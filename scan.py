import math
from functools import cached_property
import cv2
import joblib
import numpy as np
import torch
from PIL import Image
from models import ARTIFACTS, CLASSES, DISPLAY, MEAN, STD, Pair, as_pixels, cnn, features, tensors

WATER_NAMES={"water","sea","river","lake","swimming pool","waterfall","fountain"}
SURFACE_NAMES={"road","dirt track","earth","sidewalk","runway","path","field","sand","floor","sidewalk"}
MATERIAL_LABEL={"asphalt":"Asphalt","concrete":"Concrete","gravel":"Gravel","dirt/mud":"Dirt or mud"}
PRETTY={"crack":"Likely cracking","repair":"Likely repair","pothole":"Possible pothole"}

def overlap(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    return x*y

def area(b):
    return (b[2]-b[0])*(b[3]-b[1])

def distance(a,b):
    return math.hypot(max(0,a[0]-b[2],b[0]-a[2]),max(0,a[1]-b[3],b[1]-a[3]))

def as_rect(box):
    return [round(v,5) for v in (box[0],box[1],box[2]-box[0],box[3]-box[1])]

def localize_water(prob, surface):
    h,w=prob.shape
    raw=(prob>=.40).astype(np.uint8)
    tidy=cv2.morphologyEx(raw,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(tidy,8)
    accepted=np.zeros_like(tidy,dtype=bool)
    regions=[]
    for i in range(1,n):
        x,y,ww,hh,count=stats[i]
        if count < .006*h*w or count > .70*h*w:continue
        here=labels==i
        if float(np.quantile(prob[here],.90))<.68 or float(prob[here].max())<.79:continue
        ring=cv2.dilate(here.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)&~here
        if not np.any(ring) or float(surface[ring].mean())<.40:continue
        accepted |= here
        box=(x/w,y/h,(x+ww)/w,(y+hh)/h)
        regions.append(dict(kind="water",label="Possible standing water",rect=as_rect(box),
                            bbox=box, detail="Looks water-covered. The surface underneath is not assessable.",
                            weight=float(prob[here].mean())))
    return accepted,sorted(regions,key=lambda r:-area(r["bbox"]))[:4]

def ratio(mask,box):
    h,w=mask.shape
    a,b,c,d=box
    crop=mask[int(b*h):max(int(b*h)+1,math.ceil(d*h)),int(a*w):max(int(a*w)+1,math.ceil(c*w))]
    return float(crop.mean()) if crop.size else 0.0

def grid():
    yield (0.,0.,1.,1.)
    for ny,nx,ww,hh in [(3,4,.37,.35),(4,5,.26,.27)]:
        for y in np.linspace(.08,1-hh,ny):
            for x in np.linspace(0,1-ww,nx):
                yield (float(x),float(y),float(x+ww),float(y+hh))

def image_crop(im,box):
    w,h=im.size
    return im.crop((round(box[0]*w),round(box[1]*h),round(box[2]*w),round(box[3]*h)))

class Scanner:
    def __init__(self,pair=None):
        from transformers import SegformerForSemanticSegmentation
        self.pair=pair or Pair()
        torch.set_num_threads(3)
        self.semantic=SegformerForSemanticSegmentation.from_pretrained(
             ARTIFACTS/"scene",local_files_only=True).float().eval()
        self.labels={int(i):n.strip().lower() for i,n in self.semantic.config.id2label.items()}
        self.water_ids=[i for i,n in self.labels.items() if n in WATER_NAMES]
        self.surface_ids=[i for i,n in self.labels.items() if n in SURFACE_NAMES]

    @cached_property
    def materials(self):
        if not (ARTIFACTS/"surface-backbone.pt").exists():
            return None
        model=cnn()
        weights=torch.load(ARTIFACTS/"surface-backbone.pt",weights_only=True,map_location="cpu")
        model.features.load_state_dict(weights["features"])
        return model.eval(),joblib.load(ARTIFACTS/"surface.joblib")

    @torch.inference_mode()
    def scene(self,image):
        a=np.asarray(image.resize((512,512),Image.Resampling.LANCZOS)).copy()
        pixels=(torch.from_numpy(a).permute(2,0,1).float()/255-MEAN)/STD
        logits=self.semantic(pixel_values=pixels[None]).logits[0]
        p=logits.softmax(0).numpy()
        return p[self.water_ids].sum(0),p[self.surface_ids].sum(0)

    @torch.inference_mode()
    def material(self,patches):
        if self.materials is None or not len(patches):return None,0.
        model,forest=self.materials
        score=forest.predict_proba(model.avgpool(model.features(tensors(patches))).flatten(1).numpy())
        s=score.mean(0)
        i=int(np.argmax(s))
        agreement=float(np.mean(score.argmax(1)==i))
        if s[i]<.56 or agreement<.60:return None,float(s[i])
        return str(forest.classes_[i]),float(s[i])

    def details_for(self, im, box, manual_material=None, manual_obscured=False):
        # For user-selected close-ups, spatial cues supplement (not replace) the learned wet patch class.
        if manual_obscured:
            return dict(decision="Needs review",reason="Surface marked as obscured. The area underneath is not assessable.")
        prob,surface=self.scene(im)
        mask,water=localize_water(prob,surface)
        selected=image_crop(im,box)
        a=self.pair.predict(selected)
        if ratio(mask,box)>=.15 or a.get("reason","") and "standing water" in a["reason"]:
            return dict(a,decision="Needs review",reason="Possible standing water in this patch. The area underneath is not assessable.")
        if manual_material in {"dirt/mud","gravel","other"}:
            return dict(a,decision="Needs review",reason="The defect models were trained on paved surfaces. We can’t reliably label defects on this material.")
        if a.get("decision")=="Needs review" and a.get("alternatives"):
            p,q=a["alternatives"][:2]
            if p["label"]==a.get("forest") and p["label"]!=DISPLAY["water"] and p["score"]>=.63 and p["score"]-q["score"]>=.24:
                return dict(a,decision="Likely "+p["label"].lower(),
                            reason="Both models favour this label, but the result still warrants review.")
            return dict(a,reason="Not enough evidence for a single label. Compare the candidates or select a smaller patch.")
        return a

    def inspect(self,image,box=(0.,0.,1.,1.),manual_material=None,manual_obscured=False):
        region=image_crop(image,box)
        prob,surface=self.scene(region)
        mask,water=localize_water(prob,surface)
        h,w=mask.shape
        context_pixels=float((surface>=.55).mean())
        possible_road=context_pixels>=.18
        if manual_obscured:
            water=[dict(kind="obscured",label="Obscured area",rect=[0,0,1,1],bbox=(0,0,1,1),
                       detail="User marked the surface as obscured. The area underneath is not assessable.",weight=1.)]
            mask[:]=True
        available=[]
        for b in grid():
            if area(b)>.9 or ratio(mask,b)>.10 or ratio(surface,b)<.45:continue
            available.append((b,as_pixels(image_crop(region,b))))
        material,mat_score=self.material([p for b,p in available[:12]])
        mat_label=MATERIAL_LABEL.get(material,"Surface material uncertain")
        if not possible_road and not manual_material:
            material=None
            mat_label="Surface material uncertain"
        if manual_material:
            material=manual_material
            mat_label=MATERIAL_LABEL.get(material,"Other / unspecified")+" (selected)"
        unpaved=material in {"gravel","dirt/mud","other"}
        defects=[]
        dry=[(b,p) for b,p in available if ratio(mask,b)<.07]
        if possible_road and not unpaved and dry:
            bounds,px=zip(*dry)
            rf=self.pair.rf.predict_proba([features(x) for x in px])
            with torch.inference_mode():dl=self.pair.cnn(tensors(px)).softmax(1).numpy()
            candidates=[]
            for b, ps, rs in zip(bounds,dl,rf):
                rank=np.argsort(ps)[::-1]
                i,j=rank[:2]
                tag=CLASSES[i]
                if tag not in PRETTY:continue
                if ps[i]-ps[j]<.25:continue
                agree=i==int(np.argmax(rs))
                if ps[i] < (.80 if agree else .94) or (tag in {"pothole","repair"} and not agree):continue
                if water and tag in {"repair","pothole"} and any(distance(b,r["bbox"])<.08 for r in water):continue
                candidates.append(dict(kind=tag,label=PRETTY[tag],bbox=b,rect=as_rect(b),
                    weight=float(ps[i]),agreement=bool(agree),
                    detail="Candidate from screening overlapping patches. Review the marked area."))
            for q in sorted(candidates,key=lambda r:(r["agreement"],r["weight"]),reverse=True):
                if not q["agreement"] and not any(other["kind"]==q["kind"] and other is not q and overlap(q["bbox"],other["bbox"])>.22*min(area(q["bbox"]),area(other["bbox"])) for other in candidates):
                    continue
                if any(overlap(q["bbox"],z["bbox"])>.45*min(area(q["bbox"]),area(z["bbox"])) for z in defects):
                    continue
                defects.append(q)
                if len(defects)==5:break
        findings=water+defects
        around=any(d["kind"]=="crack" and distance(d["bbox"],r["bbox"])<=.17 for d in defects for r in water if r["kind"]=="water")
        if around:
            summary="Likely cracking near standing water. The surface underneath the water is not assessable."
        elif water:
            summary="One or more areas may be obscured. The surface underneath is not assessable."
        elif defects:
            summary="Visible defect candidates found. Inspect the marked areas."
        else:
            summary="No reliable feature identified. This does not mean the road is clear."
        if unpaved:
            limit="Paved-road defect labels are withheld on this surface. Obscured areas can still be flagged."
        elif not possible_road:
            limit="Road surface was not confidently located. Select a road area or supply a closer photo."
        else:
            limit="Screening only. Candidates are not precise outlines or a safety assessment."
        x,y,ex,ey=box
        for r in findings:
            a,b,c,d=r.pop("bbox")
            r["rect"]=as_rect((x+a*(ex-x),y+b*(ey-y),x+c*(ex-x),y+d*(ey-y)))
            r.pop("weight",None)
        return dict(summary=summary, surface=mat_label,material=material, material_score=round(mat_score,3),
                    note=limit,findings=findings, tiles_checked=len(dry))
