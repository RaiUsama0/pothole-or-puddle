from pathlib import Path
import joblib
import numpy as np
from PIL import Image
import torch
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

BASE = Path(__file__).resolve().parent
ARTIFACTS = BASE/"artifacts"
MEAN = torch.tensor([.485,.456,.406]).view(3,1,1)
STD = torch.tensor([.229,.224,.225]).view(3,1,1)
CLASSES = ("crack","intact","pothole","repair","water")
DISPLAY = dict(crack="Crack", intact="Intact-looking road", pothole="Pothole", repair="Repaired patch", water="Possible standing water")

def as_pixels(im):
    return np.asarray(im.convert("RGB").resize((96,96),Image.Resampling.LANCZOS))

def features(pixels):
    a = pixels.astype(np.float32)/255
    g = a @ np.array([.299,.587,.114],dtype=np.float32)
    gy,gx = np.gradient(g)
    magnitude = np.hypot(gx,gy)
    angle = (np.arctan2(gy,gx)+np.pi) % np.pi
    result = []
    for y in range(0,96,32):
        for x in range(0,96,32):
            s = np.s_[y:y+32,x:x+32]
            rgb, gray, mag = a[s],g[s],magnitude[s]
            result.extend(rgb.mean((0,1)))
            result.extend(rgb.std((0,1)))
            result.extend(np.quantile(gray,[.10,.25,.5,.75,.90]))
            result.extend(np.histogram(angle[s], bins=8,range=(0,np.pi),weights=mag)[0]/(mag.size+1e-6))
            result.extend([mag.mean(),mag.std(),np.quantile(mag,.90)])
    return np.array(result,dtype=np.float32)

def tensors(pixels):
    a = torch.as_tensor(np.array(pixels)).permute(0,3,1,2).float()/255
    return (a-MEAN)/STD

def cnn(pretrained=False):
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features,len(CLASSES))
    return model

def classify(dl, rf, rules):
    order = np.argsort(dl)[::-1]
    i,j = order[:2]
    candidate = CLASSES[i]
    if candidate == "water":
        return "Needs review", "Possible standing water. We can’t assess the surface underneath."
    if dl[i] < rules["min_score"] or dl[i]-dl[j] < rules["min_margin"]:
        return "Needs review", "The model cannot separate its top candidates reliably."
    if i != np.argmax(rf) and dl[i] < rules["disagreement_score"]:
        return "Needs review", "The models disagree and the leading score is not strong enough."
    return DISPLAY[candidate], None

class Pair:
    def __init__(self):
        import json
        torch.set_num_threads(2)
        self.rf = joblib.load(ARTIFACTS/"forest.joblib")
        self.cnn = cnn()
        self.cnn.load_state_dict(torch.load(ARTIFACTS/"mobile.pt",map_location="cpu",weights_only=True))
        self.cnn.eval()
        self.rules = json.loads((ARTIFACTS/"rules.json").read_text())

    def predict(self, im):
        p = as_pixels(im)
        if np.max(p.astype(float).std(axis=(0,1))) < 3.0:
            return dict(decision="Needs review", reason="There is too little texture to assess the selection.")
        rf = self.rf.predict_proba([features(p)])[0]
        with torch.inference_mode():
            dl = self.cnn(tensors([p])).softmax(1)[0].numpy()
        label, reason = classify(dl,rf,self.rules)
        order = np.argsort(dl)[::-1][:3]
        return dict(decision=label, reason=reason, forest=DISPLAY[CLASSES[np.argmax(rf)]],
                    alternatives=[dict(label=DISPLAY[CLASSES[i]],score=round(float(dl[i]),4)) for i in order])
