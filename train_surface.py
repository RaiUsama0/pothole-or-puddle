import concurrent.futures as cf
import hashlib
import io
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
import random
import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import torch
from models import Pair, as_pixels, tensors, ARTIFACTS, BASE

REPO="rezzzq/RSCD-1million"
HF="https://huggingface.co"
DATA=BASE/"data"
MATERIALS=("asphalt","concrete","dirt/mud","gravel")
CATEGORIES={
"asphalt":["dry_asphalt_smooth","wet_asphalt_smooth","water_asphalt_slight"],
"concrete":["dry_concrete_smooth","wet_concrete_smooth","water_concrete_smooth"],
"dirt/mud":["dry_mud","wet_mud","water_mud"],
"gravel":["dry_gravel","wet_gravel","water_gravel"],
}

def get(url):
    p=subprocess.run(["curl","-fLsS","--max-time","11",url],capture_output=True)
    return p.stdout if p.returncode==0 else b""

def download(job):
    label, group, path=job
    out=DATA/"surface-crops"/Path(path).name
    raw=out.read_bytes() if out.exists() else get(f"{HF}/datasets/{REPO}/resolve/main/{path}")
    if not raw:return None
    try:
        with Image.open(io.BytesIO(raw)) as img:
            px=as_pixels(img)
    except OSError:
        return None
    if not out.exists():out.write_bytes(raw)
    return label,group,path,hashlib.sha256(raw).hexdigest(),px

def collect():
    (DATA/"surface-crops").mkdir(parents=True,exist_ok=True)
    rng=random.Random(76)
    tasks=[]
    for label,cats in CATEGORIES.items():
        for cat in cats:
            url=f"{HF}/api/datasets/{REPO}/tree/main/train/{cat}?limit=1000"
            try: ls=json.loads(get(url))
            except ValueError:continue
            paths=[r["path"] for r in ls if r["path"].lower().endswith(".jpg")]
            rng.shuffle(paths)
            # Vary the capture date rather than taking a run of adjacent frames.
            dates=Counter()
            subset=Counter()
            for p in paths:
                m=re.match(r"\d{8}",Path(p).name)
                if m is None:continue
                day=m.group()
                test=int(hashlib.sha256(day.encode()).hexdigest(),16)%10<3
                if dates[day]>=14 or subset[test]>=(22 if test else 40):continue
                dates[day]+=1
                subset[test]+=1
                tasks.append((label,day,p))
    with cf.ThreadPoolExecutor(max_workers=24) as ex:
        rows=[r for r in ex.map(download,tasks) if r is not None]
    result=[]
    seen=set()
    for label,group,path,sha,p in rows:
        if sha in seen:continue
        seen.add(sha)
        split="test" if int(hashlib.sha256(group.encode()).hexdigest(),16)%10<3 else "train"
        result.append((dict(label=label,day=group,path=path,sha256=sha,split=split),p))
    return result

def embeddings(model,px):
    pixels=tensors(px)
    with torch.inference_mode():
        chunks=[model.avgpool(model.features(x)).flatten(1).numpy() for x in pixels.split(32)]
    return np.concatenate(chunks)

def main():
    tagged=collect()
    rows=[a for a,_ in tagged]
    px=np.stack([p for _,p in tagged])
    yes=np.array([r["split"]=="train" for r in rows])
    truth=np.array([r["label"] for r in rows])
    y_counts=Counter(zip(yes,truth))
    print(y_counts,flush=True)
    if any(y_counts[a,b]<5 for a in [False,True] for b in MATERIALS):
        raise RuntimeError("Not enough capture-day-separated examples for all four materials.")
    # Freeze the ImageNet backbone: the defect model was trained for a different task.
    from models import cnn
    model=cnn(pretrained=True).eval()
    torch.set_num_threads(4)
    em=embeddings(model,px)
    forest=RandomForestClassifier(n_estimators=180,min_samples_leaf=3,random_state=76,class_weight="balanced",n_jobs=4)
    forest.fit(em[yes],truth[yes])
    pred=forest.predict(em[~yes])
    torch.save({"features":{k:v.half() if v.is_floating_point() else v for k,v in model.features.state_dict().items()}},
               ARTIFACTS/"surface-backbone.pt")
    joblib.dump(forest,ARTIFACTS/"surface.joblib",compress=3)
    report=classification_report(truth[~yes],pred,labels=MATERIALS,output_dict=True,zero_division=0)
    report["matrix_order"]=MATERIALS
    report["confusion"]=confusion_matrix(truth[~yes],pred,labels=MATERIALS).tolist()
    report["train_n"]=int(sum(yes))
    report["test_n"]=int(sum(~yes))
    (ARTIFACTS/"surface_metrics.json").write_text(json.dumps(report,indent=2))
    (DATA/"surface_manifest.json").write_text(json.dumps(rows,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
