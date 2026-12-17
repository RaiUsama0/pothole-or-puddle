import csv
import json
from pathlib import Path
from PIL import Image, ImageOps
from scan import Scanner

def main():
    import sys
    base=Path(sys.argv[1])
    rows=json.loads((base/"replay.json").read_text())
    model=Scanner()
    out=[]
    for row in rows:
        with Image.open(base/f'{row["key"]}.jpg') as im:
            img=ImageOps.exif_transpose(im).convert("RGB")
        result=model.inspect(img)
        kinds=sorted({r["kind"] for r in result["findings"]})
        out.append(dict(image=row["key"],visual_category=row["label"],water_flag="water" in kinds,
                        visible_candidates=";".join(kinds),source=row["source"]))
    with open("artifacts/photo_replay.csv","w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    for label in ("obscured","visible_pothole","repair"):
        records=[r for r in out if r["visual_category"]==label]
        print(label,sum(r["water_flag"] for r in records),len(records))
if __name__=="__main__":
    main()
