import json
import math
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError
from models import BASE
from scan import Scanner

app=Flask(__name__)
app.config["MAX_CONTENT_LENGTH"]=12*1024*1024
EXAMPLES=BASE/"data/examples"
Image.MAX_IMAGE_PIXELS=24_000_000
MATERIALS={"asphalt","concrete","gravel","dirt/mud","other"}

def examples():
    return json.loads((EXAMPLES/"replay.json").read_text())

def checked_box(box,size):
    if not isinstance(box,list) or len(box)!=4 or not all(type(n) in (int,float) and math.isfinite(n) for n in box):
        raise ValueError("Draw a rectangle inside the image.")
    x,y,w,h=box
    if min(box)<0 or x+w>1.000001 or y+h>1.000001:
        raise ValueError("Draw a rectangle inside the image.")
    iw,ih=size
    if min(round((x+w)*iw)-round(x*iw),round((y+h)*ih)-round(y*ih))<12:
        raise ValueError("Draw a slightly larger rectangle.")
    return x,y,min(1.,x+w),min(1.,y+h)

@app.get("/")
def index():
    return render_template("index.html",examples=examples())

@app.get("/sample/<key>")
def sample(key):
    item=next((e for e in examples() if e["key"]==key),None)
    if item is None:return "",404
    return send_from_directory(EXAMPLES,item.get("file",f"{key}.jpg"))

@app.post("/inspect")
def inspect():
    f=request.files.get("photo")
    key=request.form.get("sample")
    item=next((e for e in examples() if e["key"]==key),None) if not f else None
    if not f and item is None:
        return jsonify(error="Choose a photo first."),400
    try:
        with Image.open(f.stream if f else EXAMPLES/item.get("file",f"{key}.jpg")) as src:
            if src.format not in {"PNG","JPEG","MPO","WEBP"} or src.width*src.height>24_000_000:
                return jsonify(error="Use a JPEG, PNG or WebP under 24 megapixels."),400
            im=ImageOps.exif_transpose(src).convert("RGB")
        bounds=checked_box(json.loads(request.form.get("box","[0,0,1,1]")),im.size)
        mode=request.form.get("mode","scan")
        if mode not in {"scan","patch"}:return jsonify(error="Unrecognised mode."),400
        material=request.form.get("material")
        if material not in MATERIALS:material=None
        if "scanner" not in app.extensions:app.extensions["scanner"]=Scanner()
        engine=app.extensions["scanner"]
        obscured=request.form.get("obscured")=="1"
        if mode=="patch":
            return jsonify(engine.details_for(im,bounds,manual_material=material,manual_obscured=obscured))
        return jsonify(engine.inspect(im,bounds,manual_material=material,manual_obscured=obscured))
    except (ValueError,TypeError,UnidentifiedImageError,Image.DecompressionBombError):
        return jsonify(error="Couldn’t read the image or selection. Try a smaller photo and a slightly larger box."),400
    except FileNotFoundError:
        return jsonify(error="Cannot find the model files. Extract the full v3 ZIP before running."),503

@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Photo exceeds the 12 MB upload limit."),413

if __name__=="__main__":
    app.run(host="127.0.0.1",port=5000)
