from pathlib import Path
import zipfile

base=Path(__file__).resolve().parent
out=base.parent/"Pothole-or-Puddle-v3.zip"
paths=[*base.glob("*.py"), *base.glob("*.md"), base/"requirements.txt",
       *base.glob("artifacts/**/*"),*base.glob("templates/*.html"),*base.glob("tests/*.py"),
       *base.glob("data/examples/*"),base/"data/surface_manifest.json",*base.glob("licenses/*")]
with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in dict.fromkeys(paths):
        if p.is_file():
            z.write(p,Path("pothole-or-puddle-v3")/p.relative_to(base))
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    assert not any("library-read-" in n or "surface-crops/" in n for n in z.namelist())
    print(len(z.namelist()), "files,",out.stat().st_size,"bytes")
