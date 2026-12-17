"""Retrieve the pinned v3 model and demo files for a source checkout."""

from hashlib import sha256
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile


URL = "https://github.com/RaiUsama0/pothole-or-puddle/releases/download/v3.0.0/Pothole-or-Puddle-v3.zip"
SHA256 = "e585ae3f70a3422937f6c28189aeccfc63c73adeee5c3cc442cb02dda687d4b6"
BUNDLED_DIRS = {"artifacts", "data", "licenses", "templates", "tests"}


def install(archive, root):
    with ZipFile(archive) as bundle:
        for member in bundle.infolist():
            parts = PurePosixPath(member.filename).parts
            if member.is_dir() or len(parts) < 3 or parts[1] not in BUNDLED_DIRS:
                continue
            relative = Path(*parts[1:])
            target = (root / relative).resolve()
            if not target.is_relative_to(root):
                raise RuntimeError("Unexpected path in the release archive")
            if target.exists():
                print(f"Keeping existing {relative}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as source, target.open("xb") as output:
                copyfileobj(source, output)


def main():
    root = Path(__file__).resolve().parent
    with TemporaryDirectory() as temp:
        archive = Path(temp) / "release.zip"
        print("Downloading the v3.0.0 bundle (about 18 MB)...")
        with urlopen(URL, timeout=60) as source, archive.open("wb") as output:
            copyfileobj(source, output)
        if sha256(archive.read_bytes()).hexdigest() != SHA256:
            raise SystemExit("Release checksum did not match. No files were installed.")
        install(archive, root)
    print("Ready. Install requirements.txt and run app.py.")


if __name__ == "__main__":
    main()
