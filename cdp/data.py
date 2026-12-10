import json
import urllib.request
import zipfile
from pathlib import Path

import tifffile

ZENODO_RECORD = "25014629"
ARCHIVE = "single-shot-coded-diffraction-data.zip"


def download(root):
    root = Path(root)
    if (root / "brno/frames.json").exists():
        return
    root.mkdir(parents=True, exist_ok=True)
    zip_path = root / ARCHIVE
    url = f"https://zenodo.org/records/{ZENODO_RECORD}/files/{ARCHIVE}?download=1"
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(root)
    zip_path.unlink()


def read_json(path):
    with open(path) as f:
        return json.load(f)


class Dataset:
    def __init__(self, root, name):
        self.root = Path(root) / name
        self.calibration = read_json(self.root / "calibration.json")
        self.instrument_phase = tifffile.imread(self.root / "instrument_phase.tif")

    def shift(self, key):
        s = self.calibration["shift"]
        return tuple(s[key] if isinstance(s, dict) else s)

    def signal(self, key):
        return tifffile.imread(self.root / "signals" / f"{key}.tif")

    def mask(self, key):
        return tifffile.imread(self.root / "masks" / f"{key}.tif")

    def measurement(self, key):
        return tifffile.imread(self.root / "measurements" / f"{key}.tif")


def brno_frames(root):
    info = read_json(Path(root) / "brno/frames.json")
    frames = [f for f in info["frames"] if f not in info["excluded"]]
    return frames, info["gallery"]
