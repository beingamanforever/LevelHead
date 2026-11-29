"""Base view images for the VLM backbones, for every public page.

Every page of the manifest (ORB, OmniDocBench, Real5).
For each page the same inputs as cache_views.py, saved once as JPEG (long side 1024) so every
model sees identical bytes:
raw, level (shared jdeskew angle, border fill, ink crop), crop, jit90, jit80, blank.
"""
import json, os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from levelhead.deskew import level as _level  # skips tilts under 1 deg, border fill, ink crop

B = Path(os.environ.get("BENCH", "bench")); V = B / "vlm" / "views"

def ink_crop(img):
    a = np.asarray(img.convert("L")) < 128; r, c = np.flatnonzero(a.any(1)), np.flatnonzero(a.any(0))
    return img if not r.size else img.crop((int(c[0]), int(r[0]), int(c[-1]) + 1, int(r[-1]) + 1))

def save(img, path):
    img = img.copy(); img.thumbnail((1024, 1024)); img.save(path, quality=90)

def prepare(job):
    m, s = job; d = Path(m["views"])
    if (d / "blank.jpg").exists(): return
    d.mkdir(parents=True, exist_ok=True)
    img = Image.open(m["path"]).convert("RGB"); img.thumbnail((1650, 1650)); s = s if abs(s) >= 1 else 0.0
    save(img, d / "raw.jpg"); save(_level(img, s), d / "level.jpg"); save(ink_crop(img), d / "crop.jpg")
    w, h = img.size
    for f in (0.9, 0.8):
        dw, dh = int(w * (1 - f) / 2), int(h * (1 - f) / 2); save(img.crop((dw, dh, w - dw, h - dh)), d / f"jit{int(f * 100)}.jpg")
    save(Image.new("RGB", img.size, "white"), d / "blank.jpg")

if __name__ == "__main__":
    subset = [m for m in json.load(open(B / "manifest.json")) if m["dataset"] != "Real"]; skews = json.load(open(B / "skew.json"))
    for m in subset: m["views"] = str(V / f"{m['dataset']}_{m['split']}_{m['id']}")
    with ProcessPoolExecutor(4) as ex: list(ex.map(prepare, [(m, skews[m["path"]]) for m in subset], chunksize=16))
    json.dump(subset, open(B / "vlm" / "subset.json", "w"))
    print("PREP_DONE", len(subset), Counter(f"{m['dataset']}:{m['split']}" for m in subset))
