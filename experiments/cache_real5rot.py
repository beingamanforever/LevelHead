"""Orientation backbones on Real5-Rot (real photographs turned by known angles), in the cache_views.py format.

Per image: the four counterclockwise turns of the raw photo (classify-first), of the photo levelled with
jdeskew's angle (the paper's Step 1) and of the photo levelled with the projection-profile angle (the
camera-capture Step 1), each with the same border fill and ink crop as cache_views.py.
Usage: BACKBONE=hf:mansee/swin-tiny-patch4-window7-224-img_orientation python cache_real5rot.py
"""
import json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
from cache_views import BACKBONE, _level, make_backbone   # noqa: E402

D = Path(os.environ.get("ROT_DIR", "bench/real5rot"))   # DISE-any: ROT_DIR=.../dise_any

if __name__ == "__main__":
    probs = make_backbone(BACKBONE)
    man = json.load(open(D / "manifest.json")); skews = json.load(open(D / "skew.json"))
    hann = os.environ.get("HANN") == "1"   # only the views levelled by Hann-tapered jdeskew (skew_hann.json), in a side file
    out_path = D / f"cache_{BACKBONE.replace('/', '__').replace(':', '_')}{'_hann' if hann else ''}.jsonl"
    if hann: skh = json.load(open(D / "skew_hann.json"))
    done = {json.loads(l)["file"] for l in open(out_path)} if out_path.exists() else set()
    with open(out_path, "a") as out:
        for n, m in enumerate(man):
            if m["file"] in done or (hann and m["file"] not in skh): continue   # Hann angles exist for RotAny only
            img = Image.open(D / m["file"]).convert("RGB"); img.thumbnail((1650, 1650))
            sj, sp = (s if abs(s) >= 1 else 0.0 for s in (skews[m["file"]]["jdeskew"], skews[m["file"]]["profile"]))
            rec = {**m, "skew": sj, "skew_p": sp}
            views = (("raw", img), ("level", _level(img, sj)), ("level_p", _level(img, sp)))
            if hann:
                sh = skh[m["file"]] if abs(skh[m["file"]]) >= 1 else 0.0; rec = {**m, "skew_h": sh}; views = (("level_h", _level(img, sh)),)
            for name, inp in views:
                rec[name] = np.round(probs([np.rot90(np.asarray(inp), k) for k in range(4)]), 6).tolist()
            out.write(json.dumps(rec) + "\n")
            if n % 300 == 0: print(BACKBONE, n, len(man), flush=True)
    print("REAL5ROT_CACHE_DONE", BACKBONE)
