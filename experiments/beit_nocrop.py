"""Ablation: is BEiT's loss with levelling caused by the ink crop? Level + cyclic on the levelled page
without the ink crop (border fill and expand kept), compared with the cached run that crops.
Labelled public datasets only; scored as in score.py (right = within 15 deg).
Usage: python beit_nocrop.py
"""
import json, os
from collections import defaultdict
import numpy as np
from PIL import Image
os.environ["BACKBONE"] = "hf:amaye15/Beit-Base-Image-Orientation-Fixer"
import cache_views as cv  # noqa: E402
from levelhead.deskew import level  # noqa: E402

B = cv.B; OUT = B / "ablation_beit_nocrop.jsonl"
lg = lambda x: np.log(np.clip(np.asarray(x, float), 1e-12, 1))
frame = lambda p: np.array([np.roll(np.asarray(p, float)[k], -k) for k in range(4)])

def level_no_crop(img, s):  # the levelled page without its final ink crop
    return level(img, s, crop_to_ink=False)

def right(r, scores):
    pred = r["skew"] + 90 * ((-int(np.argmax(scores))) % 4)
    return abs((pred - r["label"] % 360 + 180) % 360 - 180) <= 15

if __name__ == "__main__":
    probs = cv.make_backbone(os.environ["BACKBONE"]); skews = json.load(open(B / "skew.json"))
    cached = {r["path"]: r for r in map(json.loads, open(B / "cache_hf_amaye15__Beit-Base-Image-Orientation-Fixer.jsonl"))
              if r["label"] is not None and r["dataset"] != "Real"}
    done = {json.loads(l)["path"] for l in open(OUT)} if OUT.exists() else set()
    with open(OUT, "a") as out:
        for n, (path, r) in enumerate(cached.items()):
            if path in done: continue
            img = Image.open(path).convert("RGB"); img.thumbnail((1650, 1650))
            views = [np.rot90(np.asarray(level_no_crop(img, r["skew"])), k) for k in range(4)]
            out.write(json.dumps({"path": path, "level_nocrop": np.round(probs(views), 6).tolist()}) + "\n")
            if n % 500 == 0: out.flush(); print("beit nocrop", n, len(cached), flush=True)
    res = defaultdict(lambda: [[], []])
    for d in map(json.loads, open(OUT)):
        r = cached[d["path"]]; key = f"{r['dataset']}:{r['split']}"
        res[key][0].append(right(r, lg(frame(r["level"])).mean(0))); res[key][1].append(right(r, lg(frame(d["level_nocrop"])).mean(0)))
    print("| Dataset | pages | level + cyclic, ink crop | level + cyclic, no crop |\n|---|---:|---:|---:|")
    for k, (a, b) in sorted(res.items()): print(f"| {k} | {len(a)} | {100 * np.mean(a):.1f} | {100 * np.mean(b):.1f} |")
