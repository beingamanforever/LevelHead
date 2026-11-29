"""Three controls from cached outputs (no new model calls), for the claims about the vote and the order.

1. Bias injection: add a known bias b to one output class of every view's log-probabilities (the "upright" answer)
   and compare the geometric vote with majority and arithmetic-mean votes as b grows (Proposition 3 in practice,
   including the probability floor).
2. Equivariance across two rotations of the same page: ODB-4 page i and ODB-any page i are the same page turned by
   different angles; the predictions should differ by exactly the difference of the true angles (within 15 deg).
3. Attribution with the ink crop held fixed (CNNs): the "crop" views are the raw page cropped to its ink without
   levelling, so crop + cyclic vs level + cyclic isolates the deskew, and classify-first + cyclic vs crop + cyclic
   isolates the crop.
Usage: CACHES=<dir> python controls.py > ../results/controls.md
"""
import json, os
from pathlib import Path
import numpy as np

B = Path(os.environ.get("CACHES", "bench"))
lg = lambda x: np.log(np.clip(np.asarray(x, float), 1e-4, 1))   # the paper's floor
frame = lambda p: np.array([np.roll(np.asarray(p, float)[k], -k) for k in range(4)])
pred = lambda r, s, skew=True: ((r["skew"] if skew else 0.0) + 90 * ((-int(np.argmax(s))) % 4)) % 360
err = lambda a, b: abs((a - b + 180) % 360 - 180)
right = lambda r, s, skew=True: err(pred(r, s, skew), r["label"] % 360) <= 15
rows = lambda f: [r for r in map(json.loads, open(B / f)) if r.get("label") is not None and "level" in r]

def geo(L): return frame(L).mean(0)
def arith(L): return np.log(np.exp(frame(L)).mean(0))
def major(L): F = frame(L); return np.bincount(F.argmax(1), minlength=4) + 1e-3 * F.mean(0)

print("## 1. Bias injection (Qwen3-VL-32B and Qwen3-VL-8B, ODB-any, level views): LevelHead accuracy (%)\n")
print("| Backbone | bias b on the 'upright' answer | geometric | majority | arithmetic |\n|---|---:|---:|---:|---:|")
for f, name in (("vlm/cache_vlm_qwen__qwen3-vl-32b-instruct.jsonl", "Qwen3-VL-32B"), ("vlm/cache_vlm_qwen__qwen3-vl-8b-instruct.jsonl", "Qwen3-VL-8B")):
    rs = [r for r in rows(f) if r["dataset"] == "ODB-any"]
    for b in (0, 1, 2, 4, 8):
        acc = {}
        for nm, rule in (("geo", geo), ("maj", major), ("ari", arith)):
            ok = []
            for r in rs:
                L = lg(r["level"]); L[:, 0] += b   # class 0 of every view = "upright" in that view's frame
                L = L - np.log(np.exp(L).sum(1, keepdims=True))   # renormalise each view
                ok.append(right(r, rule(L)))
            acc[nm] = 100 * np.mean(ok)
        print(f"| {name} | {b} | {acc['geo']:.1f} | {acc['maj']:.1f} | {acc['ari']:.1f} |")

print("\n## 2. Equivariance across two rotations of the same page (ODB-4 page i vs ODB-any page i)\n")
print("| Backbone | pages | LevelHead consistent | classify-first + vote consistent |\n|---|---:|---:|---:|")
for f, name in (("cache_doctr.jsonl", "docTR"), ("cache_ppdoc.jsonl", "PP-LCNet"), ("cache_hf_mansee__swin-tiny-patch4-window7-224-img_orientation.jsonl", "Swin-T"),
                ("cache_hf_amaye15__Beit-Base-Image-Orientation-Fixer.jsonl", "BEiT-B"), ("vlm/cache_vlm_qwen__qwen3-vl-8b-instruct.jsonl", "Qwen3-VL-8B"),
                ("vlm/cache_vlm_qwen__qwen3-vl-32b-instruct.jsonl", "Qwen3-VL-32B")):
    rs = rows(f); a = {r["id"]: r for r in rs if r["dataset"] == "ODB-4"}; b_ = {r["id"]: r for r in rs if r["dataset"] == "ODB-any"}
    ids = sorted(set(a) & set(b_)); out = []
    for views in ("level", "raw"):
        ok = [err((pred(b_[i], geo(lg(b_[i][views]))) - pred(a[i], geo(lg(a[i][views])))) % 360, (b_[i]["label"] - a[i]["label"]) % 360) <= 15 for i in ids]
        out.append(100 * np.mean(ok))
    print(f"| {name} | {len(ids)} | {out[0]:.1f}% | {out[1]:.1f}% |")

print("\n## 3. Attribution with the ink crop held fixed (CNNs, ODB-any): accuracy (%)\n")
print("| Backbone | classify-first + vote | crop + vote (no levelling) | level (with crop) + vote = LevelHead |\n|---|---:|---:|---:|")
for f, name in (("cache_doctr.jsonl", "docTR"), ("cache_ppdoc.jsonl", "PP-LCNet"), ("cache_hf_mansee__swin-tiny-patch4-window7-224-img_orientation.jsonl", "Swin-T"),
                ("cache_hf_amaye15__Beit-Base-Image-Orientation-Fixer.jsonl", "BEiT-B")):
    rs = [r for r in rows(f) if r["dataset"] == "ODB-any"]
    cf = np.mean([right(r, geo(lg(r["raw"]))) for r in rs]); cr = np.mean([right(r, geo(lg(r["crop"]))) for r in rs]); lv = np.mean([right(r, geo(lg(r["level"]))) for r in rs])
    print(f"| {name} | {100 * cf:.1f} | {100 * cr:.1f} | {100 * lv:.1f} |")
