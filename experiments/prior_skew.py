"""Step 3 on public data: does the label-free prior help when the intake is skewed toward upright?

From ODB-4 (balanced quarter turns) and ODB-any we draw intakes whose upright share is 25% (balanced),
80%, 90% and 95%, the rest spread evenly over the other three turns (sampling pages with replacement,
seeded, 20 draws of 1,000 pages). On each draw we score LevelHead with a uniform prior and with the prior
estimated by EM on that draw's unlabelled posteriors (Saerens et al. 2002), as score.py does.
Usage: CACHES=<dir> python prior_skew.py > ../results/prior_skew.md
"""
import json, os
from pathlib import Path
import numpy as np

B = Path(os.environ.get("CACHES", "bench"))
lg = lambda x: np.log(np.clip(np.asarray(x, float), 1e-12, 1))
frame = lambda p: np.array([np.roll(np.asarray(p, float)[k], -k) for k in range(4)])
right = lambda r, s: abs(((r["skew"] + 90 * ((-int(np.argmax(s))) % 4)) - r["label"] % 360 + 180) % 360 - 180) <= 15
turn = lambda r: int(round((r["label"] % 360) / 90)) % 4   # nearest clockwise quarter turn of the page

def em(S, iters=100):
    post = np.exp(S - S.max(1, keepdims=True)); post /= post.sum(1, keepdims=True); pi = np.full(4, 0.25)
    for _ in range(iters):
        w = post * pi; w /= w.sum(1, keepdims=True); pi = w.mean(0)
    return np.log(np.clip(pi, 1e-6, 1))

# T: the temperature of Eq. (2) fitted by likelihood on balanced ODB-4 (results/temperature.md); EM needs calibrated posteriors
BACKBONES = [("cache_doctr.jsonl", "docTR", 0.89), ("cache_ppdoc.jsonl", "PP-LCNet", 0.57), ("cache_hf_mansee__swin-tiny-patch4-window7-224-img_orientation.jsonl", "Swin-T", 1.28),
             ("cache_hf_amaye15__Beit-Base-Image-Orientation-Fixer.jsonl", "BEiT-B", 1.52), ("vlm/cache_vlm_qwen__qwen3-vl-8b-instruct.jsonl", "Qwen3-VL-8B", 0.33),
             ("vlm/cache_vlm_qwen__qwen3-vl-32b-instruct.jsonl", "Qwen3-VL-32B", 0.41)]
MODE = os.environ.get("T_MODE", "fitted")   # "one": T = 1 as in the paper's default; "fitted": T from ODB-4
SHARES = [0.25, 0.80, 0.90, 0.95]
for ds in ("ODB-4", "ODB-any"):
    print(f"\n## {ds} (T {MODE}): LevelHead accuracy (%), uniform prior / EM prior, mean of 20 draws of 1,000 pages\n")
    print("| Backbone | " + " | ".join(f"{int(100 * s)}% upright" for s in SHARES) + " |\n|---|" + "---:|" * len(SHARES))
    for f, name, T in BACKBONES:
        T = 1.0 if MODE == "one" else T
        rows = [r for r in map(json.loads, open(B / f)) if r.get("dataset") == ds and r.get("label") is not None]
        by = [[r for r in rows if turn(r) == k] for k in range(4)]; cells = []
        for share in SHARES:
            p = np.array([share] + [(1 - share) / 3] * 3); uni, emp = [], []
            for d in range(20):
                rng = np.random.default_rng(1000 * d + int(100 * share)); ks = rng.choice(4, 1000, p=p)
                draw = [by[k][rng.integers(len(by[k]))] for k in ks]
                S = np.array([lg(frame(r["level"])).mean(0) for r in draw]) / T
                # score in the cache's class order: class c = turned c quarter turns counterclockwise
                pi = em(S); uni.append(np.mean([right(r, s) for r, s in zip(draw, S)])); emp.append(np.mean([right(r, s + pi) for r, s in zip(draw, S)]))
            cells.append(f"{100 * np.mean(uni):.1f} / {100 * np.mean(emp):.1f}")
        print(f"| {name} | " + " | ".join(cells) + " |")
