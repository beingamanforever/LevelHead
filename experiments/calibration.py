"""Is the vote's confidence honest? Expected calibration error (15 equal-width bins) and accuracy of
the single view vs level + cyclic, per backbone, on the labelled quarter-turn and any-angle sets.
The prior step (Saerens) assumes calibrated scores, so this checks that assumption (T = 1, uniform prior).
Usage: CACHES=/dir python calibration.py
"""
import json, os
from pathlib import Path
import numpy as np

B = Path(os.environ.get("CACHES", "bench"))
lg = lambda x: np.log(np.clip(np.asarray(x, float), 1e-12, 1))
frame = lambda p: np.array([np.roll(np.asarray(p, float)[k], -k) for k in range(4)])
softmax = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()

def right(r, scores, skew):
    pred = (r["skew"] if skew else 0.0) + 90 * ((-int(np.argmax(scores))) % 4)
    return abs((pred - r["label"] % 360 + 180) % 360 - 180) <= 15

def ece(conf, ok, bins=15):
    conf, ok = np.asarray(conf), np.asarray(ok, float); idx = np.minimum((conf * bins).astype(int), bins - 1)
    return sum(abs(ok[idx == b].mean() - conf[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())

def true_class(r):
    for c in range(4):
        if right(r, np.eye(4)[c], True): return c
    return None

def fit_temperature(rows):
    """T of Eq. (2) by likelihood on these rows: P = softmax(mean_j log f / T), the level + cyclic vote."""
    data = [(lg(frame(r["level"])).mean(0), true_class(r)) for r in rows]; data = [(z, c) for z, c in data if c is not None]
    nll = lambda t: -np.mean([np.log(softmax(z / t)[c] + 1e-12) for z, c in data])
    grid = np.arange(0.05, 3.001, 0.01); return float(grid[np.argmin([nll(t) for t in grid])])

def temperature_table(files):
    """Fit T on ODB-4 only; report ECE of the level + cyclic vote on every other labelled public set at T = 1 and at that T."""
    print("\n| Backbone | T fitted on ODB-4 | ECE at T = 1 (other sets, max) | ECE at fitted T (other sets, max) |\n|---|---:|---:|---:|")
    for f in files:
        rows = [r for r in map(json.loads, open(f)) if r.get("label") is not None and r["dataset"] not in ("Real", "Real5-Skew") and "level" in r]
        fit = [r for r in rows if r["dataset"] == "ODB-4"]
        if not fit: continue
        t = fit_temperature(fit); sets = {}
        for r in rows:
            if r["dataset"] != "ODB-4": sets.setdefault((r["dataset"], r["split"]), []).append(r)
        def max_ece(temp):
            out = []
            for g in sets.values():
                post = [softmax(lg(frame(r["level"])).mean(0) / temp) for r in g]
                out.append(ece([q.max() for q in post], [right(r, np.log(q), True) for r, q in zip(g, post)]))
            return max(out)
        print(f"| {f.stem.replace('cache_vlm_', '').replace('cache_', '')} | {t:.2f} | {max_ece(1.0):.3f} | {max_ece(t):.3f} |")

if __name__ == "__main__" and os.environ.get("FIT_T"):
    temperature_table(sorted(B.glob("cache_*.jsonl")) + sorted((B / "vlm").glob("cache_vlm_qwen__*.jsonl"))); raise SystemExit

if __name__ == "__main__":
    print("| Backbone | pages | one view (production order): acc / ECE | level + cyclic: acc / ECE |\n|---|---:|---|---|")
    for f in sorted(B.glob("cache_*.jsonl")):
        rows = [r for r in map(json.loads, open(f)) if r["label"] is not None and r["dataset"] != "Real"]
        out = []
        for fn in (lambda r: lg(r["raw"][0]), lambda r: lg(frame(r["level"])).mean(0)):
            post = [softmax(fn(r)) for r in rows]; ok = [right(r, np.log(p), True) for r, p in zip(rows, post)]
            out.append(f"{100 * np.mean(ok):.1f} / {ece([p.max() for p in post], ok):.3f}")
        print(f"| {f.stem[6:]} | {len(rows)} | " + " | ".join(out) + " |")
