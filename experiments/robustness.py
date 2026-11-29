"""Cheap robustness checks from the cached outputs (no new model calls).
1. Deskewer error: residual tilt after levelling, e = label - skew folded to [-45, 45), per arbitrary-angle set.
   |e| > 15 means even a perfect quarter-turn classifier is wrong; |e| near 45 is the wrap-around case.
2. Vote sensitivity for VLMs: LevelHead accuracy when the probability floor is raised (1e-4 -> 1e-3, 1e-2)
   and when each view keeps only its top-k answers (k = 1, 2, 3), the rest floored.
Usage: CACHES=<dir with cache_*.jsonl and vlm/> python robustness.py > ../results/robustness.md
"""
import json, os
from pathlib import Path
import numpy as np

B = Path(os.environ.get("CACHES", "bench"))
frame = lambda p: np.array([np.roll(np.asarray(p, float)[k], -k) for k in range(4)])
fold = lambda d: (d + 45) % 90 - 45
right = lambda r, s: abs(((r["skew"] + 90 * ((-int(np.argmax(s))) % 4)) - r["label"] % 360 + 180) % 360 - 180) <= 15
ANY = [("ODB-any", "omnidocbench"), ("ORB", "orb_en_12_class"), ("ORB", "orb_indic_8_class")]

def rows(f):
    return [r for r in map(json.loads, open(f)) if r.get("label") is not None and "level" in r]

print("## Deskewer residual tilt on the arbitrary-angle sets (jdeskew, from the docTR cache)\n")
print("| Set | pages | median abs error (deg) | share within 2 deg | share above 15 deg | share above 40 deg (wrap-around zone) |\n|---|---:|---:|---:|---:|---:|")
R = rows(B / "cache_doctr.jsonl")
for ds, sp in ANY:
    e = np.array([abs(fold(r["label"] - r["skew"])) for r in R if r["dataset"] == ds and r["split"] == sp])
    print(f"| {sp if ds == 'ORB' else ds} | {len(e)} | {np.median(e):.2f} | {100 * (e <= 2).mean():.1f}% | {100 * (e > 15).mean():.1f}% | {100 * (e > 40).mean():.1f}% |")

def vote(p, floor, k):
    p = np.asarray(p, float).copy()
    if k < 4:
        for v in p: v[np.argsort(v)[:4 - k]] = 0.0
    return np.log(np.clip(frame(p), floor, 1)).mean(0)

print("\n## Vote sensitivity (VLMs, all public labelled pages): LevelHead accuracy (%)\n")
cfg = [("floor 1e-4 (paper)", 1e-4, 4), ("floor 1e-3", 1e-3, 4), ("floor 1e-2", 1e-2, 4), ("top-3 per view", 1e-4, 3), ("top-2 per view", 1e-4, 2), ("top-1 per view (majority)", 1e-4, 1)]
print("| Backbone | " + " | ".join(c[0] for c in cfg) + " |\n|---|" + "---:|" * len(cfg))
for f in sorted((B / "vlm").glob("cache_vlm_qwen__qwen3-*.jsonl")):
    rs = [r for r in rows(f) if r["dataset"] not in ("Real", "Real5-Skew")]
    acc = [100 * np.mean([right(r, vote(r["level"], fl, k)) for r in rs]) for _, fl, k in cfg]
    print(f"| {f.stem.replace('cache_vlm_qwen__', '')} ({len(rs)}) | " + " | ".join(f"{a:.1f}" for a in acc) + " |")
