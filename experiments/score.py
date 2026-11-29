"""Score test-time rules on cached views, every backbone x dataset cell.

Right = predicted correction within 15 deg of the truth (exact class for quarter turns; the right
30-deg class for arbitrary angles). Uniform prior, no review rule. 95% CIs: paired bootstrap over
pages. Passes = classifier evaluations per page (4 views of one input are one batched call).
"""
import json, math, os
from collections import defaultdict
from pathlib import Path
import numpy as np

B = Path(os.environ.get("CACHES", "bench")); RNG = np.random.default_rng(0)
lg = lambda x: np.log(np.clip(np.asarray(x, float), 1e-12, 1))
frame = lambda p: np.array([np.roll(np.asarray(p, float)[k], -k) for k in range(4)])

def hard_vote(v):  # RotBench normalised rotation voting: majority of rolled argmaxes, ties by mean prob
    c = np.bincount(v.argmax(1), minlength=4).astype(float); return c + 1e-3 * v.mean(0)

RULES = {  # name: (scorer(rec) -> 4 class scores, uses skew, views per page)
    "single view": (lambda r: lg(r["raw"][0]), False, 1),
    "control: 4 non-rotation views": (lambda r: (lg(r["raw"][0]) + lg(r["crop"][0]) + lg(r["jit"]).sum(0)) / 4, False, 4),
    "cyclic, hard vote (RotBench)": (lambda r: hard_vote(frame(r["raw"])), False, 4),
    "cyclic, arithmetic mean": (lambda r: lg(frame(r["raw"]).mean(0)), False, 4),
    "cyclic, geometric mean": (lambda r: lg(frame(r["raw"])).mean(0), False, 4),
    "single view, bias removed": (lambda r: lg(r["raw"][0]) - r["_bias"], False, 1),
    "shape-only control (blank page, same size)": (lambda r: lg(r["blank"]), False, 1),
    "classify first, then deskew (single view)": (lambda r: lg(r["raw"][0]), True, 1),
    "classify first, then deskew (cyclic)": (lambda r: lg(frame(r["raw"])).mean(0), True, 4),
    "level, single view": (lambda r: lg(r["level"][0]), True, 1),
    "level, single view, bias removed": (lambda r: lg(r["level"][0]) - r["_bias"], True, 1),
    "level + cyclic (ours)": (lambda r: lg(frame(r["level"])).mean(0), True, 4),
    "level + cyclic + EM prior": (lambda r: lg(frame(r["level"])).mean(0) + r["_prior"], True, 4),
    "content crop + cyclic": (lambda r: lg(frame(r["crop"])).mean(0), False, 4),
    "cyclic over raw + level (8 views)": (lambda r: (lg(frame(r["raw"])).mean(0) + lg(frame(r["level"])).mean(0)) / 2, True, 8),
    "cyclic over level + crop (8 views)": (lambda r: (lg(frame(r["level"])).mean(0) + lg(frame(r["crop"])).mean(0)) / 2, True, 8),
}

def correct(r, scores, skew):
    k = int(np.argmax(scores)); pred = (r["skew"] if skew else 0.0) + 90 * ((-k) % 4)
    return abs((pred - r["label"] % 360 + 180) % 360 - 180) <= 15

def gated(r, tau):  # identity view of the level page first; the other three turns only when unsure
    p = np.asarray(r["level"][0], float)
    if p.max() >= tau: return correct(r, lg(p), True), 1
    return correct(r, lg(frame(r["level"])).mean(0), True), 4

def class_bias(rows):
    """The backbone's input-independent preference per output class, estimated without labels:
    over a set of pages each shown in all four turns every true class is equally present, so the
    mean log-probability per output index is the model's bias (up to a constant)."""
    m = np.mean([lg(r["raw"]).mean(0) for r in rows], 0); return m - m.mean()

def em_prior(rows, iters=100):  # Saerens et al. 2002: EM on the vote's uniform-prior posteriors; returns log pi
    post = np.array([np.exp(s - s.max()) / np.exp(s - s.max()).sum() for s in (lg(frame(r["level"])).mean(0) for r in rows)])
    pi = np.full(4, 0.25)
    for _ in range(iters):
        w = post * pi; w /= w.sum(1, keepdims=True); pi = w.mean(0)
    return np.log(np.clip(pi, 1e-6, 1))

BIAS = {}
cells = {}
for f in sorted(B.glob("cache_*.jsonl")):
    backbone = f.stem[6:]; groups = defaultdict(list)
    for line in open(f):
        r = json.loads(line)
        if r["label"] is not None:   # Real5 photos carry no angle label; they are scored through OCR only
            groups[f"{r['dataset']}:{r['split'].replace('orb_', '').replace('_class', '')}"].append(r)
    for key in groups:  # bias for each dataset estimated on the *other* datasets only
        BIAS[key] = class_bias([r for k, g in groups.items() if k != key for r in g])
    for key, g in groups.items():
        prior = em_prior(g)   # turn frequencies of this set, estimated without its labels
        for r in g: r["_bias"] = BIAS[key]; r["_prior"] = prior
    print(f"\n## {backbone}\n\n| Rule | " + " | ".join(f"{k} (n={len(g)})" for k, g in sorted(groups.items())) + " | views |")
    print("|---|" + "---:|" * (len(groups) + 1))
    for rule, (fn, skew, views) in RULES.items():
        row = []
        for key, g in sorted(groups.items()):
            ok = np.array([correct(r, fn(r), skew) for r in g], float); cells[(backbone, key, rule)] = ok
            b = [RNG.choice(ok, len(ok)).mean() * 100 for _ in range(500)]
            row.append(f"{ok.mean()*100:.1f} [{np.percentile(b, 2.5):.1f}, {np.percentile(b, 97.5):.1f}]")
        print(f"| {rule} | " + " | ".join(row) + f" | {views} |")
    for tau in (0.9, 0.99, 0.999):
        row, passes = [], []
        for key, g in sorted(groups.items()):
            res = [gated(r, tau) for r in g]; row.append(f"{np.mean([a for a, _ in res])*100:.1f}"); passes.append(np.mean([p for _, p in res]))
        print(f"| level + gated cyclic (tau={tau}) | " + " | ".join(row) + f" | {np.mean(passes):.2f} |")

# "any backbone + ours improves": gain over the backbone's own single view, per cell
print("\n## Gain of level + cyclic over the single view, per backbone x dataset (points)\n")
keys = sorted({(b, k) for b, k, _ in cells})
gains = []
for b, k in keys:
    base, ours = cells[(b, k, "single view")], cells[(b, k, "level + cyclic (ours)")]
    d = ours.mean() - base.mean(); gains.append(d)
    n01 = int(((base == 1) & (ours == 0)).sum()); n10 = int(((base == 0) & (ours == 1)).sum())
    p = min(1.0, 2 * sum(math.comb(n01 + n10, i) for i in range(min(n01, n10) + 1)) / 2 ** max(1, n01 + n10)) if n01 + n10 else 1.0
    print(f"- {b} / {k}: {d*100:+.1f} (fixed {n10}, broken {n01}, McNemar p={p:.2g})")
pos = sum(g > 0 for g in gains); neg = sum(g < 0 for g in gains)
p_sign = sum(math.comb(pos + neg, i) for i in range(pos, pos + neg + 1)) / 2 ** (pos + neg) if pos + neg else 1
print(f"\ncells improved {pos}, worse {neg}, equal {len(gains) - pos - neg}; one-sided sign test p={p_sign:.2g}; median gain {np.median(gains)*100:+.1f}")

# level-first vs classify-first by true tilt off the nearest quarter turn (ODB-any only)
TILT = {}
print("\n## Arbitrary angles by tilt off the nearest quarter turn (ODB-any)\n")
for f in sorted(B.glob("cache_*.jsonl")):
    rows = [json.loads(l) for l in open(f)]; rows = [r for r in rows if r["dataset"] == "ODB-any"]
    if not rows: continue
    off = np.array([abs(((r["label"] % 90) + 45) % 90 - 45) for r in rows])
    line = []
    for lo, hi in ((0, 5), (5, 15), (15, 30), (30, 46)):
        sel = [r for r, o in zip(rows, off) if lo <= o < hi]
        cf = np.mean([correct(r, lg(frame(r["raw"])).mean(0), True) for r in sel]) * 100
        lf = np.mean([correct(r, lg(frame(r["level"])).mean(0), True) for r in sel]) * 100
        line.append(f"{lo}-{min(hi, 45)} deg (n={len(sel)}): classify-first {cf:.1f} / level-first {lf:.1f}")
        TILT.setdefault(f.stem[6:], []).append({"lo": lo, "hi": min(hi, 45), "n": len(sel), "classify_first": cf, "level_first": lf})
    print(f"- {f.stem[6:]}: " + "; ".join(line))

# machine-readable copy for the paper's figure and table scripts: accuracy, 95% bootstrap CI, pages
out = {}
for (b, k, rule), ok in cells.items():
    boot = [RNG.choice(ok, len(ok)).mean() * 100 for _ in range(500)]
    out.setdefault(b, {}).setdefault(k, {})[rule] = [ok.mean() * 100, np.percentile(boot, 2.5), np.percentile(boot, 97.5), len(ok)]
json.dump({"cells": out, "tilt": TILT}, open(B / "scores.json", "w"), indent=1)
