"""Score the Tesseract OSD runs (tess_osd.py) with the paper's rule: right = within 15 deg of the truth.

OSD's "Rotate: r" is mapped to a clockwise page turn by r -> (sign * r) mod 360. The sign is chosen once,
on ODB-4 single views only, and then fixed for every set (reported in the output).
Pipelines: classify-first (OSD on the raw page, then deskew), level-first single view (OSD on the level
page), and LevelHead with OSD as backbone (majority over the four rolled turns of the level page; OSD
gives no probabilities, so the geometric vote reduces to a majority vote, ties broken by OSD confidence).
Pages where OSD finds too little text count as wrong. Usage: python tess_score.py tess_osd.jsonl
"""
import json, sys
from collections import defaultdict
import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1]) if "error" not in l]
err = lambda a, lab: abs((a - lab % 360 + 180) % 360 - 180)

def turn_of(o, sign):  # OSD answer for one view -> clockwise quarter turn of that view's page, or None
    return None if o is None else (sign * o[0]) % 360

def predict(r, rule, sign):
    if rule == "classify-first":
        t = turn_of(r["raw"], sign); return None if t is None else (t + r["skew"]) % 360   # undo quarter turn, then deskew
    views = r["level"]
    if rule == "level, single view":
        t = turn_of(views[0], sign); return None if t is None else (t + r["skew"]) % 360
    votes = np.zeros(4)   # view k is the level page turned k quarter turns counterclockwise: roll its answer back
    for k, o in enumerate(views):
        t = turn_of(o, sign)
        if t is not None: votes[int(round(((t + 90 * k) % 360) / 90)) % 4] += 1 + 1e-3 * o[1]   # view k = level page turned k ccw, so page turn = view turn + k
    return None if not votes.any() else (90 * int(votes.argmax()) + r["skew"]) % 360

def acc(rs, rule, sign):
    return 100 * np.mean([(p := predict(r, rule, sign)) is not None and err(p, r["label"]) <= 15 for r in rs])

odb4 = [r for r in rows if r["dataset"] == "ODB-4"]
sign = max((1, -1), key=lambda s: acc(odb4, "level, single view", s) + acc(odb4, "classify-first", s))
groups = defaultdict(list)
for r in rows: groups[f"{r['dataset']}:{r['split'].replace('orb_', '').replace('_class', '')}"].append(r)
rules = ["classify-first", "level, single view", "LevelHead (majority of 4)"]
print(f"OSD sign chosen on ODB-4: {sign}\n\n| Set | pages | " + " | ".join(rules) + " | OSD found no text (raw) |\n|---|---:|" + "---:|" * (len(rules) + 1))
for k, g in sorted(groups.items()):
    print(f"| {k} | {len(g)} | " + " | ".join(f"{acc(g, r, sign):.1f}" for r in rules) + f" | {100 * np.mean([r['raw'] is None for r in g]):.1f}% |")
