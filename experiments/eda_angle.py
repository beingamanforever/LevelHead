"""Per-page OCR quality on ODB-any against the angle each page was turned by, for every correction policy.

For each ODB-any page and each OCR engine the read texts already exist (ocr_downstream.py, one file per engine);
this joins them with the orientation caches and writes one row per page: applied angle, tilt off the nearest
quarter turn, and NED / character F1 for the page as given, classify-first, LevelHead, LevelHead + EM prior and
the true correction. eda_plot.py turns the rows into the figure.
Usage: OCR_DIR=<dir with ocr_*.jsonl> CACHES=<dir with cache_*.jsonl and vlm/> python eda_angle.py > eda_rows.json
"""
import json, os, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
from rapidfuzz.distance import Levenshtein

OCR = Path(os.environ["OCR_DIR"]); C = Path(os.environ["CACHES"]); GT = Path(os.environ.get("GT", os.environ.get("ODB", "odb") + "/data/OmniDocBench.json"))
lg = lambda x: np.log(np.clip(np.asarray(x, float), 1e-12, 1))
frame = lambda p: np.array([np.roll(np.asarray(p, float)[k], -k) for k in range(4)])
angle = lambda r, s, skew=True: ((r["skew"] if skew else 0.0) + 90 * ((-int(np.argmax(s))) % 4)) % 360
norm = lambda s: re.sub(r"\s+", "", s)
ned = lambda a, b: Levenshtein.normalized_distance(norm(a), norm(b))
def f1(a, b):
    a, b = Counter(norm(a)), Counter(norm(b)); hit = sum((a & b).values())
    return 0.0 if not hit else 2 * hit / (sum(a.values()) + sum(b.values()))

def em(rows):
    S = np.array([lg(frame(r["level"])).mean(0) for r in rows]); P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True); pi = np.full(4, .25)
    for _ in range(100): w = P * pi; w /= w.sum(1, keepdims=True); pi = w.mean(0)
    return np.log(np.clip(pi, 1e-6, 1))

def gt_texts():
    """Page index (sorted image order, as prep_data.py) -> ground-truth text, the way ocr_downstream.py builds it."""
    sys.path.insert(0, str(Path(__file__).parent)); os.environ.setdefault("ENGINE", "doctr")
    from ocr_downstream import gt_text
    return gt_text()

if __name__ == "__main__":
    texts = gt_texts(); out = []
    for engine in ("doctr", "ppocr"):
        read = {}
        for line in open(OCR / f"ocr_{engine}.jsonl"): r = json.loads(line); read[(r["dataset"], r["id"], r["angle"])] = r["text"]
        for cache, backbone in (("cache_ppdoc.jsonl", "PP-LCNet"), ("vlm/cache_vlm_qwen__qwen3-vl-32b-instruct.jsonl", "Qwen3-VL-32B")):
            recs = [r for r in map(json.loads, open(C / cache)) if r["dataset"] == "ODB-any"]; pi = em(recs)
            for r in recs:
                k = ("ODB-any", r["id"]); gt = texts[r["id"]][1]
                pol = {"as given": 0.0, "classify-first": angle(r, lg(r["raw"][0])), "classify-first + vote": angle(r, lg(frame(r["raw"])).mean(0)),
                       "LevelHead": angle(r, lg(frame(r["level"])).mean(0)), "LevelHead + EM prior": angle(r, lg(frame(r["level"])).mean(0) + pi),
                       "oracle": r["label"] % 360}
                got = {p: read.get((*k, round(a, 1))) for p, a in pol.items()}
                if any(got[p] is None for p in ("as given", "classify-first", "LevelHead", "oracle")): continue
                tilt = abs(((r["label"] % 90) + 45) % 90 - 45)
                out.append({"engine": engine, "backbone": backbone, "id": r["id"], "angle": round(r["label"] % 360, 2), "tilt": round(tilt, 2),
                            **{p: (None if t is None else [round(ned(t, gt), 4), round(f1(t, gt), 4)]) for p, t in got.items()}})
    json.dump(out, sys.stdout); print(file=sys.stderr); print("EDA_ROWS", len(out), file=sys.stderr)
