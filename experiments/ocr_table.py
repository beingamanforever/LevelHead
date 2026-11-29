"""Score the downstream OCR caches: one row per engine x dataset x backbone, every column on that
backbone's own pages, so CNN (all pages) and VLM (150-page subset) rows are each fair.

Columns: none (page as given), production order, ours, the engine's built-in orientation (its
"_auto" cache, page as given), oracle (true angle undone). Two metrics against the OmniDocBench
text: NED (normalised edit distance, reading-order sensitive) and character-bag F1 (order-free, so
multi-column reading order cannot dominate). Whitespace is removed for both.
"""
import json, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).parent)); os.environ.setdefault("ENGINE", "doctr")
from ocr_downstream import B, DATASETS, OUT, PIPELINES, angle, em_prior, frame, gt_text, lg  # noqa: E402

norm = lambda s: re.sub(r"\s+", "", s)
def f1(a, b):
    a, b = Counter(norm(a)), Counter(norm(b)); hit = sum((a & b).values())
    return 0.0 if not hit else 2 * hit / (sum(a.values()) + sum(b.values()))
def load(engine):
    p = OUT / f"ocr_{engine}.jsonl"; d = {}
    if p.exists():
        for line in open(p): r = json.loads(line); d[(r["dataset"], r["id"], r["angle"])] = r["text"]
    return d

def ned(a, b): return Levenshtein.normalized_distance(norm(a), norm(b))

if __name__ == "__main__":
    texts = gt_text(); rows = []; summary = {}
    for engine in ("doctr", "ppocr", "qwen3vl8b", "qwen3vl32b"):
        read, auto = load(engine), load(engine + "_auto")
        if not read: continue
        caches = sorted(B.glob("cache_*.jsonl")) + sorted((B / "vlm").glob("cache_vlm_*.jsonl"))
        for f in caches:
            backbone = f.stem.replace("cache_vlm_", "").replace("cache_", "").replace("qwen__", "")
            cells = defaultdict(lambda: defaultdict(list)); recs = [json.loads(l) for l in open(f)]
            prior = {d: em_prior([r for r in recs if r["dataset"] == d]) for d in {r["dataset"] for r in recs}}
            for r in recs:
                if r["dataset"] not in DATASETS: continue
                k = (r["dataset"], r["id"]); gt = texts[r["id"]][1]
                got = {"none": read.get((*k, 0.0)), "built-in": auto.get((*k, 0.0)),
                       "oracle": None if r["label"] is None else read.get((*k, round(r["label"] % 360, 1)))}
                for name, (fn, skew) in PIPELINES.items(): got[name] = read.get((*k, round(angle(r, fn(r), skew), 1)))
                got["ours + EM prior"] = read.get((*k, round(angle(r, lg(frame(r["level"])).mean(0) + prior[r["dataset"]], True), 1)))
                if any(got[c] is None for c in ("none", *PIPELINES)): continue   # page not read by this engine
                for c, t in got.items():
                    if t is not None: cells[r["dataset"]][c].append((ned(t, gt), f1(t, gt)))
            for ds, c in sorted(cells.items()):
                n = len(c["none"])
                for col, v in c.items():
                    if len(v) == n: summary.setdefault(engine, {}).setdefault(ds, {}).setdefault(backbone, {})[col] = [float(np.mean([x[0] for x in v])), float(np.mean([x[1] for x in v])), n]
                fmt = lambda col, i: f"{np.mean([x[i] for x in c[col]]):.3f}" if len(c[col]) == n else "-"
                rows.append(f"| {engine} | {ds} | {backbone} | {n} | " + " | ".join(f"{fmt(col, 0)} / {fmt(col, 1)}" for col in ("none", "production order", "level + cyclic (ours)", "ours + EM prior", "built-in", "oracle")) + " |")
    head = "| Engine | Dataset | Backbone | pages | none | production order | ours | ours + EM prior | engine built-in | oracle |\n|---|---|---|---:|---|---|---|---|---|---|\n"
    out = "Cells: NED (lower is better) / character F1 (higher is better)\n\n" + head + "\n".join(rows) + "\n"
    (OUT / "ocr_table.md").write_text(out); json.dump(summary, open(OUT / "ocr_scores.json", "w"), indent=1); print(out)
