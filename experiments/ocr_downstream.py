"""Downstream OCR: does the orientation pipeline change what a fixed OCR engine reads?

For every OmniDocBench page in ODB-4 / ODB-any and every cached backbone (CNN and VLM), each
pipeline predicts the clockwise angle that was applied; we undo it, run one OCR engine with its own
orientation handling off, and score page-level normalised edit distance (NED) against the
OmniDocBench ground truth (text blocks in reading order, whitespace removed). "oracle" undoes the
true angle (the engine's ceiling), "none" leaves the page as given. Engine outputs are cached per
(page, angle rounded to 0.1 deg), so pipelines that agree share one OCR call.
Engines: doctr (docTR db_resnet50 + crnn_vgg16_bn), ppocr (PP-OCRv5, Chinese and English), each with
its orientation handling off; doctr_auto / ppocr_auto run the same engine with its own orientation
handling on, on the page as given (the "built-in" baseline). qwen3vl8b / qwen3vl32b use a Qwen3-VL
model (OpenRouter) as the reader on every page; its "none" column is the VLM reading the page as given.
Scoring lives in ocr_table.py.
Usage: ENGINE=doctr [DEVICE=cpu] python ocr_downstream.py   (English and mixed pages only for docTR)
"""
import base64, io, json, os, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

ENGINE = os.environ.get("ENGINE", "doctr"); GPU = os.environ.get("DEVICE", "gpu") == "gpu"; B = Path(os.environ.get("BENCH", "bench")); OUT = B / "ocr"
OUT.mkdir(exist_ok=True); CACHE = OUT / f"ocr_{ENGINE}.jsonl"
DATASETS = ("ODB-4", "ODB-any", "Real5-Skew")
READERS = {"qwen3vl8b": "qwen/qwen3-vl-8b-instruct", "qwen3vl32b": "qwen/qwen3-vl-32b-instruct"}   # VLMs as OCR readers
lg = lambda x: np.log(np.clip(np.asarray(x, float), 1e-12, 1))
frame = lambda p: np.array([np.roll(np.asarray(p, float)[k], -k) for k in range(4)])
PIPELINES = {  # name: (scores from a cache record, add the measured skew)
    "production order": (lambda r: lg(r["raw"][0]), True),
    "level + cyclic (ours)": (lambda r: lg(frame(r["level"])).mean(0), True),
}

def angle(r, scores, skew):  # clockwise angle the pipeline believes was applied (score.py convention)
    return ((r["skew"] if skew else 0.0) + 90 * ((-int(np.argmax(scores))) % 4)) % 360

def em_prior(rows, iters=100):
    """Turn frequencies of an unlabelled page set (Saerens et al. 2002): EM on the vote's posteriors,
    which were computed under a uniform prior. Returns log pi, to add to the vote's scores."""
    post = np.array([np.exp(s - s.max()) / np.exp(s - s.max()).sum() for s in (lg(frame(r["level"])).mean(0) for r in rows)])
    pi = np.full(4, 0.25)
    for _ in range(iters):
        w = post * pi; w /= w.sum(1, keepdims=True); pi = w.mean(0)
    return np.log(np.clip(pi, 1e-6, 1))

def gt_text():
    pages = sorted((Path(os.environ.get("ODB", "odb")) / "data/images").glob("*"))
    gt = {p["page_info"]["image_path"]: p for p in json.load(open(os.environ.get("ODB", "odb") + "/data/OmniDocBench.json"))}
    out = {}
    for i, p in enumerate(pages):
        g = gt[p.name]; lang = g["page_info"]["page_attribute"]["language"]
        blocks = sorted((d for d in g["layout_dets"] if d.get("text")), key=lambda d: d.get("order") or 0)
        out[f"{i:04d}"] = out[p.stem] = (lang, "".join(d["text"] for d in blocks))   # ODB ids and Real5 stems
    return out

def engine():
    if ENGINE.startswith("doctr"):
        from doctr.models import ocr_predictor
        auto = ENGINE == "doctr_auto"   # docTR's page classifier plus text-angle straightening
        m = ocr_predictor("db_resnet50", "crnn_vgg16_bn", pretrained=True, assume_straight_pages=not auto,
                          detect_orientation=auto, straighten_pages=auto)
        m = m.cuda() if GPU else m
        return lambda img: m([np.asarray(img)]).render()
    if ENGINE.startswith("ppocr"):
        from paddleocr import PaddleOCR
        auto = ENGINE == "ppocr_auto"   # PP-LCNet page orientation plus text-line orientation
        m = PaddleOCR(use_doc_orientation_classify=auto, use_doc_unwarping=False, use_textline_orientation=auto, device="gpu" if GPU else "cpu")
        return lambda img: "\n".join(m.predict(np.ascontiguousarray(np.asarray(img)[:, :, ::-1]))[0]["rec_texts"])
    if ENGINE in READERS:
        import requests
        key = os.environ["OPENROUTER_API_KEY"]
        def read(img):
            img = img.copy(); img.thumbnail((1600, 1600)); buf = io.BytesIO(); img.save(buf, format="JPEG", quality=90)
            body = {"model": READERS[ENGINE], "temperature": 0, "max_tokens": 4096, "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}},
                {"type": "text", "text": "Transcribe all text in this document image in reading order. Output plain text only."}]}]}
            for attempt in range(6):
                try:
                    r = requests.post("https://openrouter.ai/api/v1/chat/completions", json=body, timeout=300, headers={"Authorization": f"Bearer {key}"})
                    r.raise_for_status(); return r.json()["choices"][0]["message"]["content"] or ""
                except Exception:  # noqa: BLE001  transient provider errors: back off and retry
                    time.sleep(min(60, 2 ** attempt))
            raise RuntimeError("OpenRouter gave up")
        return read
    raise ValueError(ENGINE)

if __name__ == "__main__":
    texts = gt_text(); keep = {"english", "en_ch_mixed"} if ENGINE.startswith("doctr") else None   # docTR reads Latin script only
    man = {(m["dataset"], m["id"]): m for m in json.load(open(B / "manifest.json")) if m["dataset"] in DATASETS}
    want = defaultdict(dict)   # (dataset, id) -> {pipeline label: angle}
    caches = sorted(B.glob("cache_*.jsonl")) + sorted((B / "vlm").glob("cache_vlm_*.jsonl"))
    api = ENGINE in READERS
    if api:   # paid readers: the two detectors the paper's OCR table reports (best CNN, a VLM); free readers take every detector
        caches = [f for f in caches if f.stem in ("cache_ppdoc", "cache_vlm_qwen__qwen3-vl-32b-instruct")]
    for f in caches:
        backbone = f.stem.replace("cache_vlm_", "vlm:").replace("cache_", "")
        recs = [json.loads(line) for line in open(f)]
        prior = {d: em_prior([r for r in recs if r["dataset"] == d]) for d in {r["dataset"] for r in recs}}
        for r in recs:
            key = (r["dataset"], r["id"])
            if key not in man or (keep and texts[r["id"]][0] not in keep): continue
            if r["label"] is not None: want[key]["oracle"] = r["label"] % 360   # Real5 photos have no angle label
            want[key]["none"] = 0.0
            if not ENGINE.endswith("_auto"):
                for name, (fn, skew) in PIPELINES.items(): want[key][f"{backbone} | {name}"] = angle(r, fn(r), skew)
                want[key][f"{backbone} | ours + EM prior"] = angle(r, lg(frame(r["level"])).mean(0) + prior[r["dataset"]], True)
    if ENGINE.endswith("_auto"): want = {k: {"built-in": 0.0} for k in want}   # the engine sees the page as given
    done = {}
    if CACHE.exists():
        for line in open(CACHE): d = json.loads(line); done[(d["dataset"], d["id"], d["angle"])] = d["text"]
    read = engine(); n = 0
    jobs = [(key, a) for key, angles in want.items() for a in sorted({round(v, 1) for v in angles.values()}) if (*key, a) not in done]
    def run(job):
        (ds, i), a = job; img = Image.open(man[(ds, i)]["path"]).convert("RGB")
        try: return ds, i, a, read(img.rotate(a, resample=Image.BICUBIC, expand=True, fillcolor="white"))
        except RuntimeError as e: print("READ_FAILED", ds, i, a, e, flush=True); return ds, i, a, None   # a rerun retries it
    print(ENGINE, "to read", len(jobs), flush=True)
    with open(CACHE, "a") as out, ThreadPoolExecutor(12 if api else 1) as pool:
        for ds, i, a, text in pool.map(run, jobs):
            if text is None: continue
            out.write(json.dumps({"dataset": ds, "id": i, "angle": a, "text": text}) + "\n"); n += 1
            if n % 200 == 0: out.flush(); print("ocr", n, flush=True)
    print("OCR_DONE", ENGINE, n, "new pages read")
