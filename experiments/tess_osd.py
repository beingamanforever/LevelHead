"""Tesseract OSD as an orientation backbone (the classify-first system named in the introduction).

Per public labelled page: OSD on the raw page (classify-first) and on the four counterclockwise turns
of the level page (LevelHead with a non-probabilistic backbone). OSD returns "Rotate: r" (degrees to
turn the image clockwise to make it upright, so r is also the clockwise turn of the page) and a
confidence; we store r per view and score after the run. A failed OSD call (too little text) stores None.
Usage: P=2 python tess_osd.py   (writes vlm/views-based cache to tess_osd.jsonl; resumable)
"""
import json, os, re, subprocess, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

B = Path(os.environ.get("BENCH", "bench")); OUT = B / "tess_osd.jsonl"; TESS = os.environ.get("TESS", "tesseract")

def osd(img):
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        img.save(f.name); r = subprocess.run([TESS, f.name, "stdout", "--psm", "0"], capture_output=True, text=True, timeout=120)
    rot = re.search(r"Rotate:\s*(\d+)", r.stdout); conf = re.search(r"Orientation confidence:\s*([\d.]+)", r.stdout)
    return [int(rot.group(1)), float(conf.group(1))] if rot else None

def page(m):
    v = Path(m["views"]); load = lambda n: Image.open(v / f"{n}.jpg").convert("RGB")
    rec = {k: m[k] for k in ("dataset", "split", "id", "label", "skew")}
    try:
        rec["raw"] = osd(load("raw")); lv = np.asarray(load("level"))
        rec["level"] = [osd(Image.fromarray(np.ascontiguousarray(np.rot90(lv, k)))) for k in range(4)]   # k counterclockwise turns
    except Exception as e:  # noqa: BLE001  one bad page must not stop the run
        rec["error"] = str(e)[:200]
    return rec

if __name__ == "__main__":
    subset = json.load(open(B / "vlm" / "subset.json")); skews = json.load(open(B / "skew.json"))
    for m in subset: s = skews[m["path"]]; m["skew"] = s if abs(s) >= 1 else 0.0
    key = lambda m: (m["dataset"], m["split"], m["id"])
    done = {key(json.loads(l)) for l in open(OUT)} if OUT.exists() else set()
    todo = [m for m in subset if key(m) not in done]; print("tesseract osd todo", len(todo), flush=True)
    with open(OUT, "a") as out, ProcessPoolExecutor(int(os.environ.get("P", "2"))) as ex:
        for n, rec in enumerate(ex.map(page, todo, chunksize=8)):
            out.write(json.dumps(rec) + "\n"); out.flush()
            if n % 200 == 0: print("osd", n, flush=True)
    print("OSD_DONE", len(todo), flush=True)
