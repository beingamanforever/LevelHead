"""Hann-tapered jdeskew (deskew_real.hann_angle) for every arbitrary-angle page of the benchmark manifest and for
DISE-any, to compare with skew.json (plain jdeskew) and skew_profile.json. Writes skew_hann.json next to each manifest.
Usage: python skew_hann.py <bench_dir>
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from PIL import Image
from deskew_real import hann_angle

B = Path(sys.argv[1])
def one(job):
    root, rel = job
    im = Image.open(root / rel).convert("RGB")   # hann_angle rescales to 2,048 px high, as skew_pass.py does
    return str(rel), round(float(hann_angle(im)), 3)

if __name__ == "__main__":
    man = json.load(open(B / "manifest.json"))
    done = json.load(open(B / "skew_hann.json")) if (B / "skew_hann.json").exists() else {}
    jobs = [(B, Path(m["path"])) for m in man if m["dataset"] in ("ODB-4", "ODB-any", "ORB") and m["path"] not in done]
    if (B / "dise_any" / "manifest.json").exists():
        jobs += [(B / "dise_any", Path(m["file"])) for m in json.load(open(B / "dise_any" / "manifest.json"))]
    jobs = [j for j in jobs if str(j[1]) not in done]
    with ProcessPoolExecutor(4) as ex: out = {**done, **dict(ex.map(one, jobs, chunksize=8))}
    json.dump(out, open(B / "skew_hann.json", "w")); print("HANN_DONE", len(out))
