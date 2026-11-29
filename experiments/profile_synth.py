"""Check the projection-profile deskewer on the synthetic arbitrary-angle sets (ODB-any, ORB En-12 and Indic-8)
against jdeskew (skew.json, the paper's Step 1), so it is only recommended if it does not lose accuracy there.
Usage: P=2 python profile_synth.py > profile_synth.md   (run where manifest.json, skew.json and the images live)
"""
import json, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from deskew_real import profile_angle

B = Path(os.environ.get("BENCH", "bench")); fold = lambda d: ((d + 45) % 90) - 45
SETS = {("ODB-any", "omnidocbench"), ("ORB", "orb_en_12_class"), ("ORB", "orb_indic_8_class")}

def one(m): return m["path"], float(profile_angle(Image.open(m["path"]).convert("RGB")))

if __name__ == "__main__":
    man = [m for m in json.load(open(B / "manifest.json")) if (m["dataset"], m["split"]) in SETS]; jd = json.load(open(B / "skew.json"))
    with ProcessPoolExecutor(int(os.environ.get("P", "2"))) as ex: prof = dict(ex.map(one, man, chunksize=8))
    json.dump(prof, open(B / "skew_profile.json", "w"))
    print("| Set | pages | jdeskew median error | jdeskew >15 deg | profile median error | profile >15 deg |\n|---|---:|---:|---:|---:|---:|")
    for s in sorted(SETS):
        rows = [m for m in man if (m["dataset"], m["split"]) == s]
        ej = np.array([abs(fold(fold(m["label"]) - jd[m["path"]])) for m in rows]); ep = np.array([abs(fold(fold(m["label"]) - prof[m["path"]])) for m in rows])
        print(f"| {s[1] if s[0] == 'ORB' else s[0]} | {len(rows)} | {np.median(ej):.2f} | {100 * (ej > 15).mean():.1f}% | {np.median(ep):.2f} | {100 * (ep > 15).mean():.1f}% |")
