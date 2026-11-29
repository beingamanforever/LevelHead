"""Benchmark inputs for the multi-backbone study, as PNG files plus one manifest.

label = clockwise degrees the page was turned (ORB's convention); the correct counterclockwise
correction is label modulo 360.
  ORB            : the five official splits as released.
  ODB-4          : OmniDocBench v1.6, all 1,651 pages (EN and ZH, 9 document types), each turned
                   by one of 0/90/180/270 clockwise, balanced by a seeded shuffle.
  ODB-any        : the same pages at a seeded uniform angle in [0, 360), white fill.
"""
import json, os, random
from pathlib import Path
from PIL import Image

B = Path(os.environ.get("BENCH", "bench")); IMG = B / "images"; manifest = []
def add(dataset, split, name, path, label): manifest.append({"dataset": dataset, "split": split, "id": name, "path": str(path), "label": int(label)})

for split in ["orb_en_4_class_sroie", "orb_en_4_class_synthdog", "orb_indic_4_class", "orb_en_12_class", "orb_indic_8_class"]:
    for f in sorted(Path(f"{os.environ.get('ORB', 'orb')}/inputs/{split}/rot").glob("*.png")):
        add("ORB", split, f.stem, f, int(f.stem.split("lab")[1]))

pages = sorted((Path(os.environ.get("ODB", "odb")) / "data/images").glob("*"))
rng = random.Random(20261003); order = list(range(len(pages))); rng.shuffle(order)
quarter = {i: 90 * (rank % 4) for rank, i in enumerate(order)}
angles = {i: rng.uniform(0, 360) for i in range(len(pages))}
for kind in ("odb4", "odbany"): (IMG / kind).mkdir(parents=True, exist_ok=True)
for i, p in enumerate(pages):
    img = Image.open(p).convert("RGB"); img.thumbnail((2200, 2200))
    q = quarter[i]; a = angles[i]
    out4 = IMG / "odb4" / f"{i:04d}.png"; outa = IMG / "odbany" / f"{i:04d}.png"
    if not out4.exists(): img.rotate(-q, expand=True).save(out4)                      # clockwise turn
    if not outa.exists(): img.rotate(-a, resample=Image.BICUBIC, expand=True, fillcolor="white").save(outa)
    add("ODB-4", "omnidocbench", f"{i:04d}", out4, q); add("ODB-any", "omnidocbench", f"{i:04d}", outa, round(a, 3))

json.dump(manifest, open(B / "manifest.json", "w"))
from collections import Counter
print(Counter((m["dataset"], m["split"]) for m in manifest))
