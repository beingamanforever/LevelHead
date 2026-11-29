"""ORB parquet splits written as PNG files named {index}_lab{label mod 360}.png."""
import io, os, pyarrow.parquet as pq
from pathlib import Path
from PIL import Image
for s in ["orb_en_4_class_sroie", "orb_en_4_class_synthdog", "orb_indic_4_class", "orb_en_12_class", "orb_indic_8_class"]:
    out = Path(f"{os.environ.get('ORB', 'orb')}/inputs/{s}/rot"); out.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(pq.read_table(f"{os.environ.get('ORB', 'orb')}/data/{s}.parquet").to_pylist()):
        Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB").save(out / f"{i:04d}_lab{r['rotation_label'] % 360:03d}.png")
    print("exported", s, i + 1, flush=True)
