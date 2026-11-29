"""jdeskew angle (counterclockwise degrees to level, searching +-45 at height 2048) for every image, once."""
import json, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
from jdeskew.estimator import get_angle
def one(m):
    return m["path"], float(get_angle(np.asarray(Image.open(m["path"]).convert("RGB")), vertical_image_shape=2048, angle_max=45))
if __name__ == "__main__":
    man = json.load(open(Path(os.environ.get("BENCH", "bench")) / "manifest.json"))
    with ProcessPoolExecutor(3) as ex: out = dict(ex.map(one, man, chunksize=8))
    json.dump(out, open(Path(os.environ.get("BENCH", "bench")) / "skew.json", "w")); print("skews", len(out))
