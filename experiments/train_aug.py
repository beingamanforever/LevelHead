"""Baseline: the practitioner's fix, a classifier fine-tuned with arbitrary-angle augmentation.

Swin-T (mansee/swin-tiny-patch4-window7-224-img_orientation) is fine-tuned to predict the quarter turn
of pages turned by a uniform angle in [0, 360), so it sees tilted pages in training. Two folds over the
1,651 OmniDocBench source pages (even / odd index): each fold's model is trained on the other fold's
upright originals and evaluated on its held-out ODB-4 and ODB-any pages; ORB is evaluated with fold 0.
The output is a cache in the cache_views.py format (raw and level, four counterclockwise turns each),
so score.py reports classify-first, classify-first + vote and LevelHead on top of the augmented model.
Usage: CUDA_VISIBLE_DEVICES=0 python train_aug.py   (about 20 GPU-minutes per fold)
"""
import json, math, os, random
from pathlib import Path
import numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

B = Path(os.environ.get("BENCH", "bench")); SRC = sorted((Path(os.environ.get("ODB", "odb")) / "data/images").glob("*"))
NAME = "mansee/swin-tiny-patch4-window7-224-img_orientation"; OUT = B / "cache_swin_aug360.jsonl"
EPOCHS, BATCH, LR = int(os.environ.get("EPOCHS", "6")), 32, 3e-5; dev = "cuda"
proc = AutoImageProcessor.from_pretrained(NAME)

def sample(img, rng):
    """Turn an upright page clockwise by theta ~ U[0, 360); target = nearest quarter turn, counterclockwise (cache convention)."""
    theta = rng.uniform(0, 360); k = round(-theta / 90) % 4
    return img.rotate(-theta, resample=Image.BICUBIC, expand=True, fillcolor="white"), k

def batches(pages, rng):
    imgs = [Image.open(p).convert("RGB") for p in pages]
    for im in imgs: im.thumbnail((900, 900))
    for _ in range(EPOCHS):
        order = list(range(len(imgs))); rng.shuffle(order)
        for i in range(0, len(order), BATCH):
            xs, ys = zip(*(sample(imgs[j], rng) for j in order[i:i + BATCH]))
            yield proc(list(xs), return_tensors="pt")["pixel_values"], torch.tensor(ys)

def train(pages, seed):
    rng = random.Random(seed); torch.manual_seed(seed)
    model = AutoModelForImageClassification.from_pretrained(NAME, num_labels=4, ignore_mismatched_sizes=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05); steps = EPOCHS * math.ceil(len(pages) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.1); model.train()
    for n, (x, y) in enumerate(batches(pages, rng)):
        loss = torch.nn.functional.cross_entropy(model(pixel_values=x.to(dev)).logits, y.to(dev))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if n % 50 == 0: print(f"fold seed {seed} step {n}/{steps} loss {loss.item():.3f}", flush=True)
    return model.eval()

@torch.no_grad()
def probs(model, views):
    x = proc(views, return_tensors="pt")["pixel_values"].to(dev)
    return torch.softmax(model(pixel_values=x).logits, -1).cpu().numpy().round(6).tolist()

def turns(img): return [Image.fromarray(np.ascontiguousarray(np.rot90(np.asarray(img), k))) for k in range(4)]

if __name__ == "__main__":
    subset = json.load(open(B / "vlm" / "subset.json")); skews = json.load(open(B / "skew.json"))
    folds = [[p for i, p in enumerate(SRC) if i % 2 == f] for f in (0, 1)]
    models = [train(folds[1 - f], 20261003 + f) for f in (0, 1)]   # model f never saw fold f's pages
    with open(OUT, "w") as out:
        for m in subset:
            if m["dataset"] in ("ODB-4", "ODB-any"): model = models[int(m["id"]) % 2]
            else: model = models[0]
            v = Path(m["views"]); raw, level = (Image.open(v / f"{n}.jpg").convert("RGB") for n in ("raw", "level"))
            s = skews[m["path"]]; rec = {k: m[k] for k in ("dataset", "split", "id", "path", "label")} | {"skew": s if abs(s) >= 1 else 0.0}
            rec |= {"raw": probs(model, turns(raw)), "level": probs(model, turns(level)),
                    "crop": [[0.25] * 4] * 4, "jit": [[0.25] * 4] * 2, "blank": [0.25] * 4, "views": "core"}
            out.write(json.dumps(rec) + "\n")
    print("AUG_DONE", len(subset), flush=True)
