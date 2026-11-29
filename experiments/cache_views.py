"""Backbone-agnostic cache of 4-class orientation probabilities for every benchmark page.

For each page, three inputs, each in its four counterclockwise quarter turns (np.rot90):
  raw   : the page as given (long side capped at 1650 px)
  level : levelled by the shared jdeskew angle when |angle| >= 1 deg (border fill, cut to ink)
  crop  : the page as given, cut to its ink (content crop, no rotation)
Probabilities are stored in one convention for all backbones: column k = the page is turned k
quarter turns counterclockwise. Usage: BACKBONE=doctr|ppdoc|seeing_straight python cache_views.py
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
from levelhead.deskew import level as _level  # skips tilts under 1 deg, border fill, ink crop

BACKBONE = os.environ["BACKBONE"]; B = Path(os.environ.get("BENCH", "bench"))

def ink_crop(img):
    a = np.asarray(img.convert("L")) < 128; r, c = np.flatnonzero(a.any(1)), np.flatnonzero(a.any(0))
    return img if not r.size else img.crop((int(c[0]), int(r[0]), int(c[-1]) + 1, int(r[-1]) + 1))

def make_backbone(name):
    if name.startswith("doctr"):  # doctr_bn<N>: test-time BN, blend source and batch statistics (Schneider et al. 2020)
        import torch, torch.nn.functional as F
        from doctr.models import page_orientation_predictor
        pred = page_orientation_predictor("mobilenet_v3_small_page_orientation", pretrained=True).cuda()
        pred.model.eval()
        N = float(name[len("doctr_bn"):]) if name.startswith("doctr_bn") else None
        for m in pred.model.modules() if N else ():
            if isinstance(m, torch.nn.BatchNorm2d):
                def fwd(x, m=m):
                    n = x.shape[0]; mu = x.mean((0, 2, 3)); var = x.var((0, 2, 3), unbiased=False)
                    mu = (N * m.running_mean + n * mu) / (N + n); var = (N * m.running_var + n * var) / (N + n)
                    return F.batch_norm(x, mu, var, m.weight, m.bias, False, 0.0, m.eps)
                m.forward = fwd
        def f(views):
            with torch.inference_mode():
                return torch.cat([torch.softmax(pred.model(b.cuda()).float(), 1).cpu() for b in pred.pre_processor(views)]).numpy()
        return f
    if name == "ppdoc":
        from paddleocr import DocImgOrientationClassification
        m = DocImgOrientationClassification(model_name="PP-LCNet_x1_0_doc_ori", topk=4)
        def f(views):
            out = []
            for x in m.predict([np.ascontiguousarray(v[:, :, ::-1]) for v in views], batch_size=len(views)):
                d = dict(zip(map(int, x.json["res"]["label_names"]), x.json["res"]["scores"]))
                out.append([d[(360 - 90 * k) % 360] for k in range(4)])  # label = clockwise turn applied
            return np.array(out)
        return f
    if name == "seeing_straight":
        sys.path.insert(0, str(Path(__file__).parent))
        import torch
        import orb_ss_lib as ss
        enc, heads, norm = ss.load()
        def f(views):
            out = []
            with torch.inference_mode():
                for v in views:
                    crops = ss.dynamic_preprocess(Image.fromarray(np.ascontiguousarray(v)), max_num=16, image_size=336, use_thumbnail=True)
                    x = torch.stack([norm(c) for c in crops]).half().cuda()
                    logit = heads["english"](enc(pixel_values=x).last_hidden_state[:, 0].float().mean(0, keepdim=True))[0]
                    p = torch.softmax(logit[[0, 3, 6, 9]], 0).cpu().numpy()   # clockwise 0/90/180/270
                    out.append([p[(4 - k) % 4] for k in range(4)])
            return np.array(out)
        return f
    if name == "rapid":  # RapidOrientation's ONNX (PULC text_image_orientation), one centre view
        from rapid_orientation.utils.infer_engine import OrtInferSession
        from rapid_orientation.utils.preprocess import Preprocess
        from rapid_orientation.utils.utils import read_yaml
        import rapid_orientation, pathlib
        root = pathlib.Path(rapid_orientation.__file__).parent
        cfg = read_yaml(root / "config.yaml"); cfg["model_path"] = root / "models" / "rapid_orientation.onnx"
        sess = OrtInferSession(cfg); labels = [int(x) for x in sess.get_character_list()]; pre = Preprocess(batch_size=1)
        def raw(views):
            return np.concatenate([sess(pre(np.ascontiguousarray(v[:, :, ::-1])))[0][:1] for v in views]), labels
        return probe(raw)
    if name.startswith("hf:"):  # any Hugging Face image-classification orientation model
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification
        repo = name[3:]; proc = AutoImageProcessor.from_pretrained(repo); model = AutoModelForImageClassification.from_pretrained(repo).cuda().eval()
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        def raw(views):
            with torch.inference_mode():
                x = proc(images=[Image.fromarray(np.ascontiguousarray(v)) for v in views], return_tensors="pt")["pixel_values"].cuda()
                return torch.softmax(model(pixel_values=x).logits.float(), 1).cpu().numpy(), labels
        return probe(raw)
    raise ValueError(name)


def probe(raw):
    """Learn which output index means which counterclockwise quarter turn from 40 upright public
    pages (OmniDocBench English text) turned by known amounts: a label permutation, nothing else."""
    pages = sorted((Path(os.environ.get("ODB", "odb")) / "inputs/en_text").glob("*"))[:40]
    votes = None
    for pth in pages:
        img = Image.open(pth).convert("RGB"); img.thumbnail((1650, 1650)); a = np.asarray(img)
        p, labels = raw([np.rot90(a, k) for k in range(4)])
        votes = np.zeros((4, p.shape[1])) if votes is None else votes
        for k in range(4): votes[k, int(np.argmax(p[k]))] += 1
    order = [int(np.argmax(votes[k])) for k in range(4)]   # output index meaning "turned k ccw"
    assert len(set(order)) == 4, f"no consistent convention: {votes.tolist()}"
    print("convention probe", [labels[i] for i in order], "agreement", votes.max(1).sum() / votes.sum(), flush=True)
    return lambda views: raw(views)[0][:, order]

if __name__ == "__main__":
    probs = make_backbone(BACKBONE)
    man = json.load(open(B / "manifest.json")); skews = json.load(open(B / "skew.json"))
    only = os.environ.get("DATASETS"); man = [m for m in man if not only or m["dataset"] in only.split(",")]
    out_path = B / f"cache_{BACKBONE.replace('/', '__').replace(':', '_')}.jsonl"; done = set()
    if out_path.exists(): done = {json.loads(l)["path"] for l in open(out_path)}
    with open(out_path, "a") as out:
        for n, m in enumerate(man):
            if m["path"] in done: continue
            img = Image.open(m["path"]).convert("RGB"); img.thumbnail((1650, 1650))
            s = skews[m["path"]]; s = s if abs(s) >= 1 else 0.0
            rec = {**m, "skew": s}
            for name, inp in (("raw", img), ("level", _level(img, s)), ("crop", ink_crop(img))):
                views = [np.rot90(np.asarray(inp), k) for k in range(4)]
                t = time.perf_counter(); p = probs(views); rec[f"t_{name}"] = time.perf_counter() - t
                rec[name] = np.round(p, 6).tolist()
            # compute-matched control: the identity view of two centre crops (90%, 80% of each side)
            w, h = img.size; jits = []
            for f in (0.9, 0.8):
                dw, dh = int(w * (1 - f) / 2), int(h * (1 - f) / 2); jits.append(np.asarray(img.crop((dw, dh, w - dw, h - dh))))
            t = time.perf_counter(); p = probs(jits); rec["t_jit"] = time.perf_counter() - t
            rec["jit"] = np.round(p, 6).tolist()
            # shortcut control: a blank page of the same size, only the shape is left to read
            rec["blank"] = np.round(probs([np.full_like(np.asarray(img), 255)])[0], 6).tolist()
            out.write(json.dumps(rec) + "\n")
            if n % 200 == 0: print(BACKBONE, n, len(man), flush=True)
    print("CACHE_DONE", BACKBONE)
