"""Backbone adapters. Each returns a callable images -> (N, 4) probabilities, column k = turned k quarter turns counterclockwise.

Bring your own model with `from_labels`; the classes below wrap the backbones from the paper.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Sequence

import numpy as np
from PIL import Image

HARD_ANSWER = (0.94, 0.02)   # a bare answer becomes this one-hot; under it the geometric vote is a majority vote


def from_labels(fn: Callable[[list[Image.Image]], np.ndarray], degrees: Sequence[float] | None = None, clockwise: bool = False):
    """Adapt any orientation model to LevelHead.

    `fn(images)` returns either (N, C) scores whose column i means "turned `degrees[i]` degrees", or one angle per
    image (an (N,) array, e.g. Tesseract OSD or a VLM's bare answer). `clockwise` says which way the model's
    degrees run. Angles are snapped to the nearest quarter turn.
    """
    sign = -1 if clockwise else 1

    def backbone(images):
        out = np.asarray(fn(list(images)), dtype=float)
        if out.ndim == 1:   # one angle per image
            k = np.round(sign * out / 90).astype(int) % 4
            p = np.full((len(out), 4), HARD_ANSWER[1]); p[np.arange(len(out)), k] = HARD_ANSWER[0]
            return p
        if degrees is None or len(degrees) != out.shape[1]:
            raise ValueError("pass `degrees`, one angle per output column")
        ks = [round(sign * d / 90) % 4 for d in degrees]
        if sorted(ks) != [0, 1, 2, 3]:
            raise ValueError(f"degrees {list(degrees)} do not cover the four quarter turns")
        return out[:, [ks.index(k) for k in range(4)]]
    return backbone


def probe_convention(raw, pages: Sequence[Image.Image]) -> list[int]:
    """Learn which output index means "turned k quarter turns counterclockwise" from upright pages turned by known
    amounts. `raw(images)` returns (N, C) probabilities; returns, for k = 0..3, the output index to read."""
    votes = None
    for page in pages:
        a = np.asarray(page.convert("RGB"))
        p = np.asarray(raw([Image.fromarray(np.ascontiguousarray(np.rot90(a, k))) for k in range(4)]))
        votes = np.zeros((4, p.shape[1])) if votes is None else votes
        for k in range(4):
            votes[k, int(np.argmax(p[k]))] += 1
    order = [int(np.argmax(votes[k])) for k in range(4)]
    if len(set(order)) != 4:
        raise ValueError(f"no consistent convention: {votes.tolist()}")
    return order


class HFOrientationClassifier:
    """A Hugging Face image-classification model with four orientation labels.

    `order[k]` is the output index meaning "turned k quarter turns counterclockwise". By default it is read from
    label names such as "90_degree", assuming counterclockwise degrees (true for
    mansee/swin-tiny-patch4-window7-224-img_orientation); check a new model with `probe_convention`.
    """

    def __init__(self, repo: str = "mansee/swin-tiny-patch4-window7-224-img_orientation", order: Sequence[int] | None = None, device: str | None = None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoImageProcessor.from_pretrained(repo)
        self.model = AutoModelForImageClassification.from_pretrained(repo).to(self.device).eval()
        labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        if order is None:
            degrees = [int(re.search(r"\d+", label).group()) % 360 for label in labels]
            order = [degrees.index(90 * k) for k in range(4)]
        self.order = list(order)

    def raw(self, images: Sequence[Image.Image]) -> np.ndarray:
        with self.torch.inference_mode():
            x = self.proc(images=[im.convert("RGB") for im in images], return_tensors="pt")["pixel_values"].to(self.device)
            return self.torch.softmax(self.model(pixel_values=x).logits.float(), 1).cpu().numpy()

    def __call__(self, images: Sequence[Image.Image]) -> np.ndarray:
        return self.raw(images)[:, self.order]


class PPLCNet:
    """PaddleOCR's document orientation classifier (PP-LCNet_x1_0_doc_ori), the strongest classifier in the paper.
    Needs `pip install paddleocr paddlepaddle`."""

    def __init__(self, model_name: str = "PP-LCNet_x1_0_doc_ori"):
        from paddleocr import DocImgOrientationClassification
        self.model = DocImgOrientationClassification(model_name=model_name, topk=4)

    def __call__(self, images: Sequence[Image.Image]) -> np.ndarray:
        bgr = [np.ascontiguousarray(np.asarray(im.convert("RGB"))[:, :, ::-1]) for im in images]
        out = []
        for res in self.model.predict(bgr, batch_size=len(bgr)):
            score = dict(zip(map(int, res.json["res"]["label_names"]), res.json["res"]["scores"]))
            out.append([score[(360 - 90 * k) % 360] for k in range(4)])   # its labels are clockwise degrees
        return np.array(out)


class DocTR:
    """docTR's page orientation classifier (mobilenet_v3_small_page_orientation). Needs `pip install python-doctr torch`."""

    def __init__(self, arch: str = "mobilenet_v3_small_page_orientation", device: str | None = None):
        import torch
        from doctr.models import page_orientation_predictor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.predictor = page_orientation_predictor(arch, pretrained=True)
        self.predictor.model.to(self.device).eval()

    def __call__(self, images: Sequence[Image.Image]) -> np.ndarray:
        arrays = [np.asarray(im.convert("RGB")) for im in images]
        with self.torch.inference_mode():   # its class order already is counterclockwise quarter turns 0..3
            return self.torch.cat([self.torch.softmax(self.predictor.model(b.to(self.device)).float(), 1).cpu()
                                   for b in self.predictor.pre_processor(arrays)]).numpy()


PROVIDERS = {   # OpenAI-compatible chat endpoints: base URL and the environment variable that holds the key
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "anthropic": ("https://api.anthropic.com/v1", "ANTHROPIC_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "ollama": ("http://localhost:11434/v1", None),
}


class VLM:
    """Any vision-language model as a backbone, as in the paper: the four answers are shuffled per call so no letter
    carries a fixed meaning, and probabilities come from the answer letter's log-probabilities when the API returns
    them, else from the bare answer.

    Built in: any OpenAI-compatible chat endpoint, by `provider` (see PROVIDERS; the key comes from `api_key` or that
    provider's environment variable) or by `base_url`. Anything else (another SDK, Bedrock, Azure, an in-house
    server): pass `ask(image, prompt)` returning the reply text, or a {letter: probability} dict if you have them.
    """

    OPTIONS = [("up: the text is upright and reads normally", 0),
               ("left: the page is turned a quarter turn counterclockwise, so lines of text run from bottom to top", 1),
               ("down: the page is upside down", 2),
               ("right: the page is turned a quarter turn clockwise, so lines of text run from top to bottom", 3)]

    def __init__(self, model: str = "qwen/qwen3-vl-32b-instruct", provider: str = "openrouter", api_key: str | None = None,
                 base_url: str | None = None, ask: Callable[[Image.Image, str], str | dict] | None = None, workers: int = 4, max_side: int = 1024):
        self.model, self.workers, self.max_side = model, workers, max_side
        self.ask = ask or self.chat
        if ask is None:
            default_url, key_name = PROVIDERS[provider]
            self.base_url = (base_url or default_url).rstrip("/")
            self.api_key = api_key or (os.environ.get(key_name) if key_name else "none")
            if not self.api_key:
                raise ValueError(f"pass api_key or set {key_name}")

    def prompt(self, order: Sequence[int]) -> str:
        options = "\n".join(f"{'ABCD'[i]}) {self.OPTIONS[o][0]}" for i, o in enumerate(order))
        return ("This is a scanned or photographed document page. It may be rotated. Look at the text and decide "
                f"which way the top of the text points in this image.\n{options}\nReply with only the letter (A, B, C or D), nothing else.")

    def view_probs(self, image: Image.Image, seed: int) -> list[float]:
        """Probabilities over counterclockwise quarter turns for one view."""
        order = list(range(4)); random.Random(seed).shuffle(order)
        image = image.convert("RGB"); image.thumbnail((self.max_side, self.max_side))
        reply = self.ask(image, self.prompt(order))
        if isinstance(reply, dict) and reply:
            p_letter = np.array([reply.get(c, 0.0) for c in "ABCD"]) + 1e-4
        elif isinstance(reply, str) and (answer := re.search(r"\b([ABCD])\b", reply.upper())):
            p_letter = np.full(4, HARD_ANSWER[1]); p_letter["ABCD".index(answer.group(1))] = HARD_ANSWER[0]
        else:
            p_letter = np.full(4, 0.25)   # no usable answer: this view abstains
        p = np.zeros(4)
        for i, o in enumerate(order):
            p[self.OPTIONS[o][1]] = p_letter[i]
        return (p / p.sum()).tolist()

    def chat(self, image: Image.Image, prompt: str) -> str | dict:
        """One OpenAI-compatible chat call: the answer letters' probabilities if the endpoint returns log-probabilities,
        else the reply text."""
        buf = io.BytesIO(); image.save(buf, format="JPEG", quality=90)
        body = {"model": self.model, "temperature": 0, "max_tokens": 16, "logprobs": True, "top_logprobs": 5,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}},
                    {"type": "text", "text": prompt}]}]}
        choice = self._post(body)["choices"][0]
        letters = {}
        for t in ((choice.get("logprobs") or {}).get("content") or [{}])[0].get("top_logprobs") or []:
            token = t["token"].strip().strip("(").upper()
            if token in ("A", "B", "C", "D"):
                letters[token] = letters.get(token, 0.0) + math.exp(t["logprob"])
        return letters or (choice["message"].get("content") or "")

    def _post(self, body: dict) -> dict:
        error = None
        for attempt in range(4):
            request = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode(), method="POST",
                                             headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    reply = json.load(response)
                if "choices" in reply:
                    return reply
                error = RuntimeError(str(reply.get("error", reply))[:200])
            except urllib.error.HTTPError as e:
                if e.code == 400 and "logprobs" in body:   # an endpoint without log-probabilities: ask for the bare answer
                    body = {k: v for k, v in body.items() if k not in ("logprobs", "top_logprobs")}
                    continue
                if e.code < 500 and e.code != 429:
                    raise RuntimeError(f"{self.model}: HTTP {e.code}: {e.read()[:300]!r}") from e
                error = e
            except OSError as e:   # network errors: back off and retry
                error = e
            time.sleep(2 ** attempt)
        raise RuntimeError(f"{self.model}: no answer after 4 attempts: {error}")

    def __call__(self, images: Sequence[Image.Image]) -> np.ndarray:
        with ThreadPoolExecutor(self.workers) as pool:
            return np.array(list(pool.map(self.view_probs, images, range(len(images)))))


def load_backbone(name: str):
    """A backbone by name: "hf" (Swin-T) or "hf:<repo>", "pp-lcnet", "doctr", or "<provider>:<model>" for a VLM, with
    provider one of PROVIDERS ("vlm:<model>" means OpenRouter), e.g. "openai:gpt-4o-mini"."""
    if name in ("hf", "swin"):
        return HFOrientationClassifier()
    if name.startswith("hf:"):
        return HFOrientationClassifier(name[3:])
    if name in ("pp-lcnet", "ppdoc"):
        return PPLCNet()
    if name == "doctr":
        return DocTR()
    provider, _, model = name.partition(":")
    if model and (provider in PROVIDERS or provider == "vlm"):
        return VLM(model, provider="openrouter" if provider == "vlm" else provider)
    raise ValueError(f"unknown backbone {name!r}: use hf[:<repo>], pp-lcnet, doctr or <provider>:<model> with provider in {list(PROVIDERS)}")
