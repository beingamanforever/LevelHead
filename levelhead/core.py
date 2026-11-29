"""Step 2 and 3: vote over the four quarter turns of the level page, rolled back, with a geometric mean.

A backbone is any callable that maps a list of RGB images to an (N, 4) array of probabilities, where column k is
"this image is turned k quarter turns counterclockwise" (`backbones.from_labels` adapts any other convention).
Views are made with numpy.rot90, so view j of a page turned c quarter turns is turned c + j; rolling row j back by
j puts every view in the page's frame, and the mean of the log-probabilities (a product of experts) cancels any
input-independent class bias of the backbone.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Sequence, Union

import numpy as np
from PIL import Image

from .deskew import estimate_tilt, level

Backbone = Callable[[Sequence[Image.Image]], np.ndarray]
ImageLike = Union[Image.Image, np.ndarray, str, os.PathLike]


def as_image(image: ImageLike) -> Image.Image:
    """A PIL image, an RGB or greyscale array (H, W[, 3]) or a file path, as an RGB PIL image."""
    if isinstance(image, (str, os.PathLike)):
        image = Image.open(image)
    elif isinstance(image, np.ndarray):
        image = Image.fromarray(np.ascontiguousarray(image))
    return image.convert("RGB")


def quarter_views(image: Image.Image) -> list[Image.Image]:
    """The page turned 0, 1, 2 and 3 quarter turns counterclockwise."""
    a = np.asarray(image.convert("RGB"))
    return [Image.fromarray(np.ascontiguousarray(np.rot90(a, k))) for k in range(4)]


def rolled_vote(probs: np.ndarray, prior: Sequence[float] | None = None, temperature: float = 1.0, floor: float = 1e-4) -> np.ndarray:
    """Posterior over counterclockwise quarter turns of the page from the four views' probabilities (4 x 4)."""
    p = np.asarray(probs, dtype=float)
    rolled = np.stack([np.roll(p[j], -j) for j in range(4)])           # view j read at its own offset
    score = np.log(np.clip(rolled, floor, 1.0)).mean(0) / temperature    # geometric mean of the four experts
    if prior is not None:
        score = score + np.log(np.clip(np.asarray(prior, dtype=float), floor, 1.0))
    post = np.exp(score - score.max())
    return post / post.sum()


@dataclass
class Prediction:
    angle: float          # clockwise angle the page is turned by, in [0, 360); rotate counterclockwise by it to fix
    tilt: float           # clockwise tilt read by the deskewer, modulo 90
    quarter_turns: int    # clockwise quarter turns of the level page
    posterior: np.ndarray  # over clockwise quarter turns 0, 90, 180, 270

    def apply(self, image: ImageLike, fill=(255, 255, 255)) -> Image.Image:
        """The page turned upright."""
        return as_image(image).rotate(self.angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=fill)


class LevelHead:
    """Level first, then vote. Works with any orientation backbone and any deskewer that reads the tilt modulo 90.

    `backbone` is a callable (see the module docstring) or a name for `backbones.load_backbone`: "hf:<repo>",
    "pp-lcnet", "doctr" or "vlm:<model>". Calling the instance on a page returns the page upright, so it drops into
    any pipeline as a preprocessing step.
    """

    def __init__(self, backbone: Backbone | str = "hf", deskewer: Callable[[Image.Image], float] = estimate_tilt, prior=None, temperature: float = 1.0):
        if isinstance(backbone, str):
            from .backbones import load_backbone
            backbone = load_backbone(backbone)
        self.backbone, self.deskewer, self.prior, self.temperature = backbone, deskewer, prior, temperature

    def predict_batch(self, images: Sequence[ImageLike]) -> list[Prediction]:
        """Predictions for several pages with one backbone call (4 views per page)."""
        pages = [as_image(im) for im in images]
        tilts = [float(self.deskewer(page)) for page in pages]
        tilts = [t if abs(t) >= 1.0 else 0.0 for t in tilts]                 # level pages pass through untouched
        views = [v for page, t in zip(pages, tilts) for v in quarter_views(level(page, t))]
        probs = np.asarray(self.backbone(views), dtype=float).reshape(len(pages), 4, 4)
        out = []
        for tilt, p in zip(tilts, probs):
            cw = rolled_vote(p, None, self.temperature)[[0, 3, 2, 1]]     # counterclockwise k == clockwise (4 - k) % 4
            if self.prior is not None:
                cw = cw * np.asarray(self.prior, dtype=float); cw = cw / cw.sum()
            k = int(np.argmax(cw))
            out.append(Prediction(angle=(tilt + 90 * k) % 360, tilt=tilt, quarter_turns=k, posterior=cw))
        return out

    def predict(self, image: ImageLike) -> Prediction:
        return self.predict_batch([image])[0]

    def correct(self, image: ImageLike, fill=(255, 255, 255)) -> Image.Image:
        """The page turned upright."""
        return self.predict(image).apply(image, fill)

    __call__ = correct


def classify_first(backbone: Backbone, image: ImageLike, deskewer: Callable[[Image.Image], float] = estimate_tilt) -> float:
    """The baseline order: classify the page as given (one view), then deskew. Returns the clockwise angle."""
    image = as_image(image)
    p = np.asarray(backbone([image]), dtype=float)[0]
    tilt = float(deskewer(image)); tilt = tilt if abs(tilt) >= 1.0 else 0.0
    return (tilt + 90 * ((-int(np.argmax(p))) % 4)) % 360
