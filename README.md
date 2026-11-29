# LevelHead

**Deskew before you classify: training-free page orientation for any model.**
Orientation models are trained on level pages, so a tilted page fools them before the deskewer runs.
LevelHead swaps the order: level the page, then let any frozen model vote over the four quarter turns of the level page.

<a href="https://beingamanforever.github.io/LevelHead/#film"><img src="assets/video.gif" width="100%" alt="Opening of the LevelHead video: a page tilted 35 degrees and classifier accuracy falling to 37-64 percent"></a>

[Video](https://beingamanforever.github.io/LevelHead/#film) · [Paper](paper/levelhead.pdf) · [Supplementary](paper/supplementary.pdf) · [Interactive page](https://beingamanforever.github.io/LevelHead/) with a live in-browser demo

<img src="assets/teaser.png" width="100%" alt="Classify-first leaves a page turned 152 degrees upside down; levelling first reads it, and lifts accuracy at 30-45 degrees of tilt for every backbone">

## How it works

<img src="assets/method.png" width="100%" alt="Level the page, ask the backbone four times, roll back and combine">

Any angle splits as θ = 90°·k + s. Rows of text reveal the tilt *s* and look the same after a quarter turn; the shapes of letters reveal *k*.
So the deskewer removes *s* first, the frozen model judges the four quarter turns of the level page, and the rolled-back answers are combined by a geometric mean.

## Results

| Accuracy within 15° (%) | Classify-first | **LevelHead** |
|---|:---:|:---:|
| 4 orientation classifiers, pages at any angle | 71.9 | **85.2** |
| 4 Qwen3-VL models, 7 benchmarks | 41.9 | **84.6** |
| GPT-4o-mini / Gemma-4-31B / DeepSeek-V4.1-Flash | 34.3 / 62.0 / 68.8 | **69.9 / 94.5 / 96.5** |
| 4 classifiers, phone photos / DISE scans at any angle | 69.3 / 65.0 | **89.8 / 91.3** |

Classify-first breaks at every diagonal; LevelHead stays flat, and OCR on its output reads like the true correction:

<img src="assets/angle.png" width="100%" alt="Accuracy and OCR edit distance by the angle a page was turned, classify-first vs LevelHead">

The same holds for every backbone as the tilt off the nearest quarter turn grows:

<img src="assets/tilt.png" width="100%" alt="Accuracy by tilt for eleven backbones, classify-first plus vote vs LevelHead">

Per backbone and rule: [`results/`](results/).

## Quickstart

```bash
git clone https://github.com/beingamanforever/LevelHead && cd LevelHead
pip install -e ".[hf]"
python examples/demo.py scan.jpg --out upright.jpg
```

`LevelHead(backbone).predict(image)` wraps anything that maps images to (N, 4) probabilities: CNN, ViT, OCR page classifier or VLM.

## Repository

`levelhead/` the method · `examples/`, `tests/` demo and self-checks · `experiments/` every script behind the paper's tables · `results/` scores on public benchmarks · `paper/` the paper and supplementary · `docs/` project page and video

Builds on [jdeskew](https://github.com/phamquiluan/jdeskew); evaluates on [OmniDocBench](https://github.com/opendatalab/OmniDocBench), [ORB](https://arxiv.org/abs/2511.04161), Real5-OmniDocBench and [DISE 2021](https://huggingface.co/datasets/phamquiluan/DISE-2021).
Paper under review at CVPR 2027; a citation will follow. [Apache 2.0](LICENSE).
