# LevelHead

**Deskew before you classify: training-free page orientation for any model.**
Orientation models are trained on level pages, so a tilted page fools them before the deskewer runs.
LevelHead swaps the order: level the page, then let any frozen model vote over the four quarter turns of the level page.

<a href="https://beingamanforever.github.io/LevelHead/#film"><img src="assets/film-hook.gif" width="100%" alt="A page turned 152 degrees asks which way is up"></a>

[Film](https://beingamanforever.github.io/LevelHead/#film) · [Interactive page](https://beingamanforever.github.io/LevelHead/) with a live in-browser demo

## Quickstart

```bash
git clone https://github.com/beingamanforever/LevelHead && cd LevelHead
pip install -e ".[hf]"
python examples/demo.py scan.jpg --out upright.jpg
```

`LevelHead(backbone).predict(image)` wraps anything that maps images to (N, 4) probabilities: CNN, ViT, OCR page classifier or VLM.

## Results

| Accuracy within 15° (%) | Classify-first | **LevelHead** |
|---|:---:|:---:|
| 4 orientation classifiers, pages at any angle | 71.9 | **85.2** |
| 4 Qwen3-VL models, 7 benchmarks | 41.9 | **84.6** |
| GPT-4o-mini / Gemma-4-31B / DeepSeek-V4.1-Flash | 34.3 / 62.0 / 68.8 | **69.9 / 94.5 / 96.5** |
| 4 classifiers, phone photos / DISE scans at any angle | 69.3 / 65.0 | **89.8 / 91.3** |

Per backbone and rule: [`results/`](results/). OCR on corrected pages matches the oracle correction (edit distance 0.481 vs 0.481 with docTR).

## Repository

`levelhead/` the method · `examples/`, `tests/` demo and self-checks · `experiments/` every script behind the paper's tables · `results/` scores on public benchmarks · `docs/` project page · `film/` the film's source

Builds on [jdeskew](https://github.com/phamquiluan/jdeskew); evaluates on [OmniDocBench](https://github.com/opendatalab/OmniDocBench), [ORB](https://arxiv.org/abs/2511.04161), Real5-OmniDocBench and [DISE 2021](https://huggingface.co/datasets/phamquiluan/DISE-2021).
Paper under review; a citation will follow. [Apache 2.0](LICENSE).
