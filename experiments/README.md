# Experiments

Scripts behind the paper's results on public data.
Each reads and writes a working directory `BENCH` (default `./bench`); the scorers read the caches from `CACHES` (default `./bench`).
Source datasets live where `ODB` (OmniDocBench, default `./odb`) and `ORB` (ORB splits and Seeing Straight head weights, default `./orb`) point.

| Step | Script | What it does |
|---|---|---|
| Data | `export_orb.py` | ORB parquet splits to PNG files named by their label. |
| | `prep_data.py` | ORB, **ODB-4** and **ODB-any** pages plus one `manifest.json` (seed 20261003). |
| | `build_bench.py` | Rebuilds ODB-4 and ODB-any bit for bit from a local OmniDocBench copy. |
| | `fetch_real5_label.py`, `label_tool.py` | Downloads the Real5 photographs; keyboard tool with a ruler overlay for hand-labelling their tilt. |
| | `build_real5_rot.py`, `build_dise_any.py` | Builds **Real5-Rot** (photos at known quarter turns and angles) and **DISE-any** (2,800 scans). |
| Step 1: level | `skew_pass.py` | jdeskew tilt for every page, once (`skew.json`). |
| | `deskew_real.py`, `skew_hann.py` | The Hann-tapered jdeskew and a projection-profile baseline, scored on hand-labelled photos and run on every page. |
| | `skew_real5_rot.py`, `profile_synth.py` | Tilt from both deskewers on Real5-Rot / DISE-any; the profile deskewer checked on the synthetic sets. |
| Step 2: ask | `cache_views.py` | Any classifier (`BACKBONE=doctr`, `ppdoc`, `seeing_straight`, `rapid`, `hf:<repo>`) on raw, levelled and control views of every page. |
| | `orb_ss_lib.py` | Seeing Straight, head-only reconstruction on the stock CLIP encoder. |
| | `vlm_prep.py`, `vlm_views.py`, `local_vlm.py` | Identical view images for every VLM; VLMs through OpenRouter (`OPENROUTER_API_KEY`) or run locally. |
| | `cache_real5rot.py`, `tess_osd.py` | Classifiers on Real5-Rot / DISE-any; Tesseract OSD as a backbone. |
| Step 3: score | `score.py` | Every rule on every backbone x dataset cell, with bootstrap CIs, McNemar tests and accuracy by tilt (`scores.json`). |
| | `score_real5rot.py`, `tess_score.py` | The same scoring for Real5-Rot / DISE-any and for Tesseract. |
| Analyses | `controls.py`, `robustness.py`, `calibration.py`, `prior_skew.py` | Vote and order controls, robustness, calibration and the label-free prior, from cached outputs. |
| | `beit_nocrop.py`, `train_aug.py` | BEiT without the ink crop; a classifier fine-tuned with arbitrary-angle augmentation. |
| OCR | `ocr_downstream.py`, `ocr_table.py`, `eda_angle.py` | docTR, PP-OCRv5 and VLM readers on each corrected page, scored by normalised edit distance. |

`levelhead.deskew.level` stands in for the internal levelling helper used for the paper's caches (same rule: tilts under 1° pass through, border fill, ink crop).
Scores for the public benchmarks are in `../results/`: `classifiers.json`, `vlms.json` (accuracy, 95% CI, pages per rule) and `ocr.json`.

Labels are released, images are not: every source dataset stays under its own terms.
Ground truth: `labels/real5_hand_labels.jsonl` (clockwise tilt of 139 Real5 photographs, one annotator), `labels/real5_rot.json` and `labels/dise_any.json` (label = clockwise angle the image is turned by).
