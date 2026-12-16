# ExoDet — Exoplanet Detection from Photometric Light Curves

Config-driven Python pipeline for detecting transiting exoplanets in **NASA TESS** light curves. It covers download, preprocessing, Box Least Squares (BLS) candidate search, ML representations, training, scientific inference, and reports.

This repository is my solo research implementation of ExoDet. It was developed end to end: from the problem statement, through pipeline design and model choice, to a live run on real TESS SPOC PDCSAP data.

**Status:** working research pipeline (not a scaffold). Concrete data sources, preprocessing, TCE search, Fusion CNN+Transformer training, inference, and reporting are implemented.

---

## Table of contents

1. [The problem](#the-problem)
2. [Ideation](#ideation)
3. [Planning](#planning)
4. [Software architecture](#software-architecture)
5. [Dataset](#dataset)
6. [Models](#models)
7. [What was actually run](#what-was-actually-run)
8. [Results](#results)
9. [Held-out inference example](#held-out-inference-example)
10. [Limitations](#limitations)
11. [Installation](#installation)
12. [Usage](#usage)
13. [Repository layout](#repository-layout)
14. [License](#license)

---

## The problem

A light curve is a time series of a star’s brightness. When a planet crosses in front of its host star, the flux drops periodically — a **transit**. Most periodic dips found by a blind search are **not** planets. Common impostors include background eclipsing binaries, stellar variability, instrumental systematics, and dusty occultations.

The pipeline’s job is:

1. Download real TESS photometry for a TIC (TESS Input Catalog) target.
2. Clean and detrend the light curve.
3. Search for periodic box-shaped dips (BLS).
4. Turn each peak into ML-ready views and physics features.
5. Classify planet vs false positive, then write a scientific report.

---

## Ideation

The starting point was a research question, not a model:

> Can a single config-driven tool take a TIC ID, pull real NASA photometry, find transit-like signals, and score them with a hybrid neural network — without falling back to synthetic data?

Design constraints that followed from that:

- **Real data only.** The live run uses TESS SPOC 2-minute PDCSAP flux. The `auto` download backend was rejected because it silently fell back to synthetic curves.
- **Science before ML.** BLS period, epoch, duration, and SDE are first-class artifacts. The network does not replace the search; it vets candidates.
- **Config-driven.** Every stage is YAML + `exodet` CLI. No hidden notebooks as the source of truth.
- **Honest evaluation.** Small labeled catalogs are useful for proving the pipeline, not for claiming state-of-the-art planet recovery.

A 10-target catalog was chosen so labels were known in advance: confirmed planets / strong candidates vs documented false positives (instrumental, variables, background EB, triple star, dusty occultation).

---

## Planning

Work was sequenced as a pipeline, then executed in that order.

| Phase | Goal | Outcome |
| ----- | ---- | ------- |
| 1 | Define stages and CLI | `exodet update / train / evaluate / infer / report / benchmark / …` |
| 2 | Incremental ingest | `exodet update` downloads → preprocess → BLS → representations → registry |
| 3 | Real TESS wiring | Lightkurve + SPOC author filter, per-sector download, skip MAST 404s |
| 4 | Labeled catalog | 10 TICs split into positive / negative CSVs (label column is **not** auto-read; two update passes set `labeling.default_label`) |
| 5 | Representations | Global view 2001 bins, local view 401 bins, 33 physics features, existing feature scaler reused at inference |
| 6 | Models | Sklearn baselines + Fusion CNN+Transformer+physics |
| 7 | Live E2E | 9/10 TICs processed, 40 ML samples, fusion trained 15 epochs on Apple MPS |
| 8 | Scientific inference | Reports, FP diagnostics, Grad-CAM / integrated gradients |
| 9 | Portability | Replace POSIX-only `resource` / macOS `sysctl` with `psutil` so Windows, macOS, and Linux import the same code |

```
TIC catalog
    → download SPOC PDCSAP
    → quality filter, stitch, detrend, normalize
    → BLS / TCE peaks
    → phase fold + global/local views + physics features
    → train / evaluate
    → infer + report
```

---

## Software architecture

ExoDet is a package (`src/exodet`) with a registry of pluggable components. YAML configs inherit from `configs/base.yaml` and can be overridden with `-o key=value`.

| Stage | CLI | Role |
| ----- | --- | ---- |
| Ingest | `exodet update` | Download, preprocess, BLS, dataset append |
| Search | `exodet tce` | Standalone BLS search |
| Dataset | `exodet dataset` | Build representation splits |
| Train | `exodet train` | Sklearn or PyTorch (research trainer) |
| Evaluate | `exodet evaluate` | Test-split metrics |
| Infer | `exodet infer` | Probabilities, transit fit, FP flags, explainability |
| Report | `exodet report` | Per-candidate JSON / PDF / CSV / figures |
| Benchmark | `exodet benchmark` | Baseline comparison (portable process metrics) |

Artifacts are written under experiment subdirectories, not the parent folder. After training, look in `outputs/checkpoints/<experiment_name>/` (for example `fusion_research_v1/last.pt`). An empty-looking `outputs/checkpoints/` directory does **not** mean training failed.

---

## Dataset

Catalog (committed): `data/tic_training_catalog.csv`

| TIC | Label | Class | Note |
| --- | ----- | ----- | ---- |
| 25155310 | 1 | confirmed planet | WASP-126 c |
| 100990000 | 1 | confirmed planet | HD 22946 multi-planet |
| 172900988 | 1 | confirmed planet | circumbinary planet |
| 38467100 | 1 | strong candidate | TOI 2310.01 |
| 261136679 | 1 | validated system | planetary system |
| 55497281 | 0 | instrumental | step-like systematic |
| 5092088 | 0 | stellar variability | poor detrend / variability |
| 326919774 | 0 | false positive | background EB (TOI 1552) |
| 209409435 | 0 | eclipsing triple | triply eclipsing triple |
| 400799224 | 0 | dusty occultation | **no SPOC TESS data on MAST** (expected failure) |

Live ingest: **9/10 TICs**, **40 ML samples** (20 label=1, 20 label=0, 8 stars after splits). Raw FITS/NPZ products are gitignored and regenerated with `exodet update`.

---

## Models

### Baselines (sklearn)

- Logistic regression
- Random forest / gradient-boosted trees (XGBoost where installed)

Fast path: flatten global/local/physics features and fit. Checkpoints are `model.joblib`, not `best.pt`.

### Fusion network (research model)

`HybridExoplanetNetwork` — three branches fused by cross-attention:

1. **Local CNN** — 401-bin in-transit view. Convolution captures ingress/egress shape (box vs V-shape).
2. **Global Transformer** — 2001-bin full-orbit view. Self-attention can see secondary eclipses near phase 0.5 and variability across the orbit.
3. **Physics MLP** — 33 engineered features (period, depth, SNR/SDE, duration, …).

Fusion: branch embeddings (dim 64) → cross-attention + gating → classification head (5 logits: transit, eclipsing_binary, variable_star, blend, noise) and a confidence head.

**Live training used binary BCE** on planet vs rest (`trainer_output: binary_transit`), AdamW, cosine schedule, 15 epochs, batch size 4. Curriculum, class-imbalance reweighting, and augmentation were **off** because the 40-sample set is too small and some augmenters had shape bugs.

Research extras that exist in code: EMA and SWA checkpoint averaging, hard-example mining, optional MC dropout / Grad-CAM / integrated gradients at inference.

---

## What was actually run

Not a paper-scale survey. One controlled end-to-end session on real TESS data:

1. Two-pass `exodet update` on `data/tics_positive.csv` (`default_label=1`) and `data/tics_negative.csv` (`default_label=0`).
2. `exodet train -c configs/training_research.yaml` with fusion, 15 epochs, batch size 4, Apple MPS (~19 s).
3. `exodet evaluate` on the test split.
4. `exodet infer` + `exodet report` for candidate PDFs/JSON.
5. Single-target inference on **TIC 326919774** (known background eclipsing binary) **without retraining**, using `fusion_research_v1/best.pt` and the existing feature scaler.
6. Cross-platform audit: `resource` / `sysctl` replaced with `psutil` so `exodet benchmark` imports on Windows.

---

## Results

### Fusion training (`fusion_research_v1`)

| Item | Value |
| ---- | ----- |
| Device | Apple MPS |
| Epochs | 15 |
| Batch size | 4 |
| Wall time | ~19 s |
| Train loss | 0.79 → **0.10** |
| Val loss | NaN (no val loop during this train run) |
| Checkpoints | `last.pt`, `ema.pt`, `swa.pt` (~3 MB weights) |

### Test split

| Metric | Value |
| ------ | ----- |
| Accuracy | 1.0 |
| Calibration error | ~0.04 |
| ROC-AUC | NaN |

Accuracy 1.0 is **not** a discovery claim. The test split was tiny (10 samples, 2 stars, **all label=1**), so ROC-AUC is undefined and the number can come from memorizing star-level patterns.

### Single-target inference: TIC 326919774

Ground truth: **false positive (background eclipsing binary)**.

| Field | Result |
| ----- | ------ |
| Predicted class | `not_planet` |
| Planet probability | 0.277 (threshold 0.5) |
| Predicted label | 0 |
| Correct? | **YES** |
| FP flags | secondary eclipse, V-shaped, sinusoidal, eclipsing binary |
| BLS period (rank-1) | 1.336 d |
| SDE | ~55 |

All five BLS peaks scored below 0.5 planet probability (0.13–0.28). Grad-CAM and integrated gradients were saved; the attention heatmap path hits a known 0-d weight bug and was skipped.

---

## Held-out inference example

Reproduce scoring of TIC 326919774 (after a labeled dataset and fusion checkpoint exist):

```bash
exodet update -c configs/update.yaml --tic 326919774 --force-reprocess \
  -o labeling.default_label=0 \
  -o update.resume_training=false \
  -o update.evaluation.enabled=false

exodet infer -c configs/report.yaml \
  -o inference.checkpoint_path=outputs/checkpoints/fusion_research_v1 \
  -o inference.explainability.enabled=true
```

Full co-researcher commands: `docs/CO_RESEARCHER_SETUP.txt`. Science/ML walkthrough: `docs/EXODET_RESEARCH_GUIDE.txt`. Portability notes: `docs/CROSS_PLATFORM_COMPATIBILITY.md`.

---

## Limitations

- **Sample size:** 40 samples / ~8–9 stars is too small for a reliable deep model.
- **Test design:** single-class test split → ROC-AUC undefined.
- **Star-level labels:** every BLS peak on a star inherits the same 0/1 label.
- **TIC 400799224:** no SPOC TESS light curve on MAST.
- **Research knobs off** in the live run: augmentation, curriculum, imbalance.
- **Attention explainability** can crash on this fusion layout; Grad-CAM / IG still run.
- Trained weights and processed NPZs are **not** in git; they are regenerated locally.

---

## Installation

Requires Python 3.11+.

```bash
python -m venv .venv
```

#### Windows

```cmd
.venv\Scripts\activate
pip install -e ".[dev]"
pip install lightkurve astropy torch
```

#### macOS / Linux

```bash
source .venv/bin/activate
pip install -e ".[dev]"
pip install lightkurve astropy torch
```

```bash
exodet info
pytest -q
```

`psutil` is a core dependency (process metrics on Windows/macOS/Linux). PyTorch is optional for fusion training; sklearn baselines run without it.

---

## Usage

Configs inherit from `configs/base.yaml`. Override any dotted key with `-o`.

```bash
# Ingest positives then negatives (CSV label column is NOT auto-read)
exodet update -c configs/update.yaml --tic-file data/tics_positive.csv \
  -o labeling.default_label=1 \
  -o update.resume_training=false \
  -o update.evaluation.enabled=false

exodet update -c configs/update.yaml --tic-file data/tics_negative.csv \
  -o labeling.default_label=0 \
  -o update.resume_training=false \
  -o update.evaluation.enabled=false

# Fusion train
exodet train -c configs/training_research.yaml \
  -o training.epochs=15 \
  -o training.batch_size=4 \
  -o training.trainer.params.research.augmentation.enabled=false \
  -o training.trainer.params.research.imbalance.enabled=false \
  -o training.trainer.params.research.curriculum.enabled=false

# Evaluate / infer / report
exodet evaluate -c configs/training_research.yaml
exodet infer -c configs/report.yaml -o inference.explainability.enabled=false
exodet report -c configs/report.yaml -o report.include_explainability=false
```

Other commands: `preprocess`, `tce`, `dataset`, `predict`, `catalog`, `benchmark`, `ablation`, `experiment`, `sweep`.

---

## Repository layout

```
configs/          YAML for update, TCE, fusion training, inference, reports
data/             Committed TIC CSVs only; raw/processed NPZs are gitignored
docs/             Research guide, co-researcher setup, portability report
scripts/          Benchmarks and one-off runners
src/exodet/       Package: CLI, update, tce, representation, models, training,
                  inference, reporting, benchmarking
tests/            pytest suite
```

---

## License

MIT — see `LICENSE`.
