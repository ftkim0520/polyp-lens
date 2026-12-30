# PolypLens

**Lightweight polyp segmentation on Kvasir-SEG — a reproducible benchmark, a controlled ablation study, and an interactive demo.**

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1.2%2Bcu121-ee4c2c)
![License](https://img.shields.io/badge/License-MIT-green)
![Dataset](https://img.shields.io/badge/Dataset-Kvasir--SEG-6b7280)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)
![GitHub](https://img.shields.io/badge/GitHub-ftkim0520%2Fpolyp--lens-181717?logo=github)
![Release](https://img.shields.io/github/v/release/ftkim0520/polyp-lens)

> **Research and educational prototype only — not a medical device and not validated for clinical use.**
> See [Responsible use and limitations](#responsible-use-and-limitations).
> 한국어 초록: [docs/abstract_ko.md](docs/abstract_ko.md)

![Qualitative examples: best and worst test predictions](docs/figures/qualitative_best_worst.png)

## Overview

PolypLens asks a small, concrete research question:

> **On 1,000 annotated colonoscopy frames and a single 6 GB laptop GPU, how much does ImageNet pretraining actually matter for lightweight polyp segmentation — and what is the accuracy–efficiency trade-off?**

To answer it, the project provides:

- a **reproducible pipeline** (fixed splits, seeds, configs, logs, one command per result);
- a **lightweight U-Net** with an EfficientNet-B0 encoder (**6.25 M parameters**);
- **controlled ablations** on pretraining, encoder, loss, test-time augmentation (TTA) and input resolution;
- **three-seed replication** and **bootstrap confidence intervals** instead of single-number claims;
- **error analysis** by polyp size and contrast, with failure cases;
- **zero-shot external validation** on CVC-ClinicDB (612 frames) to measure the generalization gap;
- a **Gradio demo** for interactive exploration.

## Key findings

| Finding | Evidence (Kvasir-SEG test set, n = 100 unless noted) |
|---|---|
| **Main model.** U-Net + ImageNet-pretrained EfficientNet-B0 | **Dice 0.897** (95% CI 0.867–0.923), IoU 0.836, precision 0.920, recall 0.910, HD95 21.7 px; 3 seeds: **0.899 ± 0.002** |
| **ImageNet pretraining is the single large effect.** | +0.148 Dice vs. training from scratch (0.897 vs 0.749; paired 95% CI +0.113 to +0.186; p < 0.001); HD95 21.7 vs 45.4 px |
| **Encoder choice is a speed/accuracy/boundary trade-off, not a clear winner.** | ResNet-18 0.899 Dice (Δ +0.002, p = 0.70) but HD95 27.3 px; MobileNetV2 0.886 (Δ −0.011, p = 0.21); EfficientNet-B0 has the best boundary error and fewest parameters |
| **Loss function:** no statistically detectable difference. | BCE-only 0.894, BCE+Dice 0.897, Dice-only 0.905 (Δ +0.008, p = 0.22); point estimates slightly favour Dice-only, so we do not claim one loss is best |
| **Flip TTA:** negligible in-distribution, real on external data. | Kvasir: Δ +0.002 Dice (p = 0.52), HD95 21.7 → 20.5 px; CVC-ClinicDB: Δ **+0.009** Dice (p = 0.004), at ≈4× inference cost |
| **Higher resolution (352²)** did not clearly help. | Dice 0.902 (Δ +0.005, p = 0.36) with worse HD95 (27.7 px) and ≈1.8× batch-16 latency |
| **Generalization gap.** Zero-shot on CVC-ClinicDB | Dice **0.829** (95% CI 0.811–0.846; 0.837 with TTA) vs 0.897 in-distribution; HD95 30.5 px; recall drops 0.910 → 0.836 |
| **Failure is driven by low contrast and small polyps.** | Low-contrast tertile Dice 0.831 vs 0.935 mid-contrast (Spearman ρ = 0.32, p = 0.001); polyps <5% of frame: 0.827; 4/100 images below 0.5 Dice |

Full tables are in [Results](#results); raw tables are in [results/tables.md](results/tables.md).

## Research questions and experiment design

| # | Question | Controlled change | Fixed |
|---|---|---|---|
| RQ1 | How much does ImageNet pretraining contribute? | encoder weights `imagenet` vs `None` | architecture, loss, seed, data, schedule |
| RQ2 | Which lightweight encoder is the best trade-off? | MobileNetV2 / ResNet-18 / EfficientNet-B0 (all ImageNet-pretrained) | everything else |
| RQ3 | Does the loss function matter? | BCE only / Dice only / BCE+Dice | everything else |
| RQ4 | Do cheap inference tricks help? | 4-way flip TTA; 352×352 input | same checkpoint / same recipe |
| RQ5 | Does the model transfer to another centre? | train on Kvasir-SEG only, test on all 612 CVC-ClinicDB frames (zero-shot) | no fine-tuning, no threshold tuning |

Every ablation changes one factor at a time. The test split is never used for model selection; it is only read out by `evaluate.py` after training.

## Dataset

**Kvasir-SEG** (Jha et al., 2020) — 1,000 colonoscopy images with pixel-level polyp masks.

| Property | Value |
|---|---|
| Image/mask pairs | 1,000 / 1,000, all paired; **0 empty masks**; 0 size mismatches |
| Resolution | 332–1920 × 352–1072 px; most common 622×530 (78 images) |
| Polyp area (share of frame) | median **11.4%**, mean 15.4%, range 0.47–81.2% |
| Split | **800 / 100 / 100** train / val / test, stratified by polyp-area decile, seed 42 |
| Mask binarisation | `mask > 127` (masks are JPEGs, so edges contain intermediate grey values) |
| License | Research and educational use only (see [Attribution and licenses](#attribution-and-licenses)) |

The data is **not redistributed** in this repository; `prepare_data.py` downloads it from the mirror above and verifies pairing. A 5-fold assignment is also stored in the split CSV for future cross-validation.

**External validation set:** **CVC-ClinicDB** (Bernal et al., 2015) — 612 frames from 29 colonoscopy sequences, native 384×288 px, median polyp area 6.8%. It is used **only** for zero-shot evaluation of the model trained on Kvasir-SEG.

<p align="center">
  <img src="docs/figures/eda_samples.png" width="720" alt="Six Kvasir-SEG examples spanning small to large polyps">
</p>

## Method

| Component | Choice |
|---|---|
| Architecture | `smp.Unet(encoder="efficientnet-b0", encoder_weights="imagenet", classes=1)` — 6.25 M trainable parameters |
| Input / output | 256×256 RGB (ImageNet mean/std) → 256×256 logits → sigmoid → threshold 0.5 |
| Loss (main) | `0.5 × BCEWithLogits + 0.5 × (1 − soft Dice)` |
| Augmentation (train only) | random resized crop (p = 0.3, scale 0.8–1.0), horizontal/vertical flip, 90° rotation, brightness/contrast jitter (p = 0.3), Gaussian blur (p = 0.2) |
| Optimizer | AdamW, lr 3e-4, weight decay 1e-4, cosine annealing to 1% of lr |
| Schedule | 30 epochs, batch 16, mixed precision (AMP), gradient clipping 1.0, early stopping (patience 12 on val Dice) |
| Model selection | best checkpoint by validation Dice; test set used only for final reporting |
| Metrics | per-image Dice, IoU, precision, recall, HD95 (boundary distance at 256×256), averaged over images; 95% CIs by percentile bootstrap (5,000 resamples) |
| Hardware / software | NVIDIA RTX 3060 Laptop (6 GB), Python 3.10, PyTorch 2.1.2+cu121, albumentations 2.0.8, smp 0.6.0, timm 1.0.32 |
| Reproducibility | seed 42 (main) + seeds 123 and 2024 for the main configuration; deterministic cuDNN, DataLoader generator seeding |

<p align="center">
  <img src="docs/figures/training_curves.png" width="900" alt="Validation Dice and training loss curves">
</p>

## Results

### In-distribution test results (Kvasir-SEG, n = 100)

| Model | Pretraining | Loss | Input | TTA | Seed | Params (M) | GFLOPs | Dice [95% CI] | IoU | Precision | Recall | HD95 (px) |
|---|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|
| EfficientNet-B0 | ImageNet | BCE+Dice | 256 | No | 42 | 6.25 | 5.92 | **0.897 [0.867, 0.923]** | 0.836 | 0.920 | 0.910 | 21.7 |
| EfficientNet-B0 | None | BCE+Dice | 256 | No | 42 | 6.25 | 5.92 | 0.749 [0.703, 0.792] | 0.644 | 0.748 | 0.844 | 45.4 |
| ResNet-18 | ImageNet | BCE+Dice | 256 | No | 42 | 14.33 | 10.80 | 0.899 [0.867, 0.925] | 0.839 | 0.911 | 0.923 | 27.3 |
| MobileNetV2 | ImageNet | BCE+Dice | 256 | No | 42 | 6.63 | 6.69 | 0.886 [0.851, 0.915] | 0.823 | 0.904 | 0.914 | 25.6 |
| EfficientNet-B0 | ImageNet | BCE | 256 | No | 42 | 6.25 | 5.92 | 0.894 [0.868, 0.918] | 0.828 | 0.917 | 0.904 | 22.7 |
| EfficientNet-B0 | ImageNet | Dice | 256 | No | 42 | 6.25 | 5.92 | 0.905 [0.879, 0.927] | 0.843 | 0.922 | 0.913 | 19.3 |
| EfficientNet-B0 | ImageNet | BCE+Dice | 256 | Yes | 42 | 6.25 | 5.92 | 0.898 [0.868, 0.924] | 0.839 | 0.923 | 0.910 | 20.5 |
| EfficientNet-B0 | ImageNet | BCE+Dice | 256 | No | 123 | 6.25 | 5.92 | 0.899 [0.869, 0.924] | 0.837 | 0.920 | 0.911 | 22.0 |
| EfficientNet-B0 | ImageNet | BCE+Dice | 256 | No | 2024 | 6.25 | 5.92 | 0.901 [0.875, 0.924] | 0.838 | 0.933 | 0.896 | 20.9 |
| EfficientNet-B0 | ImageNet | BCE+Dice | 352 | No | 42 | 6.25 | 11.19\* | 0.902 [0.875, 0.925] | 0.841 | 0.916 | 0.918 | 27.7 |

\* GFLOPs for 352×352 are scaled from the measured 256×256 value; a direct measurement gives 11.18 GFLOPs.
CIs are percentile bootstrap 95% intervals over the 100 test images. Main configuration = row 1. Seeds 123 / 2024 replicate the main configuration only.
HD95 is reported in pixels **at the evaluation resolution** (256×256 unless noted).

<p align="center">
  <img src="docs/figures/ablation_dice.png" width="900" alt="Ablation study: test Dice with bootstrap 95% CIs">
</p>

### Paired comparisons against the main model

| Model | Δ Dice vs main [95% CI] | two-sided bootstrap p |
|---|---:|---:|
| EfficientNet-B0, from scratch | −0.148 [−0.186, −0.113] | **< 0.001** |
| ResNet-18 | +0.002 [−0.008, +0.014] | 0.705 |
| MobileNetV2 | −0.011 [−0.031, +0.006] | 0.208 |
| BCE only | −0.002 [−0.015, +0.014] | 0.685 |
| Dice only | +0.008 [−0.004, +0.023] | 0.217 |
| Flip TTA (same checkpoint) | +0.002 [−0.003, +0.006] | 0.520 |
| Seed 123 | +0.002 [−0.006, +0.010] | 0.717 |
| Seed 2024 | +0.004 [−0.007, +0.020] | 0.611 |
| 352×352 input | +0.005 [−0.006, +0.017] | 0.362 |

Paired bootstrap over the same 100 test images (5,000 resamples); Δ = model − main. With a 100-image test set, only effects larger than roughly ±0.02 Dice are reliably detectable — this is why the non-pretraining comparisons are reported as inconclusive rather than as wins.

**Reading the ablations**

- **Pretraining:** from-scratch training collapses to an all-background prediction (validation Dice 0.000) until epoch 8, and ends at Dice 0.749 / HD95 45.4 px. Under the same 30-epoch budget, ImageNet initialisation is worth **+14.8 Dice points** and cuts boundary error by more than half. This is the one result with a confidence interval far from zero.
- **Encoder:** ResNet-18 has a marginally higher Dice (0.899) and the lowest single-image latency (6.3 ms) but 2.3× more parameters, 1.8× more FLOPs and clearly worse boundary error (HD95 27.3 vs 21.7 px). EfficientNet-B0 is the best balance of size, boundary accuracy and overlap. MobileNetV2 is fastest at batch 16 and smallest in FLOPs, but its Dice point estimate is 0.011 lower and the CI is wide.
- **Loss:** all three losses land within 0.011 Dice of each other. Dice-only has the best point estimate (0.905) and HD95 (19.3 px), but the paired CI includes zero (p = 0.22). We keep BCE+Dice as the pre-specified main configuration and do not claim a loss winner.
- **TTA:** four flip passes buy +0.002 Dice in-distribution (not significant) but improve HD95 by 1.2 px, and give a statistically clearer +0.009 Dice on CVC-ClinicDB (p = 0.004), at ≈4× inference compute.
- **Resolution:** 352×352 raises Dice by only 0.005 (CI includes zero), worsens HD95 to 27.7 px, and raises batch-16 latency from 39.2 to 73.4 ms. In this data regime, extra resolution is not a free win.
- **Seed variance:** three seeds give 0.8969 / 0.8986 / 0.9010 → **0.899 ± 0.002** (mean ± sample std). This is the scale against which the smaller ablation differences should be judged.

### Efficiency

Measured in FP32 with batch sizes 1 and 16, after warm-up, on the RTX 3060 Laptop (6 GB); forward pass only, including the segmentation head.

| Encoder | Params (M) | GFLOPs | ↓ Latency bs=1 (ms) | ↑ FPS bs=1 | Latency bs=16 (ms) | FPS bs=16 | Peak GPU mem, bs=1 (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| EfficientNet-B0 | 6.25 | 5.92 | 15.10 | 66.2 | 39.18 | 25.5 | 169.7 |
| ResNet-18 | 14.33 | 10.80 | **6.33** | **157.9** | 32.96 | 30.3 | 83.7 |
| MobileNetV2 | 6.63 | 6.69 | 10.00 | 100.0 | **32.47** | **30.8** | 169.1 |

**FLOPs do not predict latency.** ResNet-18 has ~1.8× the FLOPs of EfficientNet-B0 yet runs ~2.4× faster at batch 1: depthwise-separable convolutions (EfficientNet/MobileNet) have low arithmetic intensity and underutilise the GPU at small batch sizes. At batch 16 the three encoders converge to 25–31 FPS. At 352×352, EfficientNet-B0 takes 15.2 ms (bs=1, 65.8 FPS) and 73.4 ms (bs=16, 13.6 FPS). Numbers are single-run measurements on a laptop GPU; treat absolute values as indicative and relative trends as the finding.

### Generalization: zero-shot external validation

The main checkpoint (trained only on the 800 Kvasir-SEG training images) is applied directly to all 612 CVC-ClinicDB frames — no fine-tuning, no threshold tuning, no test-time adaptation.

| Dataset | Setting | n | Dice [95% CI] | IoU | Precision | Recall | HD95 (px) |
|---|---|---:|---|---:|---:|---:|---:|
| Kvasir-SEG test | in-distribution | 100 | 0.897 [0.867, 0.923] | 0.836 | 0.920 | 0.910 | 21.7 |
| CVC-ClinicDB | zero-shot external | 612 | 0.829 [0.811, 0.846] | 0.753 | 0.886 | 0.836 | 30.5 |
| CVC-ClinicDB | zero-shot external + flip TTA | 612 | **0.837 [0.820, 0.854]** | 0.762 | 0.900 | 0.841 | 28.9 |

<p align="center">
  <img src="docs/figures/generalization.png" width="820" alt="Generalization: in-distribution vs zero-shot external validation">
</p>

- **Gap:** ≈6.8 Dice points (0.897 → 0.829) and +8.8 px HD95. Recall falls more than precision (0.910 → 0.836), i.e. the model becomes more conservative and misses more polyp pixels on the new centre's data.
- **TTA helps more out-of-distribution:** +0.0086 Dice [95% CI +0.0025, +0.0147], p = 0.004 (paired bootstrap over the 612 frames). This is a useful, cheap robustness intervention when labels for the target centre are unavailable.
- **Case mix matters:** CVC-ClinicDB polyps are smaller (median 6.8% vs 11.4% of frame). External Dice by size group: small (<5%, n=230) 0.810; medium (5–15%, n=262) 0.866; large (≥15%, n=120) 0.783. The gap should therefore be read as "performance on a different centre with a different case mix", not as an isolated measure of domain shift.
- **Implication:** the in-distribution number is not a deployment estimate. Multi-centre training/fine-tuning and centre-specific validation are the natural next steps.

### Error analysis (main model, Kvasir-SEG test set)

| Group | n | Mean Dice | 95% CI |
|---|---:|---:|---|
| Small polyp (<5% of frame) | 20 | 0.827 | 0.741–0.898 |
| Medium polyp (5–15%) | 40 | 0.939 | 0.914–0.959 |
| Large polyp (≥15%) | 40 | 0.889 | 0.834–0.934 |
| Low contrast (tertile) | 34 | 0.831 | 0.752–0.894 |
| Mid contrast | 32 | 0.935 | 0.904–0.957 |
| High contrast | 34 | 0.927 | 0.901–0.951 |

<p align="center">
  <img src="docs/figures/error_analysis.png" width="900" alt="Error analysis by polyp size and contrast">
</p>

- **Contrast is the clearest correlate of failure:** Spearman ρ = 0.32 (p = 0.001) between polyp–background contrast and Dice; low-contrast polyps average 0.831 vs 0.935 for mid-contrast. Large polyps have a high *median* Dice (0.959) but a low *mean* (0.889): a few large, flat, low-contrast lesions dominate the errors.
- **Small polyps are harder on average** (0.827 for <5% area), although the median small-polyp Dice is 0.909 — most small polyps are segmented well, a minority are missed or over-segmented.
- **Image brightness alone is not predictive:** ρ = −0.08 (p = 0.43).
- **Failure count:** 4/100 images have Dice < 0.5, 6/100 < 0.7, and no image received an empty prediction. The worst case (Dice 0.134) is a large (21.7% area) lesion with near-zero contrast (0.004).
- **Threshold sensitivity:** mean test Dice is flat between 0.35 and 0.70; the best post-hoc threshold is 0.40 with Dice 0.8987 vs 0.8985 at 0.50 (TTA off). Tuning the threshold is therefore not where the gains are, and we keep the conventional 0.50.

<p align="center">
  <img src="docs/figures/qualitative_best_worst.png" width="760" alt="Best and worst test cases with error maps">
</p>

Rows 1–3: worst test cases (low-contrast missed lesion; over-segmentation of a protruding polyp; missed flat lesion next to a correctly found polyp). Rows 4–6: best cases (Dice 0.983–0.986). Error map: grey = true positive, **red = false positive**, **blue = false negative**.

## Interactive demo

![PolypLens Gradio demo](docs/figures/demo.png)

*Demo preview: the same outputs that `app.py` displays for a held-out test image — input, overlay, binary mask and probability map (threshold 0.50, flip TTA on). The per-image Dice is computed against the ground-truth mask.*

```powershell
# from the project root, after installing requirements and downloading the checkpoint
.\.venv\Scripts\python.exe app.py --checkpoint runs\effb0_imagenet_bcedice_256\best.pt --port 7860
# open http://127.0.0.1:7860
```

Upload any colonoscopy frame (or pick one of the bundled test-set examples): the app returns an overlay, a binary mask and a probability heat map, with sliders for the probability threshold and a flip-TTA toggle. If the checkpoint is not present locally, download it from the GitHub **Releases** page of this repository and pass its path via `--checkpoint`.

## Quick start

Requirements: Python 3.10 or 3.11, and ideally an NVIDIA GPU with ≥ 6 GB VRAM (CPU works but is slow).

```powershell
git clone https://github.com/ftkim0520/polyp-lens.git
cd polyp-lens

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1) install dependencies (CUDA 12.1 build of PyTorch 2.1.2 is pinned)
pip install -r requirements.txt

# 2) download Kvasir-SEG (≈50 MB, 2,000 files), verify pairs, build the split, draw EDA figures
python prepare_data.py

# 3) train the main model (30 epochs, ~6 minutes on an RTX 3060 Laptop)
python train.py --config configs/baseline_effb0.yaml

# 4) evaluate on the test split (with optional flip TTA)
python evaluate.py --checkpoint runs/effb0_imagenet_bcedice_256/best.pt --split test
python evaluate.py --checkpoint runs/effb0_imagenet_bcedice_256/best.pt --split test --tta

# 5) interactive demo
python app.py --checkpoint runs/effb0_imagenet_bcedice_256/best.pt
```

**Notes**

- `requirements.txt` pins `torch==2.1.2+cu121` from the PyTorch wheel index. On a newer GPU driver this works as-is; for CPU-only, follow the comment at the top of the file (or install `torch==2.1.2` / `torchvision==0.16.2` from the CPU index and set `train.amp: false`).
- If the Hugging Face client cannot reach the Hub (corporate proxy, TLS interception, etc.), run `python scripts/download_weights.py` once; `polyp_lens/models.py` automatically prefers weights in `weights/`.
- On Windows, if `num_workers > 0` raises `PermissionError`, keep `num_workers: 0` (the shipped configs already do).
- The dataset and ImageNet weights are not committed to git (see `.gitignore`). A full run needs ≈ 1.5 GB of disk space excluding the virtual environment (datasets ≈100 MB, encoder weights ≈80 MB, nine checkpoints runs ≈500 MB).

## Reproducing the reported numbers

```powershell
# all ablations + seeds 123 and 2024 (skips runs whose best.pt already exists; ~45 min on the RTX 3060 Laptop)
python scripts\run_experiments.py --seeds 123 2024
# the 352x352 extra point
python scripts\run_experiments.py --only extra_effb0_352

# efficiency benchmark (256x256) and the 352x352 point
python benchmark.py
python benchmark.py --encoders efficientnet-b0 --image-size 352 --output results/efficiency_352.csv

# external validation set + zero-shot evaluation
python prepare_external.py            # 612 frames + masks, ≈50 MB
python evaluate_external.py --checkpoint runs\effb0_imagenet_bcedice_256\best.pt
python evaluate_external.py --checkpoint runs\effb0_imagenet_bcedice_256\best.pt --tta

# rebuild every table, confidence interval, figure and error analysis from the saved predictions
python make_report.py --main-run effb0_imagenet_bcedice_256

# fast unit tests for metrics, losses, transforms and model inference (no data/GPU needed)
python -m unittest discover -s tests -v
```

`make_report.py` writes `results/metrics_table.csv`, `results/paired_tests.csv`, `results/error_analysis.json`, `results/external_summary.json`, `results/tables.md` and all figures under `docs/figures/`. The test-set evaluation is deterministic given a checkpoint; rerunning `evaluate.py` reproduces the numbers exactly.

## Repository structure

```text
polyp-lens/
├── app.py                    # Gradio demo (upload → overlay / mask / probability map)
├── prepare_data.py           # download Kvasir-SEG, verify pairs, stratified split, EDA figures
├── prepare_external.py       # download CVC-ClinicDB for zero-shot evaluation
├── train.py                  # training loop (single config, CLI overrides)
├── evaluate.py               # test evaluation with Dice / IoU / precision / recall / HD95 (+ TTA)
├── evaluate_external.py      # zero-shot evaluation on CVC-ClinicDB
├── benchmark.py              # parameters, GFLOPs, latency, FPS, peak memory
├── make_report.py            # tables, bootstrap CIs, paired tests, error analysis, figures
├── configs/                  # main config + 6 ablation configs (YAML)
├── polyp_lens/               # package: data, models, losses, metrics, engine, utils
├── scripts/
│   ├── download_weights.py   # offline-friendly ImageNet encoder weights (smp-hub)
│   ├── run_experiments.py    # run the ablation suite sequentially
│   └── make_demo_preview.py  # render the demo preview figure from app.py outputs
├── docs/
│   ├── report.md             # project report (English)
│   ├── abstract_ko.md        # Korean abstract
│   ├── ROADMAP.md            # 7-day build plan (Chinese)
│   ├── learning_notes_zh.md  # concepts, self-tests, interview points (Chinese)
│   ├── setup_notes_zh.md     # environment and troubleshooting notes (Chinese)
│   ├── resume_bullets.md     # CV bullets (EN + ZH)
│   ├── interview_prep_zh.md  # interview Q&A (Chinese)
│   ├── RELEASE_NOTES.md      # v1.0.0 model card, asset checksums, usage
│   └── figures/              # all report figures
├── results/                  # metrics tables, per-sample predictions, analysis JSONs
├── tests/                    # fast unit tests (metrics, losses, transforms, model)
├── requirements.txt
├── LICENSE
└── CITATION.cff
```

## Responsible use and limitations

This is a **research prototype**, not a medical device. It has not been reviewed or approved by any regulator, and must not be used for diagnosis, screening decisions or treatment planning.

- **Single training centre, small test set.** All ablations use one 800-image training split and a 100-image test split. Confidence intervals are correspondingly wide (roughly ±0.03 Dice); only the pretraining effect exceeds that noise level. Ablations use one seed each, while the main configuration has three.
- **External performance is lower.** Zero-shot Dice on CVC-ClinicDB is 0.829 (0.837 with TTA), with a different case mix (smaller polyps). This is not a deployment estimate.
- **No polyp-free frames.** Kvasir-SEG contains no negative images, so the specificity / false-positive rate on normal colonoscopy cannot be measured with these data. The `n_zero_prediction` field is reported only for completeness.
- **Evaluation resolution.** HD95 is computed on 256×256 masks (352×352 for that run), so its absolute value is not directly comparable to papers that evaluate at native resolution. Metrics are averaged per image; no pixel-level pooling.
- **Fixed threshold, single model.** No threshold tuning, calibration analysis, ensembling or post-processing was applied. The post-hoc threshold sweep is descriptive only.
- **Dataset license.** Kvasir-SEG and CVC-ClinicDB are released for research and educational use. Check their terms before any other use. No patient-identifying metadata is included in this repository, and no images are redistributed.
- **Bias.** Endoscopy appearance, equipment and patient populations vary; performance may differ across devices, demographics and bowel-preparation quality.

**What I would do next:** multi-centre training and leave-one-centre-out evaluation; 5-fold cross-validation with mean ± std; adding polyp-free negatives and reporting per-image false-positive rates; boundary-aware losses and higher-resolution decoding; calibration; ensembling of diverse encoders; temporal consistency across video frames; and prospective clinical evaluation.

## Attribution and licenses

- **Code:** MIT License (see [LICENSE](LICENSE)).
- **Kvasir-SEG:** Jha, D., Smedsrud, P. H., Riegler, M. A., Halvorsen, P., de Lange, T., Johansen, D., Johansen, H. D. *Kvasir-SEG: A Segmented Polyp Dataset.* MultiMedia Modeling (MMM), 2020. Data: <https://datasets.simula.no/kvasir-seg/> — research and educational use only. The copy used here is the [file mirror](https://huggingface.co/datasets/berkaytrhn/kvasir-seg).
- **CVC-ClinicDB:** Bernal, J., Sánchez, F. J., Fernández-Esparrach, G., Gil, D., Rodríguez, C., Vilariño, F. *WM-DOVA Maps for Accurate Polyp Highlighting in Colonoscopy: Validation vs. Saliency Maps from Physicians.* Computerized Medical Imaging and Graphics, 2015. Mirror: <https://huggingface.co/datasets/berkaytrhn/cvc-clinicdb>.
- **U-Net:** Ronneberger, O., Fischer, P., Brox, T. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI, 2015.
- **EfficientNet:** Tan, M., Le, Q. V. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML, 2019.
- **Libraries:** [segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) (Pavel Iakubovskii), [timm](https://github.com/huggingface/pytorch-image-models), [albumentations](https://github.com/albumentations-team/albumentations), [PyTorch](https://pytorch.org), [Gradio](https://www.gradio.app).

```bibtex
@inproceedings{jha2020kvasir,
  title     = {Kvasir-SEG: A Segmented Polyp Dataset},
  author    = {Jha, Debesh and Smedsrud, Pia H. and Riegler, Michael A. and
               Halvorsen, Pal and de Lange, Thomas and Johansen, Dag and
               Johansen, Havard D.},
  booktitle = {MultiMedia Modeling},
  year      = {2020}
}
```

## Acknowledgements

Built as a self-directed computer-vision portfolio project for graduate applications. Thanks to the authors of Kvasir-SEG and CVC-ClinicDB for making the datasets available for research, and to the open-source maintainers of PyTorch, segmentation-models-pytorch, timm, albumentations and Gradio.
