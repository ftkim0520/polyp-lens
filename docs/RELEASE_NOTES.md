# PolypLens v1.0.0 — Release notes

**Research and educational prototype — not a medical device; not validated for clinical use.**

This release packages the trained main model, its configuration and training logs, together with all reproducible results, per-sample predictions and report figures.

## Assets

| Asset | Size | SHA-256 |
|---|---:|---|
| `polyp-lens-v1.0.0-model.zip` | 22.3 MB | `78b632e556a942b05fac35d50756b6207e890e07250a4c2c0d6db414bb6110ad` |
| `polyp-lens-v1.0.0-results.zip` | 5.1 MB | `1f1c50460755f24671e4e91fb441baba77297e31da7ed84ef3a36d63c20b48c3` |

**Model zip layout**

```text
polyp-lens-v1.0.0-model/
├── best.pt        # main checkpoint (epoch 26, selected by validation Dice)
├── config.json    # full training configuration
├── summary.json   # best epoch, validation score, training time, parameter count
└── history.csv    # per-epoch train/val loss, val Dice, val IoU, learning rate
```

**Results zip layout**: `results/` (metrics tables, bootstrap CIs, paired tests, error analysis, per-sample predictions for test and external validation, figures) and `figures/`.

## Model card

- **Task:** binary polyp segmentation from colonoscopy frames.
- **Architecture:** U-Net with an ImageNet-pretrained EfficientNet-B0 encoder — 6.25 M trainable parameters, 5.92 GFLOPs at 256×256.
- **Training data:** Kvasir-SEG train split only (800 images); 100 validation images for model selection; test split (100 images) used only for final reporting.
- **Recipe:** 256×256 input, BCE + soft Dice loss (0.5 / 0.5), AdamW (lr 3e-4, wd 1e-4, cosine annealing), 30 epochs, batch 16, AMP, early-stopping patience 12 on validation Dice, seed 42.
- **Intended use:** research, education, benchmarking and portfolio demonstration. **Not** for diagnosis, screening or treatment decisions.

## Headline numbers

| Evaluation | n | Dice | IoU | Precision | Recall | HD95 (px) |
|---|---:|---:|---:|---:|---:|---:|
| Kvasir-SEG test (no TTA) | 100 | **0.8969** | 0.8362 | 0.9203 | 0.9097 | 21.68 |
| Kvasir-SEG test + flip TTA | 100 | **0.8985** | 0.8385 | 0.9226 | 0.9099 | 20.53 |
| CVC-ClinicDB, zero-shot | 612 | **0.8288** | 0.7525 | 0.8858 | 0.8358 | 30.47 |
| CVC-ClinicDB, zero-shot + flip TTA | 612 | **0.8374** | 0.7619 | 0.8997 | 0.8414 | 28.95 |

Three seeds of the main configuration (42 / 123 / 2024) give test Dice 0.8969 / 0.8986 / 0.9010 → **0.899 ± 0.002** (mean ± sample std).
The full ablation suite, paired bootstrap comparisons and error analysis are in `results/tables.md` and `docs/report.md`.

## How to use the model

```powershell
# unzip the model asset first, then from the repository root:
.\.venv\Scripts\python.exe app.py --checkpoint polyp-lens-v1.0.0-model\best.pt

# or evaluate it
.\.venv\Scripts\python.exe evaluate.py --checkpoint polyp-lens-v1.0.0-model\best.pt --split test
```

The checkpoint stores the full configuration consumed by `app.py` and `evaluate.py`; the architecture and preprocessing are therefore reproduced automatically.

## Reproducing from source

```powershell
python prepare_data.py
python scripts\run_experiments.py --seeds 123 2024
python scripts\run_experiments.py --only extra_effb0_352
python benchmark.py
python prepare_external.py
python evaluate_external.py --checkpoint runs\effb0_imagenet_bcedice_256\best.pt
python make_report.py --main-run effb0_imagenet_bcedice_256
```

## Licenses

- Code: MIT (see `LICENSE`).
- Kvasir-SEG and CVC-ClinicDB: research and educational use only; check their original terms. Data and third-party encoder weights are **not** redistributed in the git repository; the model checkpoint is a derived artefact of Kvasir-SEG training.
