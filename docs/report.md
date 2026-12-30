# PolypLens: How Much Does Pretraining Matter for Lightweight Polyp Segmentation?

**Author:** Minghao Jin (GitHub: ftkim0520) · **Date:** January 2026
**Code and data pipeline:** https://github.com/ftkim0520/polyp-lens

---

## Abstract

Polyp segmentation from colonoscopy frames is a standard medical-imaging task, but published results are usually obtained with large models and large compute budgets. This report studies what is achievable with a lightweight model on a single 6 GB laptop GPU and asks which design choices actually matter. Using the 1,000-image Kvasir-SEG dataset with a fixed, area-stratified 800/100/100 split, we train a 6.25 M-parameter U-Net with an EfficientNet-B0 encoder and run controlled ablations on ImageNet pretraining, encoder backbone, loss function, test-time augmentation (TTA) and input resolution. The main model reaches **Dice 0.897** (95% bootstrap CI 0.867–0.923), IoU 0.836 and HD95 21.7 px on the held-out test set, with **0.899 ± 0.002** across three seeds. ImageNet pretraining is the only large, clearly significant effect: training from scratch drops Dice to 0.749 (−0.148, p < 0.001) and doubles boundary error. Differences between encoders (0.886–0.899 Dice), losses (0.894–0.905) and TTA (+0.002 in-distribution) have paired confidence intervals that include zero. Zero-shot evaluation on all 612 frames of CVC-ClinicDB yields Dice 0.829 (0.837 with TTA), quantifying a ≈0.07 generalization gap. Error analysis shows that low-contrast and small polyps drive failures. Code, configurations, logs and per-sample predictions are released for reproduction.

**Keywords:** polyp segmentation · colonoscopy · U-Net · efficient encoders · transfer learning · test-time augmentation · external validation

---

## 1. Introduction

Colorectal cancer frequently develops from adenomatous polyps, and colonoscopy is the reference procedure for their detection and removal. Automatic pixel-level segmentation of polyps can support computer-aided detection and analysis. Deep encoder–decoder networks [1, 2] are the standard tool for this task.

A practical question for a student or a small lab is different from "what is the state of the art on Kvasir-SEG?" It is: **with one public dataset of 1,000 images and one 6 GB laptop GPU, which decisions should I spend effort on, and which do not matter?** This report answers that question with a reproducible study rather than a new architecture.

We ask five research questions:

- **RQ1 (pretraining).** How much does ImageNet initialisation contribute to a lightweight polyp segmentation model under an identical training recipe?
- **RQ2 (encoder).** How do MobileNetV2, ResNet-18 and EfficientNet-B0 compare in accuracy, boundary error and measured efficiency?
- **RQ3 (loss).** Do BCE-only, Dice-only and BCE+Dice differ in segmentation quality?
- **RQ4 (inference).** Do 4-way flip test-time augmentation and a larger input (352×352) provide gains that justify their cost?
- **RQ5 (generalization).** How well does a model trained on Kvasir-SEG transfer, without fine-tuning, to a different dataset (CVC-ClinicDB)?

**Contributions.**

1. A reproducible lightweight baseline (U-Net + EfficientNet-B0, 6.25 M parameters, 5.92 GFLOPs) reaching 0.897 test Dice on Kvasir-SEG in about six minutes of training on an RTX 3060 Laptop.
2. A controlled ablation suite with paired bootstrap comparisons, showing that only ImageNet pretraining produces an effect that clearly exceeds test-set uncertainty; encoder, loss, TTA and resolution differences are small or inconclusive.
3. An error analysis by polyp size and contrast, with best/worst-case visualisation.
4. A zero-shot external validation study on CVC-ClinicDB (612 frames) that reveals a ≈0.07 Dice generalization gap, partially mitigated by flip TTA (+0.009 Dice, p = 0.004).
5. A fully reproducible pipeline (configs, seeds, logs, per-sample predictions, one-command report generation) and an interactive demo.

## 2. Related Work

**U-Net** [1] combines a contracting encoder with an expanding decoder and skip connections, and remains a strong baseline for medical image segmentation. **EfficientNet** [2] scales width, depth and resolution jointly and provides compact variants (B0 has 5.3 M parameters in its classification form) suitable for GPU-poor settings. Modern polyp segmentation methods (e.g. PraNet, HarDNet-MSEG, Polyp-PVT) report Dice around 0.90 on Kvasir-SEG, typically with ImageNet-pretrained backbones, higher input resolutions and much larger compute footprints. We do not aim to outperform them; instead we use a standard U-Net as a controlled testbed for design choices that are shared by all of these methods.

**Transfer learning** from ImageNet is ubiquitous in medical imaging because labelled medical data are scarce. Its benefit is often assumed rather than ablated under a fixed compute budget. Our RQ1 measures this directly.

**Kvasir-SEG** [3] contains 1,000 colonoscopy frames with pixel-level masks; **CVC-ClinicDB** [4] contains 612 frames extracted from 29 sequences. Both are released for research and educational use. We follow the common practice of an 80/10/10 area-stratified split for Kvasir-SEG and use CVC-ClinicDB only as an external validation set.

## 3. Data

### 3.1 Kvasir-SEG

The dataset contains 1,000 paired images and masks (no empty masks, no size mismatches). Image resolution varies from 332×352 to 1920×1072 px (most common 622×530; 78 images). Polyp area occupies a median 11.4% of the frame (mean 15.4%, range 0.47–81.2%). Masks are grayscale JPEGs; because JPEG compression produces intermediate edge values, masks are binarised at `> 127`.

**Split protocol.** Images are stratified by polyp-area decile and split into **800 training, 100 validation and 100 test** images with seed 42. The validation set selects the best checkpoint and drives early stopping; the test set is evaluated once per trained model and never used for tuning. Five fold identifiers are also stored in `data/splits/split_seed42.csv` for future cross-validation.

![Kvasir-SEG examples spanning small to large polyps](figures/eda_samples.png)

### 3.2 External validation set: CVC-ClinicDB

CVC-ClinicDB contains 612 frames from 29 colonoscopy sequences at a native resolution of 384×288 px, with 0 empty masks and a median polyp area of 6.8% of the frame. No image from this dataset is used for training, model selection or threshold tuning. The main Kvasir-SEG checkpoint is evaluated on all 612 frames as-is (zero-shot).

## 4. Method

### 4.1 Model and loss

We use a U-Net with an EfficientNet-B0 encoder and ImageNet initialisation, implemented with `segmentation-models-pytorch` 0.6.0 (6.25 M trainable parameters). The network takes 256×256 RGB images normalised with ImageNet statistics and outputs a single-channel logit map; polyp probability is obtained by a sigmoid and binarised at 0.5 for evaluation.

The default loss is

$$\mathcal{L} = 0.5\,\mathrm{BCEWithLogits} + 0.5\,(1-\mathrm{softDice}),$$

where soft Dice is computed on probabilities and averaged over the batch. BCE provides stable pixel-wise gradients; the Dice term optimises the overlap metric directly. Both are ablated individually (Section 5.3).

### 4.2 Training

The training set is augmented with random resized crops (p = 0.3, scale 0.8–1.0, aspect ratio 0.9–1.1), horizontal and vertical flips, 90° rotations, brightness/contrast jitter (p = 0.3) and Gaussian blur (p = 0.2). Validation and test images are only resized and normalised.

We optimise with AdamW (learning rate 3 × 10⁻⁴, weight decay 10⁻⁴, cosine annealing to 1% of the initial rate) for 30 epochs with batch size 16, mixed-precision training and gradient clipping at 1.0. Early stopping uses a patience of 12 epochs on validation Dice. All experiments use deterministic cuDNN settings and fixed seeds. On the RTX 3060 Laptop, one 30-epoch run takes about 6–7 minutes (about 11 s per epoch); the 352×352 run takes about 19 s per epoch.

### 4.3 Evaluation metrics and statistics

Let TP, FP and FN be the pixel-level counts for one image at threshold 0.5. We report, averaged over images:

- **Dice** = 2TP / (2TP + FP + FN), **IoU** = TP / (TP + FP + FN);
- **Precision** = TP / (TP + FP), **Recall** = TP / (TP + FN);
- **HD95** = the 95th percentile of the symmetric boundary distance (in pixels at the evaluation resolution), computed on boundary pixels with Euclidean distance transforms. If exactly one mask is empty, the penalty is the image diagonal; if both are empty, HD95 is 0.

For each run we report a percentile bootstrap 95% confidence interval over the 100 test images (5,000 resamples). For comparisons against the main model we use a **paired** bootstrap over the same images, reporting the mean Dice difference, its 95% CI and a two-sided sign-based bootstrap p-value. The main configuration is additionally repeated with seeds 123 and 2024. Ablations use seed 42 only.

### 4.4 External evaluation protocol

The best Kvasir-SEG checkpoint is applied to CVC-ClinicDB frames resized and normalised exactly as in validation (256×256). No fine-tuning, threshold search or adaptation is performed. We report the same metrics and bootstrap CIs over the 612 frames, with and without flip TTA.

## 5. Results

### 5.1 Main in-distribution result

The main model reaches **Dice 0.897 (95% CI 0.867–0.923)**, IoU 0.836, precision 0.920, recall 0.910 and HD95 21.7 px on the 100-image Kvasir-SEG test split; its best validation Dice is 0.904 at epoch 26. Repeating the configuration with seeds 123 and 2024 gives test Dice 0.899 and 0.901, i.e. **0.899 ± 0.002** (mean ± sample std). The close agreement between validation (0.904) and test (0.897) suggests no meaningful overfitting to the validation split.

### 5.2 RQ1 — ImageNet pretraining is the dominant factor

| Pretraining | Dice [95% CI] | IoU | Precision | Recall | HD95 (px) |
|---|---|---|---|---|---|
| ImageNet | **0.897 [0.867, 0.923]** | 0.836 | 0.920 | 0.910 | **21.7** |
| From scratch | 0.749 [0.703, 0.792] | 0.644 | 0.748 | 0.844 | 45.4 |
| Paired Δ (scratch − ImageNet) | **−0.148 [−0.186, −0.113]**, p < 0.001 | | | | |

Under the identical architecture, loss, augmentation, seed and 30-epoch budget, removing ImageNet weights costs 14.8 Dice points and increases HD95 from 21.7 to 45.4 px. The validation curves (Figure 2) show why: the from-scratch model predicts all background (validation Dice 0.000) until epoch 8 and reaches a best validation Dice of 0.771 only at epoch 29. ImageNet initialisation provides generic edge/texture features that make optimisation both faster and better in this low-data regime. This is the only factor whose effect is unambiguously larger than the test-set uncertainty.

![Validation Dice and training-loss curves](figures/training_curves.png)

### 5.3 RQ2/RQ3 — Encoder and loss choices are within noise

| Model | Pretraining | Loss | TTA | Seed | Params (M) | GFLOPs | Dice [95% CI] | HD95 (px) |
|---|---|---|---|---:|---:|---:|---|---:|
| EfficientNet-B0 (main) | ImageNet | BCE+Dice | No | 42 | 6.25 | 5.92 | 0.897 [0.867, 0.923] | 21.7 |
| ResNet-18 | ImageNet | BCE+Dice | No | 42 | 14.33 | 10.80 | 0.899 [0.867, 0.925] | 27.3 |
| MobileNetV2 | ImageNet | BCE+Dice | No | 42 | 6.63 | 6.69 | 0.886 [0.851, 0.915] | 25.6 |
| EfficientNet-B0 | ImageNet | BCE only | No | 42 | 6.25 | 5.92 | 0.894 [0.868, 0.918] | 22.7 |
| EfficientNet-B0 | ImageNet | Dice only | No | 42 | 6.25 | 5.92 | 0.905 [0.879, 0.927] | 19.3 |

Paired comparisons against the main model: ResNet-18 Δ = +0.002 [−0.008, +0.014], p = 0.705; MobileNetV2 Δ = −0.011 [−0.031, +0.006], p = 0.208; BCE-only Δ = −0.002 [−0.015, +0.014], p = 0.685; Dice-only Δ = +0.008 [−0.004, +0.023], p = 0.217. **All intervals include zero.** The test set (n = 100) can only reliably detect differences larger than roughly ±0.02 Dice, which is also the scale of the seed-to-seed variation (0.002) and of the smaller ablation effects.

The point estimates nevertheless suggest two practical observations. First, ResNet-18 reaches slightly higher overlap (0.899) and is the fastest encoder at batch 1 (Section 5.5), but has worse boundary error (HD95 27.3 vs 21.7 px) and 2.3× more parameters. EfficientNet-B0 offers the best balance of size and boundary quality; MobileNetV2 is smallest in FLOPs but its overlap estimate is the lowest. Second, the three losses perform within 0.011 Dice of each other; Dice-only is nominally best on both Dice (0.905) and HD95 (19.3 px), but the uncertainty is too large to claim superiority. We therefore retain BCE+Dice as the pre-specified main configuration.

![Controlled ablations with bootstrap 95% CIs](figures/ablation_dice.png)

### 5.4 RQ4 — TTA and input resolution

- **Flip TTA** (averaging identity, horizontal, vertical and both flips) changes in-distribution Dice by +0.002 [−0.003, +0.006], p = 0.520, and improves HD95 from 21.7 to 20.5 px (0.898 [0.868, 0.924] Dice). It costs four forward passes. Its value is clearer out-of-distribution (Section 5.6).
- **352×352 input** yields Dice 0.902 [0.875, 0.925], a paired Δ of +0.005 [−0.006, +0.017] (p = 0.362), but worse HD95 (27.7 px) and 11.18 GFLOPs instead of 5.92. Batch-16 latency rises from 39.2 to 73.4 ms. Higher resolution therefore is not a clear win in this data/recipe regime.

### 5.5 Efficiency: FLOPs are not latency

| Encoder | Params (M) | GFLOPs | Latency bs=1 (ms) | FPS bs=1 | Latency bs=16 (ms) | FPS bs=16 | Peak GPU mem bs=1 (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| EfficientNet-B0 | 6.25 | 5.92 | 15.10 | 66.2 | 39.18 | 25.5 | 169.7 |
| ResNet-18 | 14.33 | 10.80 | **6.33** | **157.9** | 32.96 | 30.3 | 83.7 |
| MobileNetV2 | 6.63 | 6.69 | 10.00 | 100.0 | **32.47** | **30.8** | 169.1 |

Forward-pass measurements in FP32 on the RTX 3060 Laptop after warm-up (batch 1: 30 warm-up + 100 timed iterations; batch 16: 10 + 30). ResNet-18 executes about 1.8× more FLOPs than EfficientNet-B0 yet is about 2.4× faster at batch 1. Depthwise-separable convolutions (EfficientNet, MobileNetV2) have low arithmetic intensity and do not saturate the GPU for small batches. At batch 16 the encoders converge to 25–31 FPS. For deployment decisions, measured latency on the target hardware should take precedence over parameter counts or FLOPs.

![Error analysis by polyp size and contrast](figures/error_analysis.png)

### 5.6 RQ5 — Zero-shot external validation on CVC-ClinicDB

| Dataset | Setting | n | Dice [95% CI] | IoU | Precision | Recall | HD95 (px) |
|---|---|---:|---|---:|---:|---:|---:|
| Kvasir-SEG test | in-distribution | 100 | 0.897 [0.867, 0.923] | 0.836 | 0.920 | 0.910 | 21.7 |
| CVC-ClinicDB | zero-shot | 612 | 0.829 [0.811, 0.846] | 0.753 | 0.886 | 0.836 | 30.5 |
| CVC-ClinicDB | zero-shot + flip TTA | 612 | 0.837 [0.820, 0.854] | 0.762 | 0.900 | 0.841 | 28.9 |

The same checkpoint loses ≈6.8 Dice points and its HD95 increases by 8.8 px on the unseen centre. Recall drops more than precision (0.910 → 0.836 vs 0.920 → 0.886), consistent with a more conservative model that misses more polyp pixels. Flip TTA helps significantly on the external data: Δ +0.0086 [+0.0025, +0.0147], p = 0.004, and reduces HD95 from 30.5 to 28.9 px, whereas the same intervention was not distinguishable from zero in-distribution. This matches the common observation that test-time augmentation acts as a cheap robustness intervention when the test distribution shifts.

![In-distribution vs zero-shot external validation](figures/generalization.png)

Two caveats apply. First, the external set has a different case mix: CVC-ClinicDB polyps are smaller (median 6.8% vs 11.4% of the frame). Second, the datasets differ in acquisition devices and image statistics. The gap is therefore best described as "performance drop on another centre with a different case mix", not as a pure domain-shift estimate.

**External Dice by size group:** small (<5% of frame, n = 230) 0.810; medium (5–15%, n = 262) 0.866; large (≥15%, n = 120) 0.783. Medium polyps transfer best; large lesions drop most, suggesting that appearance differences (flat morphology, lighting, occlusion) matter more than area alone.

### 5.7 In-distribution error analysis

| Group | n | Mean Dice | 95% CI |
|---|---:|---:|---|
| Small polyps (<5% of frame) | 20 | 0.827 | 0.741–0.898 |
| Medium polyps (5–15%) | 40 | 0.939 | 0.914–0.959 |
| Large polyps (≥15%) | 40 | 0.889 | 0.834–0.934 |
| Low contrast (tertile) | 34 | 0.831 | 0.752–0.894 |
| Mid contrast | 32 | 0.935 | 0.904–0.957 |
| High contrast | 34 | 0.927 | 0.901–0.951 |

Contrast between the polyp interior and a surrounding ring is the clearest correlate of failure (Spearman ρ = 0.32, p = 0.001); brightness alone is not (ρ = −0.08, p = 0.43). Small polyps have the lowest mean Dice (0.827), although their median (0.909) is high: most small polyps are handled well and a minority are missed or over-segmented. Large polyps show the opposite pattern — high median (0.959) but lower mean (0.889) — because a few large, flat and low-contrast lesions produce very low scores. Overall, 4/100 test images have Dice < 0.5, 6/100 < 0.7, and no image receives an empty prediction. The worst case (Dice 0.134) is a large (21.7% of frame) lesion with a contrast of 0.004.

The post-hoc threshold sweep is flat over 0.35–0.70 (best 0.40: 0.8987 vs 0.50: 0.8985, without TTA), so threshold tuning is not a fruitful direction here; 0.5 is kept throughout.

![Best and worst qualitative test cases with error maps](figures/qualitative_best_worst.png)

Figure 5 shows the three worst and three best test cases. The failure modes are not random noise: a large low-contrast lesion that is barely segmented (Dice 0.134); a protruding polyp whose surrounding tissue is included (0.296); and a missed flat lesion beside a correctly segmented one (0.384). The best cases achieve Dice 0.983–0.986 with near-boundary-perfect masks.

## 6. Discussion

**What matters.** Under a fixed, realistic compute budget, ImageNet pretraining is the factor that determines whether the model works at all. The from-scratch model eventually learns but ends 0.148 Dice behind; practitioners with small labelled datasets should prioritise obtaining good pretrained features over fine-tuning loss functions or test-time tricks.

**What does not (detectably) matter at this scale.** Encoder family, loss formulation, flip TTA and input resolution all change test Dice by less than 0.012, with paired CIs crossing zero. This does not mean these choices are irrelevant in general — the confidence intervals are wide because the test set has only 100 images — but a single-seed result on this benchmark should not be used to declare one loss or backbone superior.

**Efficiency is hardware-dependent.** ResNet-18 is slower in FLOPs but faster in measured latency than EfficientNet-B0 at batch 1, and uses less peak memory. A deployment-oriented project should benchmark on the target device rather than reason from parameter counts.

**Generalization.** The 6.8-point drop on CVC-ClinicDB is larger than every ablation effect except pretraining. A model evaluated only on the Kvasir-SEG test split would give an overly optimistic impression of its robustness. TTA recovers part of the gap at 4× inference cost; fine-tuning on target-centre data or multi-centre training is the logical next step.

**Limitations.** (1) One training centre, one 100-image test split: CIs are wide (±0.03 Dice) and ablations use one seed each. (2) HD95 is measured at 256×256 (352×352 for that run), not native resolution. (3) Kvasir-SEG has no polyp-free frames, so specificity and false-positive rate on normal colonoscopy cannot be estimated. (4) No threshold tuning, calibration or ensembling was applied. (5) CVC-ClinicDB differs in case mix and acquisition, so the external gap is descriptive. (6) The study is a research prototype and has not been clinically validated.

## 7. Conclusion

On Kvasir-SEG, a 6.25 M-parameter U-Net with an ImageNet-pretrained EfficientNet-B0 encoder reaches 0.897 test Dice (0.899 ± 0.002 over three seeds) and can be trained on a 6 GB laptop GPU in minutes. In controlled comparisons, **ImageNet pretraining is the only factor with a large and statistically clear effect (+0.148 Dice, p < 0.001)**; encoder, loss, TTA and resolution differences are small and mostly inconclusive on 100 test images. Zero-shot transfer to CVC-ClinicDB drops Dice to 0.829 (0.837 with TTA), and failures concentrate on low-contrast and small polyps. Future work should add multi-centre training, five-fold cross-validation, polyp-free negatives, boundary-aware losses and evaluation at native resolution.

## Reproducibility

All training and analysis code, YAML configs, split files (generated deterministically by `prepare_data.py`), results, per-sample predictions and figures are included. `python scripts/run_experiments.py --seeds 123 2024` reproduces all runs; `python make_report.py` regenerates every table and figure from saved predictions. Raw dataset and encoder weights are downloaded by scripts and are not committed. Environment details and troubleshooting notes are in `docs/setup_notes_zh.md`.

## References

[1] Ronneberger, O., Fischer, P., Brox, T. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI, 2015.

[2] Tan, M., Le, Q. V. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML, 2019.

[3] Jha, D., Smedsrud, P. H., Riegler, M. A., Halvorsen, P., de Lange, T., Johansen, D., Johansen, H. D. *Kvasir-SEG: A Segmented Polyp Dataset.* MultiMedia Modeling (MMM), 2020.

[4] Bernal, J., Sánchez, F. J., Fernández-Esparrach, G., Gil, D., Rodríguez, C., Vilariño, F. *WM-DOVA Maps for Accurate Polyp Highlighting in Colonoscopy: Validation vs. Saliency Maps from Physicians.* Computerized Medical Imaging and Graphics, 2015.

[5] Iakubovskii, P. *Segmentation Models PyTorch.* GitHub, 2019. <https://github.com/qubvel-org/segmentation_models.pytorch>

[6] Buslaev, A. et al. *Albumentations: Fast and Flexible Image Augmentations.* Information, 2020.
