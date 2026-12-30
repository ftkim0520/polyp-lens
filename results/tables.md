### Test-set results (Kvasir-SEG, n = 100)

| Model | Pretraining | Loss | Input | TTA | Seed | Params (M) | GFLOPs | Dice [95% CI] | IoU | Precision | Recall | HD95 (px) |
|---|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|
| EfficientNet-B0 | ImageNet | BCE+Dice | 256 | No | 42 | 6.25 | 5.92 | 0.897 [0.867, 0.923] | 0.836 | 0.920 | 0.910 | 21.7 |
| EfficientNet-B0 | None | BCE+Dice | 256 | No | 42 | 6.25 | 5.92 | 0.749 [0.703, 0.792] | 0.644 | 0.748 | 0.844 | 45.4 |
| ResNet-18 | ImageNet | BCE+Dice | 256 | No | 42 | 14.33 | 10.80 | 0.899 [0.867, 0.925] | 0.839 | 0.911 | 0.923 | 27.3 |
| MobileNetV2 | ImageNet | BCE+Dice | 256 | No | 42 | 6.63 | 6.69 | 0.886 [0.851, 0.915] | 0.823 | 0.904 | 0.914 | 25.6 |
| EfficientNet-B0 | ImageNet | BCE | 256 | No | 42 | 6.25 | 5.92 | 0.894 [0.868, 0.918] | 0.828 | 0.917 | 0.904 | 22.7 |
| EfficientNet-B0 | ImageNet | Dice | 256 | No | 42 | 6.25 | 5.92 | 0.905 [0.879, 0.927] | 0.843 | 0.922 | 0.913 | 19.3 |
| EfficientNet-B0 | ImageNet | BCE+Dice | 256 | Yes | 42 | 6.25 | 5.92 | 0.898 [0.868, 0.924] | 0.839 | 0.923 | 0.910 | 20.5 |
| EfficientNet-B0 | ImageNet | BCE+Dice | 256 | No | 123 | 6.25 | 5.92 | 0.899 [0.869, 0.924] | 0.837 | 0.920 | 0.911 | 22.0 |
| EfficientNet-B0 | ImageNet | BCE+Dice | 256 | No | 2024 | 6.25 | 5.92 | 0.901 [0.875, 0.924] | 0.838 | 0.933 | 0.896 | 20.9 |
| EfficientNet-B0 | ImageNet | BCE+Dice | 352 | No | 42 | 6.25 | 11.19 | 0.902 [0.875, 0.925] | 0.841 | 0.916 | 0.918 | 27.7 |

*95% CI: percentile bootstrap with 5,000 resamples over the 100 test images.*

### Efficiency benchmark (RTX 3060 Laptop 6 GB, FP32)

| Encoder | Params (M) | GFLOPs | Latency bs=1 (ms) | FPS bs=1 | Latency bs=16 (ms) | FPS bs=16 | Peak GPU mem bs=1 (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| EfficientNet-B0 | 6.25 | 5.92 | 15.10 | 66.2 | 39.18 | 25.5 | 169.7 |
| ResNet-18 | 14.33 | 10.80 | 6.33 | 157.9 | 32.96 | 30.3 | 83.7 |
| MobileNetV2 | 6.63 | 6.69 | 10.00 | 100.0 | 32.47 | 30.8 | 169.1 |

### Generalization: in-distribution vs zero-shot external validation

| Dataset | Setting | n | Dice [95% CI] | IoU | Precision | Recall | HD95 (px) |
|---|---|---:|---|---:|---:|---:|---:|
| Kvasir-SEG test | in-distribution | 100 | 0.897 [0.867, 0.923] | 0.836 | 0.920 | 0.910 | 21.7 |
| CVC-ClinicDB | zero-shot external | 612 | 0.829 [0.811, 0.846] | 0.753 | 0.886 | 0.836 | 30.5 |
| CVC-ClinicDB | zero-shot external + flip TTA | 612 | 0.837 [0.820, 0.854] | 0.762 | 0.900 | 0.841 | 28.9 |

*Flip TTA on CVC-ClinicDB: Δ Dice +0.0086 [+0.0025, +0.0147], paired bootstrap p = 0.004.*

*External validation: the same checkpoint (trained only on the Kvasir-SEG train split) is evaluated on all 612 CVC-ClinicDB frames without any fine-tuning.*


### Paired comparison against the main model (per-image Dice)

| Model | Δ Dice vs main [95% CI] | two-sided bootstrap p |
|---|---:|---:|
| EfficientNet-B0 · from scratch · BCE+Dice [effb0_scratch_bcedice_256] | -0.1478 [-0.1856, -0.1134] | 0.000 |
| ResNet-18 · BCE+Dice [resnet18_imagenet_bcedice_256] | +0.0023 [-0.0084, +0.0138] | 0.705 |
| MobileNetV2 · BCE+Dice [mobilenetv2_imagenet_bcedice_256] | -0.0114 [-0.0308, +0.0062] | 0.208 |
| EfficientNet-B0 · BCE [effb0_imagenet_bce_256] | -0.0025 [-0.0150, +0.0141] | 0.685 |
| EfficientNet-B0 · Dice [effb0_imagenet_dice_256] | +0.0082 [-0.0037, +0.0228] | 0.217 |
| EfficientNet-B0 · BCE+Dice · TTA | +0.0016 [-0.0031, +0.0064] | 0.520 |
| EfficientNet-B0 · BCE+Dice [effb0_imagenet_bcedice_256_seed123] | +0.0017 [-0.0064, +0.0099] | 0.717 |
| EfficientNet-B0 · BCE+Dice [effb0_imagenet_bcedice_256_seed2024] | +0.0041 [-0.0069, +0.0198] | 0.611 |
| EfficientNet-B0 · BCE+Dice [effb0_imagenet_bcedice_352] | +0.0054 [-0.0060, +0.0173] | 0.362 |

*Paired bootstrap over the same 100 test images (5,000 resamples); Δ = model − main. p is a two-sided bootstrap estimate and is descriptive; the 100-image test set gives wide confidence intervals.*

