# 简历要点（Resume Bullets）· PolypLens

> 下面所有数字都来自本仓库的真实运行结果（`results/metrics_table.csv`、`results/tables.md`）。
> 写进简历前请：①把链接换成你的 GitHub 地址；②确认每一条你都能在面试里解释；③不要添加没做过的内容。

## 1. 英文简历（推荐版，3 条）

**PolypLens — Lightweight Polyp Segmentation on Kvasir-SEG** | Python, PyTorch, U-Net, EfficientNet, Gradio · [GitHub: github.com/ftkim0520/polyp-lens]

- Built a reproducible, end-to-end polyp segmentation pipeline in PyTorch (U-Net + ImageNet-pretrained EfficientNet-B0, 6.25 M parameters) achieving **0.897 Dice / 0.836 IoU / 21.7 px HD95** on a held-out Kvasir-SEG test split, training in ~6 minutes on a single 6 GB laptop GPU.
- Designed and ran a controlled ablation study (pretraining, encoder backbone, loss, test-time augmentation, input resolution) with paired bootstrap confidence intervals and 3-seed replication, showing ImageNet pretraining is the dominant factor (**+0.148 Dice**, p < 0.001; best result 0.899 ± 0.002 Dice) while encoder, loss and TTA differences were not statistically significant.
- Evaluated generalisation zero-shot on 612 CVC-ClinicDB frames (**0.829 Dice**, 0.837 with flip TTA, p = 0.004) and analysed failures by polyp size and contrast (low-contrast 0.831 vs mid-contrast 0.935 Dice), then shipped an interactive Gradio demo and a one-command report pipeline.

## 2. 英文简历（短版，2 条，适合空间有限时）

- **PolypLens — Lightweight Polyp Segmentation** (PyTorch, U-Net, EfficientNet-B0, Gradio) · [GitHub: github.com/ftkim0520/polyp-lens]
  - Built a reproducible segmentation pipeline that reaches **0.897 test Dice** (0.899 ± 0.002 across three seeds); controlled ablations with paired bootstrap CIs identified ImageNet pretraining as the only large effect (**+0.148 Dice**, p < 0.001).
  - Quantified a **≈0.07 Dice zero-shot generalization gap** on 612 external CVC-ClinicDB frames and built an interactive Gradio demo plus full evaluation/reporting tooling.

## 3. 中文简历（推荐版）

**PolypLens：面向结肠镜图像的轻量级息肉分割（个人项目）**｜Python、PyTorch、U-Net、EfficientNet、Gradio · GitHub：github.com/ftkim0520/polyp-lens

- 从零搭建可复现的医学图像分割训练与评估流程（U-Net + ImageNet 预训练 EfficientNet-B0，6.25M 参数），在 Kvasir-SEG 测试集取得 **Dice 0.897 / IoU 0.836 / HD95 21.7 px**，单张 RTX 3060 Laptop（6 GB 显存）约 6 分钟完成一轮训练。
- 设计并完成 5 组控制变量消融（预训练、编码器、损失函数、TTA、输入分辨率），使用配对 bootstrap 置信区间与 3 个随机种子复现，证明 ImageNet 预训练是最大且唯一统计显著的因素（**+0.148 Dice**，p < 0.001；最优 0.899 ± 0.002），而编码器/损失/TTA 差异在 100 张测试集上不显著。
- 在 612 张 CVC-ClinicDB 图像上完成零样本外部验证（**Dice 0.829**，TTA 后 0.837），按息肉大小与对比度完成误差分析（低对比度 0.831 vs 中对比度 0.935），并开发 Gradio 交互演示与一键生成全部图表的一键复现脚本。

## 4. 中文精简行（简历一行式）

- **PolypLens（个人项目，Python/PyTorch）**：实现 U-Net + EfficientNet-B0 轻量息肉分割，测试集 **Dice 0.897**；用配对 bootstrap 消融证明预训练贡献 **+0.148 Dice**；完成 612 张外部数据零样本泛化测试与 Gradio 演示。

## 5. GitHub 个人主页 / LinkedIn 简介（可选）

- **GitHub bio:** Computer-vision projects: lightweight medical image segmentation (U-Net / EfficientNet), reproducible ablations, external validation. Python · PyTorch.
- **LinkedIn project title:** PolypLens — Reproducible Lightweight Polyp Segmentation with Controlled Ablations
- **LinkedIn description:** Built a PyTorch segmentation pipeline (U-Net + EfficientNet-B0) on Kvasir-SEG: 0.897 test Dice, 0.899 ± 0.002 across 3 seeds, trained on a 6 GB laptop GPU. Controlled ablations with paired bootstrap CIs showed ImageNet pretraining is the dominant factor (+0.148 Dice); zero-shot external validation on CVC-ClinicDB quantified a ~0.07 Dice generalization gap. Shipped a Gradio demo and one-command report generation.

## 6. 个人陈述（SOP）里可以这样写（英文一句）

> In PolypLens, a self-directed project, I built a reproducible lightweight polyp-segmentation pipeline and used controlled ablations to show that ImageNet pretraining, not encoder or loss choice, was the decisive factor under a 6 GB GPU budget; zero-shot evaluation on an external dataset made the generalization gap concrete and taught me to treat validation results with caution.

## 7. 简历上不要写 / 慎写

- ❌ "最先进（state-of-the-art）"、"超越现有方法"：本项目没有这个结论，而且与 PraNet 等论文相比使用不同数据划分与分辨率，不可直接比较。
- ❌ "可用于临床"、"准确率 99% 的医疗 AI"：这是研究原型，没有临床验证，数据集也不含无息肉图像。
- ❌ 把别人做的部分写成自己独立完成；要能说清楚你负责的每个模块。
- ⚠️ 如果投递的实验室偏工程（系统/部署），把"效率基准 + 延迟"那条提前；如果偏医学影像/研究，把"消融 + 配对置信区间 + 外部验证 + 误差分析"提前。
- ⚠️ 每所学校/岗位可以改重点，但数字和表述保持真实。

## 8. 面试官看到这条简历最可能追问什么

1. "Dice 0.897 是怎么算的？为什么不用准确率？" → 看 `docs/interview_prep_zh.md` 第 4 节。
2. "你说预训练贡献 +0.148 Dice，怎么证明不是随机波动？" → 同一配置、同一种子、仅改初始化；配对 bootstrap CI [−0.186, −0.113]；三个种子方差仅 0.002。
3. "为什么其他对比不显著？" → test 只有 100 张，配对 CI 宽约 ±0.02；我们如实把 M 说成不确定，而不是挑一个最好看的 seed。
4. "外部验证为什么掉这么多？" → 不同中心、不同病例构成（CVC 息肉更小、中位面积 6.8% vs 11.4%）；TTA 有显著但有限的帮助；改进方向是多中心训练/微调。
5. "FLOPs 更少的 EfficientNet 为什么在 GPU 上反而更慢？" → 深度可分离卷积计算强度低，小 batch 下 GPU 利用率差；以实测延迟为准。
