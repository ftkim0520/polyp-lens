# PolypLens · 7 天执行计划（2026-12-30 → 2027-01-05）

> 项目：**PolypLens — 面向结肠镜图像的轻量级息肉分割：可复现基准、消融研究与交互演示**
> 数据：Kvasir-SEG（1000 张结肠镜图像 + 像素级掩码）
> 主线研究问题：**在 1000 张标注图像、6 GB 显存的条件下，ImageNet 预训练对轻量息肉分割模型贡献多大？精度与效率如何权衡？**

## 当前状态（Day 0 准备完成 + 实验/文档已先行跑通）

- [x] 本机环境：Python 3.10 venv + PyTorch 2.1.2 (CUDA 12.1)，RTX 3060 Laptop 6 GB 可用
- [x] 代码骨架：数据管线、模型、损失、指标（Dice/IoU/精确率/召回率/HD95）、训练/评估/效率基准
- [x] 数据：Kvasir-SEG 1000 对图像-掩码下载并校验（0 个空掩码，0 个尺寸不匹配）
- [x] 划分：800 / 100 / 100（train/val/test，按息肉面积分层，seed 42）
- [x] EDA 图：`docs/figures/eda_samples.png`、`docs/figures/eda_distributions.png`
- [x] 端到端冒烟测试通过（3 步训练 + 验证 + 检查点 + 测试评估 + 效率基准）
- [x] 主模型训练完成（最佳 val Dice 0.904 @ epoch 26）→ 测试集 **Dice 0.897 [0.867, 0.923]**、IoU 0.836、HD95 21.7 px
- [x] 全部消融跑完（9 个 run：预训练、3 编码器、3 损失、TTA、352²、额外 2 个种子）；主配置 3 种子均值 **0.899 ± 0.002**
- [x] 效率基准：6.25M 参数 / 5.92 GFLOPs / bs=1 15.1 ms（66 FPS，FP32，RTX 3060 Laptop）
- [x] 误差分析 + 失败案例 + 阈值敏感性；CVC-ClinicDB 612 帧零样本外部验证（Dice 0.829，TTA 0.837）
- [x] README、英文报告、韩语摘要、简历要点、面试手册、Day 1–7 学习笔记、Gradio 预览图
- [x] **已发布**（2026-12-30）：公开仓库 <https://github.com/ftkim0520/polyp-lens>（commit `b7320eb`，85 个文件）· Release v1.0.0 <https://github.com/ftkim0520/polyp-lens/releases/tag/v1.0.0>（模型包 22.3 MB + 结果包 5.1 MB）

> 说明：本机开启了 Windows Smart App Control，新版 PyTorch 的未签名 DLL 会被拦截；
> 因此固定使用 **torch 2.1.2 + Python 3.10**。预训练权重通过 `scripts/download_weights.py`
> 下载到本地 `weights/` 目录（代码自动优先加载本地权重）。

## Day 1（12-30）认识数据与任务，跑通第一条流水线

- [ ] 读懂任务：输入、标签、输出、为什么用分割而不是分类
- [ ] 看 EDA 图与统计：面积占比（中位数 11.4%，范围 0.47%–81.2%）、分辨率差异
- [ ] 理解 U-Net + 编码器、Dice 指标、二值化阈值 127 的原因
- [ ] 亲自运行一次 1 epoch / 少量 step 的冒烟训练，观察日志
- [ ] 完成 `docs/learning_notes_zh.md` 的 Day 1 自测题（面试要点）
- 产出：能解释「数据从哪来、长什么样、模型吃什么、输出什么、怎么算对错」

## Day 2（12-31）主模型训练

- [ ] 启动主模型训练：U-Net + EfficientNet-B0（ImageNet 预训练）+ BCE+Dice，256×256，30 epochs
- [ ] 读懂 `history.csv`：train/val loss、val Dice 曲线，early stopping 与 best checkpoint
- [ ] 在 **test** 上评估一次（不调参、不偷看），记录 Dice / IoU / Precision / Recall / HD95
- [ ] 学习：为什么用 val 选模型、为什么 test 只在最后用
- 产出：主模型结果 + 训练曲线 + 第一版结果记录

## Day 3（01-01）消融实验 A + B（预训练 / 编码器）

- [ ] A：EfficientNet-B0 从零训练 vs ImageNet 预训练（只变一个变量）
- [ ] B：ResNet-18 / MobileNetV2 / EfficientNet-B0（均 ImageNet 预训练）
- [ ] 把所有 run 的 test 指标汇总成一张表
- [ ] 学习：控制变量法、参数量 vs FLOPs vs 延迟、为什么 FLOPs 少不一定更快
- 产出：预训练与编码器对比表 + 初步结论

## Day 4（01-02）消融实验 C + D（损失函数 / TTA / 分辨率）

- [ ] C：BCE-only / Dice-only / BCE+Dice
- [ ] D：主模型测试时翻转 TTA 开 vs 关（同一检查点）
- [ ] 可选：主模型在 352×352 输入下重训一次，补一个精度-成本点
- [ ] 复现实验：主模型换 2 个随机种子再跑，报告均值±标准差
- 产出：完整 `results/metrics_table.csv`

## Day 5（01-03）测试集分析、误差分析、效率基准

- [ ] 生成全部报告级图表：训练曲线、消融柱状图（含 bootstrap 95% CI）、效率-精度散点
- [ ] 误差分析：按息肉面积分组、按对比度分组、Dice 与图像统计量的相关性
- [ ] 失败案例：最小 Dice 的样本及错误图（FP/FN 可视化）；成功案例对照
- [ ] 效率基准：参数量、GFLOPs、延迟、FPS、峰值显存（GPU 空闲时重跑）
- [ ] 扩展（跨中心泛化）：把主模型零样本（不微调）拿到 CVC-ClinicDB 612 张图上评估，得到泛化差距
- [ ] 写分析结论：预训练值多少 Dice？哪个编码器性价比最高？组合损失/TTA 是否有效？
- 产出：图表 + `results/error_analysis.json` + 结论要点

## Day 6（01-04）演示 + 写作

- [ ] 完善 Gradio 应用 `app.py`：上传图片 → 叠加掩码 / 概率图，阈值与 TTA 开关
- [ ] 截图/GIF 放入 `docs/figures/`
- [ ] 完成英文 `README.md`、`docs/report.md`（方法、实验、结果、误差分析、局限）
- [ ] 完成 `docs/resume_bullets.md`（中英简历要点，全部来自真实结果）
- [ ] 完成 `docs/interview_prep_zh.md`（面试问答）与 `docs/learning_notes_zh.md`
- 产出：全部文字材料 + 演示截图

## Day 7（01-05）发布与验收

- [x] 整理仓库：`.gitignore`、`.gitattributes`、LICENSE、CITATION、requirements、单元测试、目录结构
- [x] 创建公开仓库 `ftkim0520/polyp-lens`，推送 `main` 分支与 `v1.0.0` 标签
- [x] 创建 Release v1.0.0，上传模型包与结果包（两个附件均为 uploaded 状态）
- [x] 发布后验证：全新 `git clone` 后 9 个单元测试通过；从 Release 下载的模型包重新评估，5 项指标与报告完全一致（数据下载与完整训练未在克隆目录重跑）
- [ ] 英文 60–90 秒 demo 视频脚本 + 模拟面试 10 分钟
- 产出：公开 GitHub 仓库链接 + 可验证的 Release + 申请材料

## 交付物清单

1. 公开 GitHub 仓库（代码、配置、结果、图表、文档）
2. 训练好的权重（GitHub Release 附件）与一键复现说明
3. 英文项目报告 `docs/report.md`
4. Gradio 交互演示 + 截图/GIF
5. 英文 README（含结果表、图表、快速开始）
6. 中英简历要点 `docs/resume_bullets.md`
7. 中文面试问答手册 `docs/interview_prep_zh.md`
8. 中文学习笔记 `docs/learning_notes_zh.md`
9. 扩展材料：CVC-ClinicDB 零样本外部验证 + 泛化差距分析
