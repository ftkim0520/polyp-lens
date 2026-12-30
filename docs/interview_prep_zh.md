# 面试问答手册 · PolypLens

> 用法：先自己用中文答一遍，再对照答案；最后用英文答第 1 节和第 14 节。
> 原则：**只说你真的做过的；数字精确到出处在哪；不会的问题说清楚"我不知道，但我会这样验证"。**

---

## 1. 开场：60 秒讲清项目

**中文版**

> PolypLens 是我独立完成的轻量级结肠镜息肉分割项目。任务是给一张结肠镜图像，逐像素标出息肉区域，属于二值语义分割。我用 Kvasir-SEG 的 1000 张图像，按息肉面积分层划成 800/100/100，训练了一个 U-Net + ImageNet 预训练 EfficientNet-B0 的模型，只有 625 万参数，在一张 6GB 的 RTX 3060 Laptop 上大约 6 分钟训完一轮，测试集 **Dice 0.897、IoU 0.836、HD95 21.7 像素**，三个种子的均值是 **0.899 ± 0.002**。
> 这个项目的重点不是刷 SOTA，而是做控制变量实验：预训练、编码器、损失函数、TTA、输入分辨率各改一个因素，用配对 bootstrap 置信区间判断差异是否真实。结论是只有在 ImageNet 预训练带来明确的大幅提升（+0.148 Dice，p<0.001），其它差异在 100 张测试集上都无法和噪声区分。我还在 612 张 CVC-ClinicDB 上做了零样本外部验证，Dice 掉到 0.829，TTA 后回到 0.837；误差分析发现低对比度和小息肉是主要失败原因。最后我做了 Gradio 演示、完整 README 和报告，以及一键生成全部图表和置信区间的脚本。

**English (60 s)**

> PolypLens is a lightweight polyp segmentation project I built from scratch. Given a colonoscopy frame, the model predicts a pixel-wise mask of the polyp. On Kvasir-SEG, using a fixed 800/100/100 stratified split, I trained a U-Net with an ImageNet-pretrained EfficientNet-B0 encoder — 6.25 M parameters — in about six minutes on a 6 GB laptop GPU. It reaches **0.897 Dice, 0.836 IoU and 21.7 px HD95** on the held-out test set, and **0.899 ± 0.002** across three seeds.
> The focus is not chasing a leaderboard number, but a controlled ablation study: pretraining, encoder, loss, test-time augmentation and resolution, each changed one at a time, with paired bootstrap confidence intervals. The only large, clear effect is ImageNet pretraining — **+0.148 Dice, p < 0.001**; the other differences are within test-set noise. I also ran zero-shot external validation on 612 CVC-ClinicDB frames: Dice drops to 0.829, and flip TTA recovers it to 0.837. Error analysis points to low-contrast and small polyps as the main failure modes. The repo includes a Gradio demo, a report, and a one-command pipeline that regenerates every table and figure.

---

## 2. 为什么做这个项目 / 研究问题是什么

**Q：为什么选息肉分割？**
A：三个原因。第一，问题是真实的：结肠镜下息肉可能被漏检，像素级分割是医学影像里的经典任务。第二，它适合一个人用一张 6GB 显卡在有限时间里做扎实：数据量 1000 张，指标清楚，能覆盖 U-Net、迁移学习、损失函数、评估、误差分析、部署演示的完整链路。第三，我想练的是"研究习惯"——控制变量、置信区间、外部验证，而不只是跑一个 demo。

**Q：你的研究问题是什么？**
A：主问题是：在 1000 张标注图像、6GB 显存的条件下，ImageNet 预训练对轻量息肉分割贡献多大？精度和效率怎么权衡？拆成 RQ1–RQ5：预训练贡献、编码器对比、损失函数、TTA/分辨率、跨数据集泛化。

---

## 3. 数据

**Q：数据是什么？多大？**
A：Kvasir-SEG：1000 张结肠镜 RGB 图像，每张配一个像素级二值掩码。全部配对成功，0 个空掩码，0 个尺寸不匹配。分辨率 332–1920 × 352–1072，最常见 622×530（78 张）。息肉面积占整图的中位数是 11.4%，范围 0.47%–81.2%。

**Q：为什么掩码用 `> 127` 而不是 `== 255`？**
A：掩码是灰度 JPEG，压缩会让边界出现 1–254 的中间值；用 127 做阈值能保留边界像素，直接判 255 会丢边。

**Q：怎么划分数据？为什么这样划分？**
A：按息肉面积十分位分层，seed 42，划成 800 训练 / 100 验证 / 100 测试。分层保证三个集合的息肉大小分布接近，否则随机切分可能让测试集偏小息肉或偏大息肉，结果不可比。验证集用于挑选检查点、早停；测试集只在最后报告一次。数据划分在 `data/splits/split_seed42.csv`，还附带 5 折编号备用。

**Q：为什么不用 CVC-ClinicDB 一起训练？**
A：这个项目的目标是"在 Kvasir-SEG 上训练，看零样本迁移到另一个中心会怎样"。CVC 的 612 帧来自 29 个序列，如果拿来训练或调参，外部验证就不"外部"了。所以我只用它做零样本测试。实际做多中心研究时，会把多个中心的数据按中心分组做交叉验证，而不是简单混在一起。

**Q：为什么不用全部 1000 张训练？**
A：必须留出独立验证和测试。如果 1000 张全用来训练，就没有无偏的办法选检查点、报告泛化误差。800/100/100 是这类小数据集的常见做法，局限是测试集只有 100 张，置信区间宽（大约 ±0.03 Dice）。

**Q：100 张测试集够吗？**
A：不够精确，但对本项目够用，而且我如实报告了不确定性。100 张图的 bootstrap 95% CI 宽度大约是 ±0.03 Dice，所以只有大于约 0.02–0.03 的差异才可靠；这正好说明为什么我只把 +0.148 的预训练效应称为"明确"，把 ±0.01 的差异称为"不确定"。如果重做，我会用 5 折交叉验证报告均值±标准差，或者对每个配置跑 3–5 个种子。

**Q：数据有什么偏差/局限？**
A：只有一个中心；没有无息肉的负样本，所以测不了正常结肠镜上的假阳性率；图像里有日期/设备文字叠加；息肉大小差异大。CVC 的病例构成也不同，中位面积 6.8% vs 11.4%。

---

## 4. 模型与损失

**Q：介绍一下 U-Net。**
A：U-Net 是编码器-解码器结构。编码器通过下采样和卷积提取多尺度语义特征（"是什么"），解码器逐步上采样恢复空间分辨率（"在哪里"），同层的跳跃连接把编码器的高分辨率细节拼给解码器，帮助恢复精细边界。我这个主模型用 EfficientNet-B0 当编码器，ImageNet 预训练，解码器是 SMP 的标准 U-Net 解码器，输出 1 个通道的 logit，再 sigmoid 成概率。总可训练参数 6.25M。

**Q：为什么用 EfficientNet-B0？**
A：先验上它在参数量和精度之间平衡好（6.25M 参数的 U-Net），是常见的轻量基线。然后我没有只凭先验断言它最好，而是和 ResNet-18、MobileNetV2 在同一配方下做控制变量对比（见第 6 节）。

**Q：为什么用 ImageNet 预训练？医学图像和自然图像差那么远。**
A：底层特征（边缘、纹理、形状）是可迁移的；但"有帮助"必须用实验验证。我的对照实验是：同一架构、同一损失、同一种子、同一增强和训练预算，只把 encoder_weights 从 imagenet 改成 None。结果 Dice 从 0.897 掉到 0.749，HD95 从 21.7 涨到 45.4，而且从零训练的模型前 8 个 epoch 验证 Dice 是 0（全预测背景）。所以在这份 800 张训练数据上，预训练不只是涨点，而是让优化收敛得更快更好。

**Q：损失函数为什么用 BCE + Dice？**
A：BCE 逐像素算交叉熵，梯度稳定，但背景占多数时容易被背景主导；Dice loss 直接优化重叠率，和评测指标一致，但对早期训练/小目标可能不稳定。两者各 0.5 组合是常用做法。不过我没有直接认定它最好，而是做了 BCE-only、Dice-only、BCE+Dice 的消融：Dice 分别是 0.894、0.905、0.897，配对置信区间都跨 0（例如 Dice-only vs 主模型 +0.0082，95% CI [−0.0037, +0.0228]，p=0.217）。所以结论是"在 100 张测试集上损失函数之间没有可检测的差异"；Dice-only 点估计略高，但不足以宣称它更好。主配置是事先定的 BCE+Dice，我没有因为 Dice-only 高就事后换主模型。

**Q：soft Dice 的公式？**
A：Dice = (2·TP)/(2·TP + FP + FN)。训练时用概率代替硬计数：`softDice = (2·Σp·y + s) / (Σp + Σy + s)`，s 是平滑项（1.0）；损失是 `1 − softDice`，按样本计算再平均。

**Q：数据增强用了什么？为什么？**
A：训练集：随机缩放裁剪（p=0.3，scale 0.8–1.0，ratio 0.9–1.1）、水平/垂直翻转、90° 旋转、亮度对比度扰动（p=0.3）、高斯模糊（p=0.2）。都是对息肉分割语义保持的变换（翻转/旋转不改变"是不是息肉"；亮度对比度模糊模拟内镜成像变化），用来缓解 800 张小数据过拟合。验证/测试只做缩放和归一化，保证确定性。注意：验证/测试不翻转是刻意的，TTA 是单独的实验变量。

**Q：优化器和训练细节？**
A：AdamW，lr 3e-4，weight decay 1e-4，余弦退火到初始的 1%，30 epochs，batch 16，AMP 混合精度，梯度裁剪 1.0，验证 Dice 连续 12 epoch 不提升早停，按验证 Dice 保存最佳检查点。每 epoch 在本机约 11 秒，30 epoch 约 6 分钟。

---

## 5. 评估指标

**Q：Dice 怎么定义？和 IoU 什么关系？**
A：`Dice = 2TP/(2TP+FP+FN)`，`IoU = TP/(TP+FP+FN)`，两者满足 `Dice = 2·IoU/(1+IoU)`，单调对应。Dice 对重叠更"宽容"一点。主模型 Dice 0.897，IoU 0.836。

**Q：为什么不用准确率？**
A：病灶占比小，比如一张图只有 2% 是息肉，全预测背景就有 98% 的像素准确率，但 Dice=0。Dice/IoU 只看前景重叠，不会被大量背景稀释。

**Q：Precision 和 Recall 在你的结果里说明什么？**
A：主模型测试集 Precision 0.920、Recall 0.910，两者比较接近。外部验证时 Precision 0.886、Recall 0.836，召回下降更多——说明模型在新中心变得更"保守"，漏掉的息肉像素更多。这对应临床上"漏检"的风险比"误报"增加得更明显，但请注意这只是研究原型上的现象。

**Q：HD95 是什么？为什么要报？**
A：把预测和真实掩码的边界像素提出来，对每个预测边界点到最近真实边界点的距离取 95 分位数，反过来也做一次，取较大值。单位是像素（在 256×256 评估分辨率下）。Dice 相同不代表边界一样好：它衡量面积重叠，HD95 对边界偏移、孤立误检更敏感，两者互补。比如 ResNet-18 的 Dice 和主模型几乎相同（0.899 vs 0.897），但 HD95 明显更差（27.3 vs 21.7 px）。实现上若一个掩码为空另一个非空，HD95 取图像对角线；两者都空取 0。Kvasir 里所有样本都有息肉，所以没有"两者都空"的情况。

**Q：为什么 HD95 在 256×256 上算？有什么问题？**
A：统一到同一评估分辨率，方便不同配置比较；代价是不能和原始分辨率评估的论文直接比数字。报告里我明确写了这一点。更理想的协议是上采样回原始分辨率再算边界指标，或者两个都报。

**Q：置信区间怎么算的？**
A：两层。单个模型的 Dice 95% CI：对 100 张测试图的每图 Dice 做 5000 次有放回重采样，取均值分布的 2.5% 和 97.5% 分位。两个模型的比较：用**配对** bootstrap——对同一批图像重采样，每次算 `mean(Dice_A − Dice_B)`，得到差值的 95% CI；p 值用重采样分布中 ≤0 或 ≥0 的比例（双侧）。配对的好处是消除了图像难度差异带来的方差。它衡量的是"在这 100 张图上的差异是否稳定"，不是对总体人群的正式统计推断。

---

## 6. 结果怎么解读（最重要的是诚实）

| 对比 | Dice | 配对 Δ [95% CI] | p | 结论 |
|---|---:|---|---:|---|
| 主模型 vs 从零训练 | 0.897 vs 0.749 | −0.148 [−0.186, −0.113] | <0.001 | **预训练显著且效应大** |
| 主模型 vs ResNet-18 | 0.897 vs 0.899 | +0.002 [−0.008, +0.014] | 0.705 | 无法区分 |
| 主模型 vs MobileNetV2 | 0.897 vs 0.886 | −0.011 [−0.031, +0.006] | 0.208 | 无法区分 |
| 主模型 vs BCE-only | 0.897 vs 0.894 | −0.002 [−0.015, +0.014] | 0.685 | 无法区分 |
| 主模型 vs Dice-only | 0.897 vs 0.905 | +0.008 [−0.004, +0.023] | 0.217 | 无法区分 |
| 主模型 vs TTA | 0.897 vs 0.898 | +0.002 [−0.003, +0.006] | 0.520 | 内部分布不显著 |
| 主模型 vs 352×352 | 0.897 vs 0.902 | +0.005 [−0.006, +0.017] | 0.362 | 不显著，HD95 更差 |
| 主模型三个种子 | 0.897 / 0.899 / 0.901 | 均值 0.899 ± 0.002 | — | 种子方差很小 |

**Q：所以你的结论是什么？**
A：一句话：**在这个预算下，ImageNet 预训练是决定性因素；其它设计选择的差异都小于测试集能可靠分辨的尺度。** 我不把 0.002–0.011 的差异包装成"更优"，因为它们的配对区间都跨 0。这比硬凑一个"我改进了 X%"更可信。

**Q：ResNet-18 的 Dice 略高，你为什么还选 EfficientNet-B0 作为主模型？**
A：第一，差异不显著（+0.002，CI 跨 0）。第二，ResNet-18 参数 14.33M 是 EfficientNet-B0 的 2.3 倍，HD95 更差（27.3 vs 21.7 px）。第三，主模型是事先确定的，不能因为另一个在测试集上高 0.002 就事后换——那等于用测试集做模型选择。EffNet-B0 是参数效率、边界质量、重叠之间的平衡点。如果目标是最低单张延迟，ResNet-18 在这个 GPU 上确实更快（6.3ms vs 15.1ms，bs=1）。

**Q：为什么 EfficientNet-B0 的 FLOPs 更少，但在你的 GPU 上反而更慢？**
A：FLOPs 不是延迟。EfficientNet 和 MobileNet 大量使用深度可分离卷积（depthwise separable conv），计算量小但每个输出元素的算术强度低、对 GPU 的张量核心利用不充分；ResNet-18 是标准 3×3 卷积，虽然 FLOPs 多（10.8 vs 5.92 GFLOPs），但小 batch 下并行度更好。实测 bs=1 延迟：ResNet-18 6.3ms、MobileNetV2 10.0ms、EfficientNet-B0 15.1ms。大 batch（16）时三者接近（32–39ms）。结论：部署前必须在目标硬件上实测。

**Q：TTA 为什么内部提升不大，外部却显著？**
A：翻转 TTA 平均 4 个视角（原图、水平翻转、垂直翻转、双向翻转）的概率，能降低预测方差、平滑边界。Kvasir 测试集和训练集同分布，模型本来就很稳，所以只涨 +0.002（p=0.52），但 HD95 从 21.7 降到 20.5 px；CVC 是外部中心，预测更不稳定，TTA 带来 +0.0086 Dice（p=0.004），是统计显著的。代价是 4 次前向，约 4 倍推理计算。

**Q：352×352 为什么没涨？**
A：Dice 只从 0.897 到 0.902（p=0.36），HD95 反而从 21.7 到 27.7，GFLOPs 从 5.92 到 11.18，bs=16 延迟从 39.2 到 73.4ms。可能原因：数据只有 800 张，更大输入没有带来更多有效信息，反而让训练更不稳定/边界标签噪声被放大；也可能需要配套的更小学习率、更长训练。无论如何，在"这个配置"下它不是一个明确的收益，我如实报告。

**Q：为什么从零训练前 8 个 epoch 全是 0？**
A：验证 Dice 0 表示模型把验证集图全部预测成背景。没有预训练特征时，编码器初始化随机，BCE 里背景占绝大多数、Dice 一开始也在推"少预测前景"，模型落入了全背景的局部最优；到第 8 个 epoch 后才开始跳出，最终最佳验证 Dice 0.771。这本身就是预训练价值的一部分：它提供了可用的起始特征，让优化不必从"发现前景"开始。报告里我没有掩盖这个现象。

**Q：外部验证为什么掉这么多？怎么改进？**
A：零样本下 Dice 从 0.897 到 0.829（−0.068），HD95 21.7→30.5，Recall 0.910→0.836。原因包括域偏移（不同中心的设备、光照、颜色）和病例构成不同（CVC 中位息肉面积 6.8%，Kvasir 11.4%）。CVC 按面积分组：小 0.810（n=230）、中 0.866（n=262）、大 0.783（n=120）；大息肉反而最低，提示平坦形态/低对比度更难。改进：多中心训练、目标中心少量微调、更强的域泛化增强（颜色、对比度）、TTA/模型集成。TTA 在这里有效（+0.0086，p=0.004），但只是部分缓解。

---

## 7. 误差分析与失败案例

**Q：你怎么做误差分析的？**
A：对测试集每张图除 Dice 外，还计算息肉面积占比、亮度，以及一个"对比度"代理：息肉内部平均灰度与周围 12 像素环带平均灰度之差的绝对值 / 255。按面积分三组（<5%、5–15%、≥15%），按对比度三分位分组，算组内 Dice 均值、bootstrap CI，做 Spearman 相关。再挑出最差/最好各 3 张做定性图：原图、GT 叠加（绿）、预测叠加（红）、错误图（灰 TP、红 FP、蓝 FN）。

**Q：发现了什么？**
A：低对比度组 Dice 0.831，中对比度 0.935，高对比度 0.927；Dice 与对比度 Spearman ρ=0.32（p=0.001）。小息肉组均值最低（0.827，n=20），但中位数 0.909，说明多数小息肉做得不错，少数被漏掉/过分割。亮度单独不相关（ρ=−0.08，p=0.43）。4/100 张 Dice<0.5，6/100 <0.7，没有全空预测。最差一张（Dice 0.134）是一个面积 21.7%、对比度只有 0.004 的大病灶，模型几乎没分出来。定性的三类失败：低对比度漏检、把突起息肉周围黏膜也包进去（过分割）、漏掉平坦病灶。
**Q：这个对比度指标可靠吗？**
A：它只是灰度差代理，没有控制镜面反光、息肉内部纹理、环带宽度等，也没有临床金标准；所以我只把它当作探索性分组依据，报告里用"相关/关联"，不说因果。更严谨的做法是请医生标注对比度分级，或用模型表示/不确定性分析。

**Q：阈值为什么定 0.5？调阈值能涨点吗？**
A：阈值本来就是常规默认 0.5，全程固定。事后在测试集上扫了 0.35–0.70（只做分析）：最好 0.40 时 Dice 0.8987，0.50 时 0.8985，几乎没有差别。所以阈值不是主要矛盾，也不值得为 0.0002 去调参；真正的问题在低对比度/小病灶的表示和分割能力。

---

## 8. 效率与工程

**Q：效率结果？**
A：参数量：EffNet-B0 6.25M、ResNet-18 14.33M、MobileNetV2 6.63M。GFLOPs（前向，256²）：5.92、10.80、6.69。bs=1 延迟（FP32，RTX 3060 Laptop）：15.1、6.3、10.0 ms，对应 66、158、100 FPS。bs=16 延迟：39.2、33.0、32.5ms。bs=1 峰值显存：170、84、169 MB。352² 下 EffNet-B0：11.18 GFLOPs，bs=1 15.2ms（和 256 几乎一样，小 batch 受 kernel/访存限制），bs=16 73.4ms。

**Q：项目工程上有什么亮点？**
A：（1）配置驱动：YAML config + CLI override，所有实验可一键重跑；`scripts/run_experiments.py` 自动跳过已完成 run。（2）可复现：固定种子、确定性 cuDNN、划分 CSV、保存每图指标 CSV 而非只存平均值。（3）分析自动化：`make_report.py` 从每图预测自动生成所有表图、bootstrap CI、配对检验、误差分析。（4）数据校验：下载后检查配对数、空掩码、尺寸不匹配、面积统计。（5）演示：Gradio 上传图片 → 叠加图/掩码/概率图，阈值与 TTA 开关。（6）文档：README、报告、环境排错笔记、面试手册。

**Q：遇到的最大技术问题？**
A：两个。第一，这台机器开着 Windows Smart App Control，新版 PyTorch 的未签名 DLL 被拦截（WinError 4551），我通过事件日志确认原因后改用 Python 3.10 + torch 2.1.2+cu121，验证 CUDA 可用。第二，受限环境里 DataLoader 多进程被拒绝，我全部改成 `num_workers: 0`；数据只有 800 张，每 epoch 只多花一点时间，不影响结果。另外，同环境的 Python 3.10 TLS 访问 Hugging Face 会失败，所以我用系统 Python 3.13 的纯 urllib 下载数据和预训练权重，并写了一个本地权重优先加载的小机制。这些都在 `docs/setup_notes_zh.md`。

**Q：为什么不用更新的 PyTorch？**
A：本机被 Smart App Control 拦截了 torch 2.9.1 的 `shm.dll`（未签名 DLL）。旧版 2.1.2 实测可以通过，并且 CUDA 12.1 + RTX 3060 完全够用。这不是技术上"追新"的选择，而是环境约束下的可靠选择。换到正常电脑上可以升级到更新版本。

---

## 9. 局限性与反思（一定会被问）

**Q：你这个项目最大的局限是什么？**
A：（1）数据只有一个中心，训练 800 张；测试只有 100 张，CI 宽，只有预训练效应能明确检出；消融是单种子，主模型才有 3 个种子。（2）没有无息肉图像，测不了假阳性率/特异度；真实筛查场景这是必需的。（3）HD95 在 256² 上算，不能直接和原分辨率论文比。（4）外部验证只做了零样本，没做目标域微调；CVC 病例构成与 Kvasir 不同，差距不能全归因于域偏移。（5）只有图像级划分，没有病人/视频级去重信息；CVC 有 29 个序列，但这里只做零样本评估，不涉及训练泄漏。（6）没有做阈值校准、模型集成、时间一致性；临床验证完全没做。

**Q：如果给你额外两周/更多算力，你会做什么？**
A：优先级排序：（1）5 折交叉验证 + 每配置多种子，报告均值±标准差，缩小 CI；（2）加入无息肉负样本，报告假阳性率/特异度；（3）多中心训练与 leave-one-centre-out 外部验证；（4）上采样回原生分辨率再算指标与推理；（5）边界感知损失/更高分辨率解码器、模型集成（EffNet-B0 + ResNet-18）；（6）模型校准与不确定性图；（7）把演示部署到 Hugging Face Spaces / 或做轻量 ONNX 推理。

**Q：这个项目里你觉得自己最大的贡献/学到的东西？**
A：贡献是把一个"看起来跑通就行"的任务做成了能回答问题的实验：预先定主配置、不在测试集上调参、所有差异都给出配对不确定性、如实报告不显著的结果、还做了外部验证和失败分析。学到的是：小数据集上置信区间和效应量比单个最高分更重要；以及 FLOPs、参数量、延迟是三件不同的事。

**Q：哪些东西是你自己写的，哪些参考了现成实现？**
A：要如实说。模型与预训练编码器来自开源的 `segmentation-models-pytorch`（U-Net、EfficientNet-B0 权重），增强用 Albumentations，训练/评估/消融配置/指标实现（Dice、IoU、HD95、bootstrap、误差分析、效率基准）、数据校验与划分、报告生成、Gradio 应用是本项目写的。**面试前请通读 `train.py`、`evaluate.py`、`polyp_lens/` 和 `make_report.py`**，确保每个函数能讲清输入输出；不确定的地方就提前问，不要把不了解的细节说成自己独立设计的。

**Q：模型是研究原型，你怎么看它和临床落地的距离？**
A：很远。需要前瞻性多中心验证、无息肉对照、病人级统计、监管审批、失败模式监测、以及和内镜医生的交互设计。这个项目只在公开研究数据上做方法学探索，不是医疗器械，不能用于诊断，README 里也写了。

---

## 10. 英文追问模板

- **Why did you choose this project?** "I wanted a complete, honest medical-imaging project that fits a single 6 GB GPU: a public dataset, a clear metric, and room for controlled experiments rather than just a demo."
- **What is your main finding?** "Under a fixed budget, ImageNet pretraining is the only large, statistically clear effect: +0.148 Dice, p < 0.001. Encoder, loss and TTA differences are small and mostly inconclusive on 100 test images."
- **How do you know the difference is real?** "We use paired bootstrap over the same test images and three seeds for the main configuration. The pretraining CI is [−0.186, −0.113]; the others include zero."
- **What would you improve?** "Five-fold cross-validation with multiple seeds, polyp-free negatives, multi-centre training, and evaluation at native resolution."
- **What was the hardest part?** "Making the conclusions trustworthy rather than maximizing a single number — and being honest that most small differences were within noise."

---

## 11. 术语表（中英对照）

| 中文 | English | 一句话解释 |
|---|---|---|
| 语义分割 | semantic segmentation | 给每个像素分类 |
| 掩码 | mask | 像素级标签，1=息肉，0=背景 |
| 编码器/解码器 | encoder / decoder | 下采样提特征 / 上采样恢复分辨率 |
| 跳跃连接 | skip connection | 把编码器高分辨率特征直连解码器 |
| 迁移学习 | transfer learning | 用 ImageNet 预训练权重初始化 |
| 交并比 | IoU / Jaccard | TP/(TP+FP+FN) |
| Dice 系数 | Dice similarity coefficient | 2TP/(2TP+FP+FN) |
| 测试时增强 | test-time augmentation (TTA) | 多次变换输入、平均预测 |
| 边界距离 | HD95 | 边界距离的 95 分位数 |
| 自助法 | bootstrap | 有放回重采样估计不确定性 |
| 消融实验 | ablation study | 一次只改一个因素看影响 |
| 领域偏移 | domain shift | 训练/测试分布不一致 |
| 零样本 | zero-shot | 不微调直接用于新数据 |
| 混合精度 | mixed precision (AMP) | fp16 计算加速训练 |

---

## 12. 诚实红线（再强调一次）

- 不编造数字、不把"点估计略高"说成"显著提升"；本手册所有数字可在 `results/tables.md`、`results/metrics_table.csv`、`results/error_analysis.json`、`results/paired_tests.csv` 中找到出处。
- 不把研究原型说成可用产品，不做临床效果承诺。
- 不把开源库/数据集的功劳说成自己发明的；引用清楚。
- 如果面试官问到不会的细节：坦率说"这一块我没有深入验证/我的理解到这里，我会用 XX 实验去确认"。
