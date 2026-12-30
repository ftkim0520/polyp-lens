# 环境与排错笔记（本机实测）

本文件记录 **这台电脑** 上实际遇到的问题和解决方式，方便你以后换电脑或重装时对照。

## 1. 最终环境

| 项目 | 版本 / 配置 |
|---|---|
| 系统 | Windows 11，RTX 3060 Laptop GPU（6 GB 显存），驱动 546.30 |
| Python | 3.10.0（本项目用 `.venv` 虚拟环境） |
| PyTorch | **2.1.2+cu121**（CUDA 12.1 轮子） |
| torchvision | 0.16.2+cu121 |
| numpy | 1.26.4（torch 2.1 需要 numpy<2） |
| 分割库 | segmentation-models-pytorch 0.6.0 + timm 1.0.32 |
| 演示 | Gradio 6.34.0 |

验证命令（输出应包含 `cuda True` 和 `NVIDIA GeForce RTX 3060 Laptop GPU`）：

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 2. 为什么不用最新版 PyTorch

本机开启了 **Smart App Control**（`HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy`
中 `VerifiedAndReputablePolicyState = 1`）。它拦截了 torch 2.9.1 的未签名 DLL，报错：

```text
OSError: [WinError 4551] 应用程序控制策略阻止了此文件
Error loading "...\torch\lib\shm.dll" or one of its dependencies.
```

CodeIntegrity 事件日志（Id 3077 / 3118）确认是 Smart App Control 拦截。
实测 **torch 2.1.2 的 DLL 可以通过**，因此固定使用 Python 3.10 + torch 2.1.2 + CUDA 12.1。

> 不要轻易关闭 Smart App Control：关闭后通常需要重装/重置系统才能重新开启。

## 3. 依赖安装与网络

- `pip` 默认源在这台机器上很慢/会卡住；改用阿里云镜像装其余包：
  `uv pip install --index-url https://mirrors.aliyun.com/pypi/simple/ ...`
- `uv` 默认缓存目录无写权限，设置 `UV_CACHE_DIR` 到项目内的 `.uv-cache/`。
- 项目 Python 3.10（OpenSSL 1.1.1）直连 huggingface.co 会超时，
  因此 **数据与预训练权重都用系统里的 Python 3.13（OpenSSL 3.0）下载**：
  - 数据：`python prepare_data.py --method urllib`（默认 `auto` 会先试 huggingface_hub，失败自动回退）
  - 权重：`python scripts\download_weights.py`，下载到 `weights/`
  - `polyp_lens/models.py` 会优先使用 `weights/` 下的本地文件，所以训练时无需联网
  - 运行时设置 `HF_HUB_OFFLINE=1` 可以避免无谓的网络等待
- 外部验证集 CVC-ClinicDB：`python prepare_external.py`（同样用系统 Python 3.13 运行）

## 4. 为什么 DataLoader 的 `num_workers = 0`

在当前受限环境（DSH 沙箱的 workspace-write 模式）里，Windows 多进程 DataLoader 创建管道时报
`PermissionError: [WinError 5] 拒绝访问`，所以所有配置里 `num_workers: 0`（单进程加载）。
数据量小（800 张训练图），单进程每 epoch 也只多花一两秒，不影响结论。
在你自己电脑的正常环境下可以改成 4。

## 5. 固定随机性

`train.py` 里设置了 Python / NumPy / PyTorch 随机种子、`cudnn.deterministic=True`、
`cudnn.benchmark=False`、DataLoader 生成器种子；同一配置重复运行结果应基本一致
（GPU 浮点运算仍可能有极小差异）。主模型另跑了 seed 123 与 2024 两组来估计波动范围。

## 6. 常用命令速查

```powershell
# 进入项目
cd C:\Users\kimha\Documents\deepseek-harness\default-workspace\polyp-lens

# 已验证环境
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# 数据：重建划分与 EDA（已下载时）
.\.venv\Scripts\python.exe prepare_data.py --skip-download

# 主模型训练
.\.venv\Scripts\python.exe train.py --config configs/baseline_effb0.yaml

# 测试集评估（含/不含 TTA）
.\.venv\Scripts\python.exe evaluate.py --checkpoint runs/effb0_imagenet_bcedice_256/best.pt --split test
.\.venv\Scripts\python.exe evaluate.py --checkpoint runs/effb0_imagenet_bcedice_256/best.pt --split test --tta

# 跑全部消融（自动跳过已完成）+ 主模型额外随机种子
.\.venv\Scripts\python.exe scripts\run_experiments.py --seeds 123 2024

# 外部验证（零样本，CVC-ClinicDB 612 张）
.\.venv\Scripts\python.exe evaluate_external.py --checkpoint runs/effb0_imagenet_bcedice_256/best.pt

# 效率基准（参数量 / GFLOPs / 延迟 / FPS / 显存）
.\.venv\Scripts\python.exe benchmark.py

# 汇总结果、bootstrap 置信区间、误差分析、全部图表
.\.venv\Scripts\python.exe make_report.py --main-run effb0_imagenet_bcedice_256

# 启动演示（默认 http://127.0.0.1:7860）
.\.venv\Scripts\python.exe app.py --checkpoint runs/effb0_imagenet_bcedice_256/best.pt
```

## 7. 换一台电脑时怎么装

```powershell
conda create -n polyp python=3.10 -y
conda activate polyp
pip install -r requirements.txt
python prepare_data.py            # 正常网络下会自动从 Hugging Face 下载
python scripts\download_weights.py  # 一般不需要手动执行：segmentation-models-pytorch 会自动下载
python train.py --config configs/baseline_effb0.yaml
```

如果网络访问 Hugging Face 不稳定，可以先运行 `scripts\download_weights.py` 再训练（代码自动优先本地权重）。
无 NVIDIA 显卡时按 `requirements.txt` 里的注释改装 CPU 版 PyTorch，并把配置中的 `train.amp` 改为 `false`。
