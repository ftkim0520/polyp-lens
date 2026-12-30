"""Measure parameters, FLOPs, latency, FPS and GPU memory for model variants.

Usage:
    python benchmark.py --encoders efficientnet-b0 resnet18 mobilenet_v2 --image-size 256
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from polyp_lens.models import build_model
from polyp_lens.utils import count_parameters

PROJECT_ROOT = Path(__file__).resolve().parent


def count_gflops(model: torch.nn.Module, image_size: int, device: torch.device):
    try:
        from torch.utils.flop_counter import FlopCounterMode

        x = torch.randn(1, 3, image_size, image_size, device=device)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(x)
        total = fc.get_total_flops()
        return float(total) / 1e9 if total else None
    except Exception as exc:  # pragma: no cover - depends on torch build
        print(f"[warn] FLOPs counting unavailable: {exc}")
        return None


def measure_latency(
    model: torch.nn.Module,
    batch_size: int,
    image_size: int,
    device: torch.device,
    warmup: int = 20,
    iters: int = 100,
) -> tuple[float, float]:
    """Returns (milliseconds per batch, batches per second)."""
    x = torch.randn(batch_size, 3, image_size, image_size, device=device)
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    seconds = (time.perf_counter() - t0) / iters
    return seconds * 1000.0, 1.0 / seconds


def peak_memory_mb(model: torch.nn.Module, image_size: int, device: torch.device):
    if device.type != "cuda":
        return None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(1, 3, image_size, image_size, device=device)
    model.eval()
    with torch.no_grad():
        model(x)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 1e6


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--encoders",
        nargs="+",
        default=["efficientnet-b0", "resnet18", "mobilenet_v2"],
    )
    p.add_argument("--arch", default="Unet")
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--output", default="results/efficiency.csv")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    rows = []
    for encoder in args.encoders:
        model = build_model(
            arch=args.arch, encoder=encoder, encoder_weights=None
        ).to(device).eval()
        params_m = count_parameters(model) / 1e6
        gflops = count_gflops(model, args.image_size, device)
        ms1, fps1 = measure_latency(model, 1, args.image_size, device, warmup=30, iters=100)
        ms16, fps16 = measure_latency(model, 16, args.image_size, device, warmup=10, iters=30)
        mem = peak_memory_mb(model, args.image_size, device)
        rows.append(
            {
                "arch": args.arch,
                "encoder": encoder,
                "image_size": args.image_size,
                "params_M": round(params_m, 3),
                "gflops": round(gflops, 2) if gflops is not None else None,
                "latency_ms_bs1": round(ms1, 2),
                "fps_bs1": round(fps1, 1),
                "latency_ms_bs16": round(ms16, 2),
                "fps_bs16": round(fps16, 1),
                "peak_mem_mb_bs1": round(mem, 1) if mem is not None else None,
                "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                "dtype": "fp32",
            }
        )
        print(rows[-1], flush=True)

    out = Path(args.output)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()

