"""Evaluate a trained checkpoint on a split (val/test), with optional flip TTA.

Usage:
    python evaluate.py --checkpoint runs/effb0_imagenet_bcedice_256/best.pt --split test
    python evaluate.py --checkpoint runs/effb0_imagenet_bcedice_256/best.pt --split test --tta
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from polyp_lens.data import PolypDataset
from polyp_lens.engine import evaluate
from polyp_lens.models import build_model
from polyp_lens.utils import resolve_data_paths, save_json, seed_everything

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a PolypLens checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--tta", action="store_true", help="average over identity + 3 flips")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--name", default=None, help="result file name (without extension)")
    p.add_argument("--output-dir", default="results")
    p.add_argument("--device", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(42)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = resolve_data_paths(ckpt["config"], PROJECT_ROOT)
    model_cfg = cfg["model"]
    model = build_model(
        arch=model_cfg.get("arch", "Unet"),
        encoder=model_cfg["encoder"],
        encoder_weights=None,
        in_channels=model_cfg.get("in_channels", 3),
        classes=model_cfg.get("classes", 1),
    )
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    df = pd.read_csv(cfg["data"]["split_csv"])
    split_df = df[df["split"] == args.split]
    ds = PolypDataset(
        split_df, cfg["data"]["root"], cfg["data"]["image_size"], train=False
    )
    nw = int(cfg["data"].get("num_workers", 4))
    loader = DataLoader(
        ds,
        batch_size=int(cfg["data"].get("eval_batch_size", 16)),
        shuffle=False,
        num_workers=nw,
        pin_memory=device.type == "cuda",
        persistent_workers=nw > 0,
    )

    t0 = time.perf_counter()
    out = evaluate(
        model,
        loader,
        device,
        threshold=args.threshold,
        tta=args.tta,
        include_hd95=True,
        amp=False,
    )
    elapsed = time.perf_counter() - t0
    run_name = Path(args.checkpoint).parent.name
    name = args.name or f"{run_name}_{args.split}" + ("_tta" if args.tta else "")
    metrics = out["metrics"]
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    per_dir = out_dir / "per_sample"
    per_dir.mkdir(parents=True, exist_ok=True)
    per_sample = out["per_sample"]
    per_sample.insert(0, "split", args.split)
    per_sample.to_csv(per_dir / f"{name}.csv", index=False)

    ckpt_metrics = ckpt.get("metrics", {})
    record = {
        "name": name,
        "run_name": run_name,
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "n": int(len(split_df)),
        "image_size": cfg["data"]["image_size"],
        "tta": bool(args.tta),
        "threshold": args.threshold,
        "epoch": ckpt.get("epoch"),
        "val_dice": ckpt_metrics.get("val_dice", ckpt.get("val_dice")),
        "model": cfg["model"],
        "loss": cfg["loss"],
        "metrics": metrics,
        "eval_sec": round(elapsed, 1),
    }
    save_json(record, out_dir / f"{name}_metrics.json")
    print(f"[{name}] split={args.split} n={record['n']} tta={args.tta}")
    for k in ["dice", "iou", "precision", "recall", "hd95"]:
        if k in metrics:
            print(f"  {k:9s}: {metrics[k]:.4f}")
    print(f"  saved -> {out_dir / (name + '_metrics.json')}")


if __name__ == "__main__":
    main()

