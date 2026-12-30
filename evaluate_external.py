"""Zero-shot evaluation of a Kvasir-SEG-trained checkpoint on CVC-ClinicDB.

Usage:
    python evaluate_external.py --checkpoint runs/effb0_imagenet_bcedice_256/best.pt
    python evaluate_external.py --checkpoint runs/effb0_imagenet_bcedice_256/best.pt --tta
"""

from __future__ import annotations

import argparse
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


def main() -> None:
    p = argparse.ArgumentParser(description="Zero-shot external validation")
    p.add_argument("--checkpoint", default="runs/effb0_imagenet_bcedice_256/best.pt")
    p.add_argument("--csv", default="data/splits/cvc_clinicdb.csv")
    p.add_argument("--data-root", default="data/cvc-clinicdb/CVC-ClinicDB")
    p.add_argument("--tta", action="store_true")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--name", default=None)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    seed_everything(42)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = PROJECT_ROOT / ckpt_path
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = resolve_data_paths(ckpt["config"], PROJECT_ROOT)
    mcfg = cfg["model"]
    model = build_model(
        arch=mcfg.get("arch", "Unet"), encoder=mcfg["encoder"], encoder_weights=None,
        in_channels=mcfg.get("in_channels", 3), classes=mcfg.get("classes", 1),
    )
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = PROJECT_ROOT / csv_path
    root = Path(args.data_root)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    df = pd.read_csv(csv_path)
    ds = PolypDataset(df, root, cfg["data"]["image_size"], train=False)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0,
                        pin_memory=device.type == "cuda")

    t0 = time.perf_counter()
    out = evaluate(model, loader, device, threshold=args.threshold, tta=args.tta,
                   include_hd95=True, amp=False)
    elapsed = time.perf_counter() - t0
    name = args.name or ("external_cvc_clinicdb" + ("_tta" if args.tta else ""))
    out_dir = PROJECT_ROOT / "results"
    per_dir = out_dir / "per_sample"
    per_dir.mkdir(parents=True, exist_ok=True)
    per = out["per_sample"]
    per.insert(0, "dataset", "CVC-ClinicDB")
    per.to_csv(per_dir / f"{name}.csv", index=False)
    ckpt_metrics = ckpt.get("metrics", {})
    record = {
        "name": name,
        "dataset": "CVC-ClinicDB",
        "protocol": "zero-shot external validation (trained on Kvasir-SEG train split only)",
        "checkpoint": str(args.checkpoint),
        "run_name": ckpt_path.parent.name,
        "n": int(len(df)),
        "image_size": cfg["data"]["image_size"],
        "tta": bool(args.tta),
        "threshold": args.threshold,
        "epoch": ckpt.get("epoch"),
        "val_dice": ckpt_metrics.get("val_dice"),
        "model": cfg["model"],
        "loss": cfg["loss"],
        "metrics": out["metrics"],
        "eval_sec": round(elapsed, 1),
        "source": "Bernal et al., 2015 (CVC-ClinicDB)",
    }
    save_json(record, out_dir / f"{name}_metrics.json")
    print(f"[{name}] n={record['n']} tta={args.tta}")
    for k in ["dice", "iou", "precision", "recall", "hd95"]:
        if k in out["metrics"]:
            print(f"  {k:9s}: {out['metrics'][k]:.4f}")
    print(f"  saved -> {out_dir / (name + '_metrics.json')}")


if __name__ == "__main__":
    main()

