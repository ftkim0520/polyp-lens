"""Train a PolypLens model.

Usage:
    python train.py --config configs/baseline_effb0.yaml
    python train.py --config configs/baseline_effb0.yaml --epochs 2 --max-steps 10  # quick smoke test
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import pandas as pd
import torch

from polyp_lens.data import build_dataloaders
from polyp_lens.engine import build_scheduler, evaluate, train_one_epoch
from polyp_lens.losses import build_loss
from polyp_lens.models import build_model
from polyp_lens.utils import (
    count_parameters,
    load_yaml,
    resolve_data_paths,
    save_json,
    seed_everything,
)

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PolypLens")
    p.add_argument("--config", required=True, help="path to a YAML config")
    p.add_argument("--name", default=None, help="override run_name")
    p.add_argument("--epochs", type=int, default=None, help="override number of epochs")
    p.add_argument("--max-steps", type=int, default=None, help="debug: steps per epoch")
    p.add_argument("--seed", type=int, default=None, help="override random seed")
    p.add_argument("--device", default=None, help="cuda | cpu (default: auto)")
    return p.parse_args()


def save_checkpoint(path: Path, model, cfg: dict, epoch: int, metrics: dict) -> None:
    torch.save(
        {"model": model.state_dict(), "config": cfg, "epoch": epoch, "metrics": metrics},
        path,
    )


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    cfg["run_name"] = args.name or cfg.get("run_name") or Path(args.config).stem
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.seed is not None:
        cfg["seed"] = args.seed
    seed_everything(int(cfg.get("seed", 42)))

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"

    out_root = Path(cfg.get("output_dir", "runs"))
    if not out_root.is_absolute():
        out_root = PROJECT_ROOT / out_root
    out_dir = out_root / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _ = build_dataloaders(
        resolve_data_paths(cfg, PROJECT_ROOT), device
    )

    model_cfg = cfg["model"]
    model = build_model(
        arch=model_cfg.get("arch", "Unet"),
        encoder=model_cfg["encoder"],
        encoder_weights=model_cfg.get("encoder_weights", "imagenet"),
        in_channels=model_cfg.get("in_channels", 3),
        classes=model_cfg.get("classes", 1),
    ).to(device)
    print(f"[model] {model_cfg.get('arch', 'Unet')} + {model_cfg['encoder']} "
          f"(weights={model_cfg.get('encoder_weights', 'imagenet')}), "
          f"trainable params: {count_parameters(model) / 1e6:.2f} M", flush=True)

    criterion = build_loss(**cfg["loss"])
    train_cfg = cfg["train"]
    lr = float(train_cfg["lr"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=float(train_cfg.get("weight_decay", 1e-4))
    )
    epochs = int(train_cfg["epochs"])
    scheduler = build_scheduler(
        optimizer, epochs=epochs, lr=lr, min_lr_ratio=float(train_cfg.get("min_lr_ratio", 0.01))
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # Save the portable config (relative paths) next to the logs.
    save_json(cfg, out_dir / "config.json")
    history: list[dict] = []
    best_dice, best_epoch, epochs_without_improvement = -1.0, 0, 0
    patience = int(train_cfg.get("patience", 12))
    grad_clip = train_cfg.get("grad_clip")
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            scaler=scaler,
            amp=use_amp,
            grad_clip=float(grad_clip) if grad_clip else None,
            max_steps=args.max_steps,
        )
        val_out = evaluate(
            model,
            val_loader,
            device,
            threshold=0.5,
            tta=False,
            include_hd95=False,
            criterion=criterion,
            amp=use_amp,
        )
        val_metrics = val_out["metrics"]
        val_dice = float(val_metrics["dice"])
        val_iou = float(val_metrics["iou"])
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        epoch_sec = time.perf_counter() - t0

        row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": float(train_loss),
            "val_loss": float(val_out["loss"]) if val_out["loss"] is not None else None,
            "val_dice": val_dice,
            "val_iou": val_iou,
            "epoch_sec": round(epoch_sec, 2),
        }
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

        if val_dice > best_dice:
            best_dice, best_epoch, epochs_without_improvement = val_dice, epoch, 0
            save_checkpoint(
                out_dir / "best.pt",
                model,
                cfg,
                epoch,
                {"val_dice": val_dice, "val_iou": val_iou, "val_loss": row["val_loss"]},
            )
            marker = " *"
        else:
            epochs_without_improvement += 1
            marker = ""

        print(
            f"[{cfg['run_name']}] epoch {epoch:03d}/{epochs:03d} | "
            f"lr {current_lr:.2e} | train_loss {train_loss:.4f} | "
            f"val_loss {row['val_loss']:.4f} | val_dice {val_dice:.4f} | "
            f"val_iou {val_iou:.4f} | {epoch_sec:.1f}s{marker}",
            flush=True,
        )
        if epochs_without_improvement >= patience:
            print(f"[early stop] no improvement for {patience} epochs", flush=True)
            break

    save_checkpoint(
        out_dir / "last.pt",
        model,
        cfg,
        len(history),
        {"val_dice": val_dice, "val_iou": val_iou},
    )
    summary = {
        "run_name": cfg["run_name"],
        "config": cfg,
        "best_epoch": best_epoch,
        "best_val_dice": best_dice,
        "epochs_run": len(history),
        "total_train_sec": round(time.perf_counter() - t_start, 1),
        "device": str(device),
        "amp": use_amp,
        "params_M": round(count_parameters(model) / 1e6, 3),
        "debug_max_steps": args.max_steps,
    }
    save_json(summary, out_dir / "summary.json")
    print(f"[done] best val_dice {best_dice:.4f} @ epoch {best_epoch} "
          f"-> {out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
