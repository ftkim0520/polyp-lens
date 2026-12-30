"""Training loop and evaluation helpers."""

from __future__ import annotations

import time

import torch
from torch import nn
from torch.utils.data import DataLoader

from .metrics import MetricAccumulator
from .models import predict_probs


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: "torch.cuda.amp.GradScaler | None" = None,
    amp: bool = False,
    grad_clip: float | None = None,
    max_steps: int | None = None,
) -> float:
    model.train()
    total_loss, total_n = 0.0, 0
    for step, batch in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(images)
            loss = criterion(logits, masks)
        if amp and scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        bs = images.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs
    return total_loss / max(total_n, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
    tta: bool = False,
    include_hd95: bool = False,
    criterion: nn.Module | None = None,
    amp: bool = False,
) -> dict:
    """Evaluate a model. Returns {"metrics": {...}, "per_sample": [...], "loss": float|None}."""
    model.eval()
    acc = MetricAccumulator(include_hd95=include_hd95)
    loss_sum, n = 0.0, 0
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=amp):
            probs = predict_probs(model, images, tta=tta)
            if criterion is not None:
                logits = model(images)
                loss = criterion(logits, masks)
                loss_sum += float(loss.item()) * images.size(0)
        n += images.size(0)
        acc.update(probs, masks, threshold=threshold, stems=list(batch["stem"]))
    metrics = acc.compute()
    return {
        "metrics": metrics,
        "per_sample": acc.to_frame(),
        "loss": (loss_sum / max(n, 1)) if criterion is not None else None,
    }


def build_scheduler(
    optimizer: torch.optim.Optimizer, epochs: int, lr: float, min_lr_ratio: float = 0.01
):
    """Cosine annealing over epochs (stepped once per epoch)."""
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=lr * min_lr_ratio
    )


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0
        return False
