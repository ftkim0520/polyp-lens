"""Binary segmentation losses: BCE, soft Dice, and their combination."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """1 - soft Dice, averaged over samples. Operates on logits."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits).flatten(1)
        targets = targets.flatten(1)
        intersection = (probs * targets).sum(dim=1)
        denominator = probs.sum(dim=1) + targets.sum(dim=1)
        dice = (2 * intersection + self.smooth) / (denominator + self.smooth)
        return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    """Weighted sum of BCE-with-logits and soft Dice loss."""

    def __init__(
        self, bce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1.0
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.dice = DiceLoss(smooth=smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        return self.bce_weight * bce + self.dice_weight * self.dice(logits, targets)


class BCELoss(nn.Module):
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(logits, targets)


def build_loss(name: str, **kwargs) -> nn.Module:
    name = name.lower()
    if name == "bce":
        return BCELoss()
    if name == "dice":
        return DiceLoss(smooth=float(kwargs.get("smooth", 1.0)))
    if name == "bce_dice":
        return BCEDiceLoss(
            bce_weight=float(kwargs.get("bce_weight", 0.5)),
            dice_weight=float(kwargs.get("dice_weight", 0.5)),
            smooth=float(kwargs.get("smooth", 1.0)),
        )
    raise ValueError(f"Unknown loss: {name!r} (expected bce | dice | bce_dice)")

