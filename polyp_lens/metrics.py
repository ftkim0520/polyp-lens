"""Per-image binary segmentation metrics: Dice, IoU, precision, recall, HD95."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage
import torch

_STRUCT_3X3 = np.ones((3, 3), dtype=bool)


def hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    """95th-percentile symmetric Hausdorff distance (in pixels) between mask boundaries.

    Empty masks are handled explicitly: both empty -> 0; exactly one empty -> image
    diagonal (the worst possible distance).
    """
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    if not pred.any() and not gt.any():
        return 0.0
    diagonal = float(np.hypot(*gt.shape))
    if not pred.any() or not gt.any():
        return diagonal

    pred_edge = pred ^ ndimage.binary_erosion(pred, structure=_STRUCT_3X3)
    gt_edge = gt ^ ndimage.binary_erosion(gt, structure=_STRUCT_3X3)
    if not pred_edge.any() or not gt_edge.any():  # degenerate single-pixel masks
        pred_edge, gt_edge = pred, gt
    dt_gt = ndimage.distance_transform_edt(~gt_edge)
    dt_pred = ndimage.distance_transform_edt(~pred_edge)
    d_pred_to_gt = dt_gt[pred_edge]
    d_gt_to_pred = dt_pred[gt_edge]
    return float(max(np.percentile(d_pred_to_gt, 95), np.percentile(d_gt_to_pred, 95)))


class MetricAccumulator:
    """Accumulates per-image metrics for binary masks at a fixed threshold."""

    def __init__(self, include_hd95: bool = False) -> None:
        self.include_hd95 = include_hd95
        self.records: list[dict] = []

    @torch.no_grad()
    def update(
        self,
        probs: torch.Tensor,
        targets: torch.Tensor,
        threshold: float = 0.5,
        stems: list[str] | None = None,
    ) -> None:
        pred = (probs.float() >= threshold).cpu().numpy()
        gt = targets.float().cpu().numpy()
        for i in range(pred.shape[0]):
            p = pred[i, 0].astype(bool)
            g = gt[i, 0].astype(bool)
            tp = int(np.logical_and(p, g).sum())
            fp = int(np.logical_and(p, ~g).sum())
            fn = int(np.logical_and(~p, g).sum())
            eps = 1e-7
            dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
            iou = (tp + eps) / (tp + fp + fn + eps)
            precision = (tp + eps) / (tp + fp + eps)
            recall = (tp + eps) / (tp + fn + eps)
            rec = {
                "stem": stems[i] if stems is not None else str(len(self.records)),
                "dice": float(dice),
                "iou": float(iou),
                "precision": float(precision),
                "recall": float(recall),
                "gt_area": float(g.mean()),
                "pred_area": float(p.mean()),
            }
            if self.include_hd95:
                rec["hd95"] = hd95(p, g)
            self.records.append(rec)

    def compute(self) -> dict[str, float]:
        if not self.records:
            return {}
        df = pd.DataFrame(self.records)
        cols = [c for c in ["dice", "iou", "precision", "recall", "hd95"] if c in df]
        out = {c: float(df[c].mean()) for c in cols}
        out["n"] = int(len(df))
        return out

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

