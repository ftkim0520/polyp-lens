"""Render a preview figure of the demo outputs for a held-out test image.

Uses the exact inference function of ``app.py`` (threshold 0.50, flip TTA on)
and lays out the four outputs (input, overlay, mask, probability map) with the
per-image Dice from the saved TTA evaluation.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import app as demo_app  # noqa: E402


def main() -> None:
    ckpt = PROJECT_ROOT / "runs" / "effb0_imagenet_bcedice_256" / "best.pt"
    cfg, _ = demo_app.load_checkpoint(ckpt)
    df = pd.read_csv(PROJECT_ROOT / cfg["data"]["split_csv"])
    test_df = df[df["split"] == "test"].sort_values("area_frac").reset_index(drop=True)
    row = test_df.iloc[len(test_df) // 2]  # the "typical" example shown by the demo
    image = Image.open(PROJECT_ROOT / cfg["data"]["root"] / row["image"]).convert("RGB")
    overlay, mask_rgb, heat, _status = demo_app.infer(image, threshold=0.5, use_tta=True)

    per = pd.read_csv(
        PROJECT_ROOT / "results" / "per_sample" / "effb0_imagenet_bcedice_256_test_tta.csv"
    )
    dice = float(per.loc[per["stem"] == row["stem"], "dice"].iloc[0])
    area_pct = 100.0 * float(np.mean(mask_rgb[..., 0] > 0))

    plt.rcParams["font.size"] = 11
    fig = plt.figure(figsize=(13.2, 9.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.12, wspace=0.04,
                          left=0.03, right=0.97, top=0.86, bottom=0.085)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
            fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    panels = [
        (np.array(image), "Input — held-out Kvasir-SEG test image"),
        (overlay, "Prediction overlay (flip TTA on)"),
        (mask_rgb, "Predicted mask (threshold 0.50)"),
        (heat, "Probability map"),
    ]
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(title, fontsize=13, pad=8)
        ax.axis("off")
    fig.text(0.03, 0.955, "PolypLens — Lightweight Polyp Segmentation",
             fontsize=21, fontweight="bold", ha="left", color="#0f172a")
    fig.text(0.03, 0.925,
             "U-Net + EfficientNet-B0 (6.25 M params) · Kvasir-SEG · "
             "research demo only — not a medical diagnosis",
             fontsize=11, ha="left", color="#475569")
    fig.text(0.03, 0.04,
             f"Per-image Dice vs. ground truth: {dice:.3f}   ·   "
             f"Predicted polyp area: {area_pct:.1f}% of the frame   ·   "
             "threshold 0.50, flip TTA on",
             fontsize=11, ha="left", color="#0f172a")
    out = PROJECT_ROOT / "docs" / "figures" / "demo.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"[demo] stem={row['stem']} dice_tta={dice:.3f} area_pct={area_pct:.1f} -> {out}")


if __name__ == "__main__":
    main()

