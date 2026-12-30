"""Aggregate results, compute bootstrap CIs, run error analysis and draw figures.

Run after training + evaluate.py have produced results/*_test_metrics.json.

Usage:
    python make_report.py --main-run effb0_imagenet_bcedice_256
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage, stats
from torch.utils.data import DataLoader

from polyp_lens.data import PolypDataset
from polyp_lens.models import build_model, predict_probs
from polyp_lens.utils import resolve_data_paths

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
PER_SAMPLE_DIR = RESULTS_DIR / "per_sample"
FIG_DIR = PROJECT_ROOT / "docs" / "figures"
RUNS_DIR = PROJECT_ROOT / "runs"

RUN_LABELS = {
    "effb0_imagenet_bcedice_256": "EffNet-B0 · BCE+Dice (main)",
    "effb0_scratch_bcedice_256": "EffNet-B0 · from scratch",
    "resnet18_imagenet_bcedice_256": "ResNet-18 · BCE+Dice",
    "mobilenetv2_imagenet_bcedice_256": "MobileNetV2 · BCE+Dice",
    "effb0_imagenet_bce_256": "EffNet-B0 · BCE only",
    "effb0_imagenet_dice_256": "EffNet-B0 · Dice only",
}
GROUP_COLORS = {
    "Pretraining": "#2563eb",
    "Encoder": "#0d9488",
    "Loss": "#d97706",
    "Inference": "#7c3aed",
}

plt.rcParams.update(
    {
        "figure.dpi": 140,
        "savefig.dpi": 160,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": False,
    }
)


# --------------------------------------------------------------------------- #
# Results aggregation
# --------------------------------------------------------------------------- #
def bootstrap_ci(values: np.ndarray, n_boot: int = 5000, seed: int = 0):
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap_delta(per_a: pd.DataFrame, per_b: pd.DataFrame,
                           n_boot: int = 5000, seed: int = 0) -> dict:
    """Paired bootstrap of mean(Dice_a - Dice_b) over the same test images."""
    m = per_a.merge(per_b, on="stem", suffixes=("_a", "_b"))
    d = (m["dice_a"] - m["dice_b"]).to_numpy(dtype=float)
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2.0 * min(float((boot <= 0).mean()), float((boot >= 0).mean()))
    return {
        "n": int(n),
        "mean_delta": float(d.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_two_sided": float(min(1.0, p)),
    }


def load_efficiency() -> dict:
    p = RESULTS_DIR / "efficiency.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p)
    return {r["encoder"]: r.to_dict() for _, r in df.iterrows()}


def load_eval_table() -> pd.DataFrame:
    eff = load_efficiency()
    rows = []
    paths = sorted(
        set(RESULTS_DIR.glob("*_test_metrics.json"))
        | set(RESULTS_DIR.glob("*_test_tta_metrics.json"))
    )
    for p in paths:
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("split") != "test":
            continue
        name = rec["name"]
        per_path = PER_SAMPLE_DIR / f"{name}.csv"
        if per_path.exists():
            per = pd.read_csv(per_path)
            lo, hi = bootstrap_ci(per["dice"].values)
            n_zero_pred = int((per["pred_area"] == 0).sum())
            n_lt_05 = int((per["dice"] < 0.5).sum())
        else:
            lo = hi = float("nan")
            n_zero_pred = n_lt_05 = -1
        model, loss, m = rec["model"], rec["loss"], rec["metrics"]
        encoder = model["encoder"]
        pretrained = model.get("encoder_weights") not in (None, "none", "null")
        e = eff.get(encoder, {})
        size = int(rec["image_size"])
        # Encoder efficiency is measured at 256x256; scale FLOPs for other input sizes.
        gflops = e.get("gflops")
        if gflops is not None and size != 256:
            gflops = float(gflops) * (size / 256.0) ** 2
        rows.append(
            {
                "name": name,
                "run_name": rec["run_name"],
                "encoder": encoder,
                "pretrained": pretrained,
                "loss": loss["name"],
                "tta": bool(rec["tta"]),
                "image_size": rec["image_size"],
                "epoch": rec["epoch"],
                "val_dice": rec.get("val_dice"),
                "dice": m["dice"],
                "dice_ci_low": lo,
                "dice_ci_high": hi,
                "iou": m["iou"],
                "precision": m["precision"],
                "recall": m["recall"],
                "hd95": m["hd95"],
                "n": rec["n"],
                "n_dice_lt_0.5": n_lt_05,
                "n_zero_pred": n_zero_pred,
                "params_M": e.get("params_M"),
                "gflops": gflops,
                "latency_ms_bs1": e.get("latency_ms_bs1"),
                "fps_bs1": e.get("fps_bs1"),
            }
        )
    return pd.DataFrame(rows)


def pretty_label(row) -> str:
    enc = row["encoder"]
    enc = enc.replace("efficientnet-b0", "EfficientNet-B0").replace(
        "mobilenet_v2", "MobileNetV2"
    ).replace("resnet18", "ResNet-18")
    bits = [enc]
    if not row["pretrained"]:
        bits.append("from scratch")
    bits.append(
        {"bce_dice": "BCE+Dice", "bce": "BCE", "dice": "Dice"}.get(
            str(row["loss"]), str(row["loss"])
        )
    )
    if row["tta"]:
        bits.append("TTA")
    return " · ".join(bits)


def write_markdown_tables(df: pd.DataFrame) -> None:
    lines = []
    lines.append("### Test-set results (Kvasir-SEG, n = 100)\n")
    lines.append(
        "| Model | Pretraining | Loss | Input | TTA | Seed | Params (M) | GFLOPs | Dice [95% CI] | IoU | Precision | Recall | HD95 (px) |"
    )
    lines.append("|---|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|")
    for _, r in df.iterrows():
        enc = r["encoder"].replace("efficientnet-b0", "EfficientNet-B0").replace(
            "mobilenet_v2", "MobileNetV2"
        ).replace("resnet18", "ResNet-18")
        pre = "ImageNet" if r["pretrained"] else "None"
        loss = "BCE+Dice" if r["loss"] == "bce_dice" else r["loss"].upper() if r["loss"] == "bce" else r["loss"].capitalize()
        params = f"{r['params_M']:.2f}" if pd.notna(r["params_M"]) else "–"
        gflops = f"{r['gflops']:.2f}" if pd.notna(r["gflops"]) else "–"
        seed_match = re.search(r"_seed(\d+)$", str(r["run_name"]))
        seed = seed_match.group(1) if seed_match else "42"
        lines.append(
            f"| {enc} | {pre} | {loss} | {int(r['image_size'])} | {'Yes' if r['tta'] else 'No'} | {seed} | {params} | {gflops} | "
            f"{r['dice']:.3f} [{r['dice_ci_low']:.3f}, {r['dice_ci_high']:.3f}] | {r['iou']:.3f} | "
            f"{r['precision']:.3f} | {r['recall']:.3f} | {r['hd95']:.1f} |"
        )
    lines.append("\n*95% CI: percentile bootstrap with 5,000 resamples over the 100 test images.*\n")

    eff_path = RESULTS_DIR / "efficiency.csv"
    if eff_path.exists():
        eff = pd.read_csv(eff_path)
        lines.append("### Efficiency benchmark (RTX 3060 Laptop 6 GB, FP32)\n")
        lines.append(
            "| Encoder | Params (M) | GFLOPs | Latency bs=1 (ms) | FPS bs=1 | Latency bs=16 (ms) | FPS bs=16 | Peak GPU mem bs=1 (MB) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in eff.iterrows():
            enc = r["encoder"].replace("efficientnet-b0", "EfficientNet-B0").replace(
                "mobilenet_v2", "MobileNetV2"
            ).replace("resnet18", "ResNet-18")
            lines.append(
                f"| {enc} | {r['params_M']:.2f} | {r['gflops']:.2f} | {r['latency_ms_bs1']:.2f} | "
                f"{r['fps_bs1']:.1f} | {r['latency_ms_bs16']:.2f} | {r['fps_bs16']:.1f} | "
                f"{r['peak_mem_mb_bs1']:.1f} |"
            )
        lines.append("")
    (RESULTS_DIR / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    print("[table] wrote results/tables.md")
    print("\n".join(lines))


def write_generalization(df: pd.DataFrame) -> None:
    """In-distribution vs zero-shot external (CVC-ClinicDB) table + figure."""
    ext = []
    for name, label in [
        ("external_cvc_clinicdb", "CVC-ClinicDB zero-shot"),
        ("external_cvc_clinicdb_tta", "CVC-ClinicDB zero-shot + TTA"),
    ]:
        mp = RESULTS_DIR / f"{name}_metrics.json"
        pp = PER_SAMPLE_DIR / f"{name}.csv"
        if mp.exists() and pp.exists():
            rec = json.loads(mp.read_text(encoding="utf-8"))
            per = pd.read_csv(pp)
            lo, hi = bootstrap_ci(per["dice"].values)
            ext.append({"label": label, "rec": rec, "per": per, "lo": lo, "hi": hi})
    main_rows = df[(df["run_name"] == "effb0_imagenet_bcedice_256") & (~df["tta"])]
    if not ext or main_rows.empty:
        return
    mr = main_rows.iloc[0]
    lines = [
        "",
        "### Generalization: in-distribution vs zero-shot external validation",
        "",
        "| Dataset | Setting | n | Dice [95% CI] | IoU | Precision | Recall | HD95 (px) |",
        "|---|---|---:|---|---:|---:|---:|---:|",
        f"| Kvasir-SEG test | in-distribution | {mr['n']} | {mr['dice']:.3f} "
        f"[{mr['dice_ci_low']:.3f}, {mr['dice_ci_high']:.3f}] | {mr['iou']:.3f} | "
        f"{mr['precision']:.3f} | {mr['recall']:.3f} | {mr['hd95']:.1f} |",
    ]
    for e in ext:
        m = e["rec"]["metrics"]
        setting = "zero-shot external" + (" + flip TTA" if e["rec"]["tta"] else "")
        lines.append(
            f"| CVC-ClinicDB | {setting} | {e['rec']['n']} | {m['dice']:.3f} "
            f"[{e['lo']:.3f}, {e['hi']:.3f}] | {m['iou']:.3f} | {m['precision']:.3f} | "
            f"{m['recall']:.3f} | {m['hd95']:.1f} |"
        )
    if len(ext) > 1:
        paired = paired_bootstrap_delta(ext[1]["per"], ext[0]["per"])
        lines.append(
            f"\n*Flip TTA on CVC-ClinicDB: Δ Dice {paired['mean_delta']:+.4f} "
            f"[{paired['ci_low']:+.4f}, {paired['ci_high']:+.4f}], "
            f"paired bootstrap p = {paired['p_two_sided']:.3f}.*"
        )
    lines.append(
        "\n*External validation: the same checkpoint (trained only on the Kvasir-SEG train "
        "split) is evaluated on all 612 CVC-ClinicDB frames without any fine-tuning.*\n"
    )
    with open(RESULTS_DIR / "tables.md", "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    labels = ["Kvasir-SEG\ntest (in-dist.)", "CVC-ClinicDB\nzero-shot"]
    dices = [mr["dice"], ext[0]["rec"]["metrics"]["dice"]]
    lo = [mr["dice_ci_low"], ext[0]["lo"]]
    hi = [mr["dice_ci_high"], ext[0]["hi"]]
    hd = [mr["hd95"], ext[0]["rec"]["metrics"]["hd95"]]
    if len(ext) > 1:
        labels.append("CVC-ClinicDB\nzero-shot + TTA")
        dices.append(ext[1]["rec"]["metrics"]["dice"])
        lo.append(ext[1]["lo"])
        hi.append(ext[1]["hi"])
        hd.append(ext[1]["rec"]["metrics"]["hd95"])
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1))
    xs = np.arange(len(labels))
    yerr = [[d - l for d, l in zip(dices, lo)], [h - d for d, h in zip(dices, hi)]]
    axes[0].errorbar(xs, dices, yerr=yerr, fmt="o", ms=10, capsize=5, lw=2, color="#2563eb")
    for x, d in zip(xs, dices):
        axes[0].annotate(f"{d:.3f}", (x, d), textcoords="offset points", xytext=(0, 12),
                         ha="center", fontsize=9.5)
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylim(min(lo) - 0.06, max(hi) + 0.05)
    axes[0].set_ylabel("Dice (higher is better)")
    axes[0].set_title("Overlap: in-distribution vs external")
    axes[1].bar(xs, hd, width=0.55,
                color=["#2563eb", "#f97316", "#f59e0b"][: len(labels)])
    for x, h in zip(xs, hd):
        axes[1].annotate(f"{h:.1f}", (x, h), textcoords="offset points", xytext=(0, 4),
                         ha="center", fontsize=9.5)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_ylim(0, max(hd) * 1.18)
    axes[1].set_ylabel("HD95 (px, lower is better)")
    axes[1].set_title("Boundary error: in-distribution vs external")
    fig.suptitle("Generalization of the Kvasir-SEG-trained model (no fine-tuning)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "generalization.png", bbox_inches="tight")
    plt.close(fig)
    print("[figure] generalization.png")

    # External Dice by polyp-size group (from the per-sample table)
    per = ext[0]["per"].copy()
    per["size_group"] = pd.cut(
        per["gt_area"] * 100.0, bins=[0, 5, 15, 100],
        labels=["Small (<5%)", "Medium (5–15%)", "Large (≥15%)"], right=False,
    )
    summary = {}
    for g, sub in per.groupby("size_group", observed=True):
        glo, ghi = bootstrap_ci(sub["dice"].values)
        summary[str(g)] = {"n": int(len(sub)), "mean_dice": float(sub["dice"].mean()),
                           "ci_low": glo, "ci_high": ghi}
    (RESULTS_DIR / "external_summary.json").write_text(
        json.dumps({"dataset": "CVC-ClinicDB", "n": int(len(per)),
                    "zero_shot_dice": ext[0]["rec"]["metrics"]["dice"],
                    "by_size": summary}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("[external] by size:", json.dumps(summary, ensure_ascii=False))


def paired_tests(df: pd.DataFrame) -> None:
    """Paired per-image bootstrap of every run against the main model."""
    main = df[(df["run_name"] == "effb0_imagenet_bcedice_256") & (~df["tta"])]
    if main.empty:
        return
    main_name = main.iloc[0]["name"]
    main_per_path = PER_SAMPLE_DIR / f"{main_name}.csv"
    if not main_per_path.exists():
        return
    main_per = pd.read_csv(main_per_path)
    rows = []
    for _, r in df.iterrows():
        if r["name"] == main_name:
            continue
        p = PER_SAMPLE_DIR / f"{r['name']}.csv"
        if not p.exists():
            continue
        res = paired_bootstrap_delta(pd.read_csv(p), main_per)
        label = f"{r['label']}"
        if r["run_name"] != "effb0_imagenet_bcedice_256":
            label += f" [{r['run_name']}]"
        rows.append({"name": r["name"], "label": label, **res})
    if not rows:
        return
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "paired_tests.csv", index=False)
    lines = [
        "",
        "### Paired comparison against the main model (per-image Dice)",
        "",
        "| Model | Δ Dice vs main [95% CI] | two-sided bootstrap p |",
        "|---|---:|---:|",
    ]
    for _, r in out.iterrows():
        lines.append(
            f"| {r['label']} | {r['mean_delta']:+.4f} "
            f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {r['p_two_sided']:.3f} |"
        )
    lines.append(
        "\n*Paired bootstrap over the same 100 test images (5,000 resamples); "
        "Δ = model − main. p is a two-sided bootstrap estimate and is descriptive; "
        "the 100-image test set gives wide confidence intervals.*\n"
    )
    with open(RESULTS_DIR / "tables.md", "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


# --------------------------------------------------------------------------- #
# Figures: training curves + ablation
# --------------------------------------------------------------------------- #
def plot_training_curves(df: pd.DataFrame) -> None:
    runs = [r for r in RUN_LABELS if (RUNS_DIR / r / "history.csv").exists()]
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for i, run in enumerate(runs):
        h = pd.read_csv(RUNS_DIR / run / "history.csv")
        color = plt.get_cmap("tab10")(i)
        axes[0].plot(h["epoch"], h["val_dice"], marker="o", ms=3, lw=1.7,
                     color=color, label=RUN_LABELS[run])
        axes[1].plot(h["epoch"], h["train_loss"], lw=1.7, color=color, label=RUN_LABELS[run])
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Dice")
    axes[0].set_title("Validation Dice during training")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Training loss")
    axes[1].set_title("Training loss (definitions differ across loss ablations)")
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "training_curves.png", bbox_inches="tight")
    plt.close(fig)
    print("[figure] training_curves.png")


def _row_for(df: pd.DataFrame, run_name: str, tta: bool = False):
    sub = df[(df["run_name"] == run_name) & (df["tta"] == tta)]
    return sub.iloc[0] if len(sub) else None


def plot_ablation(df: pd.DataFrame, main_run: str) -> None:
    groups = [
        ("Pretraining", [
            (main_run, False, "ImageNet"),
            ("effb0_scratch_bcedice_256", False, "Scratch"),
        ]),
        ("Encoder", [
            ("mobilenetv2_imagenet_bcedice_256", False, "MobileNetV2"),
            ("resnet18_imagenet_bcedice_256", False, "ResNet-18"),
            (main_run, False, "EfficientNet-B0"),
        ]),
        ("Loss", [
            ("effb0_imagenet_bce_256", False, "BCE only"),
            ("effb0_imagenet_dice_256", False, "Dice only"),
            (main_run, False, "BCE + Dice"),
        ]),
    ]
    if _row_for(df, main_run, True) is not None:
        groups.append(("Inference", [
            (main_run, False, "No TTA"),
            (main_run, True, "Flip TTA"),
        ]))

    fig, ax = plt.subplots(figsize=(13.2, 4.8))
    x, ticks, ticklabels, group_centers = 0.0, [], [], []
    step, gap = 1.08, 1.0
    ymin, ymax = 1.0, 0.0
    for gname, items in groups:
        start = x
        plotted = []
        for run_name, tta, lab in items:
            row = _row_for(df, run_name, tta)
            if row is None:
                continue
            y = row["dice"]
            yerr = [[max(0.0, y - row["dice_ci_low"])], [max(0.0, row["dice_ci_high"] - y)]]
            ax.errorbar(x, y, yerr=yerr, fmt="o", ms=9, color=GROUP_COLORS[gname],
                        capsize=4, lw=1.8, zorder=3)
            ax.annotate(f"{y:.3f}", (x, row["dice_ci_high"]), textcoords="offset points", xytext=(0, 4),
                        ha="center", fontsize=8.5)
            ticks.append(x)
            ticklabels.append(lab)
            plotted.append(y)
            ymin, ymax = min(ymin, row["dice_ci_low"]), max(ymax, row["dice_ci_high"])
            x += step
        if plotted:
            group_centers.append(((start + x - step) / 2.0, gname))
        x += gap
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklabels, fontsize=9)
    for cx, gname in group_centers:
        ax.text(cx, 1.008, gname, ha="center", va="bottom", fontsize=11,
                fontweight="bold", color=GROUP_COLORS[gname])
    ax.set_ylabel("Test Dice (higher is better)")
    lo = max(0.0, np.floor((ymin - 0.06) / 0.05) * 0.05)
    ax.set_ylim(lo, 1.0)
    ax.set_title("Controlled ablations on Kvasir-SEG test set (n = 100; error bars: bootstrap 95% CI)",
                 pad=26)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ablation_dice.png", bbox_inches="tight")
    plt.close(fig)
    print("[figure] ablation_dice.png")


# --------------------------------------------------------------------------- #
# Error analysis
# --------------------------------------------------------------------------- #
def compute_image_meta(split_df: pd.DataFrame, seg_dir: Path) -> pd.DataFrame:
    rows = []
    for _, r in split_df.iterrows():
        img = np.array(Image.open(seg_dir / r["image"]).convert("RGB"), dtype=np.float32)
        gray = img.mean(axis=2)
        mask = np.array(Image.open(seg_dir / r["mask"]).convert("L")) > 127
        if mask.any():
            inside = float(gray[mask].mean())
            ring = ndimage.binary_dilation(mask, iterations=12) & ~mask
            outside = float(gray[ring].mean()) if ring.any() else inside
            contrast = abs(inside - outside) / 255.0
        else:
            contrast = float("nan")
        rows.append(
            {
                "stem": r["stem"],
                "area_pct": float(mask.mean() * 100.0),
                "brightness": float(gray.mean() / 255.0),
                "contrast": float(contrast),
                "img_width": int(r["width"]),
                "img_height": int(r["height"]),
            }
        )
    return pd.DataFrame(rows)


def _group_summary(merged: pd.DataFrame, col: str, order: list[str]) -> dict:
    out = {}
    for g in order:
        vals = merged.loc[merged[col] == g, "dice"].dropna().values
        if len(vals) == 0:
            continue
        lo, hi = bootstrap_ci(vals)
        out[str(g)] = {
            "n": int(len(vals)),
            "mean_dice": float(vals.mean()),
            "median_dice": float(np.median(vals)),
            "ci_low": lo,
            "ci_high": hi,
        }
    return out


def plot_dotgroups(ax, summary: dict, color: str, ylim=(0.5, 1.0)):
    labels = list(summary.keys())
    xs = np.arange(len(labels))
    means = [summary[k]["mean_dice"] for k in labels]
    yerr = [
        [max(0.0, summary[k]["mean_dice"] - summary[k]["ci_low"]) for k in labels],
        [max(0.0, summary[k]["ci_high"] - summary[k]["mean_dice"]) for k in labels],
    ]
    ax.errorbar(xs, means, yerr=yerr, fmt="o", ms=9, color=color, capsize=4, lw=1.8)
    for x, m, k in zip(xs, means, labels):
        ax.annotate(f"{m:.3f}\n(n={summary[k]['n']})", (x, m), textcoords="offset points",
                    xytext=(0, 12), ha="center", fontsize=8.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(ylim[0], max(ylim[1], 1.14))
    ax.set_yticks(np.arange(0.4, 1.01, 0.1))


def error_analysis(main_run: str) -> pd.DataFrame | None:
    per_path = PER_SAMPLE_DIR / f"{main_run}_test.csv"
    if not per_path.exists():
        print(f"[warn] missing {per_path}; skipping error analysis")
        return None
    ckpt = torch.load(RUNS_DIR / main_run / "best.pt", map_location="cpu")
    cfg = resolve_data_paths(ckpt["config"], PROJECT_ROOT)
    df = pd.read_csv(cfg["data"]["split_csv"])
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    meta_path = RESULTS_DIR / "test_image_meta.csv"
    if meta_path.exists():
        meta = pd.read_csv(meta_path)
    else:
        meta = compute_image_meta(test_df, Path(cfg["data"]["root"]))
        meta.to_csv(meta_path, index=False)
    per = pd.read_csv(per_path)
    merged = per.merge(meta, on="stem", how="left")
    merged["size_group"] = pd.cut(
        merged["area_pct"], bins=[0, 5, 15, 100],
        labels=["Small (<5%)", "Medium (5–15%)", "Large (≥15%)"], right=False,
    )
    merged["contrast_group"] = pd.qcut(
        merged["contrast"], 3, labels=["Low contrast", "Mid contrast", "High contrast"]
    )
    merged.to_csv(RESULTS_DIR / f"error_analysis_samples_{main_run}.csv", index=False)

    size_summary = _group_summary(
        merged, "size_group", ["Small (<5%)", "Medium (5–15%)", "Large (≥15%)"]
    )
    contrast_summary = _group_summary(
        merged, "contrast_group", ["Low contrast", "Mid contrast", "High contrast"]
    )
    corr = {}
    for col in ["area_pct", "contrast", "brightness"]:
        sub = merged[[col, "dice"]].dropna()
        rho, p = stats.spearmanr(sub[col], sub["dice"])
        corr[col] = {"spearman_rho": float(rho), "p_value": float(p), "n": int(len(sub))}
    failures = {
        "n_dice_lt_0.5": int((merged["dice"] < 0.5).sum()),
        "n_dice_lt_0.7": int((merged["dice"] < 0.7).sum()),
        "n_zero_prediction": int((merged["pred_area"] == 0).sum()),
        "worst5": merged.nsmallest(5, "dice")[["stem", "dice", "area_pct", "contrast"]].to_dict("records"),
        "best5": merged.nlargest(5, "dice")[["stem", "dice", "area_pct", "contrast"]].to_dict("records"),
    }
    summary = {
        "run": main_run,
        "by_size": size_summary,
        "by_contrast": contrast_summary,
        "correlations": corr,
        "failures": failures,
    }
    (RESULTS_DIR / "error_analysis.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    plot_dotgroups(axes[0], size_summary, "#2563eb", ylim=(0.4, 1.0))
    axes[0].set_title("Dice by polyp size (area % of image)")
    axes[0].set_ylabel("Test Dice")
    plot_dotgroups(axes[1], contrast_summary, "#0d9488", ylim=(0.4, 1.0))
    axes[1].set_title("Dice by polyp–background contrast (tertiles)")
    sub = merged.dropna(subset=["area_pct", "dice"])
    axes[2].scatter(sub["area_pct"], sub["dice"], s=22, alpha=0.7, color="#d97706")
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Polyp area (% of image, log scale)")
    axes[2].set_ylabel("Test Dice")
    axes[2].set_title(
        f"Dice vs polyp area (Spearman ρ = {corr['area_pct']['spearman_rho']:.2f})"
    )
    fig.suptitle(f"Error analysis — {RUN_LABELS.get(main_run, main_run)}", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "error_analysis.png", bbox_inches="tight")
    plt.close(fig)
    print("[figure] error_analysis.png")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return merged


# --------------------------------------------------------------------------- #
# Qualitative examples + threshold sensitivity (needs a forward pass)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict_test_probs(run_name: str):
    ckpt = torch.load(RUNS_DIR / run_name / "best.pt", map_location="cpu")
    cfg = resolve_data_paths(ckpt["config"], PROJECT_ROOT)
    mcfg = cfg["model"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(
        arch=mcfg.get("arch", "Unet"), encoder=mcfg["encoder"], encoder_weights=None,
        in_channels=mcfg.get("in_channels", 3), classes=mcfg.get("classes", 1),
    )
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    df = pd.read_csv(cfg["data"]["split_csv"])
    split_df = df[df["split"] == "test"].reset_index(drop=True)
    ds = PolypDataset(split_df, cfg["data"]["root"], cfg["data"]["image_size"], train=False)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    preds = {}
    for batch in loader:
        probs = predict_probs(model, batch["image"].to(device), tta=False).float().cpu().numpy()
        for stem, p in zip(batch["stem"], probs):
            preds[stem] = p[0]
    return preds, split_df, cfg


def _overlay(img: np.ndarray, mask: np.ndarray, color, alpha=0.42) -> np.ndarray:
    out = img.astype(np.float32).copy()
    m = mask.astype(bool)
    out[m] = (1 - alpha) * out[m] + alpha * np.array(color, dtype=np.float32)
    return out.clip(0, 255).astype(np.uint8)


def qualitative_and_threshold(main_run: str, merged: pd.DataFrame | None) -> None:
    if not (RUNS_DIR / main_run / "best.pt").exists():
        return
    preds, split_df, cfg = predict_test_probs(main_run)
    seg_dir = Path(cfg["data"]["root"])
    size = int(cfg["data"]["image_size"])
    records = []
    for _, row in split_df.iterrows():
        img = np.array(
            Image.open(seg_dir / row["image"]).convert("RGB").resize((size, size), Image.BILINEAR)
        )
        gt = np.array(
            Image.open(seg_dir / row["mask"]).convert("L").resize((size, size), Image.NEAREST)
        ) > 127
        prob = preds[row["stem"]]
        pred = prob >= 0.5
        tp = int(np.logical_and(pred, gt).sum())
        fp = int(np.logical_and(pred, ~gt).sum())
        fn = int(np.logical_and(~pred, gt).sum())
        dice = (2 * tp + 1e-7) / (2 * tp + fp + fn + 1e-7)
        records.append({"stem": row["stem"], "dice": float(dice), "image": img, "gt": gt,
                        "prob": prob, "pred": pred})
    records.sort(key=lambda r: r["dice"])
    picks = [("worst", r) for r in records[:3]] + [("best", r) for r in reversed(records[-3:])]
    fig, axes = plt.subplots(len(picks), 4, figsize=(13.2, 3.15 * len(picks)))
    for i, (tag, r) in enumerate(picks):
        img, gt, pred = r["image"], r["gt"], r["pred"]
        err = np.zeros((*gt.shape, 3), dtype=np.uint8)
        err[np.logical_and(pred, ~gt)] = (235, 70, 70)    # false positive
        err[np.logical_and(~pred, gt)] = (60, 120, 255)   # false negative
        err[np.logical_and(pred, gt)] = (215, 215, 215)   # true positive
        axes[i, 0].imshow(img)
        axes[i, 1].imshow(_overlay(img, gt, (40, 220, 120)))
        axes[i, 2].imshow(_overlay(img, pred, (255, 60, 60)))
        axes[i, 3].imshow(err)
        axes[i, 0].set_ylabel(f"{tag}\nDice {r['dice']:.3f}", fontsize=9.5)
        for c in range(4):
            axes[i, c].set_xticks([])
            axes[i, c].set_yticks([])
            axes[i, c].grid(False)
        if i == 0:
            titles = ["Image", "Ground truth (green)", "Prediction (red)",
                      "Error map: TP grey, FP red, FN blue"]
            for c, t in enumerate(titles):
                axes[i, c].set_title(t, fontsize=10.5)
    fig.suptitle(f"Qualitative test examples — {RUN_LABELS.get(main_run, main_run)}",
                 fontsize=13, y=0.997)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "qualitative_best_worst.png", bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(
        [{"tag": tag, "stem": r["stem"], "dice": r["dice"]} for tag, r in picks]
    ).to_csv(RESULTS_DIR / "qualitative_cases.csv", index=False)
    print("[figure] qualitative_best_worst.png")

    # Threshold sensitivity
    thresholds = np.round(np.arange(0.10, 0.951, 0.05), 2)
    curves = []
    for t in thresholds:
        dices = []
        for r in records:
            pred = r["prob"] >= t
            gt = r["gt"]
            tp = int(np.logical_and(pred, gt).sum())
            fp = int(np.logical_and(pred, ~gt).sum())
            fn = int(np.logical_and(~pred, gt).sum())
            dices.append((2 * tp + 1e-7) / (2 * tp + fp + fn + 1e-7))
        curves.append(float(np.mean(dices)))
    best_i = int(np.argmax(curves))
    sens = {
        "thresholds": [float(t) for t in thresholds],
        "mean_dice": curves,
        "best_threshold": float(thresholds[best_i]),
        "best_mean_dice": float(curves[best_i]),
        "dice_at_0.5": float(curves[int(np.argmin(np.abs(thresholds - 0.5)))]),
    }
    (RESULTS_DIR / "threshold_sensitivity.json").write_text(
        json.dumps(sens, indent=2), encoding="utf-8"
    )
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(thresholds, curves, marker="o", ms=4, color="#2563eb")
    ax.axvline(0.5, color="#ef4444", ls="--", lw=1.2, label="default t = 0.5")
    ax.axvline(thresholds[best_i], color="#10b981", ls=":", lw=1.4,
               label=f"best t = {thresholds[best_i]:.2f} (Dice {curves[best_i]:.3f})")
    ax.set_xlabel("Probability threshold")
    ax.set_ylabel("Mean test Dice")
    ax.set_title("Threshold sensitivity on the test set (post-hoc analysis)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "threshold_sensitivity.png", bbox_inches="tight")
    plt.close(fig)
    print("[figure] threshold_sensitivity.png | best threshold", sens["best_threshold"], sens["best_mean_dice"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--main-run", default="effb0_imagenet_bcedice_256")
    args = p.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = load_eval_table()
    if df.empty:
        raise SystemExit("No *_test_metrics.json found; run evaluate.py first.")
    df["label"] = [pretty_label(r) for _, r in df.iterrows()]
    # Preferred row order: main first, then ablations, TTA last.
    order = [
        args.main_run + "_test",
        "effb0_scratch_bcedice_256_test",
        "resnet18_imagenet_bcedice_256_test",
        "mobilenetv2_imagenet_bcedice_256_test",
        "effb0_imagenet_bce_256_test",
        "effb0_imagenet_dice_256_test",
        args.main_run + "_test_tta",
    ]
    df["order"] = df["name"].map({n: i for i, n in enumerate(order)}).fillna(99)
    df = df.sort_values(["order", "name"]).drop(columns=["order"]).reset_index(drop=True)
    df.to_csv(RESULTS_DIR / "metrics_table.csv", index=False)
    write_markdown_tables(df)
    write_generalization(df)
    paired_tests(df)
    plot_training_curves(df)
    plot_ablation(df, args.main_run)
    merged = error_analysis(args.main_run)
    qualitative_and_threshold(args.main_run, merged)


if __name__ == "__main__":
    main()
