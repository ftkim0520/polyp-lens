"""Download Kvasir-SEG, verify image/mask pairs, build splits and EDA figures.

Usage:
    python prepare_data.py                 # download (if needed) + split + EDA
    python prepare_data.py --skip-download # reuse existing data/
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedKFold, train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent
REPO_ID = "berkaytrhn/kvasir-seg"
HF_URL = "https://huggingface.co/datasets/berkaytrhn/kvasir-seg"
DATA_DIR = PROJECT_ROOT / "data" / "kvasir-seg"
SEG_DIR = DATA_DIR / "Kvasir-SEG"
SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
FIG_DIR = PROJECT_ROOT / "docs" / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"
SEED = 42
MASK_THRESHOLD = 127
ENDPOINTS = ["https://huggingface.co", "https://hf-mirror.com"]
MAX_WORKERS = 8


def _get_json(url: str, timeout: int = 30) -> tuple[list, str | None]:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data, resp.headers.get("Link")


def _list_files(endpoint: str, path: str = "Kvasir-SEG") -> list[str]:
    """List files under ``path`` via the Hugging Face tree API (paginated)."""
    files: list[str] = []
    url = (
        f"{endpoint}/api/datasets/{REPO_ID}/tree/main/{path}"
        "?recursive=true&limit=1000"
    )
    while url:
        entries, link = _get_json(url)
        files.extend(e["path"] for e in entries if e.get("type") == "file")
        url = None
        if link:
            for part in link.split(","):
                if 'rel="next"' in part:
                    url = part.split(";")[0].strip().strip("<>")
    return sorted(set(files))


def _fetch_file(path: str, dest: Path, size: int | None = None) -> tuple[str, bool]:
    """Download one repo file trying each endpoint; returns (path, ok)."""
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return path, True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for endpoint in ENDPOINTS:
        url = f"{endpoint}/datasets/{REPO_ID}/resolve/main/{path}"
        for attempt in range(2):
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "Mozilla/5.0"}
                )
                with urllib.request.urlopen(req, timeout=45) as resp, open(tmp, "wb") as f:
                    while True:
                        chunk = resp.read(1 << 16)
                        if not chunk:
                            break
                        f.write(chunk)
                os.replace(tmp, dest)
                return path, True
            except Exception as exc:
                last_err = exc
                time.sleep(0.5)
    print(f"[warn] failed {path}: {type(last_err).__name__}: {last_err}")
    return path, False


def urllib_download(data_dir: Path) -> None:
    """Pure-stdlib downloader (works when the Hub client's TLS stack is blocked)."""
    files: list[str] = []
    last_err: Exception | None = None
    for endpoint in ENDPOINTS:
        try:
            files = _list_files(endpoint)
            if files:
                break
        except Exception as exc:
            last_err = exc
    if not files:
        raise RuntimeError(f"Could not list dataset files: {last_err}")
    wanted = [f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    extra = [f for f in files if f.endswith((".json", ".md"))]
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] {len(wanted)} image/mask files + {len(extra)} metadata files "
          f"from {HF_URL} -> {data_dir}", flush=True)
    ok = 0
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [
            pool.submit(_fetch_file, rel, data_dir / rel) for rel in wanted + extra
        ]
        for i, fut in enumerate(as_completed(futures), 1):
            rel, success = fut.result()
            if success:
                ok += 1
            else:
                failures.append(rel)
            if i % 250 == 0 or i == len(futures):
                print(f"[download] {i}/{len(futures)} finished ({ok} ok, "
                      f"{len(failures)} failed)", flush=True)
    if failures:
        raise SystemExit(
            f"{len(failures)} files failed to download, e.g. {failures[:3]}. "
            "Re-run prepare_data.py (already-downloaded files are skipped)."
        )


def hub_download(data_dir: Path) -> None:
    from huggingface_hub import snapshot_download

    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] {HF_URL} -> {data_dir}", flush=True)
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(data_dir),
        allow_patterns=["Kvasir-SEG/**", "README.md"],
    )


def download(data_dir: Path, method: str = "auto") -> None:
    if method in ("auto", "hub"):
        try:
            hub_download(data_dir)
            return
        except Exception as exc:
            print(f"[warn] hub download failed ({type(exc).__name__}: {exc}); "
                  "falling back to urllib", flush=True)
            if method == "hub":
                raise
    urllib_download(data_dir)


def build_metadata(seg_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    img_dir, mask_dir = seg_dir / "images", seg_dir / "masks"
    exts = {".jpg", ".jpeg", ".png"}
    img_paths = {p.stem: p for p in sorted(img_dir.iterdir()) if p.suffix.lower() in exts}
    mask_paths = {p.stem: p for p in sorted(mask_dir.iterdir()) if p.suffix.lower() in exts}
    only_img = sorted(set(img_paths) - set(mask_paths))
    only_mask = sorted(set(mask_paths) - set(img_paths))
    if only_img or only_mask:
        raise SystemExit(
            f"Unpaired files: {len(only_img)} images without mask, "
            f"{len(only_mask)} masks without image"
        )
    rows, size_mismatch = [], []
    for stem in sorted(img_paths):
        with Image.open(img_paths[stem]) as im:
            w, h = im.size
        with Image.open(mask_paths[stem]) as mk:
            mw, mh = mk.size
            m = np.array(mk.convert("L"))
        if (w, h) != (mw, mh):
            size_mismatch.append(stem)
        rows.append(
            {
                "stem": stem,
                "image": f"images/{img_paths[stem].name}",
                "mask": f"masks/{mask_paths[stem].name}",
                "width": w,
                "height": h,
                "area_frac": float((m > MASK_THRESHOLD).mean()),
                "mask_unique_values": int(len(np.unique(m))),
            }
        )
    return pd.DataFrame(rows), size_mismatch


def make_split(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """80/10/10 stratified by polyp area decile; 5-fold IDs for optional CV."""
    df = df.sort_values("stem").reset_index(drop=True)
    bins = pd.qcut(df["area_frac"], q=10, labels=False, duplicates="drop")
    idx = np.arange(len(df))
    train_val_idx, test_idx = train_test_split(
        idx, test_size=0.10, random_state=seed, stratify=bins
    )
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=1 / 9, random_state=seed, stratify=bins[train_val_idx]
    )
    split = pd.Series(index=idx, dtype=object)
    split.iloc[train_idx] = "train"
    split.iloc[val_idx] = "val"
    split.iloc[test_idx] = "test"
    df["split"] = split.values
    folds = np.zeros(len(df), dtype=int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (_, val_part) in enumerate(skf.split(idx, bins)):
        folds[val_part] = fold
    df["fold"] = folds
    return df


def mask_overlay(
    image: np.ndarray, mask: np.ndarray, color=(255, 60, 60), alpha: float = 0.45
) -> np.ndarray:
    out = image.astype(np.float32).copy()
    m = mask.astype(bool)
    c = np.array(color, dtype=np.float32)
    out[m] = (1 - alpha) * out[m] + alpha * c
    return out.clip(0, 255).astype(np.uint8)


def make_eda_figures(df: pd.DataFrame, seg_dir: Path, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    # --- qualitative grid, spread across polyp sizes -------------------------
    quantiles = [0.05, 0.20, 0.40, 0.60, 0.80, 0.95]
    chosen = []
    for q in quantiles:
        target = df["area_frac"].quantile(q)
        row = df.iloc[(df["area_frac"] - target).abs().argmin()]
        if row["stem"] not in [c["stem"] for c in chosen]:
            chosen.append(row)
    fig, axes = plt.subplots(len(chosen), 3, figsize=(10.5, 3.1 * len(chosen)))
    for r, row in enumerate(chosen):
        img = np.array(Image.open(seg_dir / row["image"]).convert("RGB"))
        m = np.array(Image.open(seg_dir / row["mask"]).convert("L")) > MASK_THRESHOLD
        axes[r, 0].imshow(img)
        axes[r, 0].set_ylabel(f"area {row['area_frac'] * 100:.1f}%", fontsize=10)
        axes[r, 1].imshow(m, cmap="gray", vmin=0, vmax=1)
        axes[r, 2].imshow(mask_overlay(img, m))
        for c in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
        if r == 0:
            axes[r, 0].set_title("Endoscopy image", fontsize=12)
            axes[r, 1].set_title("Ground-truth mask", fontsize=12)
            axes[r, 2].set_title("Mask overlay", fontsize=12)
    fig.suptitle(
        "Kvasir-SEG: six examples spanning small to large polyps", fontsize=14, y=0.995
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_samples.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # --- distributions --------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(df["area_frac"] * 100, bins=40, color="#3b82f6", edgecolor="white")
    axes[0].axvline(df["area_frac"].median() * 100, color="#ef4444", ls="--",
                    label=f"median {df['area_frac'].median() * 100:.1f}%")
    axes[0].axvline(df["area_frac"].mean() * 100, color="#f59e0b", ls="-.",
                    label=f"mean {df['area_frac'].mean() * 100:.1f}%")
    axes[0].set_xlabel("Polyp area as % of image")
    axes[0].set_ylabel("Number of images")
    axes[0].set_title("Mask area distribution")
    axes[0].legend()
    axes[1].scatter(df["width"], df["height"], s=10, alpha=0.5, color="#10b981")
    axes[1].set_xlabel("Image width (px)")
    axes[1].set_ylabel("Image height (px)")
    axes[1].set_title("Image resolution (variable-size inputs)")
    fig.suptitle("Kvasir-SEG dataset statistics (n = %d)" % len(df), fontsize=13)
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_distributions.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--method", choices=["auto", "hub", "urllib"], default="auto")
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()

    if not args.skip_download:
        download(DATA_DIR, args.method)
    if not (SEG_DIR / "images").exists():
        raise SystemExit(f"Dataset not found at {SEG_DIR}; run without --skip-download")

    df, size_mismatch = build_metadata(SEG_DIR)
    print(f"[verify] {len(df)} image/mask pairs; "
          f"{len(size_mismatch)} size mismatches")
    if size_mismatch:
        print("[verify] size-mismatched stems:", size_mismatch[:5])
    empty_masks = int((df["area_frac"] == 0).sum())
    print(f"[verify] empty masks (area == 0): {empty_masks}")

    split_df = make_split(df, args.seed)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    split_path = SPLIT_DIR / f"split_seed{args.seed}.csv"
    out_cols = [
        "stem", "image", "mask", "width", "height", "area_frac",
        "mask_unique_values", "split", "fold",
    ]
    split_df[out_cols].to_csv(split_path, index=False)
    counts = split_df["split"].value_counts().to_dict()
    print(f"[split] {counts} -> {split_path}")

    make_eda_figures(split_df, SEG_DIR, FIG_DIR)
    top_res = (
        split_df.groupby(["width", "height"]).size().sort_values(ascending=False).head(5)
    )
    stats = {
        "n_pairs": int(len(split_df)),
        "empty_masks": empty_masks,
        "size_mismatches": size_mismatch,
        "width": {k: float(v) for k, v in split_df["width"].describe().items()},
        "height": {k: float(v) for k, v in split_df["height"].describe().items()},
        "area_pct": {
            k: float(v) for k, v in (split_df["area_frac"] * 100).describe().items()
        },
        "split_counts": {k: int(v) for k, v in counts.items()},
        "top_resolutions": {f"{w}x{h}": int(n) for (w, h), n in top_res.items()},
        "seed": args.seed,
        "source": HF_URL,
        "license": "Kvasir-SEG research and educational use license (see README)",
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "eda_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, indent=2))
    print(f"[eda] figures -> {FIG_DIR}")


if __name__ == "__main__":
    main()
