"""Download CVC-ClinicDB (external validation set, 612 frames) and build its CSV.

Usage (run with a Python whose TLS stack can reach huggingface.co / hf-mirror.com):
    python prepare_external.py

The dataset is used ONLY for zero-shot evaluation of models trained on
Kvasir-SEG; it is never used for training or model selection.
"""

from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
REPO_ID = "berkaytrhn/cvc-clinicdb"
HF_URL = "https://huggingface.co/datasets/berkaytrhn/cvc-clinicdb"
ENDPOINTS = ["https://huggingface.co", "https://hf-mirror.com"]
DATA_DIR = PROJECT_ROOT / "data" / "cvc-clinicdb"
SEG_DIR = DATA_DIR / "CVC-ClinicDB"
SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
MAX_WORKERS = 8


def _get_json(url: str, timeout: int = 30):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8")), resp.headers.get("Link")


def list_files(endpoint: str) -> list[str]:
    files: list[str] = []
    url = f"{endpoint}/api/datasets/{REPO_ID}/tree/main?recursive=true&limit=1000"
    while url:
        entries, link = _get_json(url)
        files.extend(e["path"] for e in entries if e.get("type") == "file")
        url = None
        if link:
            for part in link.split(","):
                if 'rel="next"' in part:
                    url = part.split(";")[0].strip().strip("<>")
    return sorted(set(files))


def fetch_file(path: str, dest: Path, size: int | None = None) -> tuple[str, bool]:
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return path, True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    quoted = urllib.parse.quote(path, safe="/")
    last_err: Exception | None = None
    for endpoint in ENDPOINTS:
        url = f"{endpoint}/datasets/{REPO_ID}/resolve/main/{quoted}"
        for _ in range(2):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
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


def main() -> None:
    files: list[str] = []
    last_err: Exception | None = None
    for endpoint in ENDPOINTS:
        try:
            files = list_files(endpoint)
            if files:
                break
        except Exception as exc:
            last_err = exc
    if not files:
        raise SystemExit(f"Could not list files: {last_err}")
    wanted = [f for f in files if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    extra = [f for f in files if f.endswith((".csv", ".md"))]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[download] {len(wanted)} image/mask files + {len(extra)} metadata files "
          f"from {HF_URL}", flush=True)
    ok, failed = 0, []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(fetch_file, rel, DATA_DIR / rel) for rel in wanted + extra]
        for i, fut in enumerate(as_completed(futures), 1):
            rel, success = fut.result()
            ok += int(success)
            if not success:
                failed.append(rel)
            if i % 200 == 0 or i == len(futures):
                print(f"[download] {i}/{len(futures)} finished ({ok} ok, {len(failed)} failed)",
                      flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} files failed, e.g. {failed[:3]}; re-run to resume.")

    img_dir, mask_dir = SEG_DIR / "Original", SEG_DIR / "Ground Truth"
    imgs = {p.stem: p for p in sorted(img_dir.glob("*.png"))}
    masks = {p.stem: p for p in sorted(mask_dir.glob("*.png"))}
    if set(imgs) != set(masks):
        raise SystemExit("Unpaired CVC-ClinicDB files")
    meta = pd.read_csv(DATA_DIR / "metadata.csv") if (DATA_DIR / "metadata.csv").exists() else None
    seq_map = {}
    if meta is not None and {"frame_id", "sequence_id"}.issubset(meta.columns):
        seq_map = {str(r["frame_id"]): int(r["sequence_id"]) for _, r in meta.iterrows()}
    rows = []
    for stem in sorted(imgs, key=lambda s: (len(s), s)):
        with Image.open(imgs[stem]) as im:
            w, h = im.size
        with Image.open(masks[stem]) as mk:
            m = np.array(mk.convert("L"))
        rows.append(
            {
                "stem": stem,
                "image": f"Original/{imgs[stem].name}",
                "mask": f"Ground Truth/{masks[stem].name}",
                "width": w,
                "height": h,
                "area_frac": float((m > 127).mean()),
                "sequence_id": seq_map.get(stem, -1),
                "split": "test",
            }
        )
    df = pd.DataFrame(rows)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    out = SPLIT_DIR / "cvc_clinicdb.csv"
    df.to_csv(out, index=False)
    print(f"[verify] {len(df)} pairs | resolutions: "
          f"{df.groupby(['width', 'height']).size().to_dict()}")
    print(f"[verify] empty masks: {int((df['area_frac'] == 0).sum())} | "
          f"area % median {df['area_frac'].median() * 100:.1f} | "
          f"sequences: {df['sequence_id'].nunique()}")
    print(f"[csv] {out}")


if __name__ == "__main__":
    main()

