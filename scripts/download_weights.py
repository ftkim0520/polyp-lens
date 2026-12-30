"""Pre-download ImageNet encoder weights used by the project (offline mirror).

Run with any Python that can reach huggingface.co / hf-mirror.com:
    python scripts/download_weights.py

Files land in ``weights/<org>--<repo>/{config.json,model.safetensors}`` and are
picked up automatically by ``polyp_lens.models``.
"""

from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = PROJECT_ROOT / "weights"
ENDPOINTS = ["https://huggingface.co", "https://hf-mirror.com"]

# encoder name -> (repo_id, revision) as defined by segmentation-models-pytorch
ENCODER_WEIGHTS = {
    "efficientnet-b0": ("smp-hub/efficientnet-b0.imagenet",
                        "1bbe7ecc1d5ea1d2058de1a2db063b8701aff314"),
    "resnet18": ("smp-hub/resnet18.imagenet",
                 "3f2325ff978283d47aa6a1d6878ca20565622683"),
    "mobilenet_v2": ("smp-hub/mobilenet_v2.imagenet",
                     "e67aa804e17f7b404b629127eabbd224c4e0690b"),
}
FILES = ["config.json", "model.safetensors"]


def fetch(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
        while True:
            chunk = resp.read(1 << 18)
            if not chunk:
                break
            f.write(chunk)


def main() -> None:
    for encoder, (repo_id, revision) in ENCODER_WEIGHTS.items():
        out_dir = WEIGHTS_DIR / repo_id.replace("/", "--")
        out_dir.mkdir(parents=True, exist_ok=True)
        for filename in FILES:
            dest = out_dir / filename
            if dest.exists() and dest.stat().st_size > 0:
                print(f"[skip] {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
                continue
            ok = False
            for endpoint in ENDPOINTS:
                url = f"{endpoint}/{repo_id}/resolve/{revision}/{filename}"
                try:
                    print(f"[get ] {url}")
                    fetch(url, dest)
                    ok = True
                    break
                except Exception as exc:
                    print(f"[warn] {type(exc).__name__}: {exc}")
                    time.sleep(1)
            if not ok:
                print(f"[FAIL] {encoder}: {filename}")
                sys.exit(1)
            print(f"[ok  ] {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

