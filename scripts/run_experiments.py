"""Run the full ablation suite (training + test evaluation) sequentially.

Usage:
    python scripts/run_experiments.py                      # skip finished runs
    python scripts/run_experiments.py --force              # retrain everything
    python scripts/run_experiments.py --include-extra      # also 352x352 run
    python scripts/run_experiments.py --seeds 123 2024     # extra seeds for main
    python scripts/run_experiments.py --only baseline_effb0 ablation_loss_bce
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS = {
    "baseline_effb0": "configs/baseline_effb0.yaml",
    "ablation_scratch_effb0": "configs/ablation_scratch_effb0.yaml",
    "ablation_encoder_resnet18": "configs/ablation_encoder_resnet18.yaml",
    "ablation_encoder_mobilenetv2": "configs/ablation_encoder_mobilenetv2.yaml",
    "ablation_loss_bce": "configs/ablation_loss_bce.yaml",
    "ablation_loss_dice": "configs/ablation_loss_dice.yaml",
    "extra_effb0_352": "configs/extra_effb0_352.yaml",
}


def run(cmd: list[str]) -> None:
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)


def read_name(cfg_key: str) -> str:
    cfg = yaml.safe_load((PROJECT_ROOT / CONFIGS[cfg_key]).read_text(encoding="utf-8"))
    return cfg["run_name"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", default=None, choices=list(CONFIGS))
    p.add_argument("--force", action="store_true")
    p.add_argument("--include-extra", action="store_true")
    p.add_argument("--seeds", nargs="*", type=int, default=[])
    p.add_argument("--no-tta", action="store_true")
    args = p.parse_args()

    py = sys.executable
    keys = args.only
    if keys is None:
        keys = [k for k in CONFIGS if k != "extra_effb0_352"]
        if args.include_extra:
            keys.append("extra_effb0_352")

    t0 = time.time()
    for key in keys:
        name = read_name(key)
        best = PROJECT_ROOT / "runs" / name / "best.pt"
        if args.force or not best.exists():
            run([py, "train.py", "--config", CONFIGS[key]])
        else:
            print(f"[skip train] {name} (best.pt exists)")
        metrics = PROJECT_ROOT / "results" / f"{name}_test_metrics.json"
        if args.force or not metrics.exists():
            run([py, "evaluate.py", "--checkpoint", f"runs/{name}/best.pt", "--split", "test"])
        else:
            print(f"[skip eval ] {name}")

    main_name = read_name("baseline_effb0")
    tta_metrics = PROJECT_ROOT / "results" / f"{main_name}_test_tta_metrics.json"
    if not args.no_tta and (args.force or not tta_metrics.exists()):
        run([py, "evaluate.py", "--checkpoint", f"runs/{main_name}/best.pt",
             "--split", "test", "--tta"])

    for seed in args.seeds:
        name = f"{main_name}_seed{seed}"
        best = PROJECT_ROOT / "runs" / name / "best.pt"
        if args.force or not best.exists():
            run([py, "train.py", "--config", CONFIGS["baseline_effb0"],
                 "--seed", str(seed), "--name", name])
        metrics = PROJECT_ROOT / "results" / f"{name}_test_metrics.json"
        if args.force or not metrics.exists():
            run([py, "evaluate.py", "--checkpoint", f"runs/{name}/best.pt", "--split", "test"])
    print(f"\n[done] experiments finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

