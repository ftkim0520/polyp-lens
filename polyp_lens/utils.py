"""Shared helpers: seeding, config loading, small IO utilities."""

from __future__ import annotations

import json
import os
import random
import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch and prefer deterministic cuDNN kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Give each DataLoader worker a deterministic, different seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_yaml(path: str | os.PathLike) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(obj: Any, path: str | os.PathLike) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_data_paths(cfg: dict[str, Any], base_dir: str | os.PathLike) -> dict[str, Any]:
    """Return a copy of ``cfg`` with data paths anchored at ``base_dir``."""
    cfg = copy.deepcopy(cfg)
    base = Path(base_dir)
    for key in ("root", "split_csv"):
        p = Path(cfg["data"][key])
        if not p.is_absolute():
            cfg["data"][key] = str((base / p).resolve())
    return cfg
