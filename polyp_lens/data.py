"""Dataset, transforms and DataLoader helpers for Kvasir-SEG."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import albumentations as A
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .utils import seed_worker

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(image_size: int, train: bool) -> A.Compose:
    """Albumentations pipeline.

    Train: geometric + photometric augmentation.
    Val/Test: resize + ImageNet normalisation only (deterministic).
    Masks are binarised before augmentation and cropped/flipped with the image.
    """
    if train:
        return A.Compose(
            [
                A.RandomResizedCrop(
                    size=(image_size, image_size),
                    scale=(0.8, 1.0),
                    ratio=(0.9, 1.1),
                    p=0.3,
                ),
                A.Resize(image_size, image_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.RandomBrightnessContrast(
                    brightness_limit=0.2, contrast_limit=0.2, p=0.3
                ),
                A.GaussianBlur(blur_limit=(3, 5), p=0.2),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ]
        )
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


class PolypDataset(Dataset):
    """Returns ``{"image": float32[3,H,W], "mask": float32[1,H,W], "stem": str}``."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        root: str | Path,
        image_size: int = 256,
        train: bool = False,
    ) -> None:
        self.df = dataframe.reset_index(drop=True)
        self.root = Path(root)
        self.train = train
        self.transform = build_transforms(image_size, train)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        image = np.array(Image.open(self.root / row["image"]).convert("RGB"))
        mask = np.array(Image.open(self.root / row["mask"]).convert("L"))
        # Masks are grayscale JPEGs with soft edges; 127 is a clean binarisation.
        mask = (mask > 127).astype(np.float32)

        out = self.transform(image=image, mask=mask)
        image_t = out["image"]
        mask_t = out["mask"]
        if mask_t.ndim == 2:
            mask_t = mask_t.unsqueeze(0)
        mask_t = mask_t.float()
        if mask_t.max() > 1.0:
            mask_t = mask_t / 255.0
        return {"image": image_t, "mask": mask_t, "stem": str(row["stem"])}


def build_dataloaders(
    cfg: dict[str, Any],
    device: torch.device,
) -> tuple[DataLoader, DataLoader, pd.DataFrame]:
    """Build train/val loaders from the split CSV referenced by ``cfg``."""
    data_cfg = cfg["data"]
    df = pd.read_csv(data_cfg["split_csv"])
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]

    train_ds = PolypDataset(
        train_df, data_cfg["root"], data_cfg["image_size"], train=True
    )
    val_ds = PolypDataset(
        val_df, data_cfg["root"], data_cfg["image_size"], train=False
    )

    nw = int(data_cfg.get("num_workers", 4))
    pin = device.type == "cuda"
    g = torch.Generator()
    g.manual_seed(int(cfg.get("seed", 42)))
    common = dict(
        num_workers=nw,
        pin_memory=pin,
        worker_init_fn=seed_worker if nw > 0 else None,
        persistent_workers=nw > 0,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=int(data_cfg["batch_size"]),
        shuffle=True,
        generator=g,
        drop_last=False,
        **common,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(data_cfg.get("eval_batch_size", 16)),
        shuffle=False,
        **common,
    )
    return train_loader, val_loader, df
