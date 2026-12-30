"""Model factory and inference helpers."""

from __future__ import annotations

import os
from pathlib import Path

import torch

import segmentation_models_pytorch as smp
import segmentation_models_pytorch.encoders as _smp_encoders

ARCHS = {
    "Unet": smp.Unet,
    "UnetPlusPlus": smp.UnetPlusPlus,
    "DeepLabV3Plus": smp.DeepLabV3Plus,
}

WEIGHTS_DIR = Path(
    os.environ.get("POLYP_LENS_WEIGHTS_DIR", Path(__file__).resolve().parent.parent / "weights")
)


def _local_first_hf_hub_download(repo_id, filename, revision=None, **kwargs):
    """Use pre-downloaded encoder weights in ``weights/`` when present.

    ``segmentation-models-pytorch`` fetches ImageNet weights via
    ``hf_hub_download``. In restricted networks the Hub client can fail even when
    plain HTTPS works, so ``scripts/download_weights.py`` can populate a local
    mirror (``weights/<org>--<repo>/<file>``) and this hook resolves it offline.
    """
    local_file = WEIGHTS_DIR / repo_id.replace("/", "--") / filename
    if local_file.exists():
        return str(local_file)
    return _orig_hf_hub_download(repo_id, filename, revision=revision, **kwargs)


if not getattr(_smp_encoders, "_polyp_lens_patched", False):
    _orig_hf_hub_download = _smp_encoders.hf_hub_download
    _smp_encoders.hf_hub_download = _local_first_hf_hub_download
    _smp_encoders._polyp_lens_patched = True


def build_model(
    arch: str = "Unet",
    encoder: str = "efficientnet-b0",
    encoder_weights: str | None = "imagenet",
    in_channels: int = 3,
    classes: int = 1,
) -> torch.nn.Module:
    if arch not in ARCHS:
        raise ValueError(f"Unknown arch {arch!r}; choose from {sorted(ARCHS)}")
    return ARCHS[arch](
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
    )


@torch.no_grad()
def predict_probs(
    model: torch.nn.Module, images: torch.Tensor, tta: bool = False
) -> torch.Tensor:
    """Return sigmoid probabilities. With ``tta`` average over identity + 3 flips."""
    probs = torch.sigmoid(model(images))
    if not tta:
        return probs
    for dims in ([3], [2], [2, 3]):
        flipped = model(torch.flip(images, dims=dims))
        probs = probs + torch.sigmoid(torch.flip(flipped, dims=dims))
    return probs / 4.0
