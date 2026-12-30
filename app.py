"""PolypLens interactive demo (Gradio).

Usage:
    python app.py --checkpoint runs/effb0_imagenet_bcedice_256/best.pt --port 7860

Then open http://127.0.0.1:7860 in a browser.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image, ImageOps

from polyp_lens.data import IMAGENET_MEAN, IMAGENET_STD
from polyp_lens.models import build_model, predict_probs

PROJECT_ROOT = Path(__file__).resolve().parent

_STATE: dict = {}


def load_checkpoint(path: str | Path) -> tuple[dict, dict]:
    ckpt = torch.load(path, map_location="cpu")
    cfg = ckpt["config"]
    mcfg = cfg["model"]
    model = build_model(
        arch=mcfg.get("arch", "Unet"),
        encoder=mcfg["encoder"],
        encoder_weights=None,
        in_channels=mcfg.get("in_channels", 3),
        classes=mcfg.get("classes", 1),
    )
    model.load_state_dict(ckpt["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    _STATE.update(
        model=model,
        cfg=cfg,
        device=device,
        ckpt=ckpt,
        image_size=int(cfg["data"]["image_size"]),
        run_name=Path(path).parent.name,
    )
    return cfg, ckpt


def _load_metrics(run_name: str) -> dict | None:
    for name in (
        f"{run_name}_test_metrics.json",
        f"{run_name}_test_tta_metrics.json",
    ):
        p = PROJECT_ROOT / "results" / name
        if p.exists():
            import json

            return json.loads(p.read_text(encoding="utf-8"))
    return None


def infer(image: Image.Image | None, threshold: float, use_tta: bool, alpha: float = 0.45):
    if image is None:
        empty = np.zeros((256, 256, 3), dtype=np.uint8)
        return empty, empty, empty, "Please upload an endoscopy image or pick an example."
    image = ImageOps.exif_transpose(image).convert("RGB")
    cfg = _STATE["cfg"]
    size = _STATE["image_size"]
    tf = A.Compose(
        [
            A.Resize(size, size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
    arr = np.array(image)
    x = tf(image=arr)["image"].unsqueeze(0).to(_STATE["device"])
    probs = predict_probs(_STATE["model"], x, tta=use_tta)[0, 0].float().cpu().numpy()

    # Bring the 256x256 probability map back to the original image size.
    prob_img = Image.fromarray((np.clip(probs, 0, 1) * 255).astype(np.uint8))
    prob = np.array(prob_img.resize(image.size, Image.BILINEAR), dtype=np.float32) / 255.0
    mask = prob >= float(threshold)

    overlay = arr.astype(np.float32).copy()
    overlay[mask] = (1 - alpha) * overlay[mask] + alpha * np.array(
        [255, 45, 45], dtype=np.float32
    )
    overlay = overlay.clip(0, 255).astype(np.uint8)

    mask_rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    mask_rgb[mask] = (255, 255, 255)

    heat = cv2.applyColorMap(
        (np.clip(prob, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO
    )[:, :, ::-1].copy()

    area_pct = 100.0 * float(mask.mean())
    if mask.any():
        status = (
            f"**Polyp region detected** — predicted area {area_pct:.1f}% of the image "
            f"(threshold {threshold:.2f}, flip-TTA {'on' if use_tta else 'off'}). "
            "Research demo only — not a medical diagnosis."
        )
    else:
        status = (
            f"**No region above threshold** (threshold {threshold:.2f}, "
            f"flip-TTA {'on' if use_tta else 'off'}). "
            "Research demo only — not a medical diagnosis."
        )
    return overlay, mask_rgb, heat, status


def build_demo(ckpt_path: Path, port: int):
    import gradio as gr

    cfg, ckpt = load_checkpoint(ckpt_path)
    metrics = _load_metrics(_STATE["run_name"])
    header = (
        "# PolypLens — Lightweight Polyp Segmentation\n"
        "Upload a colonoscopy frame and the model highlights the predicted polyp region.\n\n"
        f"**Model**: U-Net + `{cfg['model']['encoder']}` encoder · "
        f"input {cfg['data']['image_size']}×{cfg['data']['image_size']} · "
        f"trained on Kvasir-SEG (800 images) · checkpoint epoch {ckpt.get('epoch')}"
    )
    if metrics:
        m = metrics["metrics"]
        header += (
            f" · **Test Dice {m['dice']:.3f}**, IoU {m['iou']:.3f}, "
            f"HD95 {m['hd95']:.1f} px"
        )

    examples: list[list[str]] = []
    split_csv = PROJECT_ROOT / cfg["data"]["split_csv"]
    data_root = PROJECT_ROOT / cfg["data"]["root"]
    if split_csv.exists():
        df = pd.read_csv(split_csv)
        test_df = df[df["split"] == "test"].sort_values("area_frac")
        if len(test_df):
            # Three examples: small, typical and large polyp.
            picks = test_df.iloc[[0, len(test_df) // 2, len(test_df) - 1]]
            examples = [[str(data_root / rel)] for rel in picks["image"]]

    with gr.Blocks(title="PolypLens") as demo:
        gr.Markdown(header)
        with gr.Row():
            with gr.Column(scale=1):
                image_in = gr.Image(type="pil", label="Endoscopy image", height=320)
                with gr.Row():
                    threshold = gr.Slider(
                        0.10, 0.90, value=0.50, step=0.05,
                        label="Probability threshold",
                    )
                tta = gr.Checkbox(value=True, label="Flip TTA (slower, usually slightly better)")
                btn = gr.Button("Segment polyp", variant="primary")
                if examples:
                    gr.Examples(examples=examples, inputs=[image_in], label="Examples (test set)")
            with gr.Column(scale=1):
                overlay_out = gr.Image(label="Prediction overlay", height=320)
                with gr.Row():
                    mask_out = gr.Image(label="Predicted mask", height=250)
                    prob_out = gr.Image(label="Probability map", height=250)
                status = gr.Markdown("")

        outputs = [overlay_out, mask_out, prob_out, status]
        btn.click(infer, inputs=[image_in, threshold, tta], outputs=outputs)
        image_in.change(infer, inputs=[image_in, threshold, tta], outputs=outputs)
        threshold.release(infer, inputs=[image_in, threshold, tta], outputs=outputs)
        if examples:
            # Show a worked example as soon as the page opens.
            demo.load(lambda: examples[0][0], inputs=None, outputs=[image_in])
    return demo


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--checkpoint",
        default="runs/effb0_imagenet_bcedice_256/best.pt",
    )
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    args = p.parse_args()
    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = PROJECT_ROOT / ckpt
    demo = build_demo(ckpt, args.port)
    demo.queue().launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=args.share,
        show_error=True,
        allowed_paths=[str(PROJECT_ROOT / "data")],
    )


if __name__ == "__main__":
    main()
