"""Fast, deterministic unit tests for the PolypLens core (no GPU or data needed).

Run from the project root:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from polyp_lens.data import build_transforms  # noqa: E402
from polyp_lens.losses import BCEDiceLoss, DiceLoss, build_loss  # noqa: E402
from polyp_lens.metrics import MetricAccumulator, hd95  # noqa: E402
from polyp_lens.models import build_model, predict_probs  # noqa: E402
from polyp_lens.utils import seed_everything  # noqa: E402


class TestMetrics(unittest.TestCase):
    def test_perfect_prediction(self):
        acc = MetricAccumulator(include_hd95=True)
        probs = torch.tensor([[[[0.9, 0.1], [0.9, 0.1]]]])
        targets = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
        acc.update(probs, targets, threshold=0.5, stems=["perfect"])
        m = acc.compute()
        self.assertAlmostEqual(m["dice"], 1.0, places=6)
        self.assertAlmostEqual(m["iou"], 1.0, places=6)
        self.assertAlmostEqual(m["precision"], 1.0, places=6)
        self.assertAlmostEqual(m["recall"], 1.0, places=6)
        self.assertEqual(m["hd95"], 0.0)

    def test_dice_iou_relation(self):
        # TP=1, FP=1, FN=1  ->  Dice = 2/4 = 0.5, IoU = 1/3
        acc = MetricAccumulator(include_hd95=False)
        probs = torch.tensor([[[[0.9, 0.9], [0.1, 0.1]]]])
        targets = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
        acc.update(probs, targets, threshold=0.5, stems=["partial"])
        m = acc.compute()
        self.assertAlmostEqual(m["dice"], 0.5, places=5)
        self.assertAlmostEqual(m["iou"], 1.0 / 3.0, places=5)
        self.assertAlmostEqual(m["precision"], 0.5, places=5)
        self.assertAlmostEqual(m["recall"], 0.5, places=5)
        self.assertAlmostEqual(m["dice"], 2 * m["iou"] / (1 + m["iou"]), places=5)

    def test_empty_prediction_gets_zero_dice(self):
        acc = MetricAccumulator(include_hd95=True)
        probs = torch.zeros(1, 1, 4, 4)
        targets = torch.zeros(1, 1, 4, 4)
        targets[0, 0, 1:3, 1:3] = 1.0
        acc.update(probs, targets, threshold=0.5, stems=["empty"])
        m = acc.compute()
        self.assertAlmostEqual(m["dice"], 0.0, places=5)
        self.assertEqual(m["hd95"], math.hypot(4, 4))

    def test_hd95_identical_and_disjoint(self):
        a = np.zeros((16, 16), dtype=bool)
        a[4:10, 4:10] = True
        self.assertEqual(hd95(a, a), 0.0)
        b = np.zeros((8, 8), dtype=bool)
        b[0, 0] = True
        c = np.zeros((8, 8), dtype=bool)
        c[7, 7] = True
        self.assertAlmostEqual(hd95(b, c), math.sqrt(98.0), places=4)
        empty = np.zeros((10, 10), dtype=bool)
        self.assertEqual(hd95(empty, empty), 0.0)


class TestLosses(unittest.TestCase):
    def test_dice_loss_is_zero_for_perfect_logits(self):
        logits = torch.tensor([[[[20.0, -20.0], [20.0, -20.0]]]])
        targets = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
        self.assertLess(float(DiceLoss()(logits, targets)), 1e-4)

    def test_bce_dice_is_nonnegative_and_bounded(self):
        torch.manual_seed(0)
        logits = torch.randn(2, 1, 8, 8)
        targets = (torch.rand(2, 1, 8, 8) > 0.7).float()
        loss = BCEDiceLoss()(logits, targets)
        self.assertGreaterEqual(float(loss), 0.0)
        self.assertLess(float(loss), 2.0)

    def test_build_loss_names(self):
        for name in ("bce", "dice", "bce_dice"):
            module = build_loss(name=name)
            logits = torch.randn(1, 1, 4, 4)
            targets = torch.ones(1, 1, 4, 4)
            self.assertTrue(torch.isfinite(module(logits, targets)).item())
        with self.assertRaises(ValueError):
            build_loss(name="unknown")


class TestDataAndModel(unittest.TestCase):
    def test_eval_transform_shapes(self):
        tf = build_transforms(64, train=False)
        image = np.random.default_rng(0).integers(0, 255, (80, 100, 3), dtype=np.uint8)
        mask = np.zeros((80, 100), dtype=np.float32)
        mask[10:30, 20:50] = 1.0
        out = tf(image=image, mask=mask)
        self.assertEqual(tuple(out["image"].shape), (3, 64, 64))
        self.assertEqual(tuple(out["mask"].shape), (64, 64))
        self.assertLessEqual(float(out["mask"].max()), 1.0)

    def test_forward_and_tta_shape_range(self):
        seed_everything(0)
        model = build_model(encoder="resnet18", encoder_weights=None).eval()
        x = torch.randn(2, 3, 64, 64)
        probs = predict_probs(model, x, tta=False)
        self.assertEqual(tuple(probs.shape), (2, 1, 64, 64))
        self.assertGreaterEqual(float(probs.min()), 0.0)
        self.assertLessEqual(float(probs.max()), 1.0)
        probs_tta = predict_probs(model, x, tta=True)
        self.assertEqual(tuple(probs_tta.shape), (2, 1, 64, 64))
        self.assertGreaterEqual(float(probs_tta.min()), 0.0)
        self.assertLessEqual(float(probs_tta.max()), 1.0)


if __name__ == "__main__":
    unittest.main()

