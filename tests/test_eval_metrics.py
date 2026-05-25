import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from iws_agibot import eval_metrics as em


class EvalMetricsTest(unittest.TestCase):
    def test_pixel_metrics_identical_images_are_perfect_or_near_perfect(self) -> None:
        gt = np.zeros((2, 3, 8, 8), dtype=np.float32)
        pred = gt.copy()

        metrics = em.compute_pixel_metrics(pred, gt)

        self.assertEqual(metrics["frames"], 2)
        self.assertEqual(metrics["mse"], 0.0)
        self.assertGreaterEqual(metrics["psnr"], 99.0)
        self.assertAlmostEqual(metrics["ssim"], 1.0, places=6)
        self.assertAlmostEqual(metrics["uiqi"], 1.0, places=6)

    def test_pixel_metrics_detect_nonzero_error(self) -> None:
        gt = np.zeros((1, 3, 8, 8), dtype=np.float32)
        pred = np.ones((1, 3, 8, 8), dtype=np.float32) * 0.5

        metrics = em.compute_pixel_metrics(pred, gt)

        self.assertEqual(metrics["frames"], 1)
        self.assertAlmostEqual(metrics["mse"], 0.25, places=6)
        self.assertTrue(math.isfinite(metrics["psnr"]))
        self.assertLess(metrics["psnr"], 10.0)

    def test_accumulator_weighted_average_uses_frame_count(self) -> None:
        acc = em.MetricAccumulator(["mse", "psnr"])
        acc.add({"frames": 2, "mse": 0.2, "psnr": 10.0})
        acc.add({"frames": 6, "mse": 0.6, "psnr": 30.0})

        summary = acc.summary()

        self.assertEqual(summary["frames"], 8)
        self.assertAlmostEqual(summary["mse"], 0.5)
        self.assertAlmostEqual(summary["psnr"], 25.0)

    def test_optional_metric_loader_reports_missing_metric_name(self) -> None:
        status = em.load_optional_metrics(["not_a_metric"], device="cpu")

        self.assertEqual(status.available, {})
        self.assertIn("not_a_metric", status.unavailable)

    def test_optional_metric_compute_errors_are_recorded_without_raising(self) -> None:
        class BadFvd(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(()))

            def compute(self, pred: torch.Tensor, gt: torch.Tensor) -> float:
                raise RuntimeError("too short")

        status = em.OptionalMetricStatus(available={"fvd": BadFvd()}, unavailable={})
        pred = torch.zeros((2, 3, 4, 4))
        gt = torch.zeros((2, 3, 4, 4))

        result = em.compute_optional_metrics(status, pred, gt)

        self.assertEqual(result, {})
        self.assertNotIn("fvd", status.available)
        self.assertIn("fvd", status.unavailable)


if __name__ == "__main__":
    unittest.main()
