import unittest
import sys
from pathlib import Path
import importlib.util

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from iws_agibot import visualize_weights as vw


class VisualizeWeightsHelpersTest(unittest.TestCase):
    def test_lightweight_wandb_stub_has_module_spec(self) -> None:
        import wandb

        self.assertIsNotNone(wandb.__spec__)
        self.assertIsNotNone(importlib.util.find_spec("wandb"))

    def test_diff_heatmap_highlights_pixel_differences(self) -> None:
        gt = np.zeros((4, 4, 3), dtype=np.uint8)
        pred = gt.copy()
        pred[1, 2] = [255, 255, 255]

        diff = vw.diff_heatmap(gt, pred, scale=1.0)

        self.assertEqual(diff.shape, gt.shape)
        self.assertEqual(diff.dtype, np.uint8)
        self.assertGreater(int(diff[1, 2].sum()), int(diff[0, 0].sum()))

    def test_comparison_grid_wraps_columns_and_includes_diff_row(self) -> None:
        gt = [np.full((4, 5, 3), i, dtype=np.uint8) for i in range(5)]
        pred = [np.full((4, 5, 3), i + 1, dtype=np.uint8) for i in range(5)]
        diff = [vw.diff_heatmap(g, p, scale=4.0) for g, p in zip(gt, pred, strict=True)]

        grid = vw.build_comparison_grid(
            gt, pred, "Pred", diff_imgs=diff, start_t=1, grid_cols=3
        )

        tile_h = 4 + 26
        self.assertEqual(grid.shape[0], 2 * 3 * tile_h)
        self.assertEqual(grid.shape[1], 3 * 5)
        self.assertEqual(grid.shape[2], 3)


if __name__ == "__main__":
    unittest.main()
