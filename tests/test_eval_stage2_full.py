import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from iws_agibot import eval_stage2_full as ev


class EvalStage2FullTest(unittest.TestCase):
    def test_parse_windows_removes_duplicates_and_sorts(self) -> None:
        self.assertEqual(ev.parse_windows("32,8,16,8"), [8, 16, 32])

    def test_planned_indices_support_offset_stride_and_cap(self) -> None:
        indices = ev.plan_sample_indices(dataset_len=20, n_samples=5, offset=1, stride=2)

        self.assertEqual(indices, [1, 3, 5, 7, 9])

    def test_summarize_records_aggregates_each_window(self) -> None:
        records = [
            {"window": 8, "frames": 8, "mse": 0.1, "psnr": 10.0},
            {"window": 8, "frames": 8, "mse": 0.3, "psnr": 20.0},
            {"window": 16, "frames": 16, "mse": 0.5, "psnr": 30.0},
        ]

        summary = ev.summarize_records(records, metric_names=["mse", "psnr"])

        self.assertEqual(summary["windows"]["8"]["frames"], 16)
        self.assertAlmostEqual(summary["windows"]["8"]["mse"], 0.2)
        self.assertAlmostEqual(summary["windows"]["8"]["psnr"], 15.0)
        self.assertEqual(summary["windows"]["16"]["frames"], 16)


if __name__ == "__main__":
    unittest.main()
