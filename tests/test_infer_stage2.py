import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from iws_agibot import infer_stage2 as infer


class InferStage2Test(unittest.TestCase):
    def test_plan_output_paths_uses_sample_index(self) -> None:
        paths = infer.plan_output_paths(Path("out"), sample_idx=7)

        self.assertEqual(paths["metadata"], Path("out/sample_00007/metadata.json"))
        self.assertEqual(paths["pred_video"], Path("out/sample_00007/pred.mp4"))

    def test_select_frame_count_caps_by_available_frames(self) -> None:
        self.assertEqual(infer.select_frame_count(requested=32, available=10), 10)
        self.assertEqual(infer.select_frame_count(requested=8, available=10), 8)


if __name__ == "__main__":
    unittest.main()
