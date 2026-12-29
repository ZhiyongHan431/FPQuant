"""Synthetic SPDM routing tests without checkpoints or OpenMMLab."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from fpquant.landmarks import LandmarkDetector


def pose_result(points):
    instances = SimpleNamespace(keypoints=np.array([points], dtype=np.float32))
    return [SimpleNamespace(pred_instances=instances)]


class LandmarkTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((160, 180), dtype=np.uint8)
        with patch("fpquant.landmarks._load_model"):
            self.detector = LandmarkDetector("weights")

    def test_arch_checkpoint_is_optional_until_requested(self):
        with patch.object(Path, "is_file", return_value=False), \
                patch.object(self.detector, "_infer") as infer:
            for pattern in (1, 2):
                with self.assertRaisesRegex(FileNotFoundError, r"one-point.*arch\.pth"):
                    self.detector(self.image, pattern)
            infer.assert_not_called()

    def test_pattern_heads_and_cache(self):
        points = [(63.5, 42.25), (19.5, 31.0), (50.25, 81.0), (72.0, 54.5)]
        with patch("fpquant.landmarks._load_model") as load, \
                patch.object(self.detector, "_infer") as infer:
            for pattern, count in enumerate((1, 1, 2, 2, 3, 4), start=1):
                infer.return_value = pose_result(points[:count])
                actual = self.detector(self.image, np.int64(pattern))
                self.assertEqual(actual.shape, (count, 2))
                self.assertEqual(actual.dtype, np.float32)
                np.testing.assert_array_equal(actual, points[:count])
            loaded = [(path.name, cfg["model"]["head"]["out_channels"])
                      for (path, cfg, _), _kwargs in load.call_args_list]
            self.assertEqual(loaded, [
                ("arch.pth", 1), ("jixing.pth", 2),
                ("jiandou.pth", 3), ("shuangdou.pth", 4),
            ])

    def test_reject_missing_nonfinite_or_extra_arch_points(self):
        with patch("fpquant.landmarks._load_model"), \
                patch.object(self.detector, "_infer") as infer:
            for points in ([], [(3, np.nan)], [(3, 4), (6, 7)]):
                infer.return_value = pose_result(points)
                with self.assertRaises(ValueError):
                    self.detector(self.image, 1)

    def test_invalid_pattern_codes(self):
        for code in (True, False, 0, 1.0, "1", 7):
            with self.assertRaises(ValueError):
                self.detector(self.image, code)


if __name__ == "__main__":
    unittest.main()
