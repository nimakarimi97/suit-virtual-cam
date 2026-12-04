"""Unit tests for OneEuroFilter and suit affine placement geometry."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from filters import OneEuroFilter, compute_suit_placement


class TestFilters(unittest.TestCase):
    def test_one_euro_smooths_jitter(self) -> None:
        f = OneEuroFilter(min_cutoff=1.0, beta=0.01)
        outputs = []
        for i in range(20):
            noisy = 100.0 + (4.0 if i % 2 == 0 else -4.0)
            outputs.append(f.filter(noisy, i * (1.0 / 30.0)))
        # Filtered variance should be well below input +/-4 oscillation
        self.assertLess(max(abs(v - 100.0) for v in outputs[5:]), 3.5)

    def test_one_euro_tracks_step_without_blowup(self) -> None:
        f = OneEuroFilter(min_cutoff=1.5, beta=0.08)
        for i in range(10):
            f.filter(0.0, i * 0.033)
        val = 0.0
        for i in range(10, 40):
            val = f.filter(200.0, i * 0.033)
        self.assertGreater(val, 185.0)
        self.assertLessEqual(val, 200.1)

    def test_suit_placement_respects_chin_bound(self) -> None:
        placement = compute_suit_placement(
            suit_size=(1000, 860),
            left_shoulder=(400.0, 420.0),
            right_shoulder=(880.0, 420.0),
            chin_point=(640.0, 395.0),
        )
        # Collar must stay safely below chin
        self.assertGreater(placement.collar_top_y, 395.0)
        self.assertEqual(placement.src_points.shape, (3, 2))
        self.assertEqual(placement.dst_points.shape, (3, 2))


if __name__ == "__main__":
    unittest.main()
