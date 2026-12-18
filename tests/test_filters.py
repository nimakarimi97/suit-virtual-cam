"""Unit tests for OneEuroFilter, suit placement, articulated sleeves, and themes."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "assets"))

from generate_suit import THEMES

from filters import OneEuroFilter, compute_suit_placement


class TestFilters(unittest.TestCase):
    def test_one_euro_smooths_jitter(self) -> None:
        f = OneEuroFilter(min_cutoff=1.0, beta=0.01)
        outputs = []
        for i in range(20):
            noisy = 100.0 + (4.0 if i % 2 == 0 else -4.0)
            outputs.append(f.filter(noisy, i * (1.0 / 30.0)))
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

    def test_suit_placement_sleeves_and_raised_hand(self) -> None:
        placement = compute_suit_placement(
            suit_size=(1000, 860),
            left_shoulder=(400.0, 420.0),
            right_shoulder=(880.0, 420.0),
            left_elbow=(350.0, 560.0),
            right_elbow=(930.0, 560.0),
            left_wrist=(390.0, 680.0),   # Resting low (no cutout)
            right_wrist=(740.0, 460.0),  # Raised in chest zone (tight hand center)
            chin_point=(640.0, 395.0),
        )
        self.assertGreater(placement.collar_top_y, 395.0)
        self.assertEqual(len(placement.arms), 2)
        self.assertEqual(len(placement.raised_hand_centers), 1)

    def test_ten_themes_defined(self) -> None:
        self.assertEqual(len(THEMES), 10)

    def test_torso_yaw_pitch_roll_perspective_fit(self) -> None:
        neutral = compute_suit_placement(
            suit_size=(1000, 860),
            left_shoulder=(400.0, 420.0),
            right_shoulder=(880.0, 420.0),
        )
        turned = compute_suit_placement(
            suit_size=(1000, 860),
            left_shoulder=(400.0, 420.0),
            right_shoulder=(880.0, 420.0),
            left_shoulder_z=-0.15,
            right_shoulder_z=0.15,
            nose_z=-0.25,
        )
        self.assertAlmostEqual(neutral.yaw, 0.0, places=4)
        self.assertGreater(turned.yaw, 0.2)
        self.assertGreater(turned.pitch, 0.05)
        self.assertIsNotNone(turned.perspective_dst)
        # Neck center shifts toward the further shoulder (right) under positive yaw.
        self.assertGreater(turned.neck_center[0], neutral.neck_center[0])
        # Near (left) side spans taller than far (right) side in perspective quad.
        l_height = turned.perspective_dst[3][1] - turned.perspective_dst[0][1]
        r_height = turned.perspective_dst[2][1] - turned.perspective_dst[1][1]
        self.assertGreater(l_height, r_height)


if __name__ == "__main__":
    unittest.main()
