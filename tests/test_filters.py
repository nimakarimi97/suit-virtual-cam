"""Unit tests for OneEuroFilter, suit placement, articulated sleeves, and themes."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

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

    def test_collar_anchor_and_lapels_follow_pose(self) -> None:
        cases = [
            ((400, 420), (880, 420), 0.0, 0.0, None),
            ((400, 380), (880, 460), -0.15, 0.15, -0.25),
            ((400, 460), (880, 380), 0.15, -0.15, -0.25),
            ((520, 390), (760, 410), 0.0, 0.0, None),
        ]
        for left, right, lz, rz, nose_z in cases:
            with self.subTest(left=left, right=right, lz=lz):
                placement = compute_suit_placement(
                    (1000, 860), left, right,
                    left_shoulder_z=lz, right_shoulder_z=rz, nose_z=nose_z,
                )
                transform = cv2.getPerspectiveTransform(placement.perspective_src, placement.perspective_dst)
                points = np.array([[[500, 75], [382, 81], [618, 81], [500, 128]]], dtype=np.float32)
                collar, left_lapel, right_lapel, knot = cv2.perspectiveTransform(points, transform)[0]
                np.testing.assert_allclose(collar, placement.neck_center, atol=0.1)
                self.assertGreater(knot[1], collar[1])
                self.assertLess(left_lapel[0], knot[0])
                self.assertGreater(right_lapel[0], knot[0])
                self.assertAlmostEqual(
                    (right_lapel[1] - left_lapel[1]) / (right_lapel[0] - left_lapel[0]),
                    (right[1] - left[1]) / (right[0] - left[0]),
                    delta=0.03,
                )

                affine = cv2.getAffineTransform(placement.src_points, placement.dst_points)
                affine_collar = cv2.transform(points[:, :1], affine)[0, 0]
                np.testing.assert_allclose(affine_collar, placement.neck_center, atol=0.1)


if __name__ == "__main__":
    unittest.main()
