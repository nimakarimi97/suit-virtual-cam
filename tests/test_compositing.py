"""Unit tests for matte, hand mask, fade, lighting, sleeves (no camera)."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from compositing import (  # noqa: E402
    FadeController,
    LightingMatcher,
    TemporalMatte,
    apply_collar_shadow,
    hand_foreground_mask,
    refine_person_matte,
    render_shaded_sleeves,
    render_shaded_sleeves_roi,
)
from filters import ArmChain  # noqa: E402


def _synthetic_hand(cx=320, cy=240, scale=60):
    """21 landmarks: wrist + 5 finger chains fanning upward."""
    pts = [(cx, cy)]
    for finger in range(5):
        dx = (finger - 2) * scale * 0.32
        for joint in range(1, 5):
            pts.append((cx + dx * joint / 2.2, cy - scale * joint / 3.2))
    return pts


class TestFade(unittest.TestCase):
    def test_fades_in_and_out_without_pop(self):
        fade = FadeController(fade_in_s=0.3, fade_out_s=0.6)
        fade.update(True, 0.0)
        self.assertAlmostEqual(fade.update(True, 0.15), 0.5, places=2)
        self.assertEqual(fade.update(True, 0.45), 1.0)
        mid = fade.update(False, 0.75)
        self.assertTrue(0.4 < mid < 0.6)
        self.assertEqual(fade.update(False, 1.5), 0.0)


class TestMatte(unittest.TestCase):
    def test_refine_matte_smoothstep(self):
        seg = np.zeros((100, 100), dtype=np.float32)
        seg[25:75, 25:75] = 1.0
        matte = refine_person_matte(seg, (100, 100))
        self.assertGreater(matte[50, 50], 0.95)
        self.assertLess(matte[2, 2], 0.05)
        self.assertTrue(((matte >= 0) & (matte <= 1)).all())

    def test_refine_matte_handles_3d_nan_and_empty(self):
        seg3d = np.full((60, 80, 1), 0.9, dtype=np.float32)
        seg3d[0, 0, 0] = np.nan
        matte = refine_person_matte(seg3d, (60, 80))
        self.assertEqual(matte.shape, (60, 80))
        self.assertTrue(np.isfinite(matte).all())
        empty = refine_person_matte(np.zeros((0, 0), dtype=np.float32), (60, 80))
        self.assertEqual(empty.shape, (60, 80))
        self.assertEqual(empty.sum(), 0.0)

    def test_temporal_matte_reduces_flicker(self):
        tm = TemporalMatte(alpha=0.5)
        a = np.full((10, 10), 0.4, dtype=np.float32)
        b = np.full((10, 10), 0.6, dtype=np.float32)
        tm.update(a)
        out = tm.update(b)
        self.assertTrue((out > 0.4).all() and (out < 0.6).all())


class TestHandMask(unittest.TestCase):
    def test_all_fingertips_covered(self):
        hand = _synthetic_hand()
        mask = hand_foreground_mask((480, 640), [hand], dilation_px=6)
        for idx in (4, 8, 12, 16, 20):
            x, y = hand[idx]
            self.assertGreater(mask[int(y), int(x)], 0.9, f"fingertip {idx} clipped")

    def test_two_hands_and_empty(self):
        mask = hand_foreground_mask(
            (480, 640), [_synthetic_hand(160, 300), _synthetic_hand(480, 300)])
        self.assertGreater(mask.sum(), 1000)
        self.assertEqual(hand_foreground_mask((100, 100), []).sum(), 0)

    def test_spread_fingers_leave_gap_clear(self):
        # Wide spread hand (large scale) so gaps between outer fingertips stay unmasked.
        hand = _synthetic_hand(cx=320, cy=360, scale=140)
        mask = hand_foreground_mask((480, 640), [hand], dilation_px=4)
        for idx in (4, 8, 12, 16, 20):
            x, y = hand[idx]
            self.assertGreater(mask[int(round(y)), int(round(x))], 0.9)
        # Midpoint between thumb tip (4) and index tip (8) should not be filled by a convex hull.
        gx = int(round((hand[4][0] + hand[8][0]) * 0.5))
        gy = int(round((hand[4][1] + hand[8][1]) * 0.5))
        self.assertLess(mask[gy, gx], 0.2)

    def test_overlapping_and_partially_out_of_frame_hands(self):
        h1 = _synthetic_hand(cx=20, cy=475, scale=80)   # partly off left/bottom edge
        h2 = _synthetic_hand(cx=30, cy=450, scale=80)   # overlapping h1
        off = _synthetic_hand(cx=-300, cy=-300, scale=60)  # completely out of frame
        mask = hand_foreground_mask((480, 640), [h1, h2, off], dilation_px=6)
        self.assertEqual(mask.shape, (480, 640))
        self.assertTrue(((mask >= 0.0) & (mask <= 1.0)).all())
        for x, y in (h1[12], h2[12]):
            if 0 <= int(x) < 640 and 0 <= int(y) < 480:
                self.assertGreater(mask[int(y), int(x)], 0.9)


class TestLighting(unittest.TestCase):
    def test_gain_moves_toward_bright_scene(self):
        matcher = LightingMatcher(smoothing=0.5)
        bright = np.full((200, 200, 3), 230, dtype=np.uint8)
        for _ in range(10):
            est = matcher.update(bright, (100, 100), radius=60)
        self.assertGreater(est.gain, 1.1)
        dark = np.full((200, 200, 3), 40, dtype=np.uint8)
        for _ in range(20):
            est = matcher.update(dark, (100, 100), radius=60)
        self.assertLess(est.gain, 0.9)


class TestSleeves(unittest.TestCase):
    def test_sleeve_and_cuff_rendered_with_shading(self):
        arms = [ArmChain(shoulder=(200.0, 150.0), elbow=(170.0, 320.0),
                         wrist=(230.0, 450.0))]
        out = render_shaded_sleeves((540, 640), arms, 300.0,
                                    jacket_bgr=(62, 34, 22), cuff_bgr=(245, 245, 245))
        alpha = out[:, :, 3]
        self.assertGreater((alpha > 200).sum(), 5000)
        # Cuff (bright) present near the wrist end of the forearm.
        near_wrist = out[420:460, 205:260]
        self.assertGreater(near_wrist[:, :, 0].max(), 180)
        # Shading: sleeve is not one flat color.
        sleeve_px = out[alpha > 200][:, 0]
        self.assertGreater(sleeve_px.std(), 3.0)

    def test_sleeves_out_of_frame_and_foreshortened_cuff(self):
        off_arms = [ArmChain(shoulder=(-400.0, 900.0), elbow=(-420.0, 1000.0), wrist=(-410.0, 1100.0))]
        empty = render_shaded_sleeves((480, 640), off_arms, 250.0, (62, 34, 22), (245, 245, 245))
        self.assertEqual(empty.shape, (480, 640, 4))
        self.assertEqual(empty[:, :, 3].sum(), 0)

        # Foreshortened forearm (35 px) must still render a bright cuff near the wrist.
        short_arm = [ArmChain(shoulder=(200.0, 150.0), elbow=(220.0, 300.0), wrist=(225.0, 335.0))]
        out = render_shaded_sleeves((480, 640), short_arm, 280.0, (40, 30, 20), (248, 248, 248))
        near_wrist = out[315:345, 195:255]
        self.assertGreater(near_wrist[:, :, 0].max(), 170)

    def test_crossed_arms_render_independent_sleeves(self):
        arms = [
            ArmChain(shoulder=(160.0, 150.0), elbow=(180.0, 320.0), wrist=(360.0, 290.0)),
            ArmChain(shoulder=(460.0, 150.0), elbow=(440.0, 320.0), wrist=(260.0, 290.0)),
        ]
        out = render_shaded_sleeves((480, 640), arms, 280.0, (60, 40, 30), (245, 245, 245))
        self.assertGreater((out[:, :, 3] > 200).sum(), 10_000)

    def test_sleeve_roi_uses_full_frame_coordinates(self):
        arm = ArmChain(shoulder=(180.0, 100.0), elbow=(150.0, 270.0), wrist=(220.0, 400.0))
        full = render_shaded_sleeves((480, 640), [arm], 280.0, (60, 40, 30), (245, 245, 245))
        result = render_shaded_sleeves_roi((480, 640), [arm], 280.0, (60, 40, 30), (245, 245, 245))
        self.assertIsNotNone(result)
        crop, (x0, y0, x1, y1) = result
        np.testing.assert_array_equal(crop, full[y0:y1, x0:x1])

    def test_collar_shadow_darkens_under_chin_only(self):
        suit = np.full((480, 640, 3), 200, dtype=np.uint8)
        shaded = apply_collar_shadow(suit, (320.0, 200.0), 260.0, chin_point=(320.0, 175.0), roll=0.1)
        self.assertLess(shaded[215, 320, 0], 175)
        self.assertEqual(shaded[450, 600, 0], 200)


if __name__ == "__main__":
    unittest.main()
