"""Garment generator tests: presets, texture, alpha, scaling."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "assets"))

from generate_suit import PRESETS, build_suit_rgba  # noqa: E402


class TestGarment(unittest.TestCase):
    def test_all_presets_render(self):
        for name, (jacket, shirt, tie) in PRESETS.items():
            img = build_suit_rgba(jacket=jacket, shirt=shirt, tie=tie)
            self.assertEqual(img.shape, (860, 1000, 4), name)
            self.assertGreater((img[:, :, 3] > 0).sum(), 100_000, name)

    def test_fabric_texture_not_flat(self):
        img = build_suit_rgba()
        jacket_region = img[500:700, 150:350]  # left jacket body
        opaque = jacket_region[jacket_region[:, :, 3] > 0]
        # Weave + form shading must produce real luminance variation.
        self.assertGreater(opaque[:, 0].std(), 1.5)

    def test_deterministic(self):
        a = build_suit_rgba()
        b = build_suit_rgba()
        self.assertTrue(np.array_equal(a, b))

    def test_scaled_render(self):
        img = build_suit_rgba(width=500, height=430)
        self.assertEqual(img.shape, (430, 500, 4))
        self.assertGreater((img[:, :, 3] > 0).sum(), 10_000)

    def test_shirt_presets_have_no_jacket_lapels_or_stripe_bleed(self):
        shirt_only = build_suit_rgba(jacket=None, shirt="crisp_white", tie="none")
        # Chest area outside the center placket must remain bright shirt fabric (no suit lapels).
        chest = shirt_only[250:380, 340:420]
        self.assertGreater(chest[:, :, 0].mean(), 220.0)

        shirt_tie = build_suit_rgba(jacket=None, shirt="sky_blue", tie="navy")
        # Full tie reaches near bottom; left/right of tie remains sky-blue shirt (no jacket).
        self.assertLess(shirt_tie[780, 500, 2], 80)  # navy tie (low red channel)
        self.assertGreater(shirt_tie[500, 350, 0], 200)  # sky-blue shirt (high blue channel)

        navy_suit = build_suit_rgba(jacket="navy", shirt="crisp_white", tie="burgundy")
        # Just below jacket V-opening (y=445..475), no burgundy tie stripes should bleed onto navy jacket.
        below_v = navy_suit[445:475, 485:515]
        self.assertLess(below_v[:, :, 2].max(), 65)


if __name__ == "__main__":
    unittest.main()
