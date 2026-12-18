"""Unit tests for suit_cam settings precedence, vcam frame prep, and capture lifecycle."""

from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import suit_cam  # noqa: E402


def _args(**overrides) -> SimpleNamespace:
    base = {
        "theme": None,
        "preset": None,
        "jacket": None,
        "shirt": None,
        "tie": None,
        "collar_offset": None,
        "width_scale": None,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


class TestSuitCamHelpers(unittest.TestCase):
    def test_theme_cli_overrides_saved_preset(self):
        saved = {"theme": "executive_navy", "preset": "shirt_only", "collar_offset": 0.12, "width_scale": 1.2}
        theme, preset, jacket, shirt, tie, collar, scale = suit_cam.resolve_wardrobe_and_fit(
            _args(theme="boardroom_midnight", collar_offset=0.0, width_scale=1.0),
            saved,
        )
        self.assertEqual(theme, "boardroom_midnight")
        self.assertIsNone(preset)
        self.assertEqual((jacket, shirt, tie), ("midnight_blue", "sky_blue", "silver"))
        self.assertEqual(collar, 0.0)
        self.assertEqual(scale, 1.0)

    def test_saved_preset_and_corrupt_settings_handled(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "settings.json"
            p.write_text("[1, 2, 3]", encoding="utf-8")
            warning = StringIO()
            with redirect_stderr(warning):
                self.assertEqual(suit_cam._load_settings(p), {})
            self.assertIn("must contain a JSON object", warning.getvalue())

            p.write_text('{"preset": "shirt_and_tie", "collar_offset": "bad"}', encoding="utf-8")
            loaded = suit_cam._load_settings(p)
            _t, preset, jacket, shirt, tie, collar, scale = suit_cam.resolve_wardrobe_and_fit(_args(), loaded)
            self.assertEqual(preset, "shirt_and_tie")
            self.assertIsNone(jacket)
            self.assertEqual((shirt, tie), ("sky_blue", "navy"))
            self.assertEqual(collar, 0.0)
            self.assertEqual(scale, 1.0)

    def test_prepare_vcam_frame_resizes_and_contiguous(self):
        src = np.zeros((480, 640, 3), dtype=np.uint8)[:, ::-1]  # non-contiguous
        out = suit_cam.prepare_vcam_frame(src, 1280, 720)
        self.assertEqual(out.shape, (720, 1280, 3))
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(out.flags["C_CONTIGUOUS"])

    def test_open_webcam_releases_failed_backend_before_fallback(self):
        bad_cap = mock.MagicMock()
        bad_cap.isOpened.return_value = False
        good_cap = mock.MagicMock()
        good_cap.isOpened.return_value = True
        with mock.patch("suit_cam.cv2.VideoCapture", side_effect=[bad_cap, good_cap]):
            cap = suit_cam.open_webcam(0, 1280, 720, 30)
        self.assertIs(cap, good_cap)
        bad_cap.release.assert_called_once()

    def test_threaded_capture_skips_thread_when_unopened_and_stops_cleanly(self):
        closed_cap = mock.MagicMock()
        closed_cap.isOpened.return_value = False
        reader = suit_cam.ThreadedCapture(closed_cap)
        self.assertFalse(reader.is_opened)
        self.assertIsNone(reader._thread)
        reader.stop()
        closed_cap.release.assert_called_once()

    def test_blocked_capture_is_retained_until_reader_releases_it(self):
        entered_read = threading.Event()
        unblock_read = threading.Event()

        class BlockingCapture:
            def __init__(self):
                self.release_count = 0

            def isOpened(self):
                return True

            def read(self):
                entered_read.set()
                unblock_read.wait()
                return False, None

            def release(self):
                self.release_count += 1
                unblock_read.set()

        cap = BlockingCapture()
        reader = suit_cam.ThreadedCapture(cap)
        self.assertTrue(entered_read.wait(timeout=1.0))
        self.assertFalse(reader.stop(timeout_s=0.01))
        self.assertIs(reader._cap, cap)
        self.assertEqual(cap.release_count, 0)

        unblock_read.set()
        self.assertTrue(reader.stop(timeout_s=1.0))
        self.assertIsNone(reader._cap)
        self.assertEqual(cap.release_count, 1)


if __name__ == "__main__":
    unittest.main()
