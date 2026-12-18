"""Regression tests for SuitVisionPipeline lifecycle, caches, timestamps, fade, and models."""

from __future__ import annotations

import hashlib
import io
import sys
import tempfile
import unittest
import zipfile
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "assets"))

from generate_suit import build_suit_rgba  # noqa: E402

import vision_pipeline  # noqa: E402


class _PoseLandmark(IntEnum):
    NOSE = 0
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24


@dataclass
class _Pt:
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0


def _make_pose_landmarks():
    lm = [_Pt(0.5, 0.2) for _ in range(33)]
    lm[_PoseLandmark.LEFT_SHOULDER] = _Pt(0.35, 0.45)
    lm[_PoseLandmark.RIGHT_SHOULDER] = _Pt(0.65, 0.45)
    lm[_PoseLandmark.LEFT_ELBOW] = _Pt(0.30, 0.65)
    lm[_PoseLandmark.RIGHT_ELBOW] = _Pt(0.70, 0.65)
    lm[_PoseLandmark.LEFT_WRIST] = _Pt(0.35, 0.85)
    lm[_PoseLandmark.RIGHT_WRIST] = _Pt(0.65, 0.85)
    lm[_PoseLandmark.LEFT_HIP] = _Pt(0.40, 0.90)
    lm[_PoseLandmark.RIGHT_HIP] = _Pt(0.60, 0.90)
    return lm


def _make_face_landmarks(cx: float = 0.5, cy: float = 0.3):
    flm = [_Pt(cx, cy) for _ in range(468)]
    for idx in vision_pipeline.JAW_CONTOUR_IDX:
        flm[idx] = _Pt(cx + 0.08 * ((idx % 5) - 2) / 2.0, cy + 0.1)
    flm[152] = _Pt(cx, cy + 0.12)
    flm[1] = _Pt(cx, cy)
    return flm


def _make_hand_landmarks(cx: float = 0.5, cy: float = 0.6):
    return [_Pt(cx + 0.01 * (i % 5), cy - 0.01 * (i // 5)) for i in range(21)]


class _FakeLandmarker:
    def __init__(self, fn):
        self._fn = fn
        self.timestamps: list[int] = []
        self.closed = False

    def detect_for_video(self, img, ts_ms: int):
        if self.timestamps and ts_ms <= self.timestamps[-1]:
            raise AssertionError(f"Non-monotonic timestamp {ts_ms} <= {self.timestamps[-1]}")
        self.timestamps.append(ts_ms)
        return self._fn(img, ts_ms)

    def close(self):
        self.closed = True


def _fake_mediapipe_modules(pose_fn, face_fn, hand_fn, fail_on=None):
    created: dict[str, _FakeLandmarker] = {}

    def _create(kind, fn):
        if fail_on == kind:
            raise RuntimeError(f"boom creating {kind}")
        obj = _FakeLandmarker(fn)
        created[kind] = obj
        return obj

    mp = ModuleType("mediapipe")
    mp.ImageFormat = SimpleNamespace(SRGB="SRGB")
    mp.Image = lambda image_format, data: SimpleNamespace(format=image_format, data=data)

    tasks = ModuleType("mediapipe.tasks")
    tasks_py = ModuleType("mediapipe.tasks.python")
    tasks_py.BaseOptions = lambda **kwargs: SimpleNamespace(**kwargs)

    vision = ModuleType("mediapipe.tasks.python.vision")
    vision.RunningMode = SimpleNamespace(VIDEO="VIDEO")
    vision.PoseLandmark = _PoseLandmark
    vision.PoseLandmarkerOptions = lambda **kwargs: SimpleNamespace(**kwargs)
    vision.FaceLandmarkerOptions = lambda **kwargs: SimpleNamespace(**kwargs)
    vision.HandLandmarkerOptions = lambda **kwargs: SimpleNamespace(**kwargs)
    vision.PoseLandmarker = SimpleNamespace(create_from_options=lambda opts: _create("pose", pose_fn))
    vision.FaceLandmarker = SimpleNamespace(create_from_options=lambda opts: _create("face", face_fn))
    vision.HandLandmarker = SimpleNamespace(create_from_options=lambda opts: _create("hand", hand_fn))

    tasks_py.vision = vision
    tasks.python = tasks_py
    mp.tasks = tasks

    modules = {
        "mediapipe": mp,
        "mediapipe.tasks": tasks,
        "mediapipe.tasks.python": tasks_py,
        "mediapipe.tasks.python.vision": vision,
    }
    return modules, created


def _write_fake_task_zip(path: Path, size: int = 120_000) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("weights.bin", b"A" * size)
    raw = buf.getvalue()
    path.write_bytes(raw)
    return raw


def _patch_test_model_hashes(models_dir: Path):
    hashes = {
        "POSE_MODEL_SHA256": hashlib.sha256(
            (models_dir / "pose_landmarker_lite.task").read_bytes()
        ).hexdigest(),
        "FACE_MODEL_SHA256": hashlib.sha256(
            (models_dir / "face_landmarker.task").read_bytes()
        ).hexdigest(),
        "HAND_MODEL_SHA256": hashlib.sha256(
            (models_dir / "hand_landmarker.task").read_bytes()
        ).hexdigest(),
    }
    return mock.patch.multiple(vision_pipeline, **hashes)


class TestVisionPipeline(unittest.TestCase):
    def setUp(self):
        self.suit = build_suit_rgba()

    def _run_with_fake_mp(self, pose_fn, face_fn, hand_fn, fail_on=None):
        modules, created = _fake_mediapipe_modules(pose_fn, face_fn, hand_fn, fail_on=fail_on)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name in ("pose_landmarker_lite.task", "face_landmarker.task", "hand_landmarker.task"):
                _write_fake_task_zip(tmp_dir / name)
            with (
                mock.patch.dict(sys.modules, modules),
                mock.patch.object(vision_pipeline, "MODELS_DIR", tmp_dir),
                _patch_test_model_hashes(tmp_dir),
            ):
                return vision_pipeline.SuitVisionPipeline(self.suit), created

    def test_neck_mask_protects_neck_without_hiding_tie_knot(self):
        pipe = object.__new__(vision_pipeline.SuitVisionPipeline)
        pipe.config = SimpleNamespace(enable_hand_occlusion=False)
        pipe._temporal_matte = vision_pipeline.TemporalMatte()
        for slope, depth in ((-40, -0.15), (0, 0.0), (40, 0.15)):
            with self.subTest(slope=slope, depth=depth):
                placement = vision_pipeline.compute_suit_placement(
                    (1000, 860), (400, 420 - slope), (880, 420 + slope),
                    chin_point=(640, 300),
                    left_shoulder_z=-depth, right_shoulder_z=depth,
                )
                transform = cv2.getPerspectiveTransform(placement.perspective_src, placement.perspective_dst)
                knot = cv2.perspectiveTransform(
                    np.array([[[500, 128]]], dtype=np.float32), transform
                )[0, 0]
                nx, ny = placement.neck_center
                jaw = np.array([
                    [nx - 80, ny - 75], [nx - 40, ny - 38], [nx, ny - 28],
                    [nx + 40, ny - 38], [nx + 80, ny - 75],
                ], dtype=np.float32)
                for jaw_points, seg in ((None, None), (jaw, np.ones((90, 160), dtype=np.float32))):
                    mask = pipe._foreground_mask((720, 1280), seg, jaw_points, placement, [])
                    self.assertGreater(mask[int(ny - placement.shoulder_width * 0.08), int(nx)], 0.95)
                    self.assertLess(mask[int(round(knot[1])), int(round(knot[0]))], 0.05)
                warped = cv2.warpPerspective(self.suit, transform, (1280, 720))
                knot_pixel = warped[int(round(knot[1])), int(round(knot[0]))]
                self.assertGreater(knot_pixel[3], 240)
                self.assertGreater(int(knot_pixel[2]), int(knot_pixel[0]) + 30)

    def test_fade_out_reports_real_opacity_not_zero(self):
        has_pose = {"val": True}
        pose_lm = _make_pose_landmarks()

        def pose_fn(_img, _ts):
            if has_pose["val"]:
                return SimpleNamespace(pose_landmarks=[pose_lm], segmentation_masks=[])
            return SimpleNamespace(pose_landmarks=[], segmentation_masks=[])

        t = {"now": 10.0}
        with mock.patch("vision_pipeline.time.monotonic", side_effect=lambda: t["now"]):
            modules, _ = _fake_mediapipe_modules(
                pose_fn,
                lambda _i, _t: SimpleNamespace(face_landmarks=[]),
                lambda _i, _t: SimpleNamespace(hand_landmarks=[]),
            )
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                for name in ("pose_landmarker_lite.task", "face_landmarker.task", "hand_landmarker.task"):
                    _write_fake_task_zip(tmp_dir / name)
                with (
                    mock.patch.dict(sys.modules, modules),
                    mock.patch.object(vision_pipeline, "MODELS_DIR", tmp_dir),
                    _patch_test_model_hashes(tmp_dir),
                ):
                    pipe = vision_pipeline.SuitVisionPipeline(self.suit)
                    frame = np.zeros((240, 320, 3), dtype=np.uint8)
                    for step in range(4):
                        t["now"] = 10.0 + step * 0.2
                        pipe.process_frame(frame)
                    self.assertGreater(pipe.last_metrics.opacity, 0.9)

                    t["now"] = 10.8
                    pipe.process_frame(np.zeros((300, 400, 3), dtype=np.uint8))
                    has_pose["val"] = False
                    t["now"] = 11.2  # dt=0.4s -> fade_out 0.6s -> ~0.33 remaining
                    pipe.process_frame(frame)
                    self.assertFalse(pipe.last_metrics.tracked)
                    self.assertGreater(pipe.last_metrics.opacity, 0.2)
                    self.assertLess(pipe.last_metrics.opacity, 0.8)
                    self.assertIsNone(pipe._last_layer)

                    t["now"] = 12.0  # fully faded out
                    pipe.process_frame(frame)
                    self.assertEqual(pipe.last_metrics.opacity, 0.0)
                    self.assertIsNone(pipe._last_layer)
                    pipe.close()

    def test_invalid_pose_coordinates_are_rejected(self):
        landmark = _Pt(float("nan"), 0.5)
        pfilter = vision_pipeline.Point2DFilter()
        self.assertIsNone(
            vision_pipeline.SuitVisionPipeline._filtered_lm(
                [landmark], 0, 320, 240, 1.0, pfilter
            )
        )
        landmark = _Pt(0.5, 0.5, visibility=float("nan"))
        self.assertIsNone(
            vision_pipeline.SuitVisionPipeline._filtered_lm(
                [landmark], 0, 320, 240, 1.0, pfilter
            )
        )

    def test_stale_jaw_and_hand_caches_clear_on_miss_and_recovery(self):
        state = {"pose": True, "face": True, "hands": True}
        pose_lm = _make_pose_landmarks()
        face_lm = _make_face_landmarks()
        hand_lm = _make_hand_landmarks()

        modules, created = _fake_mediapipe_modules(
            lambda _i, _t: SimpleNamespace(pose_landmarks=[pose_lm] if state["pose"] else [], segmentation_masks=[]),
            lambda _i, _t: SimpleNamespace(face_landmarks=[face_lm] if state["face"] else []),
            lambda _i, _t: SimpleNamespace(hand_landmarks=[hand_lm] if state["hands"] else []),
        )
        t = {"now": 1.0}
        with (
            mock.patch("vision_pipeline.time.monotonic", side_effect=lambda: t["now"]),
            mock.patch.dict(sys.modules, modules),
            tempfile.TemporaryDirectory() as tmp,
        ):
            tmp_dir = Path(tmp)
            for name in ("pose_landmarker_lite.task", "face_landmarker.task", "hand_landmarker.task"):
                _write_fake_task_zip(tmp_dir / name)
            with (
                mock.patch.object(vision_pipeline, "MODELS_DIR", tmp_dir),
                _patch_test_model_hashes(tmp_dir),
            ):
                pipe = vision_pipeline.SuitVisionPipeline(self.suit)
                frame = np.zeros((240, 320, 3), dtype=np.uint8)
                pipe.process_frame(frame)
                self.assertIsNotNone(pipe._cached_jaw)
                self.assertEqual(pipe.last_metrics.hands_found, 1)

                # Face disappears while pose stays tracked -> jaw/chin cache must clear immediately.
                state["face"] = False
                state["hands"] = False
                t["now"] += 0.0001  # sub-ms increment tests monotonic ts_ms clamping
                pipe.process_frame(frame)
                self.assertIsNone(pipe._cached_jaw)
                self.assertIsNone(pipe._cached_chin)
                self.assertEqual(pipe.last_metrics.hands_found, 0)

                # Re-detect, then lose pose -> caches clear; on recovery secondary MUST run even under adaptive load.
                state["face"] = True
                state["hands"] = True
                t["now"] += 0.033
                pipe.process_frame(frame)
                self.assertEqual(pipe.last_metrics.hands_found, 1)

                state["pose"] = False
                t["now"] += 0.033
                pipe.process_frame(frame)
                self.assertIsNone(pipe._cached_jaw)
                self.assertEqual(pipe._cached_hands, [])

                pipe._frame_ms_ema = 60.0  # force adaptive skipping mode
                state["pose"] = True
                state["hands"] = False
                t["now"] += 0.033
                pipe.process_frame(frame)
                self.assertFalse(pipe.last_metrics.adaptive_skip)
                self.assertEqual(pipe.last_metrics.hands_found, 0)

                # Adaptive skip skips 1 frame cleanly while preserving strictly monotonic ts_ms.
                t["now"] += 0.033
                pipe.process_frame(frame)
                # Ensure all timestamps in every landmarker remained strictly increasing.
                for lm_obj in created.values():
                    self.assertEqual(lm_obj.timestamps, sorted(set(lm_obj.timestamps)))
                pipe.close()

    def test_constructor_failure_cleans_up_and_close_is_idempotent(self):
        modules, created = _fake_mediapipe_modules(
            lambda _i, _t: None, lambda _i, _t: None, lambda _i, _t: None, fail_on="hand"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name in ("pose_landmarker_lite.task", "face_landmarker.task", "hand_landmarker.task"):
                _write_fake_task_zip(tmp_dir / name)
            with (
                mock.patch.dict(sys.modules, modules),
                mock.patch.object(vision_pipeline, "MODELS_DIR", tmp_dir),
                _patch_test_model_hashes(tmp_dir),
            ):
                with self.assertRaises(RuntimeError):
                    vision_pipeline.SuitVisionPipeline(self.suit)
                self.assertTrue(created["pose"].closed)
                self.assertTrue(created["face"].closed)

        # Idempotent close
        pipe, created2 = self._run_with_fake_mp(lambda _i, _t: None, lambda _i, _t: None, lambda _i, _t: None)
        pipe.close()
        pipe.close()
        self.assertTrue(all(obj.closed for obj in created2.values()))

    def test_ensure_model_detects_corrupt_and_cleans_tmp(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_path = tmp_dir / "test.task"
            good_bytes = _write_fake_task_zip(model_path)
            digest = hashlib.sha256(good_bytes).hexdigest()

            # Valid file passes without network and writes .sha256 sidecar
            got = vision_pipeline._ensure_model("test.task", "https://example.invalid/test.task", models_dir=tmp_dir)
            self.assertEqual(got, model_path)
            self.assertEqual((tmp_dir / "test.task.sha256").read_text().strip(), digest)

            download_dir = tmp_dir / "checksum-mismatch"
            download_dir.mkdir()
            fake_resp = io.BytesIO(good_bytes)
            with mock.patch("vision_pipeline.urllib.request.urlopen", return_value=fake_resp):
                with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
                    vision_pipeline._ensure_model(
                        "test.task",
                        "https://example.invalid/test.task",
                        expected_sha256="0" * 64,
                        models_dir=download_dir,
                    )
            self.assertFalse((download_dir / "test.task").exists())
            self.assertFalse((download_dir / "test.tmp").exists())

            # Corrupt model bytes while .sha256 stays original -> triggers re-download & cleans .tmp on failure
            model_path.write_bytes(b"X" * 150_000)
            with mock.patch("vision_pipeline.urllib.request.urlopen", side_effect=OSError("offline")):
                with self.assertRaises(OSError):
                    vision_pipeline._ensure_model(
                        "test.task", "https://example.invalid/test.task", models_dir=tmp_dir
                    )
            self.assertFalse((tmp_dir / "test.tmp").exists())

            # Fake non-zip payload served over HTTP is rejected
            fake_resp = io.BytesIO(b"<html>error</html>" * 10_000)
            fake_resp.__enter__ = lambda s=fake_resp: s
            fake_resp.__exit__ = lambda *a: None
            with mock.patch("vision_pipeline.urllib.request.urlopen", return_value=fake_resp):
                with self.assertRaises(RuntimeError):
                    vision_pipeline._ensure_model(
                        "test.task", "https://example.invalid/test.task", models_dir=tmp_dir
                    )
            self.assertFalse((tmp_dir / "test.tmp").exists())


if __name__ == "__main__":
    unittest.main()
