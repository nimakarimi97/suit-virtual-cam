"""Automated hands and arms stress-test suite (9 scenarios, synthetic, no camera).

Scenarios:
  1. waving
  2. pointing
  3. typing_pose
  4. crossed_arms
  5. fist
  6. overlapping_hands
  7. hand_in_front_of_face
  8. hand_leaving_reentering_frame
  9. fast_motion
"""

from __future__ import annotations

import hashlib
import io
import math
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
from compositing import HAND_TIP_IDX, hand_foreground_mask, render_shaded_sleeves  # noqa: E402
from filters import compute_suit_placement  # noqa: E402

FRAME_W, FRAME_H = 1280, 720
HAND_FINGERTIP_FG_MIN = 0.95
HAND_GARMENT_ALPHA_MAX = 0.05
SLEEVE_CUFF_WRIST_TOL_PX = 18.0
FAST_MOTION_WRIST_LAG_MAX_PX = 35.0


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


def _hand_pose(
    wrist: tuple[float, float],
    scale: float = 110.0,
    curled: tuple[bool, bool, bool, bool, bool] = (False, False, False, False, False),
    tilt_rad: float = 0.0,
) -> list[tuple[float, float]]:
    """Build 21 realistic pixel-space hand landmarks (thumb..pinky)."""
    wx, wy = wrist
    # Base angles fanning upward (-pi/2) with spread.
    base_angles = (-2.25, -1.85, -1.57, -1.30, -1.02)
    palm_len = (0.36, 0.52, 0.54, 0.50, 0.45)
    finger_len = (0.42, 0.56, 0.62, 0.56, 0.44)
    pts: list[tuple[float, float]] = [(wx, wy)]
    for fi in range(5):
        ang = base_angles[fi] + tilt_rad
        dx, dy = math.cos(ang), math.sin(ang)
        mcp_r = scale * palm_len[fi]
        mx, my = wx + dx * mcp_r, wy + dy * mcp_r
        f_total = scale * (0.16 if curled[fi] else finger_len[fi])
        for j in range(1, 5):
            if j == 1:
                pts.append((wx + dx * (mcp_r * 0.65) if fi == 0 else mx,
                            wy + dy * (mcp_r * 0.65) if fi == 0 else my))
            else:
                frac = (j - 1) / 3.0
                if curled[fi] and j >= 3:
                    # Curl back toward palm center.
                    pts.append((mx - dx * f_total * (frac - 0.35), my - dy * f_total * (frac - 0.35)))
                else:
                    pts.append((mx + dx * f_total * frac, my + dy * f_total * frac))
    return pts


def _pose_lm_px(
    l_sh=(440, 360),
    r_sh=(840, 360),
    l_el=(380, 520),
    r_el=(900, 520),
    l_wr=(430, 650),
    r_wr=(850, 650),
) -> list[_Pt]:
    lm = [_Pt(0.5, 0.28) for _ in range(33)]
    lm[_PoseLandmark.NOSE] = _Pt(0.5, 190 / FRAME_H)
    for idx, (x, y) in (
        (_PoseLandmark.LEFT_SHOULDER, l_sh),
        (_PoseLandmark.RIGHT_SHOULDER, r_sh),
        (_PoseLandmark.LEFT_ELBOW, l_el),
        (_PoseLandmark.RIGHT_ELBOW, r_el),
        (_PoseLandmark.LEFT_WRIST, l_wr),
        (_PoseLandmark.RIGHT_WRIST, r_wr),
        (_PoseLandmark.LEFT_HIP, (500, 700)),
        (_PoseLandmark.RIGHT_HIP, (780, 700)),
    ):
        lm[idx] = _Pt(x / FRAME_W, y / FRAME_H)
    return lm


def _face_lm_px(cx: float = 640.0, cy: float = 210.0) -> list[_Pt]:
    flm = [_Pt(cx / FRAME_W, cy / FRAME_H) for _ in range(468)]
    n = len(vision_pipeline.JAW_CONTOUR_IDX)
    for k, idx in enumerate(vision_pipeline.JAW_CONTOUR_IDX):
        t = (k / max(1, n - 1)) * 2.0 - 1.0  # -1..1
        jx = cx + t * 95.0
        jy = cy + 90.0 * (1.0 - 0.35 * t * t)
        flm[idx] = _Pt(jx / FRAME_W, jy / FRAME_H)
    flm[152] = _Pt(cx / FRAME_W, (cy + 92.0) / FRAME_H)
    flm[1] = _Pt(cx / FRAME_W, cy / FRAME_H)
    return flm


def _base_seg_mask() -> np.ndarray:
    """Person matte covering head + torso, deliberately zero on outer background."""
    seg = np.zeros((256, 256), dtype=np.float32)
    # Head + neck + torso in normalized 256x256 space
    cv2.ellipse(seg, (128, 72), (24, 34), 0, 0, 360, 0.96, -1)
    cv2.rectangle(seg, (82, 118), (174, 255), 0.95, -1)
    return seg


def _write_fake_task_zip(path: Path, size: int = 120_000) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("weights.bin", b"A" * size)
    path.write_bytes(buf.getvalue())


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


def _build_mock_pipeline(state: dict, suit_bgra: np.ndarray):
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

    class _Task:
        def __init__(self, fn):
            self._fn = fn

        def detect_for_video(self, _img, _ts):
            return self._fn()

        def close(self):
            return None

    vision.PoseLandmarker = SimpleNamespace(
        create_from_options=lambda _o: _Task(
            lambda: SimpleNamespace(
                pose_landmarks=[state["pose"]] if state["pose"] is not None else [],
                segmentation_masks=[SimpleNamespace(numpy_view=lambda: state["seg"])]
                if state["seg"] is not None
                else [],
            )
        )
    )
    vision.FaceLandmarker = SimpleNamespace(
        create_from_options=lambda _o: _Task(
            lambda: SimpleNamespace(face_landmarks=[state["face"]] if state["face"] is not None else [])
        )
    )
    vision.HandLandmarker = SimpleNamespace(
        create_from_options=lambda _o: _Task(
            lambda: SimpleNamespace(
                hand_landmarks=[[_Pt(x / FRAME_W, y / FRAME_H) for x, y in hand] for hand in state["hands"]]
            )
        )
    )
    tasks_py.vision = vision
    tasks.python = tasks_py
    mp.tasks = tasks
    modules = {
        "mediapipe": mp,
        "mediapipe.tasks": tasks,
        "mediapipe.tasks.python": tasks_py,
        "mediapipe.tasks.python.vision": vision,
    }
    return modules


def _measure_cuff_wrist_error_px(
    arm,
    shoulder_width: float,
    jacket_bgr: tuple[int, int, int],
    cuff_bgr: tuple[int, int, int],
) -> tuple[float, float, bool]:
    """Measure (cuff_end_to_wrist_error_px, overshoot_past_wrist_px, elbow_covered) for one arm."""
    if arm.wrist is None:
        return 0.0, 0.0, True
    single = render_shaded_sleeves((FRAME_H, FRAME_W), [arm], shoulder_width, jacket_bgr, cuff_bgr)
    elbow_covered = int(single[int(round(arm.elbow[1])), int(round(arm.elbow[0])), 3]) > 200
    dx, dy = arm.wrist[0] - arm.elbow[0], arm.wrist[1] - arm.elbow[1]
    forearm_len = math.hypot(dx, dy)
    if forearm_len < 4.0:
        return 0.0, 0.0, elbow_covered
    ux, uy = dx / forearm_len, dy / forearm_len
    alpha = single[:, :, 3] > 140
    # Identify cuff-colored pixels (bright shirt cuff relative to dark navy jacket).
    is_cuff = alpha & (single[:, :, 0] > cuff_bgr[0] * 0.55)
    ys, xs = np.where(is_cuff)
    if len(xs) == 0:
        return forearm_len, 0.0, elbow_covered
    proj = (xs.astype(np.float32) - arm.elbow[0]) * ux + (ys.astype(np.float32) - arm.elbow[1]) * uy
    max_proj = float(proj.max())
    err = abs(forearm_len - max_proj)
    overshoot = max(0.0, max_proj - forearm_len)
    return err, overshoot, elbow_covered


def run_stress_scenarios() -> list[dict]:
    """Execute all 9 synthetic hand/arm scenarios and return collected metrics."""
    suit_bgra = build_suit_rgba(jacket="navy", shirt="crisp_white", tie="burgundy")
    # Distinct skin-tone test frame so any garment pixel leakage is measurable.
    frame = np.full((FRAME_H, FRAME_W, 3), (125, 165, 215), dtype=np.uint8)
    face_default = _face_lm_px()
    seg_default = _base_seg_mask()

    scenarios = [
        {
            "name": "waving",
            "l_el": (340, 440), "l_wr": (270, 260),
            "r_el": (900, 520), "r_wr": (850, 650),
            "hands": [_hand_pose((270, 260), scale=110.0, tilt_rad=-0.2)],
        },
        {
            "name": "pointing",
            "l_el": (380, 520), "l_wr": (430, 650),
            "r_el": (820, 490), "r_wr": (670, 420),
            "hands": [_hand_pose((670, 420), scale=110.0, curled=(True, False, True, True, True))],
        },
        {
            "name": "typing_pose",
            "l_el": (370, 540), "l_wr": (520, 620),
            "r_el": (910, 540), "r_wr": (760, 620),
            "hands": [
                _hand_pose((520, 620), scale=95.0, curled=(False, True, True, True, True), tilt_rad=0.4),
                _hand_pose((760, 620), scale=95.0, curled=(False, True, True, True, True), tilt_rad=-0.4),
            ],
        },
        {
            "name": "crossed_arms",
            "l_el": (410, 520), "l_wr": (740, 490),
            "r_el": (870, 520), "r_wr": (540, 490),
            "hands": [
                _hand_pose((740, 490), scale=100.0, tilt_rad=0.6),
                _hand_pose((540, 490), scale=100.0, tilt_rad=-0.6),
            ],
        },
        {
            "name": "fist",
            "l_el": (380, 520), "l_wr": (430, 650),
            "r_el": (860, 490), "r_wr": (710, 430),
            "hands": [_hand_pose((710, 430), scale=105.0, curled=(True, True, True, True, True))],
        },
        {
            "name": "overlapping_hands",
            "l_el": (390, 520), "l_wr": (620, 480),
            "r_el": (890, 520), "r_wr": (650, 470),
            "hands": [
                _hand_pose((620, 480), scale=105.0, tilt_rad=0.25),
                _hand_pose((650, 470), scale=105.0, tilt_rad=-0.25),
            ],
        },
        {
            "name": "hand_in_front_of_face",
            "l_el": (380, 520), "l_wr": (430, 650),
            "r_el": (830, 460), "r_wr": (645, 295),
            "hands": [_hand_pose((645, 295), scale=105.0, tilt_rad=-0.1)],
        },
    ]

    results: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for fname in ("pose_landmarker_lite.task", "face_landmarker.task", "hand_landmarker.task"):
            _write_fake_task_zip(tmp_dir / fname)

        for sc in scenarios:
            state = {
                "pose": _pose_lm_px(l_el=sc["l_el"], r_el=sc["r_el"], l_wr=sc["l_wr"], r_wr=sc["r_wr"]),
                "seg": seg_default,
                "face": face_default,
                "hands": sc["hands"],
            }
            modules = _build_mock_pipeline(state, suit_bgra)
            t = {"now": 100.0}
            with (
                mock.patch("vision_pipeline.time.monotonic", side_effect=lambda: t["now"]),
                mock.patch.dict(sys.modules, modules),
                mock.patch.object(vision_pipeline, "MODELS_DIR", tmp_dir),
                _patch_test_model_hashes(tmp_dir),
            ):
                pipe = vision_pipeline.SuitVisionPipeline(suit_bgra)
                for step in range(8):
                    t["now"] = 100.0 + step * 0.08
                    out = pipe.process_frame(frame)
                effective_alpha = pipe.last_effective_alpha((FRAME_H, FRAME_W))
                placement = compute_suit_placement(
                    suit_size=(suit_bgra.shape[1], suit_bgra.shape[0]),
                    left_shoulder=(440.0, 360.0), right_shoulder=(840.0, 360.0),
                    left_elbow=tuple(map(float, sc["l_el"])), right_elbow=tuple(map(float, sc["r_el"])),
                    left_wrist=tuple(map(float, sc["l_wr"])), right_wrist=tuple(map(float, sc["r_wr"])),
                )
                fg = pipe._foreground_mask((FRAME_H, FRAME_W), seg_default, None, placement, sc["hands"])
                sleeves = render_shaded_sleeves(
                    (FRAME_H, FRAME_W), placement.arms, placement.shoulder_width,
                    pipe.config.jacket_bgr, pipe.config.cuff_bgr,
                )
                pipe.close()

            tip_fg_vals = []
            hand_alphas = []
            max_rgb_diff = 0
            hand_mask = hand_foreground_mask(
                (FRAME_H, FRAME_W), sc["hands"],
                dilation_px=max(5, int(placement.shoulder_width * 0.022)),
            )
            hand_region = hand_mask > 0.95
            if np.any(hand_region):
                hand_alphas.extend(effective_alpha[hand_region].tolist())
            for hand in sc["hands"]:
                for l_idx, (hx, hy) in enumerate(hand):
                    x, y = int(round(hx)), int(round(hy))
                    if 0 <= x < FRAME_W and 0 <= y < FRAME_H:
                        hand_alphas.append(float(effective_alpha[y, x]))
                        diff = int(np.abs(out[y, x].astype(np.int16) - frame[y, x].astype(np.int16)).max())
                        max_rgb_diff = max(max_rgb_diff, diff)
                        if l_idx in HAND_TIP_IDX:
                            tip_fg_vals.append(float(fg[y, x]))

            wrist_errs = []
            overshoots = []
            elbows_ok = True
            for arm in placement.arms:
                if arm.wrist is not None:
                    err, over, el_ok = _measure_cuff_wrist_error_px(
                        arm, placement.shoulder_width, pipe.config.jacket_bgr, pipe.config.cuff_bgr
                    )
                    wrist_errs.append(err)
                    overshoots.append(over)
                    elbows_ok = elbows_ok and el_ok
                # Also ensure combined sleeve layer covers each elbow.
                ex, ey = int(round(arm.elbow[0])), int(round(arm.elbow[1]))
                if 0 <= ex < FRAME_W and 0 <= ey < FRAME_H:
                    elbows_ok = elbows_ok and (int(sleeves[ey, ex, 3]) > 200)

            results.append({
                "name": sc["name"],
                "min_tip_fg": min(tip_fg_vals),
                "max_hand_alpha": max(hand_alphas),
                "max_tip_rgb_diff": max_rgb_diff,
                "max_wrist_err_px": max(wrist_errs),
                "max_overshoot_px": max(overshoots),
                "elbows_covered": elbows_ok,
            })

        # 8. hand_leaving_reentering_frame (partly out -> completely out -> back in)
        leave_frames = [
            ([(120, 420)], _hand_pose((120, 420), scale=105.0)),
            ([(18, 440)], _hand_pose((18, 440), scale=105.0)),  # partly off left edge
            ([], None),                                         # left frame
            ([], None),
            ([(140, 430)], _hand_pose((140, 430), scale=105.0)),  # re-entered
        ]
        state = {"pose": _pose_lm_px(), "seg": seg_default, "face": face_default, "hands": []}
        modules = _build_mock_pipeline(state, suit_bgra)
        t = {"now": 200.0}
        leave_tip_fgs, leave_alphas = [], []
        with (
            mock.patch("vision_pipeline.time.monotonic", side_effect=lambda: t["now"]),
            mock.patch.dict(sys.modules, modules),
            mock.patch.object(vision_pipeline, "MODELS_DIR", tmp_dir),
            _patch_test_model_hashes(tmp_dir),
        ):
            pipe = vision_pipeline.SuitVisionPipeline(suit_bgra)
            for idx_f, (wr_list, hand_pts) in enumerate(leave_frames):
                lx, ly = wr_list[0] if wr_list else (-60, 440)
                state["pose"] = _pose_lm_px(l_el=(320, 500), l_wr=(lx, ly))
                state["hands"] = [hand_pts] if hand_pts is not None else []
                t["now"] = 200.0 + idx_f * 0.1
                pipe.process_frame(frame)
                if hand_pts is not None:
                    ea = pipe.last_effective_alpha((FRAME_H, FRAME_W))
                    pl = compute_suit_placement((1000, 860), (440.0, 360.0), (840.0, 360.0))
                    fg_m = pipe._foreground_mask((FRAME_H, FRAME_W), seg_default, None, pl, [hand_pts])
                    hand_mask = hand_foreground_mask(
                        (FRAME_H, FRAME_W), [hand_pts],
                        dilation_px=max(5, int(pl.shoulder_width * 0.022)),
                    )
                    hand_region = hand_mask > 0.95
                    if np.any(hand_region):
                        leave_alphas.extend(ea[hand_region].tolist())
                    for l_idx, (hx, hy) in enumerate(hand_pts):
                        tx, ty = int(round(hx)), int(round(hy))
                        if 0 <= tx < FRAME_W and 0 <= ty < FRAME_H:
                            leave_alphas.append(float(ea[ty, tx]))
                            if l_idx in HAND_TIP_IDX:
                                leave_tip_fgs.append(float(fg_m[ty, tx]))
            reentry_hands = pipe.last_metrics.hands_found
            pipe.close()
        results.append({
            "name": "hand_leaving_reentering_frame",
            "min_tip_fg": min(leave_tip_fgs),
            "max_hand_alpha": max(leave_alphas),
            "reentry_hands": reentry_hands,
        })

        # 9. fast_motion (55 px/frame sweep across chest & background, 12 frames @ 30fps)
        state = {"pose": _pose_lm_px(), "seg": seg_default, "face": face_default, "hands": []}
        modules = _build_mock_pipeline(state, suit_bgra)
        t = {"now": 300.0}
        fast_tip_fgs, fast_alphas, fast_lags = [], [], []
        with (
            mock.patch("vision_pipeline.time.monotonic", side_effect=lambda: t["now"]),
            mock.patch.dict(sys.modules, modules),
            mock.patch.object(vision_pipeline, "MODELS_DIR", tmp_dir),
            _patch_test_model_hashes(tmp_dir),
        ):
            pipe = vision_pipeline.SuitVisionPipeline(suit_bgra)
            for step in range(12):
                wx = 260.0 + step * 55.0
                wy = 520.0 - step * 18.0
                hand_pts = _hand_pose((wx, wy), scale=100.0)
                state["pose"] = _pose_lm_px(l_el=(360, 540), l_wr=(wx, wy))
                state["hands"] = [hand_pts]
                t["now"] = 300.0 + step * (1.0 / 30.0)
                pipe.process_frame(frame)
                ea = pipe.last_effective_alpha((FRAME_H, FRAME_W))
                pl = compute_suit_placement((1000, 860), (440.0, 360.0), (840.0, 360.0))
                fg_m = pipe._foreground_mask((FRAME_H, FRAME_W), seg_default, None, pl, [hand_pts])
                hand_mask = hand_foreground_mask(
                    (FRAME_H, FRAME_W), [hand_pts],
                    dilation_px=max(5, int(pl.shoulder_width * 0.022)),
                )
                hand_region = hand_mask > 0.95
                if np.any(hand_region):
                    fast_alphas.extend(ea[hand_region].tolist())
                for l_idx, (hx, hy) in enumerate(hand_pts):
                    tx, ty = int(round(hx)), int(round(hy))
                    if 0 <= tx < FRAME_W and 0 <= ty < FRAME_H:
                        fast_alphas.append(float(ea[ty, tx]))
                        if l_idx in HAND_TIP_IDX:
                            fast_tip_fgs.append(float(fg_m[ty, tx]))
                if step >= 3:
                    # Measure filtered wrist tracking lag relative to true wrist at 55 px/frame.
                    filtered_wr = (pipe._l_wr._fx._x_prev, pipe._l_wr._fy._x_prev)
                    lag = math.hypot(filtered_wr[0] - wx, filtered_wr[1] - wy)
                    fast_lags.append(lag)
            pipe.close()
        results.append({
            "name": "fast_motion",
            "min_tip_fg": min(fast_tip_fgs),
            "max_hand_alpha": max(fast_alphas),
            "max_wrist_lag_px": max(fast_lags),
        })

    return results


class TestHandsArmsStress(unittest.TestCase):
    def test_all_nine_hand_and_arm_scenarios(self):
        metrics = run_stress_scenarios()
        self.assertEqual(len(metrics), 9)
        for m in metrics:
            name = m["name"]
            self.assertGreaterEqual(m["min_tip_fg"], HAND_FINGERTIP_FG_MIN, name)
            self.assertLessEqual(m["max_hand_alpha"], HAND_GARMENT_ALPHA_MAX, name)
            if "max_tip_rgb_diff" in m:
                self.assertEqual(m["max_tip_rgb_diff"], 0, name)
            if "max_wrist_err_px" in m:
                self.assertLessEqual(m["max_wrist_err_px"], SLEEVE_CUFF_WRIST_TOL_PX, name)
                self.assertLessEqual(m["max_overshoot_px"], 4.0, name)
                self.assertTrue(m["elbows_covered"], name)
            if "reentry_hands" in m:
                self.assertEqual(m["reentry_hands"], 1, name)
            if "max_wrist_lag_px" in m:
                self.assertLessEqual(m["max_wrist_lag_px"], FAST_MOTION_WRIST_LAG_MAX_PX, name)


if __name__ == "__main__":
    if "--report" in sys.argv:
        for row in run_stress_scenarios():
            print(row)
    else:
        unittest.main()
