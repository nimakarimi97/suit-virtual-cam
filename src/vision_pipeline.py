"""Face + Pose + Hand + segmentation pipeline (MediaPipe Tasks).

Layer order: shirt -> tie -> jacket -> sleeves, then the real foreground
(face, hair, neck, hands/fingers, held objects) is restored on top via a
refined person matte. Garment opacity fades in/out on tracking loss instead
of popping. Per-stage timings land in ``last_metrics`` for the profiler
overlay and benchmark tool.
"""

from __future__ import annotations

import hashlib
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from compositing import (
    FadeController,
    LightingMatcher,
    TemporalMatte,
    add_matched_grain,
    blend_over,
    estimate_frame_noise,
    hand_foreground_mask,
    refine_person_matte,
    render_shaded_sleeves,
)
from filters import Point2DFilter, SuitPlacement, compute_suit_placement

JAW_CONTOUR_IDX = [
    234, 93, 132, 58, 172, 136, 150, 149, 176, 148,
    152,
    377, 400, 378, 379, 365, 397, 288, 361, 323, 454,
]

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
_MODEL_BASE = "https://storage.googleapis.com/mediapipe-models"
POSE_MODEL_URL = f"{_MODEL_BASE}/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
FACE_MODEL_URL = f"{_MODEL_BASE}/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
HAND_MODEL_URL = f"{_MODEL_BASE}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"


def _ensure_model(filename: str, url: str) -> Path:
    """Download a model once; verify it is non-trivial and record its hash."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / filename
    if not path.exists() or path.stat().st_size < 100_000:
        print(f"Downloading MediaPipe model {filename}...")
        tmp = path.with_suffix(".tmp")
        urllib.request.urlretrieve(url, tmp)
        if tmp.stat().st_size < 100_000:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded model {filename} looks truncated")
        tmp.replace(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        (MODELS_DIR / f"{filename}.sha256").write_text(digest + "\n", encoding="utf-8")
    return path


@dataclass
class PipelineConfig:
    collar_offset: float = 0.0
    width_scale: float = 1.0
    enable_face_mesh: bool = True
    enable_arm_sleeves: bool = True
    enable_hand_occlusion: bool = True
    enable_hands: bool = True
    enable_lighting_match: bool = True
    enable_grain_match: bool = True
    jacket_bgr: tuple[int, int, int] = (62, 34, 22)
    cuff_bgr: tuple[int, int, int] = (251, 247, 245)


@dataclass
class FrameMetrics:
    pose_ms: float = 0.0
    face_ms: float = 0.0
    hand_ms: float = 0.0
    composite_ms: float = 0.0
    total_ms: float = 0.0
    tracked: bool = False
    opacity: float = 0.0
    hands_found: int = 0
    adaptive_skip: bool = False


class SuitVisionPipeline:
    """Tracks face, neck, shoulders, arms and hands; composites the suit."""

    def __init__(self, suit_bgra: np.ndarray, config: PipelineConfig | None = None) -> None:
        self.suit_bgra = suit_bgra
        self.config = config or PipelineConfig()
        self.last_metrics = FrameMetrics()

        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._vision = vision
        pose_path = _ensure_model("pose_landmarker_lite.task", POSE_MODEL_URL)
        self._pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(pose_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.45,
                min_pose_presence_confidence=0.45,
                min_tracking_confidence=0.45,
                output_segmentation_masks=True,
            )
        )

        self._face = None
        if self.config.enable_face_mesh:
            face_path = _ensure_model("face_landmarker.task", FACE_MODEL_URL)
            self._face = vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(face_path)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_faces=1,
                    min_face_detection_confidence=0.45,
                    min_face_presence_confidence=0.45,
                    min_tracking_confidence=0.45,
                )
            )

        self._hands = None
        if self.config.enable_hands and self.config.enable_hand_occlusion:
            hand_path = _ensure_model("hand_landmarker.task", HAND_MODEL_URL)
            self._hands = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(hand_path)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=0.4,
                    min_hand_presence_confidence=0.4,
                    min_tracking_confidence=0.4,
                )
            )

        self._start_ms = int(time.monotonic() * 1000)
        self._last_ts_ms = -1
        self._frame_idx = 0
        self._frame_ms_ema = 16.0
        self._rng = np.random.default_rng(1234)
        self._noise_sigma = 0.0

        self._l_sh = Point2DFilter(min_cutoff=1.4, beta=0.05)
        self._r_sh = Point2DFilter(min_cutoff=1.4, beta=0.05)
        self._l_el = Point2DFilter(min_cutoff=1.3, beta=0.05)
        self._r_el = Point2DFilter(min_cutoff=1.3, beta=0.05)
        self._l_wr = Point2DFilter(min_cutoff=1.6, beta=0.08)
        self._r_wr = Point2DFilter(min_cutoff=1.6, beta=0.08)
        self._hip = Point2DFilter(min_cutoff=1.0, beta=0.02)
        self._chin = Point2DFilter(min_cutoff=1.8, beta=0.06)

        self._fade = FadeController()
        self._lighting = LightingMatcher()
        self._temporal_matte = TemporalMatte()
        self._last_layer: tuple[np.ndarray, np.ndarray] | None = None  # (bgr, alpha)
        self._cached_jaw: np.ndarray | None = None
        self._cached_chin: tuple[float, float] | None = None
        self._cached_hands: list[list[tuple[float, float]]] = []

    def set_wardrobe(self, suit_bgra, jacket_bgr, cuff_bgr) -> None:
        self.suit_bgra = suit_bgra
        self.config.jacket_bgr = jacket_bgr
        self.config.cuff_bgr = cuff_bgr

    def close(self) -> None:
        self._pose.close()
        if self._face is not None:
            self._face.close()
        if self._hands is not None:
            self._hands.close()

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _filtered_lm(lm, idx, fw, fh, now, pfilter):
        pt = lm[idx]
        vis = getattr(pt, "visibility", 1.0)
        if vis is not None and vis < 0.30:
            return None
        return pfilter.filter(pt.x * fw, pt.y * fh, now)

    def _foreground_mask(self, frame_shape, seg_mask, jaw_pts, placement, hands_px):
        """Pixels that must stay in front of the garment (1 = foreground)."""
        fh, fw = frame_shape
        person = None
        if seg_mask is not None:
            person = self._temporal_matte.update(refine_person_matte(seg_mask, frame_shape))

        head = np.zeros((fh, fw), dtype=np.float32)
        if jaw_pts is not None and len(jaw_pts) >= 5:
            poly = np.vstack([
                [[0, 0], [fw, 0]],
                [[fw, int(jaw_pts[-1][1])]],
                jaw_pts[::-1].astype(np.int32),
                [[0, int(jaw_pts[0][1])]],
            ])
            cv2.fillPoly(head, [poly], 1.0)
        else:
            cut_y = max(0, int(placement.collar_top_y + placement.shoulder_width * 0.08))
            head[:cut_y, :] = 1.0
        neck_w = max(8, int(placement.shoulder_width * 0.16))
        neck_h = max(8, int(placement.shoulder_width * 0.17))
        cv2.ellipse(
            head,
            (int(placement.neck_center[0]), int(placement.collar_top_y + neck_h * 0.25)),
            (neck_w, neck_h), 0, 0, 360, 1.0, -1,
        )
        if person is not None:
            # Only restore real person pixels, not background above shoulders.
            head = head * np.clip(person * 1.25, 0.0, 1.0)

        fg = head
        if self.config.enable_hand_occlusion and hands_px:
            dilation = max(5, int(placement.shoulder_width * 0.022))
            hand_mask = hand_foreground_mask(frame_shape, hands_px, dilation_px=dilation)
            if person is not None:
                # Boost the matte inside the hand hull: segmentation often
                # under-segments fingers, and clipped fingers are the worst
                # artifact. Background between fingers stays garment because
                # the matte there is near zero.
                hand_mask = hand_mask * np.clip(person * 1.6, 0.0, 1.0)
            fg = np.maximum(fg, hand_mask)
        elif self.config.enable_hand_occlusion and placement.raised_hand_centers:
            # Fallback when the hand model found nothing: wrist circles.
            radius = max(14, int(placement.shoulder_width * 0.115))
            for hx, hy in placement.raised_hand_centers:
                cv2.circle(fg, (int(hx), int(hy)), radius, 1.0, -1)
            if person is not None:
                fg = fg * np.clip(person * 1.4, 0.0, 1.0)
            fg = cv2.GaussianBlur(fg, (9, 9), 0)
        return np.clip(fg, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _collar_shadow(suit_bgr, placement):
        """Soft ambient occlusion under the chin / around the collar."""
        fh, fw = suit_bgr.shape[:2]
        shadow = np.ones((fh, fw), dtype=np.float32)
        cx, cy = placement.neck_center
        axes = (max(10, int(placement.shoulder_width * 0.30)),
                max(8, int(placement.shoulder_width * 0.16)))
        cv2.ellipse(shadow, (int(cx), int(cy + axes[1] * 0.55)), axes, 0, 0, 360, 0.72, -1)
        shadow = cv2.GaussianBlur(shadow, (0, 0), sigmaX=axes[0] * 0.35)
        return np.clip(suit_bgr.astype(np.float32) * shadow[:, :, None], 0, 255).astype(np.uint8)

    def _fade_out_frame(self, frame_bgr, now):
        opacity = self._fade.update(False, now)
        self.last_metrics.tracked = False
        self.last_metrics.opacity = opacity
        if opacity <= 0.01 or self._last_layer is None:
            return frame_bgr
        layer_bgr, layer_alpha = self._last_layer
        if layer_bgr.shape[:2] != frame_bgr.shape[:2]:
            return frame_bgr
        return blend_over(frame_bgr, layer_bgr, layer_alpha * opacity)

    # -- main --------------------------------------------------------------
    def process_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        t_start = time.monotonic()
        fh, fw = frame_bgr.shape[:2]
        now = t_start
        self._frame_idx += 1
        ts_ms = max(self._last_ts_ms + 1, int(now * 1000) - self._start_ms)
        self._last_ts_ms = ts_ms
        metrics = FrameMetrics()

        # Adaptive quality: under load, run face/hand on alternate frames
        # and reuse the cached result for one frame.
        adaptive = self._frame_ms_ema > 38.0
        run_secondary = (not adaptive) or (self._frame_idx % 2 == 0)
        metrics.adaptive_skip = adaptive and not run_secondary

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        t0 = time.monotonic()
        pose_res = self._pose.detect_for_video(mp_img, ts_ms)
        metrics.pose_ms = (time.monotonic() - t0) * 1000.0
        if not pose_res.pose_landmarks:
            out = self._fade_out_frame(frame_bgr, now)
            self._finish_metrics(metrics, t_start)
            return out

        lm = pose_res.pose_landmarks[0]
        PL = self._vision.PoseLandmark
        sh_l = self._filtered_lm(lm, PL.LEFT_SHOULDER, fw, fh, now, self._l_sh)
        sh_r = self._filtered_lm(lm, PL.RIGHT_SHOULDER, fw, fh, now, self._r_sh)
        if sh_l is None or sh_r is None:
            out = self._fade_out_frame(frame_bgr, now)
            self._finish_metrics(metrics, t_start)
            return out
        el_l = self._filtered_lm(lm, PL.LEFT_ELBOW, fw, fh, now, self._l_el)
        el_r = self._filtered_lm(lm, PL.RIGHT_ELBOW, fw, fh, now, self._r_el)
        wr_l = self._filtered_lm(lm, PL.LEFT_WRIST, fw, fh, now, self._l_wr)
        wr_r = self._filtered_lm(lm, PL.RIGHT_WRIST, fw, fh, now, self._r_wr)

        hip_center = None
        l_hip, r_hip = lm[PL.LEFT_HIP], lm[PL.RIGHT_HIP]
        if (getattr(l_hip, "visibility", 0) or 0) > 0.3 and (getattr(r_hip, "visibility", 0) or 0) > 0.3:
            hip_center = self._hip.filter(
                (l_hip.x + r_hip.x) * 0.5 * fw, (l_hip.y + r_hip.y) * 0.5 * fh, now)

        jaw_pts, chin_pt = self._cached_jaw, self._cached_chin
        face_center = ((sh_l[0] + sh_r[0]) * 0.5,
                       min(sh_l[1], sh_r[1]) - abs(sh_r[0] - sh_l[0]) * 0.45)
        if self._face is not None and run_secondary:
            t0 = time.monotonic()
            face_res = self._face.detect_for_video(mp_img, ts_ms)
            metrics.face_ms = (time.monotonic() - t0) * 1000.0
            if face_res.face_landmarks:
                flm = face_res.face_landmarks[0]
                jaw_pts = np.array([[flm[i].x * fw, flm[i].y * fh] for i in JAW_CONTOUR_IDX],
                                   dtype=np.float32)
                chin_pt = self._chin.filter(flm[152].x * fw, flm[152].y * fh, now)
                face_center = (flm[1].x * fw, flm[1].y * fh)
                self._cached_jaw, self._cached_chin = jaw_pts, chin_pt

        hands_px = self._cached_hands
        if self._hands is not None and run_secondary:
            t0 = time.monotonic()
            hand_res = self._hands.detect_for_video(mp_img, ts_ms)
            metrics.hand_ms = (time.monotonic() - t0) * 1000.0
            hands_px = [
                [(pt.x * fw, pt.y * fh) for pt in hand]
                for hand in (hand_res.hand_landmarks or [])
            ]
            self._cached_hands = hands_px
        metrics.hands_found = len(hands_px)

        t0 = time.monotonic()
        sh, sw = self.suit_bgra.shape[:2]
        placement: SuitPlacement = compute_suit_placement(
            suit_size=(sw, sh),
            left_shoulder=sh_l, right_shoulder=sh_r,
            left_elbow=el_l, right_elbow=el_r,
            left_wrist=wr_l, right_wrist=wr_r,
            hip_center=hip_center, chin_point=chin_pt,
            collar_offset=self.config.collar_offset,
            width_scale=self.config.width_scale,
        )
        affine = cv2.getAffineTransform(placement.src_points, placement.dst_points)
        warped = cv2.warpAffine(
            self.suit_bgra, affine, (fw, fh),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )

        if self.config.enable_arm_sleeves and placement.arms:
            sleeves = render_shaded_sleeves(
                (fh, fw), placement.arms, placement.shoulder_width,
                self.config.jacket_bgr, self.config.cuff_bgr,
                width_scale=self.config.width_scale,
            )
            torso_a = warped[:, :, 3:4].astype(np.float32) / 255.0
            sleeve_a = sleeves[:, :, 3:4].astype(np.float32) / 255.0
            # Torso over sleeves at the shoulder seam; sleeves elsewhere.
            suit_bgr = (torso_a * warped[:, :, :3]
                        + (1.0 - torso_a) * sleeves[:, :, :3]).astype(np.uint8)
            suit_alpha = np.maximum(torso_a, sleeve_a)[:, :, 0]
        else:
            suit_bgr = warped[:, :, :3]
            suit_alpha = warped[:, :, 3].astype(np.float32) / 255.0

        suit_bgr = self._collar_shadow(suit_bgr, placement)

        if self.config.enable_lighting_match:
            self._lighting.update(
                frame_bgr, face_center,
                radius=max(20, int(placement.shoulder_width * 0.18)))
            suit_bgr = self._lighting.apply(suit_bgr)

        if self.config.enable_grain_match:
            if self._frame_idx % 30 == 1:
                self._noise_sigma = estimate_frame_noise(frame_bgr)
            suit_bgr = add_matched_grain(suit_bgr, suit_alpha, self._noise_sigma, self._rng)

        seg_mask = None
        if pose_res.segmentation_masks:
            seg_mask = pose_res.segmentation_masks[0].numpy_view()
        foreground = self._foreground_mask((fh, fw), seg_mask, jaw_pts, placement, hands_px)

        opacity = self._fade.update(True, now)
        effective_alpha = suit_alpha * (1.0 - foreground)
        self._last_layer = (suit_bgr.copy(), effective_alpha.copy())
        out = blend_over(frame_bgr, suit_bgr, effective_alpha * opacity)
        metrics.composite_ms = (time.monotonic() - t0) * 1000.0
        metrics.tracked = True
        metrics.opacity = opacity
        self._finish_metrics(metrics, t_start)
        return out

    def _finish_metrics(self, metrics: FrameMetrics, t_start: float) -> None:
        metrics.total_ms = (time.monotonic() - t_start) * 1000.0
        self._frame_ms_ema = 0.9 * self._frame_ms_ema + 0.1 * metrics.total_ms
        self.last_metrics = metrics
