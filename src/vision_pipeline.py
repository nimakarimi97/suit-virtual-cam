"""Face + Pose + Hand + segmentation pipeline (MediaPipe Tasks).

Layer order: shirt -> tie -> jacket -> sleeves, then the real foreground
(face, hair, neck, hands/fingers, held objects) is restored on top via a
refined person matte. Garment opacity fades in/out on tracking loss instead
of popping. Per-stage timings land in ``last_metrics`` for the profiler
overlay and benchmark tool.
"""

from __future__ import annotations

import hashlib
import math
import sys
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from compositing import (
    FadeController,
    LightingMatcher,
    TemporalMatte,
    add_matched_grain,
    apply_collar_shadow,
    blend_over,
    estimate_frame_noise,
    hand_foreground_mask,
    refine_person_matte,
    render_shaded_sleeves_roi,
)
from filters import Point2DFilter, SuitPlacement, compute_suit_placement

JAW_CONTOUR_IDX = [
    234, 93, 132, 58, 172, 136, 150, 149, 176, 148,
    152,
    377, 400, 378, 379, 365, 397, 288, 361, 323, 454,
]

def _default_models_dir() -> Path:
    """Resolve a writable directory for downloaded MediaPipe model bundles."""
    if getattr(sys, "frozen", False):
        candidate = Path(sys.executable).resolve().parent / "models"
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".write_test"
            probe.write_text("", encoding="utf-8")
            probe.unlink()
            return candidate
        except OSError:
            return Path.home() / ".cache" / "suit-virtual-cam" / "models"
    return Path(__file__).resolve().parent.parent / "models"


MODELS_DIR = _default_models_dir()
_MODEL_BASE = "https://storage.googleapis.com/mediapipe-models"
POSE_MODEL_URL = f"{_MODEL_BASE}/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
FACE_MODEL_URL = f"{_MODEL_BASE}/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
HAND_MODEL_URL = f"{_MODEL_BASE}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
POSE_MODEL_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"
FACE_MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
HAND_MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_valid_model_file(path: Path, sha_path: Path, expected_sha256: str | None = None) -> bool:
    if not path.exists() or path.stat().st_size < 100_000:
        return False
    if not zipfile.is_zipfile(path):
        return False
    actual = _file_sha256(path)
    if expected_sha256 is not None and actual != expected_sha256.lower():
        return False
    if sha_path.exists():
        recorded = sha_path.read_text(encoding="utf-8", errors="replace").strip().lower()
        if recorded and actual != recorded:
            return False
    else:
        sha_path.write_text(actual + "\n", encoding="utf-8")
    return True


def _ensure_model(
    filename: str,
    url: str,
    expected_sha256: str | None = None,
    models_dir: Path | None = None,
) -> Path:
    """Download a model once; verify archive integrity and SHA-256 sidecar."""
    target_dir = models_dir if models_dir is not None else MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / filename
    sha_path = target_dir / f"{filename}.sha256"
    if _is_valid_model_file(path, sha_path, expected_sha256=expected_sha256):
        return path

    print(f"Downloading MediaPipe model {filename}...")
    tmp = path.with_suffix(".tmp")
    hasher = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=30.0) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                hasher.update(chunk)
                out.write(chunk)
        if tmp.stat().st_size < 100_000:
            raise RuntimeError(f"Downloaded model {filename} looks truncated")
        if not zipfile.is_zipfile(tmp):
            raise RuntimeError(f"Downloaded model {filename} is not a valid task archive")
        digest = hasher.hexdigest()
        if expected_sha256 is not None and digest != expected_sha256.lower():
            raise RuntimeError(
                f"Downloaded model {filename} checksum mismatch: {digest} != {expected_sha256.lower()}"
            )
        tmp.replace(path)
        sha_path.write_text(digest + "\n", encoding="utf-8")
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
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

        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._vision = vision
        self._pose = None
        self._face = None
        self._hands = None
        self._last_layer: tuple[np.ndarray, np.ndarray, tuple[int, int, int, int], tuple[int, int]] | None = None

        try:
            pose_path = _ensure_model(
                "pose_landmarker_lite.task", POSE_MODEL_URL, expected_sha256=POSE_MODEL_SHA256
            )
            self._pose = vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_buffer=pose_path.read_bytes()),
                    running_mode=vision.RunningMode.VIDEO,
                    num_poses=1,
                    min_pose_detection_confidence=0.45,
                    min_pose_presence_confidence=0.45,
                    min_tracking_confidence=0.45,
                    output_segmentation_masks=True,
                )
            )

            if self.config.enable_face_mesh:
                face_path = _ensure_model(
                    "face_landmarker.task", FACE_MODEL_URL, expected_sha256=FACE_MODEL_SHA256
                )
                self._face = vision.FaceLandmarker.create_from_options(
                    vision.FaceLandmarkerOptions(
                        base_options=mp_python.BaseOptions(model_asset_buffer=face_path.read_bytes()),
                        running_mode=vision.RunningMode.VIDEO,
                        num_faces=1,
                        min_face_detection_confidence=0.45,
                        min_face_presence_confidence=0.45,
                        min_tracking_confidence=0.45,
                    )
                )

            if self.config.enable_hands and self.config.enable_hand_occlusion:
                hand_path = _ensure_model(
                    "hand_landmarker.task", HAND_MODEL_URL, expected_sha256=HAND_MODEL_SHA256
                )
                self._hands = vision.HandLandmarker.create_from_options(
                    vision.HandLandmarkerOptions(
                        base_options=mp_python.BaseOptions(model_asset_buffer=hand_path.read_bytes()),
                        running_mode=vision.RunningMode.VIDEO,
                        num_hands=2,
                        min_hand_detection_confidence=0.4,
                        min_hand_presence_confidence=0.4,
                        min_tracking_confidence=0.4,
                    )
                )
        except Exception:
            self.close()
            raise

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
        self._cached_jaw: np.ndarray | None = None
        self._cached_chin: tuple[float, float] | None = None
        self._cached_face_center: tuple[float, float] | None = None
        self._face_cache_age = 0
        self._cached_hands: list[list[tuple[float, float]]] = []
        self._hand_cache_age = 0
        self._was_tracked = False

    def set_wardrobe(self, suit_bgra, jacket_bgr, cuff_bgr) -> None:
        self.suit_bgra = suit_bgra
        self.config.jacket_bgr = jacket_bgr
        self.config.cuff_bgr = cuff_bgr
        self._last_layer = None

    def _clear_secondary_caches(self) -> None:
        self._cached_jaw = None
        self._cached_chin = None
        self._cached_face_center = None
        self._face_cache_age = 0
        self._cached_hands = []
        self._hand_cache_age = 0

    def reset_temporal_state(self) -> None:
        """Reset fade, temporal matte, and secondary caches after long pauses."""
        self._fade = FadeController()
        self._temporal_matte = TemporalMatte()
        self._last_layer = None
        self._was_tracked = False
        self._clear_secondary_caches()

    def close(self) -> None:
        errors: list[Exception] = []
        for attr in ("_pose", "_face", "_hands"):
            obj = getattr(self, attr, None)
            setattr(self, attr, None)
            if obj is not None:
                try:
                    obj.close()
                except Exception as exc:
                    errors.append(exc)
        self._last_layer = None
        if errors:
            raise errors[0]

    def __enter__(self) -> SuitVisionPipeline:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _filtered_lm(lm, idx, fw, fh, now, pfilter):
        pt = lm[idx]
        vis = getattr(pt, "visibility", 1.0)
        if not math.isfinite(pt.x) or not math.isfinite(pt.y):
            return None
        if vis is not None and (not math.isfinite(vis) or vis < 0.30):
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
            cv2.fillPoly(head, [poly], 1.0, lineType=cv2.LINE_AA)
        else:
            cut_y = max(0, int(placement.collar_top_y))
            head[:cut_y, :] = 1.0
        neck_w = max(8, int(placement.shoulder_width * 0.16))
        neck_h = max(8, int(placement.shoulder_width * 0.17))
        cv2.ellipse(
            head,
            (int(placement.neck_center[0] + math.sin(placement.roll) * neck_h),
             int(placement.neck_center[1] - math.cos(placement.roll) * neck_h)),
            (neck_w, neck_h), math.degrees(placement.roll), 0, 360, 1.0, -1, lineType=cv2.LINE_AA,
        )
        # Soften jawline/neck contour so polygon edges never look cut out.
        head = cv2.GaussianBlur(head, (3, 3), 0)
        if person is not None:
            # Slightly tighten outer hair/neck fringe to suppress background wall halos.
            person_edge = np.power(np.clip(person * 1.25, 0.0, 1.0), 1.12)
            head = head * person_edge

        fg = head
        if self.config.enable_hand_occlusion and hands_px:
            dilation = max(5, int(placement.shoulder_width * 0.022))
            hand_mask = hand_foreground_mask(frame_shape, hands_px, dilation_px=dilation)
            fg = np.maximum(fg, hand_mask)
        elif self.config.enable_hand_occlusion and placement.raised_hand_centers:
            # Fallback when the hand model found nothing: wrist circles.
            wrist_mask = np.zeros((fh, fw), dtype=np.float32)
            radius = max(14, int(placement.shoulder_width * 0.115))
            for hx, hy in placement.raised_hand_centers:
                cv2.circle(wrist_mask, (int(hx), int(hy)), radius, 1.0, -1)
            if person is not None:
                wrist_mask = wrist_mask * np.clip(person * 1.4, 0.0, 1.0)
            wrist_mask = cv2.GaussianBlur(wrist_mask, (9, 9), 0)
            fg = np.maximum(fg, wrist_mask)
        return np.clip(fg, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _collar_shadow(
        suit_bgr: np.ndarray,
        placement: SuitPlacement,
        chin_point: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Soft ambient occlusion under the chin / around the collar."""
        return apply_collar_shadow(
            suit_bgr,
            placement.neck_center,
            placement.shoulder_width,
            chin_point=chin_point,
            roll=placement.roll,
        )

    def last_effective_alpha(self, frame_shape: tuple[int, int]) -> np.ndarray:
        """Return the full-frame effective garment alpha from the last tracked frame."""
        fh, fw = frame_shape
        full = np.zeros((fh, fw), dtype=np.float32)
        if self._last_layer is None:
            return full
        _bgr, alpha_roi, (gx0, gy0, gx1, gy1), layer_shape = self._last_layer
        if layer_shape != (fh, fw):
            return full
        full[gy0:gy1, gx0:gx1] = alpha_roi
        return full

    def _fade_out_frame(self, frame_bgr: np.ndarray, now: float, metrics: FrameMetrics) -> np.ndarray:
        self._was_tracked = False
        self._clear_secondary_caches()
        t_comp = time.monotonic()
        opacity = self._fade.update(False, now)
        metrics.tracked = False
        metrics.opacity = opacity
        if opacity <= 0.01 or self._last_layer is None:
            if opacity <= 0.01:
                self._last_layer = None
            metrics.composite_ms = (time.monotonic() - t_comp) * 1000.0
            return frame_bgr
        layer_bgr, layer_alpha, (gx0, gy0, gx1, gy1), layer_shape = self._last_layer
        if layer_shape != frame_bgr.shape[:2]:
            self._last_layer = None
            metrics.composite_ms = (time.monotonic() - t_comp) * 1000.0
            return frame_bgr
        out = frame_bgr.copy()
        out[gy0:gy1, gx0:gx1] = blend_over(out[gy0:gy1, gx0:gx1], layer_bgr, layer_alpha * opacity)
        metrics.composite_ms = (time.monotonic() - t_comp) * 1000.0
        return out

    # -- main --------------------------------------------------------------
    def process_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        if self._pose is None:
            raise RuntimeError("SuitVisionPipeline is closed")
        t_start = time.monotonic()
        fh, fw = frame_bgr.shape[:2]
        now = t_start
        self._frame_idx += 1
        ts_ms = max(self._last_ts_ms + 1, int(now * 1000) - self._start_ms)
        self._last_ts_ms = ts_ms
        metrics = FrameMetrics()

        # Adaptive quality: under load, run face/hand on alternate frames
        # and reuse the cached result for at most one frame (never across recovery).
        adaptive = self._frame_ms_ema > 38.0
        run_secondary = (not self._was_tracked) or (not adaptive) or (self._frame_idx % 2 == 0)
        metrics.adaptive_skip = adaptive and not run_secondary

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        t0 = time.monotonic()
        pose_res = self._pose.detect_for_video(mp_img, ts_ms)
        metrics.pose_ms = (time.monotonic() - t0) * 1000.0
        if not pose_res.pose_landmarks:
            out = self._fade_out_frame(frame_bgr, now, metrics)
            self._finish_metrics(metrics, t_start)
            return out

        lm = pose_res.pose_landmarks[0]
        PL = self._vision.PoseLandmark
        sh_l = self._filtered_lm(lm, PL.LEFT_SHOULDER, fw, fh, now, self._l_sh)
        sh_r = self._filtered_lm(lm, PL.RIGHT_SHOULDER, fw, fh, now, self._r_sh)
        if sh_l is None or sh_r is None:
            out = self._fade_out_frame(frame_bgr, now, metrics)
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

        jaw_pts, chin_pt = None, None
        face_center = ((sh_l[0] + sh_r[0]) * 0.5,
                       min(sh_l[1], sh_r[1]) - abs(sh_r[0] - sh_l[0]) * 0.45)
        if self._face is not None:
            if run_secondary:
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
                    self._cached_face_center = face_center
                    self._face_cache_age = 0
                else:
                    self._cached_jaw = None
                    self._cached_chin = None
                    self._cached_face_center = None
                    self._face_cache_age = 0
            elif self._face_cache_age < 1 and self._cached_jaw is not None:
                jaw_pts, chin_pt = self._cached_jaw, self._cached_chin
                if self._cached_face_center is not None:
                    face_center = self._cached_face_center
                self._face_cache_age += 1
            else:
                self._cached_jaw = None
                self._cached_chin = None
                self._cached_face_center = None

        hands_px: list[list[tuple[float, float]]] = []
        if self._hands is not None:
            if run_secondary:
                t0 = time.monotonic()
                hand_res = self._hands.detect_for_video(mp_img, ts_ms)
                metrics.hand_ms = (time.monotonic() - t0) * 1000.0
                hands_px = [
                    [(pt.x * fw, pt.y * fh) for pt in hand]
                    for hand in (hand_res.hand_landmarks or [])
                ]
                self._cached_hands = hands_px
                self._hand_cache_age = 0
            elif self._hand_cache_age < 1:
                hands_px = self._cached_hands
                self._hand_cache_age += 1
            else:
                self._cached_hands = []
        metrics.hands_found = len(hands_px)

        t0 = time.monotonic()
        sh, sw = self.suit_bgra.shape[:2]
        l_sh_z = float(getattr(lm[PL.LEFT_SHOULDER], "z", 0.0) or 0.0)
        r_sh_z = float(getattr(lm[PL.RIGHT_SHOULDER], "z", 0.0) or 0.0)
        if not math.isfinite(l_sh_z):
            l_sh_z = 0.0
        if not math.isfinite(r_sh_z):
            r_sh_z = 0.0
        nose_lm = lm[PL.NOSE] if hasattr(PL, "NOSE") else lm[0]
        nose_z = None
        if (getattr(nose_lm, "visibility", 0) or 0) > 0.3:
            candidate_nose_z = float(getattr(nose_lm, "z", 0.0) or 0.0)
            if math.isfinite(candidate_nose_z):
                nose_z = candidate_nose_z
        placement: SuitPlacement = compute_suit_placement(
            suit_size=(sw, sh),
            left_shoulder=sh_l, right_shoulder=sh_r,
            left_elbow=el_l, right_elbow=el_r,
            left_wrist=wr_l, right_wrist=wr_r,
            hip_center=hip_center, chin_point=chin_pt,
            collar_offset=self.config.collar_offset,
            width_scale=self.config.width_scale,
            left_shoulder_z=l_sh_z, right_shoulder_z=r_sh_z,
            nose_z=nose_z,
        )
        use_persp = placement.perspective_src is not None and placement.perspective_dst is not None
        corners = np.array([[[0.0, 0.0], [sw, 0.0], [sw, sh], [0.0, sh]]], dtype=np.float32)
        if use_persp:
            homog_full = cv2.getPerspectiveTransform(placement.perspective_src, placement.perspective_dst)
            proj = cv2.perspectiveTransform(corners, homog_full)[0]
        else:
            affine_full = cv2.getAffineTransform(placement.src_points, placement.dst_points)
            proj = cv2.transform(corners, affine_full)[0]

        sleeves_res = None
        if self.config.enable_arm_sleeves and placement.arms:
            sleeves_res = render_shaded_sleeves_roi(
                (fh, fw), placement.arms, placement.shoulder_width,
                self.config.jacket_bgr, self.config.cuff_bgr,
                width_scale=self.config.width_scale,
            )

        pts_x = proj[:, 0].tolist()
        pts_y = proj[:, 1].tolist()
        if sleeves_res is not None:
            _, (sx0, sy0, sx1, sy1) = sleeves_res
            pts_x.extend([sx0, sx1])
            pts_y.extend([sy0, sy1])
        gx0 = max(0, int(math.floor(min(pts_x))) - 2)
        gx1 = min(fw, int(math.ceil(max(pts_x))) + 2)
        gy0 = max(0, int(math.floor(min(pts_y))) - 2)
        gy1 = min(fh, int(math.ceil(max(pts_y))) + 2)

        seg_mask = None
        if pose_res.segmentation_masks:
            seg_mask = pose_res.segmentation_masks[0].numpy_view()
        foreground = self._foreground_mask((fh, fw), seg_mask, jaw_pts, placement, hands_px)
        opacity = self._fade.update(True, now)
        self._was_tracked = True

        if gx1 <= gx0 or gy1 <= gy0:
            self._last_layer = None
            metrics.composite_ms = (time.monotonic() - t0) * 1000.0
            metrics.tracked = True
            metrics.opacity = opacity
            self._finish_metrics(metrics, t_start)
            return frame_bgr

        rw, rh = gx1 - gx0, gy1 - gy0
        offset = np.array([gx0, gy0], dtype=np.float32)
        if use_persp:
            homog = cv2.getPerspectiveTransform(placement.perspective_src, placement.perspective_dst - offset)
            warped = cv2.warpPerspective(
                self.suit_bgra, homog, (rw, rh),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0, 0),
            )
        else:
            affine = cv2.getAffineTransform(placement.src_points, placement.dst_points - offset)
            warped = cv2.warpAffine(
                self.suit_bgra, affine, (rw, rh),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0, 0),
            )

        if sleeves_res is not None:
            sleeves_crop, (sx0, sy0, sx1, sy1) = sleeves_res
            sleeves_roi = np.zeros((rh, rw, 4), dtype=np.uint8)
            sleeves_roi[sy0 - gy0:sy1 - gy0, sx0 - gx0:sx1 - gx0] = sleeves_crop
            torso_a = warped[:, :, 3].astype(np.float32) * (1.0 / 255.0)
            sleeve_a = sleeves_roi[:, :, 3].astype(np.float32) * (1.0 / 255.0)
            suit_bgr = cv2.blendLinear(warped[:, :, :3], sleeves_roi[:, :, :3], torso_a, 1.0 - torso_a)
            suit_alpha = np.maximum(torso_a, sleeve_a)
        else:
            suit_bgr = warped[:, :, :3]
            suit_alpha = warped[:, :, 3].astype(np.float32) * (1.0 / 255.0)

        local_neck = (placement.neck_center[0] - gx0, placement.neck_center[1] - gy0)
        local_chin = (chin_pt[0] - gx0, chin_pt[1] - gy0) if chin_pt is not None else None
        suit_bgr = apply_collar_shadow(
            suit_bgr, local_neck, placement.shoulder_width, chin_point=local_chin, roll=placement.roll
        )

        if self.config.enable_lighting_match:
            self._lighting.update(
                frame_bgr, face_center,
                radius=max(20, int(placement.shoulder_width * 0.18)))
            suit_bgr = self._lighting.apply(suit_bgr)

        if self.config.enable_grain_match:
            if self._frame_idx % 30 == 1:
                self._noise_sigma = estimate_frame_noise(frame_bgr)
            suit_bgr = add_matched_grain(suit_bgr, suit_alpha, self._noise_sigma, self._rng)

        effective_alpha = suit_alpha * (1.0 - foreground[gy0:gy1, gx0:gx1])
        self._last_layer = (suit_bgr.copy(), effective_alpha.copy(), (gx0, gy0, gx1, gy1), (fh, fw))
        out = frame_bgr.copy()
        out[gy0:gy1, gx0:gx1] = blend_over(out[gy0:gy1, gx0:gx1], suit_bgr, effective_alpha * opacity)
        metrics.composite_ms = (time.monotonic() - t0) * 1000.0
        metrics.tracked = True
        metrics.opacity = opacity
        self._finish_metrics(metrics, t_start)
        return out

    def _finish_metrics(self, metrics: FrameMetrics, t_start: float) -> None:
        metrics.total_ms = (time.monotonic() - t_start) * 1000.0
        self._frame_ms_ema = 0.9 * self._frame_ms_ema + 0.1 * metrics.total_ms
        self.last_metrics = metrics
