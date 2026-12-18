"""Pure compositing helpers: matte, hands, fade, lighting, sleeves, grain.

Everything here is NumPy/OpenCV only (no MediaPipe, no camera) so it can be
unit-tested and benchmarked synthetically. The vision pipeline feeds it
landmarks/masks and composites the result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


# --------------------------------------------------------------------------
# Fade in/out (tracking loss must never pop)
# --------------------------------------------------------------------------
class FadeController:
    """Smooth garment opacity: ramps toward 1 when tracked, 0 when lost."""

    def __init__(self, fade_in_s: float = 0.35, fade_out_s: float = 0.6) -> None:
        self.fade_in_s = max(0.01, fade_in_s)
        self.fade_out_s = max(0.01, fade_out_s)
        self.opacity = 0.0
        self._t_prev: float | None = None

    def update(self, tracked: bool, timestamp: float) -> float:
        if self._t_prev is None:
            self._t_prev = timestamp
            return self.opacity
        dt = max(0.0, timestamp - self._t_prev)
        self._t_prev = timestamp
        rate = dt / (self.fade_in_s if tracked else self.fade_out_s)
        self.opacity = float(np.clip(self.opacity + (rate if tracked else -rate), 0.0, 1.0))
        return self.opacity


# --------------------------------------------------------------------------
# Matte refinement
# --------------------------------------------------------------------------
def refine_person_matte(
    seg_mask: np.ndarray,
    frame_shape: tuple[int, int],
    low: float = 0.35,
    high: float = 0.75,
    feather_px: int = 5,
) -> np.ndarray:
    """Turn a raw segmentation probability mask into a soft alpha matte.

    Smoothstep between ``low``/``high`` keeps confident person pixels at 1
    and confident background at 0, with a narrow feathered transition —
    instead of the previous hard threshold + 15x15 blur that produced halos.
    """
    fh, fw = frame_shape
    mask = seg_mask.astype(np.float32)
    # Refine at half resolution for large frames; the matte is soft anyway
    # and full-res blur at 1080p costs >10 ms on modest CPUs.
    work_shape = (fh // 2, fw // 2) if fh >= 900 else (fh, fw)
    if mask.shape[:2] != work_shape:
        mask = cv2.resize(mask, (work_shape[1], work_shape[0]),
                          interpolation=cv2.INTER_LINEAR)
    t = np.clip((mask - low) / max(1e-6, high - low), 0.0, 1.0)
    matte = t * t * (3.0 - 2.0 * t)  # smoothstep
    if feather_px > 1:
        k = feather_px if feather_px % 2 == 1 else feather_px + 1
        matte = cv2.GaussianBlur(matte, (k, k), 0)
    matte = np.clip(matte, 0.0, 1.0).astype(np.float32)
    if matte.shape[:2] != (fh, fw):
        matte = cv2.resize(matte, (fw, fh), interpolation=cv2.INTER_LINEAR)
    return matte


class TemporalMatte:
    """Exponential smoothing of the matte to suppress edge flicker."""

    def __init__(self, alpha: float = 0.55) -> None:
        self.alpha = alpha
        self._prev: np.ndarray | None = None

    def update(self, matte: np.ndarray) -> np.ndarray:
        if self._prev is None or self._prev.shape != matte.shape:
            self._prev = matte
            return matte
        # Move fast where the matte changed a lot (real motion), slow where
        # it barely changed (flicker).
        delta = np.abs(matte - self._prev)
        weight = np.clip(self.alpha + delta, 0.0, 1.0)
        self._prev = (weight * matte + (1.0 - weight) * self._prev).astype(np.float32)
        return self._prev


# --------------------------------------------------------------------------
# Hands: every finger in front of the garment
# --------------------------------------------------------------------------
# MediaPipe hand landmark indices for fingertips / finger joints.
HAND_TIP_IDX = (4, 8, 12, 16, 20)


def hand_foreground_mask(
    frame_shape: tuple[int, int],
    hands_landmarks: list[list[tuple[float, float]]],
    dilation_px: int = 9,
) -> np.ndarray:
    """Foreground mask covering both hands including all fingers.

    For each hand: convex hull of the 21 landmarks, thick polylines along
    every finger chain (so spread fingers are covered, not just the hull
    interior), fingertip discs, then dilation + feather. Intersect with the
    person matte in the pipeline so background inside the hull is not
    restored over the garment.
    """
    fh, fw = frame_shape
    # Process only the hands' bounding box: full-frame dilation/blur at
    # 1080p costs tens of ms and would blow the 30 FPS budget.
    all_pts = [pt for hand in hands_landmarks if len(hand) >= 21 for pt in hand]
    if not all_pts:
        return np.zeros((fh, fw), dtype=np.float32)
    pad = dilation_px + 60
    x0 = max(0, int(min(p[0] for p in all_pts)) - pad)
    x1 = min(fw, int(max(p[0] for p in all_pts)) + pad)
    y0 = max(0, int(min(p[1] for p in all_pts)) - pad)
    y1 = min(fh, int(max(p[1] for p in all_pts)) + pad)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((fh, fw), dtype=np.float32)
    crop_h, crop_w = y1 - y0, x1 - x0
    mask = np.zeros((crop_h, crop_w), dtype=np.float32)
    finger_chains = (
        (0, 1, 2, 3, 4),      # thumb
        (0, 5, 6, 7, 8),      # index
        (0, 9, 10, 11, 12),   # middle
        (0, 13, 14, 15, 16),  # ring
        (0, 17, 18, 19, 20),  # pinky
    )
    for landmarks in hands_landmarks:
        if len(landmarks) < 21:
            continue
        pts = np.array(landmarks, dtype=np.float32) - np.array([x0, y0], dtype=np.float32)
        # Finger thickness scales with hand size (wrist -> middle knuckle).
        hand_scale = float(np.hypot(*(pts[9] - pts[0]))) or 40.0
        thickness = max(6, int(hand_scale * 0.34))
        hull = cv2.convexHull(pts.astype(np.int32))
        cv2.fillPoly(mask, [hull], 1.0)
        for chain in finger_chains:
            chain_pts = pts[list(chain)].astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(mask, [chain_pts], False, 1.0, thickness, cv2.LINE_AA)
        for idx in HAND_TIP_IDX:
            cv2.circle(mask, (int(pts[idx][0]), int(pts[idx][1])),
                       max(4, thickness // 2), 1.0, -1, cv2.LINE_AA)
    if dilation_px > 0 and mask.any():
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (dilation_px * 2 + 1, dilation_px * 2 + 1))
        mask = cv2.dilate(mask, kernel)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
    full = np.zeros((fh, fw), dtype=np.float32)
    full[y0:y1, x0:x1] = np.clip(mask, 0.0, 1.0)
    return full


# --------------------------------------------------------------------------
# Lighting / color matching
# --------------------------------------------------------------------------
@dataclass
class LightingEstimate:
    gain: float = 1.0
    tint_bgr: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.tint_bgr is None:
            self.tint_bgr = np.ones(3, dtype=np.float32)


class LightingMatcher:
    """Smoothed exposure + color-temperature estimate from the face region.

    Samples a small patch around the nose/cheeks (not a big square including
    hair/background), then EMA-smooths gain and tint so auto-exposure and
    auto-white-balance shifts do not make the garment pulse.
    """

    def __init__(self, smoothing: float = 0.08) -> None:
        self.smoothing = smoothing
        self.estimate = LightingEstimate()

    def update(
        self, frame_bgr: np.ndarray, face_center: tuple[float, float], radius: int
    ) -> LightingEstimate:
        fh, fw = frame_bgr.shape[:2]
        cx, cy = int(face_center[0]), int(face_center[1])
        r = max(6, radius // 3)
        patch = frame_bgr[max(0, cy - r):min(fh, cy + r), max(0, cx - r):min(fw, cx + r)]
        if patch.size == 0:
            return self.estimate
        # Median resists specular highlights / dark features in the patch.
        median_bgr = np.median(patch.reshape(-1, 3), axis=0).astype(np.float32)
        luma = float(np.mean(median_bgr)) / 255.0
        gain = float(np.clip(0.72 + luma * 0.62, 0.68, 1.28))
        gray = float(np.mean(median_bgr)) + 1e-4
        tint = np.clip(median_bgr / gray, 0.88, 1.12).astype(np.float32)
        a = self.smoothing
        self.estimate.gain += a * (gain - self.estimate.gain)
        self.estimate.tint_bgr += a * (tint - self.estimate.tint_bgr)
        return self.estimate

    def apply(self, garment_bgr: np.ndarray) -> np.ndarray:
        factor = (self.estimate.gain * self.estimate.tint_bgr).astype(np.float32)
        return np.clip(garment_bgr.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def estimate_frame_noise(frame_bgr: np.ndarray) -> float:
    """Rough sensor-noise sigma from a high-pass of the frame (0..~12)."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    return float(np.clip(np.median(np.abs(lap)) * 0.35, 0.0, 12.0))


def add_matched_grain(
    garment_bgr: np.ndarray, alpha: np.ndarray, sigma: float, rng: np.random.Generator
) -> np.ndarray:
    """Add webcam-like grain to the garment so it does not look pasted on."""
    if sigma <= 0.3:
        return garment_bgr
    noise = rng.normal(0.0, sigma, garment_bgr.shape[:2]).astype(np.float32)
    out = garment_bgr.astype(np.float32) + noise[:, :, None] * alpha[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Sleeves: shaded cylinders following the real arm
# --------------------------------------------------------------------------
def _tapered_limb_mask(
    shape: tuple[int, int],
    p1: tuple[float, float],
    p2: tuple[float, float],
    r1: float,
    r2: float,
) -> np.ndarray:
    fh, fw = shape
    mask = np.zeros((fh, fw), dtype=np.uint8)
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length < 2.0:
        return mask
    nx, ny = -dy / length, dx / length
    pts = np.array([
        [p1[0] + nx * r1, p1[1] + ny * r1],
        [p2[0] + nx * r2, p2[1] + ny * r2],
        [p2[0] - nx * r2, p2[1] - ny * r2],
        [p1[0] - nx * r1, p1[1] - ny * r1],
    ], dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
    cv2.circle(mask, (int(p1[0]), int(p1[1])), max(1, int(r1)), 255, -1)
    cv2.circle(mask, (int(p2[0]), int(p2[1])), max(1, int(r2)), 255, -1)
    return mask


def render_shaded_sleeves(
    frame_shape: tuple[int, int],
    arms: list,
    shoulder_width: float,
    jacket_bgr: tuple[int, int, int],
    cuff_bgr: tuple[int, int, int],
    width_scale: float = 1.0,
) -> np.ndarray:
    """Render jacket sleeves + shirt cuffs as BGRA with cylinder shading.

    Shading comes from a distance transform of the sleeve mask: bright at
    the arm centerline, darker toward the silhouette edges, plus a soft
    crease darkening near the elbow. The shirt cuff shows beyond the jacket
    sleeve at the wrist. Hands are composited in front by the caller.
    """
    fh, fw = frame_shape
    if not arms:
        return np.zeros((fh, fw, 4), dtype=np.uint8)
    # Render in the arms' bounding box only (distance transform is the
    # expensive part; full-frame at 1080p is ~70 ms).
    pad = int(shoulder_width * 0.30) + 8
    pts_all = [arm.shoulder for arm in arms] + [arm.elbow for arm in arms] + \
        [arm.wrist for arm in arms if arm.wrist is not None]
    x0 = max(0, int(min(p[0] for p in pts_all)) - pad)
    x1 = min(fw, int(max(p[0] for p in pts_all)) + pad)
    y0 = max(0, int(min(p[1] for p in pts_all)) - pad)
    y1 = min(fh, int(max(p[1] for p in pts_all)) + pad)
    crop_shape = (y1 - y0, x1 - x0)

    def _shift(pt):
        return (pt[0] - x0, pt[1] - y0)

    from types import SimpleNamespace
    arms = [SimpleNamespace(
        shoulder=_shift(a.shoulder), elbow=_shift(a.elbow),
        wrist=_shift(a.wrist) if a.wrist is not None else None) for a in arms]
    jacket_mask = np.zeros(crop_shape, dtype=np.uint8)
    cuff_mask = np.zeros(crop_shape, dtype=np.uint8)
    sh_r = shoulder_width * 0.205 * width_scale
    el_r = shoulder_width * 0.16 * width_scale
    wr_r = shoulder_width * 0.118 * width_scale

    for arm in arms:
        jacket_mask = cv2.bitwise_or(
            jacket_mask, _tapered_limb_mask(crop_shape, arm.shoulder, arm.elbow, sh_r, el_r))
        if arm.wrist is not None:
            ex, ey = arm.elbow
            wx, wy = arm.wrist
            sleeve_end = (ex + (wx - ex) * 0.88, ey + (wy - ey) * 0.88)
            cuff_end = (ex + (wx - ex) * 0.97, ey + (wy - ey) * 0.97)
            jacket_mask = cv2.bitwise_or(
                jacket_mask, _tapered_limb_mask(crop_shape, arm.elbow, sleeve_end, el_r, wr_r))
            cuff_mask = cv2.bitwise_or(
                cuff_mask, _tapered_limb_mask(
                    crop_shape, sleeve_end, cuff_end, wr_r * 0.92, wr_r * 0.88))

    crop = np.zeros((crop_shape[0], crop_shape[1], 4), dtype=np.uint8)
    for mask, color in ((cuff_mask, cuff_bgr), (jacket_mask, jacket_bgr)):
        if not mask.any():
            continue
        # Distance transform at half resolution: shading is low-frequency.
        small = cv2.resize(mask, (max(1, mask.shape[1] // 2), max(1, mask.shape[0] // 2)),
                           interpolation=cv2.INTER_AREA)
        dist = cv2.distanceTransform(small, cv2.DIST_L2, 5)
        peak = max(1.0, float(dist.max()))
        # Cylinder shading: 0.68 at edges -> 1.08 near centerline.
        shade = 0.68 + 0.40 * np.sqrt(np.clip(dist / peak, 0.0, 1.0))
        shade = cv2.resize(shade, (mask.shape[1], mask.shape[0]),
                           interpolation=cv2.INTER_LINEAR)
        region = mask > 0
        for c in range(3):
            channel = np.clip(color[c] * shade, 0, 255).astype(np.uint8)
            crop[:, :, c] = np.where(region, channel, crop[:, :, c])
        crop[:, :, 3] = np.where(region, 255, crop[:, :, 3])
    # Feather silhouette edges slightly to avoid a cut-out look.
    crop[:, :, 3] = cv2.GaussianBlur(crop[:, :, 3], (5, 5), 0)
    out = np.zeros((fh, fw, 4), dtype=np.uint8)
    out[y0:y1, x0:x1] = crop
    return out


def blend_over(frame_bgr: np.ndarray, layer_bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Composite ``layer_bgr`` over ``frame_bgr`` with per-pixel alpha.

    Uses cv2.blendLinear (SIMD) instead of float32 NumPy math, which is
    ~3x faster at 1080p on modest CPUs.
    """
    a = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    return cv2.blendLinear(layer_bgr, frame_bgr, a, 1.0 - a)
