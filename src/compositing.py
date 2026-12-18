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
    low: float = 0.38,
    high: float = 0.76,
    feather_px: int = 5,
) -> np.ndarray:
    """Turn a raw segmentation probability mask into a soft alpha matte.

    Smoothstep between ``low``/``high`` keeps confident person pixels at 1
    and confident background at 0, with a narrow feathered transition —
    instead of the previous hard threshold + 15x15 blur that produced halos.
    """
    fh, fw = frame_shape
    if fh <= 0 or fw <= 0:
        return np.zeros((max(0, fh), max(0, fw)), dtype=np.float32)
    if seg_mask.size == 0:
        return np.zeros((fh, fw), dtype=np.float32)
    mask = np.asarray(seg_mask, dtype=np.float32)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    if not np.isfinite(mask).all():
        mask = np.nan_to_num(mask, nan=0.0, posinf=1.0, neginf=0.0)
    # Refine at half resolution for 720p+ frames; MediaPipe's raw mask is
    # low-res anyway and full-res blur costs >10 ms on modest CPUs.
    work_shape = (max(1, fh // 2), max(1, fw // 2)) if fh >= 700 else (fh, fw)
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
_PALM_IDX = (0, 1, 2, 5, 9, 13, 17)
_FINGER_CHAINS = (
    (1, 2, 3, 4),      # thumb
    (5, 6, 7, 8),      # index
    (9, 10, 11, 12),   # middle
    (13, 14, 15, 16),  # ring
    (17, 18, 19, 20),  # pinky
)


def _hand_scale_px(pts: np.ndarray) -> float:
    mid_len = float(np.hypot(*(pts[9] - pts[0])))
    palm_span = float(np.hypot(*(pts[5] - pts[17])))
    scale = max(mid_len, palm_span * 1.25)
    return scale if scale >= 4.0 else 40.0


def hand_foreground_mask(
    frame_shape: tuple[int, int],
    hands_landmarks: list[list[tuple[float, float]]],
    dilation_px: int = 9,
) -> np.ndarray:
    """Foreground mask covering both hands including all fingers.

    For each hand: palm convex hull (landmarks 0,1,2,5,9,13,17) plus tapered
    capsules along every finger chain and fingertip discs, then dilation +
    feather inside that hand's clipped ROI. Using palm + finger capsules
    instead of a full-hand convex hull prevents spread-finger webbing from
    exposing the user's real shirt/background over the suit.
    """
    fh, fw = frame_shape
    if fh <= 0 or fw <= 0:
        return np.zeros((max(0, fh), max(0, fw)), dtype=np.float32)
    full = np.zeros((fh, fw), dtype=np.float32)
    kernel = (
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_px * 2 + 1, dilation_px * 2 + 1))
        if dilation_px > 0
        else None
    )

    for landmarks in hands_landmarks:
        if len(landmarks) < 21:
            continue
        pts_full = np.array(landmarks[:21], dtype=np.float32)
        if not np.isfinite(pts_full).all():
            continue
        hand_scale = _hand_scale_px(pts_full)
        base_thick = max(6, int(round(hand_scale * 0.28)))
        pad = max(dilation_px + base_thick + 8, 24)
        x0 = max(0, int(math.floor(float(pts_full[:, 0].min()))) - pad)
        x1 = min(fw, int(math.ceil(float(pts_full[:, 0].max()))) + pad)
        y0 = max(0, int(math.floor(float(pts_full[:, 1].min()))) - pad)
        y1 = min(fh, int(math.ceil(float(pts_full[:, 1].max()))) + pad)
        if x1 <= x0 or y1 <= y0:
            continue

        pts = pts_full - np.array([x0, y0], dtype=np.float32)
        mask = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
        palm_hull = cv2.convexHull(pts[list(_PALM_IDX)].astype(np.int32))
        cv2.fillPoly(mask, [palm_hull], 1.0)

        for chain in _FINGER_CHAINS:
            for seg_idx in range(len(chain) - 1):
                a, b = pts[chain[seg_idx]], pts[chain[seg_idx + 1]]
                frac = seg_idx / max(1, len(chain) - 1)
                seg_thick = max(5, int(round(base_thick * (1.0 - 0.24 * frac))))
                cv2.line(
                    mask,
                    (int(round(a[0])), int(round(a[1]))),
                    (int(round(b[0])), int(round(b[1]))),
                    1.0,
                    seg_thick,
                    cv2.LINE_AA,
                )
        tip_r = max(4, int(round(base_thick * 0.44)))
        for idx in HAND_TIP_IDX:
            cv2.circle(
                mask,
                (int(round(pts[idx][0])), int(round(pts[idx][1]))),
                tip_r,
                1.0,
                -1,
                cv2.LINE_AA,
            )

        if kernel is not None and mask.any():
            mask = cv2.dilate(mask, kernel)
            mask = cv2.GaussianBlur(mask, (5, 5), 0)
        full[y0:y1, x0:x1] = np.maximum(full[y0:y1, x0:x1], np.clip(mask, 0.0, 1.0))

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
    auto-white-balance shifts do not make the garment pulse. Uses a cached
    256-entry BGR LUT with cv2.LUT for fast uint8 application.
    """

    def __init__(self, smoothing: float = 0.08) -> None:
        self.smoothing = smoothing
        self.estimate = LightingEstimate()
        self._lut_factor: np.ndarray | None = None
        self._lut: np.ndarray | None = None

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

    def _get_lut(self) -> np.ndarray:
        factor = (self.estimate.gain * self.estimate.tint_bgr).astype(np.float32)
        if self._lut is not None and self._lut_factor is not None:
            if np.allclose(factor, self._lut_factor, atol=1e-4):
                return self._lut
        ramp = np.arange(256, dtype=np.float32)[:, None]
        lut = np.clip(ramp * factor[None, :], 0, 255).astype(np.uint8)
        self._lut = lut.reshape(1, 256, 3)
        self._lut_factor = factor
        return self._lut

    def apply(self, garment_bgr: np.ndarray) -> np.ndarray:
        if garment_bgr.size == 0:
            return garment_bgr
        return cv2.LUT(garment_bgr, self._get_lut())


def estimate_frame_noise(frame_bgr: np.ndarray) -> float:
    """Rough sensor-noise sigma from a high-pass of the frame (0..~12)."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    return float(np.clip(np.median(np.abs(lap)) * 0.35, 0.0, 12.0))


def add_matched_grain(
    garment_bgr: np.ndarray, alpha: np.ndarray, sigma: float, rng: np.random.Generator
) -> np.ndarray:
    """Add webcam-like grain to the garment so it does not look pasted on."""
    if sigma <= 0.3 or garment_bgr.size == 0:
        return garment_bgr
    # Generate float32 noise directly and apply in int16/uint8 only on active rows/cols.
    nz_rows = np.flatnonzero(alpha.max(axis=1) > 0.01)
    if nz_rows.size == 0:
        return garment_bgr
    y0, y1 = int(nz_rows[0]), int(nz_rows[-1]) + 1
    nz_cols = np.flatnonzero(alpha[y0:y1].max(axis=0) > 0.01)
    if nz_cols.size == 0:
        return garment_bgr
    x0, x1 = int(nz_cols[0]), int(nz_cols[-1]) + 1

    out = garment_bgr.copy()
    roi = out[y0:y1, x0:x1]
    noise = rng.normal(0.0, sigma, (y1 - y0, x1 - x0)).astype(np.float32)
    delta = np.rint(noise * alpha[y0:y1, x0:x1]).astype(np.int16)
    out[y0:y1, x0:x1] = np.clip(roi.astype(np.int16) + delta[:, :, None], 0, 255).astype(np.uint8)
    return out


# --------------------------------------------------------------------------
# Sleeves: shaded cylinders following the real arm
# --------------------------------------------------------------------------
def _tapered_limb_mask(
    shape: tuple[int, int],
    p1: tuple[float, float],
    p2: tuple[float, float],
    r1: float,
    r2: float,
    cap_p1: bool = True,
    cap_p2: bool = True,
) -> np.ndarray:
    fh, fw = shape
    mask = np.zeros((fh, fw), dtype=np.uint8)
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length < 2.0:
        r = max(1, int(round(max(r1, r2))))
        if cap_p1 or cap_p2:
            cv2.circle(mask, (int(round(p1[0])), int(round(p1[1]))), r, 255, -1)
        return mask
    nx, ny = -dy / length, dx / length
    pts = np.array([
        [p1[0] + nx * r1, p1[1] + ny * r1],
        [p2[0] + nx * r2, p2[1] + ny * r2],
        [p2[0] - nx * r2, p2[1] - ny * r2],
        [p1[0] - nx * r1, p1[1] - ny * r1],
    ], dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
    if cap_p1:
        cv2.circle(mask, (int(round(p1[0])), int(round(p1[1]))), max(1, int(round(r1))), 255, -1)
    if cap_p2:
        cv2.circle(mask, (int(round(p2[0])), int(round(p2[1]))), max(1, int(round(r2))), 255, -1)
    return mask


def _shade_mask_into_crop(
    crop: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
) -> None:
    if not mask.any():
        return
    # Distance transform at half resolution: cylinder shading is low-frequency.
    small = cv2.resize(
        mask,
        (max(1, mask.shape[1] // 2), max(1, mask.shape[0] // 2)),
        interpolation=cv2.INTER_AREA,
    )
    dist = cv2.distanceTransform(small, cv2.DIST_L2, 5)
    peak = max(1.0, float(dist.max()))
    shade = 0.68 + 0.40 * np.sqrt(np.clip(dist / peak, 0.0, 1.0))
    shade = cv2.resize(shade, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_LINEAR)
    region = mask > 0
    for channel_idx in range(3):
        channel = np.clip(color[channel_idx] * shade, 0, 255).astype(np.uint8)
        crop[:, :, channel_idx] = np.where(region, channel, crop[:, :, channel_idx])
    crop[:, :, 3] = np.where(region, 255, crop[:, :, 3])


def render_shaded_sleeves_roi(
    frame_shape: tuple[int, int],
    arms: list,
    shoulder_width: float,
    jacket_bgr: tuple[int, int, int],
    cuff_bgr: tuple[int, int, int],
    width_scale: float = 1.0,
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Render sleeves + cuffs into a tight union ROI ``(bgra, (x0, y0, x1, y1))``."""
    fh, fw = frame_shape
    if fh <= 0 or fw <= 0 or not arms:
        return None

    sh_r = shoulder_width * 0.205 * width_scale
    el_r = shoulder_width * 0.16 * width_scale
    wr_r = shoulder_width * 0.118 * width_scale
    pad = int(math.ceil(max(sh_r, el_r, wr_r))) + 10

    arm_crops: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
    for arm in arms:
        pts_arm = [arm.shoulder, arm.elbow] + ([arm.wrist] if arm.wrist is not None else [])
        x0 = max(0, int(math.floor(min(p[0] for p in pts_arm))) - pad)
        x1 = min(fw, int(math.ceil(max(p[0] for p in pts_arm))) + pad)
        y0 = max(0, int(math.floor(min(p[1] for p in pts_arm))) - pad)
        y1 = min(fh, int(math.ceil(max(p[1] for p in pts_arm))) + pad)
        if x1 <= x0 or y1 <= y0:
            continue
        crop_shape = (y1 - y0, x1 - x0)

        def _shift(pt: tuple[float, float]) -> tuple[float, float]:
            return (pt[0] - x0, pt[1] - y0)

        sh = _shift(arm.shoulder)
        el = _shift(arm.elbow)
        jacket_mask = _tapered_limb_mask(crop_shape, sh, el, sh_r, el_r, cap_p1=True, cap_p2=True)
        cuff_mask = np.zeros(crop_shape, dtype=np.uint8)

        if arm.wrist is not None:
            wr = _shift(arm.wrist)
            dx, dy = wr[0] - el[0], wr[1] - el[1]
            forearm_len = math.hypot(dx, dy)
            if forearm_len >= 4.0:
                ux, uy = dx / forearm_len, dy / forearm_len
                cuff_stop = forearm_len * 0.97
                cuff_len = min(cuff_stop * 0.35, max(5.0, forearm_len * 0.09))
                sleeve_dist = max(0.0, cuff_stop - cuff_len)
                sleeve_end = (el[0] + ux * sleeve_dist, el[1] + uy * sleeve_dist)
                cuff_end = (el[0] + ux * cuff_stop, el[1] + uy * cuff_stop)
                jacket_mask = cv2.bitwise_or(
                    jacket_mask,
                    _tapered_limb_mask(crop_shape, el, sleeve_end, el_r, wr_r, cap_p1=True, cap_p2=False),
                )
                cuff_mask = _tapered_limb_mask(
                    crop_shape, sleeve_end, cuff_end, wr_r * 0.92, wr_r * 0.88, cap_p1=False, cap_p2=False
                )
            else:
                cuff_mask = _tapered_limb_mask(
                    crop_shape, wr, wr, wr_r * 0.90, wr_r * 0.90, cap_p1=True, cap_p2=True
                )

        arm_crop = np.zeros((crop_shape[0], crop_shape[1], 4), dtype=np.uint8)
        _shade_mask_into_crop(arm_crop, jacket_mask, jacket_bgr)
        _shade_mask_into_crop(arm_crop, cuff_mask, cuff_bgr)
        arm_crop[:, :, 3] = cv2.GaussianBlur(arm_crop[:, :, 3], (5, 5), 0)
        arm_crops.append((arm_crop, (x0, y0, x1, y1)))

    if not arm_crops:
        return None
    ux0 = min(box[0] for _, box in arm_crops)
    uy0 = min(box[1] for _, box in arm_crops)
    ux1 = max(box[2] for _, box in arm_crops)
    uy1 = max(box[3] for _, box in arm_crops)
    union = np.zeros((uy1 - uy0, ux1 - ux0, 4), dtype=np.uint8)
    for arm_crop, (x0, y0, x1, y1) in arm_crops:
        dst = union[y0 - uy0:y1 - uy0, x0 - ux0:x1 - ux0]
        if not dst[:, :, 3].any():
            dst[:] = arm_crop
        else:
            a = arm_crop[:, :, 3].astype(np.float32) * (1.0 / 255.0)
            dst[:, :, :3] = cv2.blendLinear(arm_crop[:, :, :3], dst[:, :, :3], a, 1.0 - a)
            dst[:, :, 3] = np.maximum(dst[:, :, 3], arm_crop[:, :, 3])
    return union, (ux0, uy0, ux1, uy1)


def render_shaded_sleeves(
    frame_shape: tuple[int, int],
    arms: list,
    shoulder_width: float,
    jacket_bgr: tuple[int, int, int],
    cuff_bgr: tuple[int, int, int],
    width_scale: float = 1.0,
) -> np.ndarray:
    """Render jacket sleeves + shirt cuffs as BGRA with cylinder shading."""
    fh, fw = frame_shape
    if fh <= 0 or fw <= 0:
        return np.zeros((max(0, fh), max(0, fw), 4), dtype=np.uint8)
    out = np.zeros((fh, fw, 4), dtype=np.uint8)
    res = render_shaded_sleeves_roi(
        frame_shape, arms, shoulder_width, jacket_bgr, cuff_bgr, width_scale=width_scale
    )
    if res is not None:
        crop, (x0, y0, x1, y1) = res
        out[y0:y1, x0:x1] = crop
    return out


def apply_collar_shadow(
    suit_bgr: np.ndarray,
    neck_center: tuple[float, float],
    shoulder_width: float,
    chin_point: tuple[float, float] | None = None,
    roll: float = 0.0,
) -> np.ndarray:
    """Two-tier soft ambient occlusion under the chin and collar fold (ROI-only)."""
    fh, fw = suit_bgr.shape[:2]
    if fh <= 0 or fw <= 0:
        return suit_bgr
    ax = max(12, int(shoulder_width * 0.30))
    ay = max(8, int(shoulder_width * 0.16))
    cx, cy = neck_center
    if chin_point is not None:
        cx = 0.65 * cx + 0.35 * chin_point[0]
        cy = max(cy, chin_point[1] + ay * 0.25)
    center_x = cx
    center_y = cy + ay * 0.55

    pad_x = int(ax * 2.0) + 8
    pad_y = int(ay * 2.2) + 8
    x0 = max(0, int(math.floor(center_x)) - pad_x)
    x1 = min(fw, int(math.ceil(center_x)) + pad_x)
    y0 = max(0, int(math.floor(center_y)) - pad_y)
    y1 = min(fh, int(math.ceil(center_y)) + pad_y)
    if x1 <= x0 or y1 <= y0:
        return suit_bgr

    rw, rh = x1 - x0, y1 - y0
    scale = 0.25 if max(rw, rh) >= 64 else 1.0
    sw, sh = max(4, int(round(rw * scale))), max(4, int(round(rh * scale)))
    shadow_small = np.ones((sh, sw), dtype=np.float32)
    lcx = int(round((center_x - x0) * scale))
    lcy = int(round((center_y - y0) * scale))
    angle = math.degrees(roll)
    outer_axes = (max(2, int(round(ax * scale))), max(2, int(round(ay * scale))))
    inner_axes = (max(1, int(round(ax * 0.58 * scale))), max(1, int(round(ay * 0.55 * scale))))
    cv2.ellipse(shadow_small, (lcx, lcy), outer_axes, angle, 0, 360, 0.80, -1)
    cv2.ellipse(shadow_small, (lcx, max(0, lcy - max(1, int(round(ay * 0.22 * scale))))),
                inner_axes, angle, 0, 360, 0.64, -1)
    sigma = max(1.0, ax * 0.32 * scale)
    shadow_small = cv2.GaussianBlur(shadow_small, (0, 0), sigmaX=sigma)
    shadow_roi = cv2.resize(shadow_small, (rw, rh), interpolation=cv2.INTER_LINEAR)

    out = suit_bgr.copy()
    roi = out[y0:y1, x0:x1].astype(np.float32) * shadow_roi[:, :, None]
    out[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)
    return out


def blend_over(frame_bgr: np.ndarray, layer_bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Composite ``layer_bgr`` over ``frame_bgr`` with per-pixel alpha.

    Uses cv2.blendLinear (SIMD) instead of float32 NumPy math, which is
    ~3x faster at 1080p on modest CPUs.
    """
    a = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    return cv2.blendLinear(layer_bgr, frame_bgr, a, 1.0 - a)
