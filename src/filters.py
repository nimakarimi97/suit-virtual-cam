"""Signal smoothing (One-Euro Filter) and geometric suit/arm placement helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np


class OneEuroFilter:
    """Adaptive low-pass filter that eliminates jitter while minimizing lag."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.03,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def filter(self, value: float, timestamp: float) -> float:
        """Filter scalar `value` sampled at monotonic `timestamp` (seconds)."""
        if self._t_prev is None or self._x_prev is None:
            self._x_prev = value
            self._t_prev = timestamp
            return value

        dt = max(timestamp - self._t_prev, 1e-4)
        self._t_prev = timestamp

        dx = (value - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        self._dx_prev = dx_hat

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * value + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        return x_hat


class Point2DFilter:
    """Pair of One-Euro filters for smoothing 2D screen coordinates."""

    def __init__(self, min_cutoff: float = 1.5, beta: float = 0.04) -> None:
        self._fx = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self._fy = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)

    def filter(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        return self._fx.filter(x, timestamp), self._fy.filter(y, timestamp)


@dataclass(frozen=True)
class ArmChain:
    shoulder: tuple[float, float]
    elbow: tuple[float, float]
    wrist: tuple[float, float] | None = None


@dataclass(frozen=True)
class SuitPlacement:
    """Computed 3-point affine & 4-point perspective torso mapping, arm chains, and hand centers."""

    src_points: np.ndarray
    dst_points: np.ndarray
    neck_center: tuple[float, float]
    shoulder_width: float
    collar_top_y: float
    arms: list[ArmChain] = field(default_factory=list)
    raised_hand_centers: list[tuple[float, float]] = field(default_factory=list)
    perspective_src: np.ndarray | None = None
    perspective_dst: np.ndarray | None = None
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0


def _deadzone_clamp(value: float, deadzone: float, limit: float) -> float:
    if abs(value) <= deadzone:
        return 0.0
    signed = value - math.copysign(deadzone, value)
    return max(-limit, min(limit, signed))


def compute_suit_placement(
    suit_size: tuple[int, int],
    left_shoulder: tuple[float, float],
    right_shoulder: tuple[float, float],
    left_elbow: tuple[float, float] | None = None,
    right_elbow: tuple[float, float] | None = None,
    left_wrist: tuple[float, float] | None = None,
    right_wrist: tuple[float, float] | None = None,
    hip_center: tuple[float, float] | None = None,
    chin_point: tuple[float, float] | None = None,
    collar_offset: float = 0.0,
    width_scale: float = 1.0,
    left_shoulder_z: float = 0.0,
    right_shoulder_z: float = 0.0,
    nose_z: float | None = None,
) -> SuitPlacement:
    """Compute torso warp (3-pt affine + 4-pt perspective), sleeves, and raised-hand centers."""
    sw, sh = suit_size
    lx, ly = left_shoulder
    rx, ry = right_shoulder

    if lx > rx:
        lx, ly, rx, ry = rx, ry, lx, ly
        left_elbow, right_elbow = right_elbow, left_elbow
        left_wrist, right_wrist = right_wrist, left_wrist
        left_shoulder_z, right_shoulder_z = right_shoulder_z, left_shoulder_z

    shoulder_vec_x = rx - lx
    shoulder_vec_y = ry - ly
    shoulder_dist = max(20.0, math.hypot(shoulder_vec_x, shoulder_vec_y))
    roll = math.atan2(shoulder_vec_y, max(1e-3, shoulder_vec_x))

    # Torso yaw (>0 when screen-right shoulder is further from camera) and pitch (>0 leaning forward).
    yaw = _deadzone_clamp((right_shoulder_z - left_shoulder_z) * 1.4, deadzone=0.05, limit=0.55)
    pitch = 0.0
    if nose_z is not None:
        mid_sh_z = 0.5 * (left_shoulder_z + right_shoulder_z)
        pitch = _deadzone_clamp((mid_sh_z - nose_z) * 0.7, deadzone=0.05, limit=0.30)

    mid_x = (lx + rx) * 0.5
    mid_y = (ly + ry) * 0.5

    perp_x = -shoulder_vec_y / shoulder_dist
    perp_y = shoulder_vec_x / shoulder_dist
    if perp_y < 0:
        perp_x, perp_y = -perp_x, -perp_y

    collar_lift = shoulder_dist * (0.24 - collar_offset)
    collar_x = mid_x - perp_x * collar_lift + (shoulder_vec_x / shoulder_dist) * (shoulder_dist * 0.10 * yaw)
    collar_y = mid_y - perp_y * collar_lift + (shoulder_vec_y / shoulder_dist) * (shoulder_dist * 0.10 * yaw)

    if chin_point is not None:
        min_collar_y = chin_point[1] + shoulder_dist * 0.06
        max_collar_y = mid_y + shoulder_dist * 0.08
        if collar_y < min_collar_y:
            collar_y = min(min_collar_y, max_collar_y)

    if hip_center is not None:
        torso_len = max(
            shoulder_dist * 1.15,
            math.hypot(hip_center[0] - mid_x, hip_center[1] - mid_y) * 0.85,
        )
    else:
        torso_len = shoulder_dist * 1.35

    chest_x = collar_x + perp_x * torso_len
    chest_y = collar_y + perp_y * torso_len

    half_pad = 0.36 * width_scale
    dst_left = (
        collar_x - shoulder_vec_x * (0.5 + half_pad),
        collar_y - shoulder_vec_y * (0.5 + half_pad),
    )
    dst_right = (
        collar_x + shoulder_vec_x * (0.5 + half_pad),
        collar_y + shoulder_vec_y * (0.5 + half_pad),
    )
    dst_points = np.array([dst_left, dst_right, (chest_x, chest_y)], dtype=np.float32)

    # The procedural artwork's collar band starts at y=75 on its 860px canvas.
    collar_source_y = sh * (75.0 / 860.0)
    src_points = np.array(
        [
            [sw * 0.075, collar_source_y],
            [sw * 0.925, collar_source_y],
            [sw * 0.500, sh * 0.960],
        ],
        dtype=np.float32,
    )

    perspective_src = np.array(
        [
            [sw * 0.075, collar_source_y],
            [sw * 0.925, collar_source_y],
            [sw * 0.860, sh * 0.960],
            [sw * 0.140, sh * 0.960],
        ],
        dtype=np.float32,
    )
    l_half = (0.5 + half_pad) * (1.0 + 0.12 * yaw)
    r_half = (0.5 + half_pad) * (1.0 - 0.12 * yaw)
    top_pitch = 1.0 + 0.08 * pitch
    bot_pitch = 1.0 - 0.08 * pitch
    bot_half_ratio = (0.860 - 0.140) / (0.925 - 0.075)
    top_center_shift = (l_half - r_half) * top_pitch * 0.5
    dst_tl = (
        collar_x - shoulder_vec_x * (l_half * top_pitch - top_center_shift),
        collar_y - shoulder_vec_y * (l_half * top_pitch - top_center_shift),
    )
    dst_tr = (
        collar_x + shoulder_vec_x * (r_half * top_pitch + top_center_shift),
        collar_y + shoulder_vec_y * (r_half * top_pitch + top_center_shift),
    )
    yaw_tilt = torso_len * (0.06 * yaw)
    dst_br = (
        chest_x + shoulder_vec_x * r_half * bot_half_ratio * bot_pitch - perp_x * yaw_tilt,
        chest_y + shoulder_vec_y * r_half * bot_half_ratio * bot_pitch - perp_y * yaw_tilt,
    )
    dst_bl = (
        chest_x - shoulder_vec_x * l_half * bot_half_ratio * bot_pitch + perp_x * yaw_tilt,
        chest_y - shoulder_vec_y * l_half * bot_half_ratio * bot_pitch + perp_y * yaw_tilt,
    )
    perspective_dst = np.array([dst_tl, dst_tr, dst_br, dst_bl], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(perspective_src, perspective_dst)
    if abs(np.linalg.det(transform)) > 1e-9:
        collar_source = np.array([[[sw * 0.5, collar_source_y]]], dtype=np.float32)
        projected = cv2.perspectiveTransform(collar_source, transform)[0, 0]
        perspective_dst += np.array([collar_x, collar_y], dtype=np.float32) - projected

    arms: list[ArmChain] = []
    l_anchor = (lx - shoulder_vec_x * 0.08 * width_scale, ly - shoulder_vec_y * 0.08 * width_scale)
    r_anchor = (rx + shoulder_vec_x * 0.08 * width_scale, ry + shoulder_vec_y * 0.08 * width_scale)
    if left_elbow is not None:
        arms.append(ArmChain(shoulder=l_anchor, elbow=left_elbow, wrist=left_wrist))
    if right_elbow is not None:
        arms.append(ArmChain(shoulder=r_anchor, elbow=right_elbow, wrist=right_wrist))

    # Top-down coords (smaller y = higher). Only occlude hands raised inside chest zone.
    raised_hands: list[tuple[float, float]] = []
    chest_left_x = lx - shoulder_dist * 0.12
    chest_right_x = rx + shoulder_dist * 0.12

    for elbow_opt, wrist_opt in ((left_elbow, left_wrist), (right_elbow, right_wrist)):
        if wrist_opt is None:
            continue
        wx, wy = wrist_opt
        in_chest_x = chest_left_x <= wx <= chest_right_x
        is_raised = wy < collar_y + shoulder_dist * 0.65 and (
            (wy < elbow_opt[1] - 10) if elbow_opt is not None else in_chest_x
        )
        if is_raised and in_chest_x:
            if elbow_opt is not None:
                dx, dy = wx - elbow_opt[0], wy - elbow_opt[1]
                length = max(1.0, math.hypot(dx, dy))
                shift = min(shoulder_dist * 0.16, length * 0.25)
                raised_hands.append((wx + (dx / length) * shift, wy + (dy / length) * shift))
            else:
                raised_hands.append((wx, wy))

    return SuitPlacement(
        src_points=src_points,
        dst_points=dst_points,
        neck_center=(collar_x, collar_y),
        shoulder_width=shoulder_dist,
        collar_top_y=collar_y,
        arms=arms,
        raised_hand_centers=raised_hands,
        perspective_src=perspective_src,
        perspective_dst=perspective_dst,
        yaw=yaw,
        pitch=pitch,
        roll=roll,
    )
