"""High-performance Face + Pose + Arm Sleeves + Occlusion pipeline (MediaPipe Tasks 1.x)."""

from __future__ import annotations

import math
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from filters import ArmChain, Point2DFilter, SuitPlacement, compute_suit_placement

JAW_CONTOUR_IDX = [
    234, 93, 132, 58, 172, 136, 150, 149, 176, 148,
    152,
    377, 400, 378, 379, 365, 397, 288, 361, 323, 454,
]

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)


def _ensure_model(filename: str, url: str) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / filename
    if not path.exists():
        print(f"Downloading MediaPipe model {filename}...")
        urllib.request.urlretrieve(url, path)
    return path


@dataclass
class PipelineConfig:
    collar_offset: float = 0.0
    width_scale: float = 1.0
    enable_face_mesh: bool = True
    enable_arm_sleeves: bool = True
    enable_hand_occlusion: bool = True
    enable_lighting_match: bool = True
    jacket_bgr: tuple[int, int, int] = (62, 34, 22)
    cuff_bgr: tuple[int, int, int] = (251, 247, 245)


class SuitVisionPipeline:
    """Tracks face, neck, shoulders, and arms to composite a full suit cleanly."""

    def __init__(self, suit_bgra: np.ndarray, config: PipelineConfig | None = None) -> None:
        self.suit_bgra = suit_bgra
        self.config = config or PipelineConfig()

        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._vision = vision
        pose_path = _ensure_model("pose_landmarker_lite.task", POSE_MODEL_URL)
        pose_opts = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(pose_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.45,
            min_pose_presence_confidence=0.45,
            min_tracking_confidence=0.45,
            output_segmentation_masks=True,
        )
        self._pose = vision.PoseLandmarker.create_from_options(pose_opts)

        self._face = None
        if self.config.enable_face_mesh:
            face_path = _ensure_model("face_landmarker.task", FACE_MODEL_URL)
            face_opts = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(face_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            self._face = vision.FaceLandmarker.create_from_options(face_opts)

        self._start_ms = int(time.monotonic() * 1000)
        self._last_ts_ms = -1

        self._l_sh_filter = Point2DFilter(min_cutoff=1.4, beta=0.05)
        self._r_sh_filter = Point2DFilter(min_cutoff=1.4, beta=0.05)
        self._l_el_filter = Point2DFilter(min_cutoff=1.3, beta=0.05)
        self._r_el_filter = Point2DFilter(min_cutoff=1.3, beta=0.05)
        self._l_wr_filter = Point2DFilter(min_cutoff=1.5, beta=0.06)
        self._r_wr_filter = Point2DFilter(min_cutoff=1.5, beta=0.06)
        self._hip_filter = Point2DFilter(min_cutoff=1.0, beta=0.02)
        self._chin_filter = Point2DFilter(min_cutoff=1.8, beta=0.06)

    def set_wardrobe(
        self,
        suit_bgra: np.ndarray,
        jacket_bgr: tuple[int, int, int],
        cuff_bgr: tuple[int, int, int],
    ) -> None:
        self.suit_bgra = suit_bgra
        self.config.jacket_bgr = jacket_bgr
        self.config.cuff_bgr = cuff_bgr

    def close(self) -> None:
        self._pose.close()
        if self._face is not None:
            self._face.close()

    @staticmethod
    def _draw_tapered_limb(
        canvas: np.ndarray,
        p1: tuple[float, float],
        p2: tuple[float, float],
        r1: float,
        r2: float,
        color_bgra: tuple[int, int, int, int],
    ) -> None:
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = math.hypot(dx, dy)
        if length < 2.0:
            return
        nx, ny = -dy / length, dx / length
        pts = np.array(
            [
                [p1[0] + nx * r1, p1[1] + ny * r1],
                [p2[0] + nx * r2, p2[1] + ny * r2],
                [p2[0] - nx * r2, p2[1] - ny * r2],
                [p1[0] - nx * r1, p1[1] - ny * r1],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [pts], color_bgra)
        cv2.circle(canvas, (int(p1[0]), int(p1[1])), max(1, int(r1)), color_bgra, -1)
        cv2.circle(canvas, (int(p2[0]), int(p2[1])), max(1, int(r2)), color_bgra, -1)

    def _render_sleeves(
        self,
        frame_shape: tuple[int, int],
        arms: list[ArmChain],
        shoulder_width: float,
    ) -> np.ndarray:
        fh, fw = frame_shape
        sleeves = np.zeros((fh, fw, 4), dtype=np.uint8)
        jacket_bgra = (*self.config.jacket_bgr, 255)
        cuff_bgra = (*self.config.cuff_bgr, 255)

        sh_r = shoulder_width * 0.21 * self.config.width_scale
        el_r = shoulder_width * 0.165 * self.config.width_scale
        wr_r = shoulder_width * 0.125 * self.config.width_scale

        for arm in arms:
            self._draw_tapered_limb(sleeves, arm.shoulder, arm.elbow, sh_r, el_r, jacket_bgra)
            if arm.wrist is not None:
                sleeve_end = (
                    arm.elbow[0] + (arm.wrist[0] - arm.elbow[0]) * 0.90,
                    arm.elbow[1] + (arm.wrist[1] - arm.elbow[1]) * 0.90,
                )
                cuff_end = (
                    arm.elbow[0] + (arm.wrist[0] - arm.elbow[0]) * 0.97,
                    arm.elbow[1] + (arm.wrist[1] - arm.elbow[1]) * 0.97,
                )
                self._draw_tapered_limb(sleeves, sleeve_end, cuff_end, wr_r * 0.94, wr_r * 0.90, cuff_bgra)
                self._draw_tapered_limb(sleeves, arm.elbow, sleeve_end, el_r, wr_r, jacket_bgra)
        return sleeves

    def _match_lighting(
        self, suit_bgr: np.ndarray, frame_bgr: np.ndarray, face_center: tuple[float, float], radius: int
    ) -> np.ndarray:
        fh, fw = frame_bgr.shape[:2]
        cx, cy = int(face_center[0]), int(face_center[1])
        x1, y1 = max(0, cx - radius), max(0, cy - radius)
        x2, y2 = min(fw, cx + radius), min(fh, cy + radius)
        if x2 <= x1 or y2 <= y1:
            return suit_bgr

        face_patch = frame_bgr[y1:y2, x1:x2]
        face_luma = float(np.mean(face_patch)) / 255.0
        gain = np.clip(0.75 + face_luma * 0.55, 0.72, 1.25)

        face_bgr_mean = np.mean(face_patch, axis=(0, 1)) + 1e-4
        gray_mean = float(np.mean(face_bgr_mean))
        tint = np.clip(face_bgr_mean / gray_mean, 0.90, 1.10).astype(np.float32)

        adjusted = suit_bgr.astype(np.float32) * (gain * tint)
        return np.clip(adjusted, 0, 255).astype(np.uint8)

    def _build_occlusion_mask(
        self,
        frame_shape: tuple[int, int],
        seg_mask: np.ndarray | None,
        jaw_pts: np.ndarray | None,
        placement: SuitPlacement,
    ) -> np.ndarray:
        fh, fw = frame_shape
        fg_mask = np.zeros((fh, fw), dtype=np.float32)

        if jaw_pts is not None and len(jaw_pts) >= 5:
            head_poly = np.vstack(
                [
                    [[0, 0], [fw, 0]],
                    [[fw, int(jaw_pts[-1][1])]],
                    jaw_pts[::-1].astype(np.int32),
                    [[0, int(jaw_pts[0][1])]],
                ]
            )
            cv2.fillPoly(fg_mask, [head_poly], 1.0)
        else:
            cut_y = max(0, int(placement.collar_top_y + placement.shoulder_width * 0.08))
            fg_mask[:cut_y, :] = 1.0

        neck_w = int(placement.shoulder_width * 0.16)
        neck_h = int(placement.shoulder_width * 0.17)
        cv2.ellipse(
            fg_mask,
            (int(placement.neck_center[0]), int(placement.collar_top_y + neck_h * 0.25)),
            (max(8, neck_w), max(8, neck_h)),
            0,
            0,
            360,
            1.0,
            -1,
        )

        if self.config.enable_hand_occlusion and placement.raised_hand_centers:
            hand_radius = max(14, int(placement.shoulder_width * 0.115))
            for hx, hy in placement.raised_hand_centers:
                cv2.circle(fg_mask, (int(hx), int(hy)), hand_radius, 1.0, -1)

        if seg_mask is not None:
            if seg_mask.shape[:2] != (fh, fw):
                seg_mask = cv2.resize(seg_mask, (fw, fh), interpolation=cv2.INTER_LINEAR)
            person_mask = np.clip((seg_mask - 0.35) / 0.35, 0.0, 1.0).astype(np.float32)
            fg_mask = np.minimum(fg_mask, np.maximum(person_mask, 0.0))

        fg_mask = cv2.GaussianBlur(fg_mask, (15, 15), 0)
        return np.clip(fg_mask, 0.0, 1.0)

    def _filtered_lm(
        self, lm, idx: int, fw: int, fh: int, now: float, pfilter: Point2DFilter
    ) -> tuple[float, float] | None:
        pt = lm[idx]
        vis = getattr(pt, "visibility", 1.0)
        if vis is not None and vis < 0.30:
            return None
        return pfilter.filter(pt.x * fw, pt.y * fh, now)

    def process_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        fh, fw = frame_bgr.shape[:2]
        now = time.monotonic()
        ts_ms = max(self._last_ts_ms + 1, int(now * 1000) - self._start_ms)
        self._last_ts_ms = ts_ms

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        pose_res = self._pose.detect_for_video(mp_img, ts_ms)
        if not pose_res.pose_landmarks:
            return frame_bgr

        lm = pose_res.pose_landmarks[0]
        PL = self._vision.PoseLandmark
        sh_l = self._filtered_lm(lm, PL.LEFT_SHOULDER, fw, fh, now, self._l_sh_filter)
        sh_r = self._filtered_lm(lm, PL.RIGHT_SHOULDER, fw, fh, now, self._r_sh_filter)
        if sh_l is None or sh_r is None:
            return frame_bgr

        el_l = self._filtered_lm(lm, PL.LEFT_ELBOW, fw, fh, now, self._l_el_filter)
        el_r = self._filtered_lm(lm, PL.RIGHT_ELBOW, fw, fh, now, self._r_el_filter)
        wr_l = self._filtered_lm(lm, PL.LEFT_WRIST, fw, fh, now, self._l_wr_filter)
        wr_r = self._filtered_lm(lm, PL.RIGHT_WRIST, fw, fh, now, self._r_wr_filter)

        l_hip = lm[PL.LEFT_HIP]
        r_hip = lm[PL.RIGHT_HIP]
        hip_center = None
        l_vis = getattr(l_hip, "visibility", 1.0) or 0.0
        r_vis = getattr(r_hip, "visibility", 1.0) or 0.0
        if l_vis > 0.3 and r_vis > 0.3:
            hx = (l_hip.x + r_hip.x) * 0.5 * fw
            hy = (l_hip.y + r_hip.y) * 0.5 * fh
            hip_center = self._hip_filter.filter(hx, hy, now)

        jaw_pts = None
        chin_pt = None
        face_center = ((sh_l[0] + sh_r[0]) * 0.5, min(sh_l[1], sh_r[1]) - abs(sh_r[0] - sh_l[0]) * 0.45)

        if self._face is not None:
            face_res = self._face.detect_for_video(mp_img, ts_ms)
            if face_res.face_landmarks:
                flm = face_res.face_landmarks[0]
                jaw_pts = np.array(
                    [[flm[i].x * fw, flm[i].y * fh] for i in JAW_CONTOUR_IDX],
                    dtype=np.float32,
                )
                chin_pt = self._chin_filter.filter(flm[152].x * fw, flm[152].y * fh, now)
                nose = flm[1]
                face_center = (nose.x * fw, nose.y * fh)

        sh, sw = self.suit_bgra.shape[:2]
        placement = compute_suit_placement(
            suit_size=(sw, sh),
            left_shoulder=sh_l,
            right_shoulder=sh_r,
            left_elbow=el_l,
            right_elbow=el_r,
            left_wrist=wr_l,
            right_wrist=wr_r,
            hip_center=hip_center,
            chin_point=chin_pt,
            collar_offset=self.config.collar_offset,
            width_scale=self.config.width_scale,
        )

        affine_mat = cv2.getAffineTransform(placement.src_points, placement.dst_points)
        warped_suit = cv2.warpAffine(
            self.suit_bgra,
            affine_mat,
            (fw, fh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )

        if self.config.enable_arm_sleeves and placement.arms:
            sleeves = self._render_sleeves((fh, fw), placement.arms, placement.shoulder_width)
            torso_a = warped_suit[:, :, 3:4].astype(np.float32) / 255.0
            sleeve_a = sleeves[:, :, 3:4].astype(np.float32) / 255.0
            merged_bgr = torso_a * warped_suit[:, :, :3] + (1.0 - torso_a) * sleeves[:, :, :3]
            merged_a = np.maximum(torso_a, sleeve_a)
            suit_bgr = merged_bgr.astype(np.uint8)
            suit_alpha = merged_a[:, :, 0]
        else:
            suit_bgr = warped_suit[:, :, :3]
            suit_alpha = warped_suit[:, :, 3].astype(np.float32) / 255.0

        if self.config.enable_lighting_match:
            suit_bgr = self._match_lighting(
                suit_bgr,
                frame_bgr,
                face_center,
                radius=max(20, int(placement.shoulder_width * 0.18)),
            )

        seg_mask = None
        if pose_res.segmentation_masks:
            seg_mask = pose_res.segmentation_masks[0].numpy_view()

        occlusion = self._build_occlusion_mask((fh, fw), seg_mask, jaw_pts, placement)
        effective_alpha = (suit_alpha * (1.0 - occlusion))[:, :, np.newaxis]
        out = (
            effective_alpha * suit_bgr.astype(np.float32)
            + (1.0 - effective_alpha) * frame_bgr.astype(np.float32)
        )
        return np.clip(out, 0, 255).astype(np.uint8)
