"""High-performance Face + Pose + Segmentation + Occlusion pipeline for Python."""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

from filters import Point2DFilter, compute_suit_placement

# MediaPipe FaceMesh jawline contour (left ear -> chin -> right ear)
JAW_CONTOUR_IDX = [
    234, 93, 132, 58, 172, 136, 150, 149, 176, 148,
    152,
    377, 400, 378, 379, 365, 397, 288, 361, 323, 454,
]


@dataclass
class PipelineConfig:
    collar_offset: float = 0.0
    width_scale: float = 1.0
    enable_face_mesh: bool = True
    enable_hand_occlusion: bool = True
    enable_lighting_match: bool = True
    model_complexity: int = 1


class SuitVisionPipeline:
    """Tracks face, neck, shoulders, and hands to composite a suit cleanly."""

    def __init__(self, suit_rgba: np.ndarray, config: PipelineConfig | None = None) -> None:
        self.suit_rgba = suit_rgba
        self.config = config or PipelineConfig()

        self._mp_pose = mp.solutions.pose
        # Built-in segmentation avoids running a second TFLite segmentation model
        self._pose = self._mp_pose.Pose(
            static_image_mode=False,
            model_complexity=self.config.model_complexity,
            enable_segmentation=True,
            smooth_landmarks=True,
            smooth_segmentation=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self._face_mesh = None
        if self.config.enable_face_mesh:
            self._mp_face = mp.solutions.face_mesh
            self._face_mesh = self._mp_face.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

        self._l_sh_filter = Point2DFilter(min_cutoff=1.4, beta=0.05)
        self._r_sh_filter = Point2DFilter(min_cutoff=1.4, beta=0.05)
        self._hip_filter = Point2DFilter(min_cutoff=1.0, beta=0.02)
        self._chin_filter = Point2DFilter(min_cutoff=1.8, beta=0.06)

    def close(self) -> None:
        self._pose.close()
        if self._face_mesh is not None:
            self._face_mesh.close()

    def _match_lighting(
        self, suit_bgr: np.ndarray, frame_bgr: np.ndarray, face_center: tuple[float, float], radius: int
    ) -> np.ndarray:
        """Gently adapt suit brightness and tint to match room lighting on face."""
        fh, fw = frame_bgr.shape[:2]
        cx, cy = int(face_center[0]), int(face_center[1])
        x1, y1 = max(0, cx - radius), max(0, cy - radius)
        x2, y2 = min(fw, cx + radius), min(fh, cy + radius)
        if x2 <= x1 or y2 <= y1:
            return suit_bgr

        face_patch = frame_bgr[y1:y2, x1:x2]
        face_luma = float(np.mean(face_patch)) / 255.0
        # Normalize target exposure around mid-tone (0.48) with safe clamping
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
        collar_top_y: float,
        neck_center: tuple[float, float],
        shoulder_width: float,
        pose_lm,
    ) -> np.ndarray:
        """Return float32 mask [0..1] where 1.0 keeps the real person in front of suit."""
        fh, fw = frame_shape
        fg_mask = np.zeros((fh, fw), dtype=np.float32)

        # 1. Head & chin protection polygon (everything above the jawline + collar arc)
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
            # Fallback neck/head cut above collar
            cut_y = max(0, int(collar_top_y + shoulder_width * 0.08))
            fg_mask[:cut_y, :] = 1.0

        # 2. Natural neck column ellipse bridging jaw to collar opening
        neck_w = int(shoulder_width * 0.16)
        neck_h = int(shoulder_width * 0.17)
        cv2.ellipse(
            fg_mask,
            (int(neck_center[0]), int(collar_top_y + neck_h * 0.25)),
            (max(8, neck_w), max(8, neck_h)),
            0,
            0,
            360,
            1.0,
            -1,
        )

        # 3. Hand occlusion when wrists/fingers enter chest region
        if self.config.enable_hand_occlusion and pose_lm is not None:
            hand_ids = [15, 16, 17, 18, 19, 20, 21, 22]
            hand_radius = max(18, int(shoulder_width * 0.22))
            for idx in hand_ids:
                lm = pose_lm[idx]
                if lm.visibility > 0.45:
                    hx, hy = int(lm.x * fw), int(lm.y * fh)
                    if hy > collar_top_y - 40:
                        cv2.circle(fg_mask, (hx, hy), hand_radius, 1.0, -1)

        # Intersect with person segmentation mask so background stays behind suit
        if seg_mask is not None:
            person_mask = np.clip((seg_mask - 0.35) / 0.35, 0.0, 1.0).astype(np.float32)
            # Keep pure head region above jaw even if segmentation flickers
            fg_mask = np.minimum(fg_mask, np.maximum(person_mask, 0.0))

        # Feather edges for natural blending
        fg_mask = cv2.GaussianBlur(fg_mask, (15, 15), 0)
        return np.clip(fg_mask, 0.0, 1.0)

    def process_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Process a single BGR frame and return composited BGR frame."""
        fh, fw = frame_bgr.shape[:2]
        now = time.monotonic()

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pose_res = self._pose.process(rgb)
        if not pose_res.pose_landmarks:
            return frame_bgr

        lm = pose_res.pose_landmarks.landmark
        l_sh = lm[self._mp_pose.PoseLandmark.LEFT_SHOULDER]
        r_sh = lm[self._mp_pose.PoseLandmark.RIGHT_SHOULDER]
        if l_sh.visibility < 0.35 or r_sh.visibility < 0.35:
            return frame_bgr

        lx, ly = self._l_sh_filter.filter(l_sh.x * fw, l_sh.y * fh, now)
        rx, ry = self._r_sh_filter.filter(r_sh.x * fw, r_sh.y * fh, now)

        # Optional hip landmarks for torso length estimation
        l_hip = lm[self._mp_pose.PoseLandmark.LEFT_HIP]
        r_hip = lm[self._mp_pose.PoseLandmark.RIGHT_HIP]
        hip_center = None
        if l_hip.visibility > 0.3 and r_hip.visibility > 0.3:
            hx = (l_hip.x + r_hip.x) * 0.5 * fw
            hy = (l_hip.y + r_hip.y) * 0.5 * fh
            hip_center = self._hip_filter.filter(hx, hy, now)

        # FaceMesh for accurate jawline + chin + lighting sample
        jaw_pts = None
        chin_pt = None
        face_center = ((lx + rx) * 0.5, min(ly, ry) - abs(rx - lx) * 0.45)

        if self._face_mesh is not None:
            face_res = self._face_mesh.process(rgb)
            if face_res.multi_face_landmarks:
                flm = face_res.multi_face_landmarks[0].landmark
                jaw_pts = np.array(
                    [[flm[i].x * fw, flm[i].y * fh] for i in JAW_CONTOUR_IDX],
                    dtype=np.float32,
                )
                chin_raw = (flm[152].x * fw, flm[152].y * fh)
                chin_pt = self._chin_filter.filter(chin_raw[0], chin_raw[1], now)
                nose = flm[1]
                face_center = (nose.x * fw, nose.y * fh)

        sh, sw = self.suit_rgba.shape[:2]
        placement = compute_suit_placement(
            suit_size=(sw, sh),
            left_shoulder=(lx, ly),
            right_shoulder=(rx, ry),
            hip_center=hip_center,
            chin_point=chin_pt,
            collar_offset=self.config.collar_offset,
            width_scale=self.config.width_scale,
        )

        # 3-point affine warp of suit onto frame canvas
        affine_mat = cv2.getAffineTransform(placement.src_points, placement.dst_points)
        warped_suit = cv2.warpAffine(
            self.suit_rgba,
            affine_mat,
            (fw, fh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )

        suit_bgr = warped_suit[:, :, :3]
        suit_alpha = warped_suit[:, :, 3].astype(np.float32) / 255.0

        if self.config.enable_lighting_match:
            suit_bgr = self._match_lighting(
                suit_bgr,
                frame_bgr,
                face_center,
                radius=max(20, int(placement.shoulder_width * 0.18)),
            )

        occlusion = self._build_occlusion_mask(
            frame_shape=(fh, fw),
            seg_mask=pose_res.segmentation_mask,
            jaw_pts=jaw_pts,
            collar_top_y=placement.collar_top_y,
            neck_center=placement.neck_center,
            shoulder_width=placement.shoulder_width,
            pose_lm=lm,
        )

        # Effective suit opacity = suit alpha minus foreground head/neck/hand occlusion
        effective_alpha = (suit_alpha * (1.0 - occlusion))[:, :, np.newaxis]
        out = (
            effective_alpha * suit_bgr.astype(np.float32)
            + (1.0 - effective_alpha) * frame_bgr.astype(np.float32)
        )
        return np.clip(out, 0, 255).astype(np.uint8)
