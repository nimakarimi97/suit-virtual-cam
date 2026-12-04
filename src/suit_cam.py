"""Cross-platform Suit & Tie Virtual Camera for macOS (Apple Silicon) and Windows."""

from __future__ import annotations

import argparse
import math
import platform
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time Suit & Tie Virtual Camera for Google Meet & Microsoft Teams."
    )
    parser.add_argument(
        "--camera", type=int, default=0, help="Webcam device index (default: 0)"
    )
    parser.add_argument(
        "--width", type=int, default=1280, help="Capture width (default: 1280)"
    )
    parser.add_argument(
        "--height", type=int, default=720, help="Capture height (default: 720)"
    )
    parser.add_argument("--fps", type=int, default=30, help="Target FPS (default: 30)")
    parser.add_argument(
        "--suit",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "assets" / "suit_navy.png",
        help="Path to transparent RGBA suit PNG",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Show local OpenCV preview window (press 'q' to quit)",
    )
    parser.add_argument(
        "--no-virtual-cam",
        action="store_true",
        help="Disable virtual camera output (useful for testing with --preview)",
    )
    parser.add_argument(
        "--smooth",
        type=float,
        default=0.35,
        help="EMA smoothing factor for landmarks (0.0-1.0, lower = smoother)",
    )
    return parser.parse_args()


def open_webcam(index: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
    """Open webcam using the best backend for macOS or Windows."""
    system = platform.system()
    if system == "Windows":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    elif system == "Darwin":
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    else:
        cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        cap = cv2.VideoCapture(index)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def overlay_rgba(
    background: np.ndarray,
    overlay: np.ndarray,
    center_x: float,
    top_y: float,
    target_width: float,
    angle_deg: float,
) -> np.ndarray:
    """Rotate, scale, and alpha-blend an RGBA suit image onto a BGR frame."""
    if target_width < 20:
        return background

    oh, ow = overlay.shape[:2]
    scale = target_width / ow
    new_w = max(1, int(ow * scale))
    new_h = max(1, int(oh * scale))
    resized = cv2.resize(overlay, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Rotate around the top-center collar point
    rot_mat = cv2.getRotationMatrix2D((new_w / 2.0, new_h * 0.1), angle_deg, 1.0)
    rotated = cv2.warpAffine(
        resized,
        rot_mat,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    x1 = int(center_x - new_w / 2.0)
    y1 = int(top_y)
    x2 = x1 + new_w
    y2 = y1 + new_h

    fh, fw = background.shape[:2]
    # Compute intersection with frame bounds
    bx1, by1 = max(0, x1), max(0, y1)
    bx2, by2 = min(fw, x2), min(fh, y2)
    if bx1 >= bx2 or by1 >= by2:
        return background

    ox1, oy1 = bx1 - x1, by1 - y1
    ox2, oy2 = ox1 + (bx2 - bx1), oy1 + (by2 - by1)

    roi_bg = background[by1:by2, bx1:bx2].astype(np.float32)
    roi_fg = rotated[oy1:oy2, ox1:ox2]

    alpha = (roi_fg[:, :, 3:4].astype(np.float32)) / 255.0
    fg_bgr = roi_fg[:, :, :3].astype(np.float32)

    blended = alpha * fg_bgr + (1.0 - alpha) * roi_bg
    out = background.copy()
    out[by1:by2, bx1:bx2] = blended.astype(np.uint8)
    return out


def main() -> int:
    args = parse_args()

    if not args.suit.exists():
        print(f"Error: Suit asset not found at {args.suit}", file=sys.stderr)
        print("Run: python assets/generate_suit.py", file=sys.stderr)
        return 1

    suit_rgba = cv2.imread(str(args.suit), cv2.IMREAD_UNCHANGED)
    if suit_rgba is None or suit_rgba.shape[2] != 4:
        print("Error: Suit image must be a valid 4-channel RGBA PNG.", file=sys.stderr)
        return 1

    cap = open_webcam(args.camera, args.width, args.height, args.fps)
    if not cap.isOpened():
        print(f"Error: Could not open webcam {args.camera}.", file=sys.stderr)
        return 1

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or args.width
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or args.height

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    vcam = None
    if not args.no_virtual_cam:
        import pyvirtualcam

        vcam = pyvirtualcam.Camera(
            width=actual_w,
            height=actual_h,
            fps=args.fps,
            fmt=pyvirtualcam.PixelFormat.BGR,
        )
        print(f"Virtual camera started: {vcam.device} ({actual_w}x{actual_h}@{args.fps}fps)")
        print("Select this camera in Google Meet or Microsoft Teams -> Settings -> Devices -> Camera.")

    ema_cx, ema_top_y, ema_width, ema_angle = None, None, None, None
    alpha = max(0.05, min(1.0, args.smooth))

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)

            output = frame
            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark
                l_sh = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
                r_sh = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]

                if l_sh.visibility > 0.4 and r_sh.visibility > 0.4:
                    lx, ly = l_sh.x * actual_w, l_sh.y * actual_h
                    rx, ry = r_sh.x * actual_w, r_sh.y * actual_h

                    cx = (lx + rx) / 2.0
                    cy = (ly + ry) / 2.0
                    shoulder_dist = math.hypot(rx - lx, ry - ly)

                    # Suit width ~ 1.65x shoulder landmark distance; collar sits slightly above shoulder line
                    target_w = shoulder_dist * 1.65
                    top_y = cy - shoulder_dist * 0.28
                    angle = -math.degrees(math.atan2(ry - ly, rx - lx))

                    if ema_cx is None:
                        ema_cx, ema_top_y, ema_width, ema_angle = cx, top_y, target_w, angle
                    else:
                        ema_cx = alpha * cx + (1 - alpha) * ema_cx
                        ema_top_y = alpha * top_y + (1 - alpha) * ema_top_y
                        ema_width = alpha * target_w + (1 - alpha) * ema_width
                        ema_angle = alpha * angle + (1 - alpha) * ema_angle

                    output = overlay_rgba(
                        frame, suit_rgba, ema_cx, ema_top_y, ema_width, ema_angle
                    )

            if vcam is not None:
                vcam.send(output)
                vcam.sleep_until_next_frame()

            if args.preview:
                cv2.imshow("Suit Virtual Cam (Press Q to quit)", output)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        pose.close()
        cap.release()
        if vcam is not None:
            vcam.close()
        if args.preview:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
