"""Cross-platform Suit & Tie Virtual Camera for macOS (Apple Silicon) and Windows."""

from __future__ import annotations

import argparse
import platform
import sys
import threading
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "assets"))
from generate_suit import JACKET_COLORS, SHIRT_COLORS, THEMES, TIE_COLORS, build_suit_rgba  # noqa: E402
from vision_pipeline import PipelineConfig, SuitVisionPipeline  # noqa: E402


class ThreadedCapture:
    """Continuously reads webcam frames on a background thread for lowest latency."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._lock = threading.Lock()
        self._frame = None
        self._running = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        while self._running:
            ok, frame = self._cap.read()
            if ok:
                with self._lock:
                    self._frame = frame

    def read(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def stop(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self._cap.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time Suit & Tie Virtual Camera for Google Meet & Microsoft Teams."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index")
    parser.add_argument("--width", type=int, default=1280, help="Capture width")
    parser.add_argument("--height", type=int, default=720, help="Capture height")
    parser.add_argument("--fps", type=int, default=30, help="Target FPS")
    parser.add_argument("--theme", choices=list(THEMES.keys()), default="executive_navy", help="10 preset suit themes")
    parser.add_argument("--jacket", choices=list(JACKET_COLORS.keys()), default=None, help="Override jacket color")
    parser.add_argument("--shirt", choices=list(SHIRT_COLORS.keys()), default=None, help="Override shirt color")
    parser.add_argument("--tie", choices=list(TIE_COLORS.keys()), default=None, help="Override tie color or 'none'")
    parser.add_argument("--suit", type=Path, default=None, help="Custom RGBA suit PNG")
    parser.add_argument("--collar-offset", type=float, default=0.0, help="Vertical collar shift")
    parser.add_argument("--width-scale", type=float, default=1.0, help="Suit shoulder width multiplier")
    parser.add_argument("--no-sleeves", action="store_true", help="Disable articulated arm sleeves")
    parser.add_argument("--no-face-mesh", action="store_true", help="Disable FaceMesh jawline tracking")
    parser.add_argument("--no-hand-occlusion", action="store_true", help="Disable raised-hand occlusion")
    parser.add_argument("--no-lighting-match", action="store_true", help="Disable room lighting matching")
    parser.add_argument("--preview", action="store_true", help="Show local OpenCV preview window (keys 1-9,0 switch themes)")
    parser.add_argument("--show-fps", action="store_true", help="Draw live FPS on preview window")
    parser.add_argument("--no-virtual-cam", action="store_true", help="Disable virtual camera output")
    return parser.parse_args()


def open_webcam(index: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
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
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _rgb_to_bgr(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return (rgb[2], rgb[1], rgb[0])


def main() -> int:
    args = parse_args()

    theme_jacket, theme_shirt, theme_tie = THEMES[args.theme]
    jacket = args.jacket or theme_jacket
    shirt = args.shirt or theme_shirt
    tie = args.tie or theme_tie

    if args.suit is not None:
        if not args.suit.exists():
            print(f"Error: Suit asset not found at {args.suit}", file=sys.stderr)
            return 1
        suit_bgra = cv2.imread(str(args.suit), cv2.IMREAD_UNCHANGED)
        if suit_bgra is None or suit_bgra.shape[2] != 4:
            print("Error: Suit image must be a valid 4-channel RGBA PNG.", file=sys.stderr)
            return 1
    else:
        suit_bgra = build_suit_rgba(jacket=jacket, shirt=shirt, tie=tie)

    cap = open_webcam(args.camera, args.width, args.height, args.fps)
    if not cap.isOpened():
        print(f"Error: Could not open webcam {args.camera}.", file=sys.stderr)
        return 1

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or args.width
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or args.height

    reader = ThreadedCapture(cap)
    pipeline = SuitVisionPipeline(
        suit_bgra,
        config=PipelineConfig(
            collar_offset=args.collar_offset,
            width_scale=args.width_scale,
            enable_face_mesh=not args.no_face_mesh,
            enable_arm_sleeves=not args.no_sleeves,
            enable_hand_occlusion=not args.no_hand_occlusion,
            enable_lighting_match=not args.no_lighting_match,
            jacket_bgr=_rgb_to_bgr(JACKET_COLORS[jacket]),
            cuff_bgr=_rgb_to_bgr(SHIRT_COLORS[shirt]),
        ),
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

    theme_keys = list(THEMES.keys())
    last_t = time.monotonic()
    fps_ema = float(args.fps)

    try:
        while True:
            frame = reader.read()
            if frame is None:
                time.sleep(0.002)
                continue

            frame = cv2.flip(frame, 1)
            output = pipeline.process_frame(frame)

            now = time.monotonic()
            dt = max(now - last_t, 1e-4)
            last_t = now
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)

            if vcam is not None:
                vcam.send(output)
                vcam.sleep_until_next_frame()

            if args.preview:
                preview_frame = output
                if args.show_fps:
                    preview_frame = output.copy()
                    cv2.putText(
                        preview_frame,
                        f"{fps_ema:.1f} FPS",
                        (18, 36),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (80, 255, 140),
                        2,
                    )
                cv2.imshow("Suit Virtual Cam (Keys 1-9,0: Themes | Q: Quit)", preview_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if ord("1") <= key <= ord("9") or key == ord("0"):
                    idx = 9 if key == ord("0") else key - ord("1")
                    t_name = theme_keys[idx]
                    j, s, t = THEMES[t_name]
                    pipeline.set_wardrobe(
                        build_suit_rgba(jacket=j, shirt=s, tie=t),
                        _rgb_to_bgr(JACKET_COLORS[j]),
                        _rgb_to_bgr(SHIRT_COLORS[s]),
                    )
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.close()
        reader.stop()
        if vcam is not None:
            vcam.close()
        if args.preview:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
