"""Cross-platform Suit & Tie Virtual Camera for macOS (Apple Silicon) and Windows."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "assets"))
from generate_suit import JACKET_COLORS, PRESETS, SHIRT_COLORS, THEMES, TIE_COLORS, build_suit_rgba  # noqa: E402

from vision_pipeline import PipelineConfig, SuitVisionPipeline  # noqa: E402

PREVIEW_TITLE = "Suit Virtual Cam (1-9,0 themes | P panic | G garment | Q quit)"


class ThreadedCapture:
    """Continuously reads webcam frames on a background thread for lowest latency."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._last_frame_t = time.monotonic()
        self._opened = bool(cap.isOpened())
        self._running = self._opened
        self._thread: threading.Thread | None = None
        if self._opened:
            self._thread = threading.Thread(target=self._reader, daemon=True)
            self._thread.start()

    @property
    def is_opened(self) -> bool:
        return self._opened

    def _reader(self) -> None:
        try:
            while self._running:
                ok, frame = self._cap.read()
                if ok and frame is not None:
                    with self._lock:
                        if self._running:
                            self._frame = frame
                            self._last_frame_t = time.monotonic()
                else:
                    time.sleep(0.02)
        finally:
            cap, self._cap = self._cap, None
            self._opened = False
            if cap is not None:
                cap.release()

    @property
    def stale_seconds(self) -> float:
        with self._lock:
            return time.monotonic() - self._last_frame_t

    def read(self) -> np.ndarray | None:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def stop(self, timeout_s: float = 1.0) -> bool:
        self._running = False
        with self._lock:
            self._frame = None
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            if self._thread.is_alive():
                self._opened = False
                return False
            self._thread = None
        elif self._cap is not None:
            self._cap.release()
            self._cap = None
        self._opened = False
        return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time Suit & Tie Virtual Camera for Google Meet & Microsoft Teams."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index")
    parser.add_argument("--width", type=int, default=1280, help="Capture width")
    parser.add_argument("--height", type=int, default=720, help="Capture height")
    parser.add_argument("--fps", type=int, default=30, help="Target FPS")
    parser.add_argument("--theme", choices=list(THEMES.keys()), default=None, help="10 preset suit themes")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default=None,
                        help="navy_suit / charcoal_suit / black_tuxedo / shirt_and_tie / shirt_only")
    parser.add_argument("--profile", action="store_true", help="Show per-stage profiler overlay")
    parser.add_argument("--no-hands", action="store_true", help="Disable hand landmark tracking")
    parser.add_argument("--no-grain", action="store_true", help="Disable webcam grain matching")
    parser.add_argument("--settings", type=Path, default=Path.home() / ".suit-virtual-cam.json",
                        help="Settings JSON path (persisted theme/fit)")
    parser.add_argument("--jacket", choices=list(JACKET_COLORS.keys()), default=None, help="Override jacket color")
    parser.add_argument("--shirt", choices=list(SHIRT_COLORS.keys()), default=None, help="Override shirt color")
    parser.add_argument("--tie", choices=list(TIE_COLORS.keys()), default=None, help="Override tie color or 'none'")
    parser.add_argument("--suit", type=Path, default=None, help="Custom RGBA suit PNG")
    parser.add_argument("--collar-offset", type=float, default=None, help="Vertical collar shift")
    parser.add_argument("--width-scale", type=float, default=None, help="Suit shoulder width multiplier")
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
        cap.release()
        cap = cv2.VideoCapture(index)

    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _rgb_to_bgr(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return (rgb[2], rgb[1], rgb[0])


def _load_settings(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        print(f"Warning: could not load settings from {path}: {exc}", file=sys.stderr)
        return {}
    if not isinstance(data, dict):
        print(f"Warning: settings file {path} must contain a JSON object.", file=sys.stderr)
        return {}
    return data


def _save_settings(path: Path, settings: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    except (OSError, TypeError, ValueError) as exc:  # settings are best-effort, never crash the cam
        print(f"Warning: could not save settings: {exc}", file=sys.stderr)


def _safe_float(val, default: float, min_val: float, max_val: float) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if not (-1e9 < num < 1e9):
        return default
    return max(min_val, min(max_val, num))


def resolve_wardrobe_and_fit(args: argparse.Namespace, settings: dict) -> tuple[
    str, str | None, str | None, str, str, float, float
]:
    """Resolve theme/preset, jacket/shirt/tie, and fit params (CLI > saved > default)."""
    saved_theme = settings.get("theme")
    theme_name = saved_theme if saved_theme in THEMES else "executive_navy"
    preset_name: str | None = settings.get("preset") if settings.get("preset") in PRESETS else None

    if args.preset is not None:
        preset_name = args.preset
        theme_jacket, theme_shirt, theme_tie = PRESETS[preset_name]
    elif args.theme is not None:
        theme_name = args.theme
        preset_name = None
        theme_jacket, theme_shirt, theme_tie = THEMES[theme_name]
    elif preset_name is not None:
        theme_jacket, theme_shirt, theme_tie = PRESETS[preset_name]
    else:
        theme_jacket, theme_shirt, theme_tie = THEMES[theme_name]

    jacket = args.jacket if args.jacket is not None else theme_jacket
    shirt = args.shirt if args.shirt is not None else theme_shirt
    tie = args.tie if args.tie is not None else theme_tie

    raw_collar = args.collar_offset if args.collar_offset is not None else settings.get("collar_offset", 0.0)
    raw_scale = args.width_scale if args.width_scale is not None else settings.get("width_scale", 1.0)
    collar_offset = _safe_float(raw_collar, 0.0, -0.5, 0.5)
    width_scale = _safe_float(raw_scale, 1.0, 0.5, 2.0)
    return theme_name, preset_name, jacket, shirt, tie, collar_offset, width_scale


def prepare_vcam_frame(frame_bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize if needed and guarantee contiguous uint8 BGR for pyvirtualcam."""
    if frame_bgr.shape[1] != target_w or frame_bgr.shape[0] != target_h:
        frame_bgr = cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(frame_bgr, dtype=np.uint8)


def main() -> int:
    args = parse_args()
    settings = _load_settings(args.settings)
    theme_name, preset_name, jacket, shirt, tie, collar_offset, width_scale = (
        resolve_wardrobe_and_fit(args, settings)
    )

    if args.suit is not None:
        if not args.suit.exists():
            print(f"Error: Suit asset not found at {args.suit}", file=sys.stderr)
            return 1
        suit_bgra = cv2.imread(str(args.suit), cv2.IMREAD_UNCHANGED)
        if suit_bgra is None or suit_bgra.ndim < 3 or suit_bgra.shape[2] != 4:
            print("Error: Suit image must be a valid 4-channel RGBA PNG.", file=sys.stderr)
            return 1
    else:
        suit_bgra = build_suit_rgba(jacket=jacket, shirt=shirt, tie=tie)

    cap = open_webcam(args.camera, args.width, args.height, args.fps)
    if not cap.isOpened():
        cap.release()
        print(f"Error: Could not open webcam {args.camera}. "
              "Check it is plugged in and not exclusively held by another app.",
              file=sys.stderr)
        return 1

    reader: ThreadedCapture | None = ThreadedCapture(cap)
    # Wait briefly for the first frame so virtual camera size matches real output.
    first_frame = None
    deadline = time.monotonic() + 0.8
    while time.monotonic() < deadline:
        first_frame = reader.read()
        if first_frame is not None:
            break
        time.sleep(0.01)

    if first_frame is not None:
        actual_h, actual_w = first_frame.shape[:2]
    else:
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or args.width
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or args.height

    jacket_bgr = _rgb_to_bgr(JACKET_COLORS[jacket]) if jacket else _rgb_to_bgr(SHIRT_COLORS[shirt])
    pipeline = SuitVisionPipeline(
        suit_bgra,
        config=PipelineConfig(
            collar_offset=collar_offset,
            width_scale=width_scale,
            enable_face_mesh=not args.no_face_mesh,
            enable_arm_sleeves=not args.no_sleeves,
            enable_hand_occlusion=not args.no_hand_occlusion,
            enable_hands=not args.no_hands,
            enable_lighting_match=not args.no_lighting_match,
            enable_grain_match=not args.no_grain,
            jacket_bgr=jacket_bgr,
            cuff_bgr=_rgb_to_bgr(SHIRT_COLORS[shirt]),
        ),
    )

    vcam = None
    if not args.no_virtual_cam:
        import pyvirtualcam

        try:
            vcam = pyvirtualcam.Camera(
                width=actual_w, height=actual_h, fps=args.fps,
                fmt=pyvirtualcam.PixelFormat.BGR,
            )
        except Exception as exc:
            print(f"Error: virtual camera unavailable ({exc}). "
                  "Install OBS Studio and start its Virtual Camera once, "
                  "or run with --no-virtual-cam --preview.", file=sys.stderr)
            pipeline.close()
            reader.stop()
            return 1
        print(f"Virtual camera started: {vcam.device} ({vcam.width}x{vcam.height}@{args.fps}fps)")

    theme_keys = list(THEMES.keys())
    last_t = time.monotonic()
    fps_ema = float(args.fps)
    panic = False          # instantly show the raw camera
    garment_on = True
    last_reconnect_t = 0.0
    vcam_warned = False

    try:
        while True:
            # Camera hot-unplug / stall recovery: reopen instead of freezing.
            needs_reconnect = reader is None or not reader.is_opened or reader.stale_seconds > 2.5
            if needs_reconnect and time.monotonic() - last_reconnect_t > 2.5:
                last_reconnect_t = time.monotonic()
                print("Camera stalled; attempting to reopen...", file=sys.stderr)
                if reader is not None:
                    if reader.stop():
                        reader = None
                    else:
                        print(
                            "Camera reader is still blocked; delaying reopen until it exits.",
                            file=sys.stderr,
                        )
                if reader is None:
                    new_cap = open_webcam(args.camera, args.width, args.height, args.fps)
                    if new_cap.isOpened():
                        reader = ThreadedCapture(new_cap)
                        pipeline.reset_temporal_state()
                    else:
                        new_cap.release()

            frame = reader.read() if reader is not None else None
            if frame is None:
                if args.preview:
                    key = cv2.waitKey(20) & 0xFF
                    if key in (ord("q"), ord("Q")):
                        break
                else:
                    time.sleep(0.02)
                continue

            frame = cv2.flip(frame, 1)
            if panic or not garment_on:
                output = frame
            else:
                output = pipeline.process_frame(frame)

            now = time.monotonic()
            dt = max(now - last_t, 1e-4)
            last_t = now
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)

            if vcam is not None:
                try:
                    vcam.send(prepare_vcam_frame(output, vcam.width, vcam.height))
                    vcam.sleep_until_next_frame()
                except Exception as exc:
                    if not vcam_warned:
                        print(f"Warning: virtual camera send failed ({exc}); disabling output.", file=sys.stderr)
                        vcam_warned = True
                    try:
                        vcam.close()
                    except Exception:
                        pass
                    vcam = None
                    if not args.preview:
                        return 1

            if args.preview:
                preview_frame = output.copy() if (args.show_fps or args.profile) else output
                if args.show_fps or args.profile:
                    m = pipeline.last_metrics
                    lines = [f"{fps_ema:.1f} FPS" + ("  PANIC: raw camera" if panic else "")]
                    if args.profile:
                        lines.append(
                            f"pose {m.pose_ms:.1f} face {m.face_ms:.1f} hand {m.hand_ms:.1f} "
                            f"comp {m.composite_ms:.1f} total {m.total_ms:.1f} ms")
                        lines.append(
                            f"tracked={m.tracked} opacity={m.opacity:.2f} hands={m.hands_found}"
                            + (" adaptive-skip" if m.adaptive_skip else ""))
                    for i, line in enumerate(lines):
                        cv2.putText(preview_frame, line, (18, 36 + i * 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 255, 140), 2)
                cv2.imshow(PREVIEW_TITLE, preview_frame)
                key = cv2.waitKey(1) & 0xFF
                ch = chr(key).lower() if 0 <= key < 128 else ""
                if ch == "q":
                    break
                if ch in ("p", " "):
                    panic = not panic
                    if not panic and garment_on:
                        pipeline.reset_temporal_state()
                elif ch == "g":
                    garment_on = not garment_on
                    if garment_on and not panic:
                        pipeline.reset_temporal_state()
                elif ch.isdigit():
                    idx = 9 if ch == "0" else int(ch) - 1
                    if idx < len(theme_keys):
                        theme_name = theme_keys[idx]
                        preset_name = None
                        j, s_, t = THEMES[theme_name]
                        jacket, shirt, tie = j, s_, t
                        pipeline.set_wardrobe(
                            build_suit_rgba(jacket=j, shirt=s_, tie=t),
                            _rgb_to_bgr(JACKET_COLORS[j]),
                            _rgb_to_bgr(SHIRT_COLORS[s_]),
                        )
                try:
                    if cv2.getWindowProperty(PREVIEW_TITLE, cv2.WND_PROP_VISIBLE) == 0:
                        break
                except cv2.error:
                    pass
    except KeyboardInterrupt:
        pass
    finally:
        _save_settings(args.settings, {
            "theme": theme_name, "preset": preset_name,
            "collar_offset": collar_offset, "width_scale": width_scale,
        })
        pipeline.close()
        if reader is not None and not reader.stop():
            print(
                "Camera reader did not stop; its capture will be released when the driver read exits.",
                file=sys.stderr,
            )
        if vcam is not None:
            try:
                vcam.close()
            except Exception:
                pass
        if args.preview:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
