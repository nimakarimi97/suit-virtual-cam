"""Synthetic, camera-free benchmark of the compositing cost.

Measures garment generation, matte refinement, hand mask, sleeve shading
and final blending at 720p/1080p. This is NOT end-to-end FPS on hardware:
MediaPipe inference and camera capture must be measured on the target
laptop with ``--preview --show-fps --profile`` (see docs/BENCHMARKS.md).

Usage: python tools/benchmark.py [--frames 200]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "assets"))

from generate_suit import build_suit_rgba  # noqa: E402

from compositing import (  # noqa: E402
    LightingMatcher,
    add_matched_grain,
    blend_over,
    hand_foreground_mask,
    refine_person_matte,
    render_shaded_sleeves,
    render_shaded_sleeves_roi,
)
from filters import ArmChain  # noqa: E402


def _bench(name: str, fn, frames: int) -> float:
    fn()  # warm-up
    t0 = time.perf_counter()
    for _ in range(frames):
        fn()
    ms = (time.perf_counter() - t0) * 1000.0 / frames
    print(f"{name:34s} {ms:7.2f} ms/frame")
    return ms


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=100)
    args = parser.parse_args()
    frames = max(10, args.frames)

    t0 = time.perf_counter()
    build_suit_rgba()
    print(f"{'garment generation (once)':34s} {(time.perf_counter() - t0) * 1000:7.2f} ms")

    for label, (h, w) in (("720p", (720, 1280)), ("1080p", (1080, 1920))):
        print(f"\n-- {label} {w}x{h} --")
        seg = np.zeros((h, w), dtype=np.float32)
        seg[h // 4: 3 * h // 4, w // 3: 2 * w // 3] = 0.95
        hand = [(w / 2, h / 2)] + [
            (w / 2 + (f - 2) * 18 * j / 2.2, h / 2 - 55 * j / 3.2)
            for f in range(5) for j in range(1, 5)
        ]
        arms = [
            ArmChain((w * 0.35, h * 0.35), (w * 0.30, h * 0.62), (w * 0.38, h * 0.85)),
            ArmChain((w * 0.65, h * 0.35), (w * 0.70, h * 0.62), (w * 0.62, h * 0.85)),
        ]
        frame = np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)
        alpha = np.random.default_rng(1).random((h, w)).astype(np.float32)
        x0, x1 = int(w * 0.2), int(w * 0.8)
        y0, y1 = int(h * 0.2), int(h * 0.9)
        roi = np.s_[y0:y1, x0:x1]

        matte_ms = _bench("matte refinement", lambda: refine_person_matte(seg, (h, w)), frames)
        hand_ms = _bench("hand mask (1 hand)", lambda: hand_foreground_mask((h, w), [hand]), frames)
        sleeves = lambda: render_shaded_sleeves_roi(
            (h, w), arms, w * 0.3, (62, 34, 22), (245, 245, 245)
        )
        sleeve_roi_ms = _bench("sleeve shading (2 arms, ROI)", sleeves, frames)
        _bench(
            "sleeve shading (full-frame API)",
            lambda: render_shaded_sleeves((h, w), arms, w * 0.3, (62, 34, 22), (245, 245, 245)),
            frames,
        )
        blend_full_ms = _bench("full-frame blend", lambda: blend_over(frame, frame, alpha), frames)
        _bench("ROI blend only", lambda: blend_over(frame[roi], frame[roi], alpha[roi]), frames)

        def copy_and_blend_roi():
            out = frame.copy()
            out[roi] = blend_over(out[roi], frame[roi], alpha[roi])
            return out

        roi_blend_ms = _bench("frame copy + ROI blend", copy_and_blend_roi, frames)
        lighting = LightingMatcher()
        lighting.estimate.gain = 1.12
        lighting.estimate.tint_bgr[:] = (0.95, 1.02, 1.08)
        garment = np.full((int(h * 0.7), int(w * 0.6), 3), (62, 34, 22), dtype=np.uint8)
        lighting_ms = _bench("lighting LUT apply", lambda: lighting.apply(garment), frames)
        factor = lighting.estimate.gain * lighting.estimate.tint_bgr

        def numpy_lighting_baseline():
            return np.clip(garment.astype(np.float32) * factor, 0, 255).astype(np.uint8)

        lighting_baseline_ms = _bench("lighting NumPy baseline", numpy_lighting_baseline, frames)
        garment_alpha = np.zeros(garment.shape[:2], dtype=np.float32)
        grain_roi = np.s_[
            int(garment.shape[0] * 0.1):int(garment.shape[0] * 0.9),
            int(garment.shape[1] * 0.1):int(garment.shape[1] * 0.9),
        ]
        garment_alpha[grain_roi] = 1.0
        rng = np.random.default_rng(2)

        def full_crop_grain_baseline():
            noise = rng.normal(0.0, 2.0, garment.shape[:2]).astype(np.float32)
            out = garment.astype(np.float32) + noise[:, :, None] * garment_alpha[:, :, None]
            return np.clip(out, 0, 255).astype(np.uint8)

        grain_baseline_ms = _bench("grain full-crop baseline", full_crop_grain_baseline, frames)
        rng = np.random.default_rng(2)
        grain_ms = _bench(
            "grain matching (active ROI)",
            lambda: add_matched_grain(garment, garment_alpha, 2.0, rng),
            frames,
        )
        current_ms = matte_ms + hand_ms + sleeve_roi_ms + roi_blend_ms + lighting_ms + grain_ms
        print(f"{'current listed-stage subtotal':34s} {current_ms:7.2f} ms/frame "
              "(inference, foreground composition and warp excluded)")
        print(f"{'full-frame blend comparison':34s} {blend_full_ms:7.2f} ms/frame")
        print(
            f"{'lighting LUT vs NumPy':34s} {lighting_ms:7.2f} vs "
            f"{lighting_baseline_ms:.2f} ms/frame"
        )
        print(
            f"{'grain active ROI vs full crop':34s} {grain_ms:7.2f} vs "
            f"{grain_baseline_ms:.2f} ms/frame"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
