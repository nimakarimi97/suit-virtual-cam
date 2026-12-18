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

from compositing import blend_over, hand_foreground_mask, refine_person_matte, render_shaded_sleeves  # noqa: E402
from filters import ArmChain  # noqa: E402
from generate_suit import build_suit_rgba  # noqa: E402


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
    suit = build_suit_rgba()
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

        total = 0.0
        total += _bench("matte refinement", lambda: refine_person_matte(seg, (h, w)), frames)
        total += _bench("hand mask (1 hand)", lambda: hand_foreground_mask((h, w), [hand]), frames)
        total += _bench("sleeve shading (2 arms)",
                        lambda: render_shaded_sleeves((h, w), arms, w * 0.3, (62, 34, 22), (245, 245, 245)),
                        frames)
        total += _bench("final blend",
                        lambda: blend_over(frame, frame, alpha),
                        frames)
        print(f"{'compositing subtotal':34s} {total:7.2f} ms/frame "
              f"(budget 33.3 ms @30fps, inference excluded)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
