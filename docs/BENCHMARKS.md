# Benchmarks

## Targets
- 30 FPS at 720p and 1080p on a mid-range laptop with integrated graphics
  and a normal built-in webcam (stretch: 60 FPS).
- Added latency under 50 ms; average CPU under 25%.

## What is measured where
- `tools/benchmark.py` — synthetic, camera-free: garment generation,
  matte refinement, hand mask, sleeve shading, blending, lighting, and grain
  at 720p/1080p. Run: `python tools/benchmark.py --frames 200`
- On-device (not claimed here): end-to-end FPS/latency/CPU with
  `--preview --show-fps --profile`, in Teams (new client), Google Meet
  (Chrome/Edge) and Zoom on the target macOS and Windows laptops.

## Results
Measured on 2026-12-18 with Python 3.15.0, NumPy 2.5.5, OpenCV 5.1.0,
macOS 27.3, Apple M5 (arm64). These are synthetic compositing timings, not
camera, MediaPipe inference, end-to-end latency, CPU utilization, or Windows
target-hardware results. Each stage reports the average of 100 timed frames
after a warm-up; the committed full-frame baseline was run immediately before
the current ROI implementation in the same environment.

| Resolution | Baseline listed stages | Current listed stages | Notes |
|------------|------------------------|-----------------------|-------|
| 720p (1280x720) | 12.30 ms/frame | 9.29 ms/frame | Current subtotal includes matte, hand mask, ROI sleeve shading, frame copy + ROI blend, lighting LUT and active-ROI grain; baseline subtotal covered matte, hand mask, full-frame sleeves and full-frame blend only. |
| 1080p (1920x1080) | 19.57 ms/frame | 12.17 ms/frame | Same stage scope difference; both exclude inference, foreground-mask composition, and torso warp. |

Per-stage measurements (baseline -> current, ms/frame):

| Stage | 720p | 1080p |
|-------|------|-------|
| Matte refinement | 1.43 -> 0.50 | 1.59 -> 1.03 |
| Hand mask (one synthetic hand) | 0.29 -> 0.30 | 0.46 -> 0.37 |
| Sleeve shading (full-frame -> ROI) | 10.09 -> 6.60 | 14.90 -> 6.68 |
| Blend (full frame -> frame copy + ROI blend) | 0.48 -> 0.34 | 2.61 -> 0.71 |

Additional current-run comparisons on the cropped garment layer:
lighting LUT vs prior NumPy multiply was 0.07 vs 1.85 ms/frame at 720p and
0.09 vs 4.16 ms/frame at 1080p; active-ROI grain vs full-crop grain was
1.49 vs 2.89 ms/frame at 720p and 3.30 vs 6.49 ms/frame at 1080p. The
current listed-stage subtotal remains a synthetic partial pipeline; it is
not evidence that 1080p30, <50 ms added latency, or <25% CPU is achievable
on the target Windows laptop. No Windows camera, conferencing-app, or
integrated-GPU tests were run here.

For the collar-fit change, another 100-frame run on the same Mac measured
listed-stage subtotals of 14.28/12.79 ms before and 8.84/12.22 ms after
at 720p/1080p respectively. These noisy subtotals exclude the changed
placement, warp and foreground-mask stages, so they do not measure the cost
or performance impact of the collar change.

## Manual test checklist (per release)
- [ ] macOS: grant Camera permission, run
      `./run.sh --preview --no-virtual-cam --show-fps --profile`, and check
      collar, lapels and tie while turning/tilting, leaning and changing distance.
      Record FPS, added latency, CPU, resolution and hardware.
- [ ] macOS: start OBS Virtual Camera and run
      `./run.sh --preview --show-fps --profile`; select OBS Virtual Camera in
      Teams, Meet (Chrome/Edge) and Zoom. Check camera reconnect and the
      appearance matrix below. OBS installation/permissions may require approval.
- [ ] Windows 10 and Windows 11: Teams (new), Meet (Chrome), Meet (Edge),
      Zoom: camera selectable, 720p/1080p, no frozen frame after sleep/resume.
- [ ] Camera hot-unplug/replug during capture; verify reopen is throttled and
      the prior capture is released; camera busy in another app; resolution change.
- [ ] Arms: down, raised, crossed, bent, reaching to camera, gesturing;
      shirt cuff visible at wrist.
- [ ] Hands: waving, pointing, typing, fist, overlapping, on face, holding
      mug/phone/pen, leaving/re-entering frame; no clipped fingers.
- [ ] Lighting: warm, cool, backlit, dim; auto-exposure/white-balance shifts.
- [ ] People: skin tones, hair lengths, glasses, beard, headphones.
- [ ] Panic key shows raw camera instantly; garment fades, never pops.
