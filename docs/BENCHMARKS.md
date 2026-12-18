# Benchmarks

## Targets
- 30 FPS at 720p and 1080p on a mid-range laptop with integrated graphics
  and a normal built-in webcam (stretch: 60 FPS).
- Added latency under 50 ms; average CPU under 25%.

## What is measured where
- `tools/benchmark.py` — synthetic, camera-free: garment generation,
  matte refinement, sleeve shading and compositing cost at 720p/1080p.
  Run: `python tools/benchmark.py --frames 200`
- On-device (must be captured on the target Windows laptop, not claimed
  here): end-to-end FPS/latency/CPU with `--preview --show-fps --profile`,
  in Teams (new client), Google Meet (Chrome/Edge) and Zoom, on Windows
  10 and 11.

## Results
| Date | Machine | OS | Resolution | FPS | Latency | CPU | Notes |
|------|---------|----|------------|-----|---------|-----|-------|
| 2026-12-17 | Linux VM, 1.5 shared vCPU (NOT target hardware) | — | 720p | compositing 23-27 ms/frame | — | — | synthetic, inference excluded; see below |
| 2026-12-17 | Linux VM, 1.5 shared vCPU (NOT target hardware) | — | 1080p | compositing ~49-53 ms/frame | — | — | synthetic, inference excluded; 1080p30 needs the real laptop check |

Synthetic compositing subtotal (`tools/benchmark.py --frames 50`): matte
refinement ~2.3/3.8 ms, hand mask ~1.3/1.7 ms, sleeve shading ~14-16/30 ms,
blend ~5-7/14 ms at 720p/1080p. Sleeve shading dominates; ROI + half-res
distance transform already applied. A mid-range laptop CPU is substantially
faster than this shared VM, but **30 FPS at 1080p is not claimed** until
measured on hardware with inference included.

## Manual test checklist (per release)
- [ ] Teams (new), Meet (Chrome), Meet (Edge), Zoom: camera selectable,
      720p/1080p, no frozen frame after sleep/resume.
- [ ] Camera hot-unplug/replug; camera busy in another app; resolution change.
- [ ] Arms: down, raised, crossed, bent, reaching to camera, gesturing;
      shirt cuff visible at wrist.
- [ ] Hands: waving, pointing, typing, fist, overlapping, on face, holding
      mug/phone/pen, leaving/re-entering frame; no clipped fingers.
- [ ] Lighting: warm, cool, backlit, dim; auto-exposure/white-balance shifts.
- [ ] People: skin tones, hair lengths, glasses, beard, headphones.
- [ ] Panic key shows raw camera instantly; garment fades, never pops.
