# Improvement Plan — Suit Virtual Cam

Status: in progress on `feat/realism-pipeline-v2`.
Owner decisions (2026-12-17): support **Windows 10 and 11**, target a **normal
laptop webcam** (720p/1080p30), and **evolve the Python core** rather than
rewriting in C#/.NET now.

## Audit (Step 0)

### Architecture found
- `src/` Python app: OpenCV capture (`CAP_DSHOW` on Windows), MediaPipe Tasks
  Pose Landmarker Lite + Face Landmarker, One-Euro smoothing, OpenCV
  compositing, `pyvirtualcam` output.
- Virtual camera on Windows is **OBS Virtual Camera** (via `pyvirtualcam`);
  there is no native Media Foundation virtual camera, installer, tray UI, or
  settings persistence.
- `macos-app/` Swift/Metal/Vision app; routes through OBS unless signed with
  an Apple Developer ID for a CMIO extension.
- Garment: flat PIL polygons (1000x860), solid colors, no fabric texture.
- No CI, no LICENSE, 4 unit tests, unpinned dependencies, MediaPipe models
  downloaded from `latest` URLs without checksums.

### Baseline metrics
Not measured: the audit environment has no Windows machine or webcam.
`tools/benchmark.py` measures the synthetic compositing cost; real FPS,
latency, CPU/GPU and Teams/Meet/Zoom checks must be captured on the target
laptop (see `docs/BENCHMARKS.md`). No numbers are claimed until then.

### Top 10 realism/engineering problems (visual impact order)
1. Flat cartoon garment — solid polygons, hard outlines, no weave/sheen.
2. Hands untracked — wrist circle occlusion only, fingers clipped/covered.
3. Sleeves are flat tapered shapes with fixed radii; vanish on low visibility.
4. Crude occlusion matte (head polygon + neck ellipse + hand circles,
   15x15 blur) — halos at hair/jaw/neck/fingers.
5. 3-point affine torso warp — no yaw/pitch/roll; collar skews when leaning.
6. Fake lighting — global gain/tint from a square face patch; no direction,
   shadows, AO, grain or sharpness matching.
7. Tracking loss pops to raw frame; no fade or prediction.
8. No Windows product shell — no installer/UI/hotkeys/camera recovery;
   OBS dependency usually needs an admin install.
9. CPU-only full-frame pipeline; no profiler, benchmark, adaptive quality.
10. No QA net — no arm/hand stress tests, visual regression, CI, licenses.

## Plan

### Phase 1 (this branch)
- [x] Docs: this plan, `ARCHITECTURE.md`, `BENCHMARKS.md`, third-party
      licenses, ethical-use note.
- [x] Garment v2: procedural wool-weave/herringbone texture, gradient
      shading, stitching, tie stripes + sheen, collar/lapel shading,
      presets (navy, charcoal, tuxedo, shirt+tie, shirt only).
      Generated procedurally in code — replace with photographed/3D assets
      later; the generator is the placeholder, not the final art.
- [x] Compositing module (pure, unit-testable): matte refinement, hand
      convex-hull foreground mask with finger dilation, fade controller,
      smoothed lighting estimate, shaded-cylinder sleeves, grain matching.
- [x] Pipeline: MediaPipe Hand Landmarker (21 pts x 2 hands) always in
      front of garment; pose segmentation matte refinement + temporal
      smoothing; fade in/out on tracking loss; per-stage profiler timings;
      adaptive skipping of face/hand inference under load.
- [x] CLI: panic key (raw camera instantly), garment toggle, settings
      persistence, camera hot-unplug reconnect, preset selection.
- [x] Tests for matte/hand/fade/lighting/garment; synthetic benchmark;
      GitHub Actions CI (Ubuntu + Windows, Python 3.11/3.12).
- [x] Windows packaging: PyInstaller spec + per-user Inno Setup script
      (installs to user profile, no admin for the app itself) + portable
      ZIP script. Virtual camera honesty below.

### Virtual camera without admin — honest status
- **Windows 11**: `MFCreateVirtualCamera` (Media Foundation virtual camera,
  Win11 22H2+) can register a virtual camera from a packaged app; it needs
  a COM media source implemented in native code and app packaging/identity.
  That is a native component, not reachable from pure Python. Planned as a
  small native helper in a later phase; **not implemented yet**.
- **Windows 10**: no equivalent user-space API. DirectShow filters register
  per-user under `HKCU` in some cases, but many hosts only enumerate
  machine-registered devices; reliability is poor.
- **Today (both)**: OBS Virtual Camera via `pyvirtualcam`. Installing OBS
  typically requires admin once. We do not claim "no admin" for this path.
- Fallback order stays: MF virtual camera (Win11, future) -> OBS (now).

### Phase 2 (needs target hardware / assets)
- Photographed or 3D PBR garment assets (4K, alpha/normal/roughness/AO)
  replacing the procedural generator; tie cloth sway; wrinkle maps.
- Native Win11 MF virtual-camera helper; WinUI 3 shell, tray, hotkeys,
  EN/IT localization, code signing.
- ONNX Runtime + DirectML segmentation (RVM/MODNet-class) if MediaPipe
  matte quality is insufficient on real footage.
- Arm/hand stress-test clips, fairness checks, Teams/Meet/Zoom matrix on
  Windows 10 and 11; measured benchmarks.

## Rules
- Feature branch only; small reviewable commits; never push to `master`.
- Generated assets are labeled as generated; no faked metrics or clips.
- Ethical use: personal presentation convenience, not deception where
  appearance is verified (identity checks, proctored interviews).
