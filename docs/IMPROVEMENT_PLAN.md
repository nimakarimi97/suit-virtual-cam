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
      adaptive skipping of face/hand inference under load; model archives
      verified against pinned SHA-256 digests.
- [x] CLI: panic key (raw camera instantly), garment toggle, settings
      persistence, camera hot-unplug reconnect, preset selection.
- [x] Tests for matte/hand/fade/lighting/garment; synthetic benchmark;
      GitHub Actions CI (Ubuntu, Windows and macOS, Python 3.11/3.12).
- [x] Windows packaging: PyInstaller spec + per-user Inno Setup script
      (installs to user profile, no admin for the app itself) + portable
      ZIP script. Virtual camera honesty below.

### Virtual camera without admin — honest status
- **Windows 11**: `MFCreateVirtualCamera` is documented from Windows build
  22000 (Windows 11 21H2) and can register a software camera using
  `MFVirtualCameraAccess_CurrentUser` without administrator access.
  `AllUsers` access requires admin; non-admin callers must use permitted
  camera interface categories. Packaged apps must declare the webcam
  capability, and all apps remain subject to Windows camera privacy
  controls. The source must be a native COM Media Foundation media source;
  Python cannot implement/serve that COM source directly. Planned as a small
  native helper, **not implemented yet**.
- **Windows 10**: no equivalent user-space API. DirectShow filters register
  per-user under `HKCU` in some cases, but many hosts only enumerate
  machine-registered devices; reliability is poor.
- **Today (both)**: OBS Virtual Camera via `pyvirtualcam`. Installing OBS
  typically requires admin once. We do not claim "no admin" for this path.
- Fallback order stays: MF virtual camera (Win11, future) -> OBS (now).

#### Win11 native helper design (proposal only; no native code in this PR)
- Build a small x64 native COM media-source component and keep the existing
  Python/OpenCV pipeline. Register a software camera with
  `MFCreateVirtualCamera`, stable friendly name/source CLSID,
  `CurrentUser` access, and an explicitly chosen session or persistent
  lifetime. Stay within the documented non-admin device categories; do not
  request `AllUsers`.
- The COM source exposes `IMFMediaSource`/`IMFMediaStream`, enumerates the
  supported video media types, and supplies timestamped `IMFSample`s in the
  format negotiated with Teams/Meet/Zoom. It must handle start/stop, stream
  events, shutdown, back-pressure, and device removal without blocking the
  frame-server threads.
- Python sends its processed BGR frames to the helper through a per-user
  named pipe or shared-memory single-slot/ring buffer. The helper copies the
  latest complete frame, drops stale frames rather than queueing latency,
  converts to the negotiated Media Foundation pixel format, and timestamps
  samples. The pipe/shared-memory ACL must restrict access to the current
  user; camera-frame transport remains local.
- **Packaging/identity is a prototype gate:** the current PyInstaller +
  Inno Setup app is unpackaged. The API requires a source CLSID; a packaged
  build must declare webcam capability and provide package COM registration.
  For the current installer, test whether per-user COM registration is
  sufficient for activation by the Media Foundation frame server; do not
  assume machine registration or silently add an admin installer. Confirm
  behavior with a clean Windows 11 user account and webcam privacy enabled
  and disabled.
- `CurrentUser` registration itself does not imply a paid signing
  certificate, but this repo's unsigned installer will continue to trigger
  SmartScreen. A trusted public release likely needs an OV/EV code-signing
  certificate (cost varies); package signing/trust and COM activation must
  be validated separately. Windows 10 continues to use OBS Virtual Camera,
  whose installation typically needs admin once.
- API references: [MFCreateVirtualCamera](https://learn.microsoft.com/en-us/windows/win32/api/mfvirtualcamera/nf-mfvirtualcamera-mfcreatevirtualcamera),
  [MFVirtualCameraAccess](https://learn.microsoft.com/en-us/windows/win32/api/mfvirtualcamera/ne-mfvirtualcamera-mfvirtualcameraaccess),
  and [IMFVirtualCamera](https://learn.microsoft.com/en-us/windows/win32/api/mfvirtualcamera/nn-mfvirtualcamera-imfvirtualcamera).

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
