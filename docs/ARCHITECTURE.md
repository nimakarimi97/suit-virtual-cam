# Architecture

## Pipeline (Python core, Windows 10/11 + macOS)

```
webcam (OpenCV CAP_DSHOW / AVFoundation)
  -> ThreadedCapture (latest frame, low latency)
  -> SuitVisionPipeline.process_frame
       1. MediaPipe Pose Landmarker (shoulders/elbows/wrists/hips + seg mask)
       2. MediaPipe Face Landmarker (jaw contour, chin, nose)
       3. MediaPipe Hand Landmarker (21 landmarks x 2 hands)
       4. One-Euro smoothing per landmark (+ velocity prediction for wrists)
       5. Garment placement (pose-fitted perspective torso warp) + shaded sleeve rendering
       6. Lighting match (smoothed gain/tint from face, grain matching)
       7. Foreground occlusion matte: head/jaw, neck, hands (hull+dilation),
          intersected/refined with person segmentation, temporally smoothed
       8. Composite: shirt -> tie -> jacket -> sleeves, hands/face in front;
          garment opacity fades on tracking loss instead of popping
  -> pyvirtualcam -> OBS Virtual Camera -> Teams / Meet / Zoom
  -> optional OpenCV preview (theme keys, panic key, profiler overlay)
```

Layer order: shirt, tie, jacket, sleeves; then the real foreground
(face, hair, neck, hands, held objects via segmentation) is restored on top.

## Modules
- `src/suit_cam.py` — CLI, capture thread, camera reconnect, settings,
  preview hotkeys (panic = raw camera), virtual-cam output.
- `src/vision_pipeline.py` — model loading/inference, placement, rendering.
  Imports MediaPipe; keep pure math out of here.
- `src/compositing.py` — pure NumPy/OpenCV helpers (matte refinement, hand
  hull mask, fade, lighting estimate, sleeve shading, grain). Unit-tested
  without MediaPipe or a camera.
- `src/filters.py` — One-Euro filter, suit/arm placement geometry.
- `assets/generate_suit.py` — procedural garment generator (placeholder art:
  weave texture, shading, stitching, tie pattern). Replace with real assets
  behind the same `build_suit_rgba` interface / `--suit` PNG option.

The Python torso warp anchors the authored collar band to the calculated neck
position, follows shoulder width and roll, and uses shoulder/nose depth as
bounded yaw/pitch cues. The neck mask ends at the collar so the tie knot can
remain visible. Custom PNGs use the same normalized layout as the procedural
artwork (collar band at y=75/860); this is a 2D approximation, not a 3D fit.

## Models
Downloaded on first run into `models/` (gitignored): pose landmarker lite,
face landmarker, hand landmarker from Google MediaPipe model storage.
Licenses: see `docs/THIRD_PARTY_LICENSES.md`.

## Virtual camera
Current: OBS Virtual Camera through `pyvirtualcam` (BGR frames); installing
OBS typically needs admin once. Planned Windows 11 native helper using
`MFCreateVirtualCamera` with current-user access (the all-users scope needs
admin); Windows 10 keeps the OBS route. See `docs/IMPROVEMENT_PLAN.md` for the
unimplemented helper design and verified admin-rights status of each path.

## Performance notes
- Inference is sequential CPU MediaPipe; face/hand inference is skipped on
  alternate frames when the frame budget is exceeded (adaptive quality).
- Per-stage timings are recorded (`pipeline.last_metrics`) and shown with
  `--profile`. Targets: 30 FPS at 720p/1080p on a mid-range laptop,
  added latency < 50 ms — to be verified on hardware, see BENCHMARKS.md.
