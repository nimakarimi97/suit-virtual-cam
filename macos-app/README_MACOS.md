# SuitCam Native macOS App (Apple Silicon)

Built with **Swift 6 + SwiftUI + Metal + CoreImage + Apple Vision (Neural Engine)**.

## Architecture Highlights
- **Apple Neural Engine (`VisionTracker`)**: Runs `VNDetectHumanBodyPoseRequest`, `VNDetectFaceLandmarksRequest` (chin/jawline contour), and `VNGeneratePersonSegmentationRequest` asynchronously without blocking camera frames.
- **Zero-Copy GPU Compositing (`MetalSuitRenderer`)**: Uses `MTLDevice` and `CIContext(mtlDevice:)` to warp the suit, apply chin/neck & raised-hand occlusion masks, match room lighting via `CIAreaAverage`, and present directly to `MTKView`.
- **One-Euro Filter (`OneEuroFilter`)**: Eliminates jitter when still while keeping near-zero lag during fast movement.
- **CoreMediaIO Camera Extension (`CameraExtension/SuitCamExtension.swift`)**: Ready-to-sign `CMIOExtensionProviderSource` for registering **"SuitCam Virtual Camera"** system-wide in Xcode.

## Build & Run (Swift CLI)
```bash
cd macos-app
swift test
swift run SuitCamApp
```

> **Note on Camera Permissions:** On first launch from Terminal, macOS prompts for Camera permission for your terminal app.
> **Note on System Extension:** Installing a `CMIOExtension` requires full Xcode and an Apple Developer Team signing identity (add `CameraExtension/SuitCamExtension.swift` to a macOS Camera Extension target in Xcode with an App Group capability).
