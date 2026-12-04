# Suit & Tie Virtual Camera (macOS Apple Silicon + Windows)

Real-time formal suit & tie overlay for **Google Meet**, **Microsoft Teams**, and **Zoom** without needing IT admin approval.

This repository provides **two implementations**:
1. **`macos-app/` — Native Apple Silicon App (Best Performance)**
   - **Swift 6 + SwiftUI + Metal + CoreImage + Apple Vision (Neural Engine)**
   - Zero-copy GPU compositing, concurrent ANE Pose + Face Landmarks + Person Segmentation, One-Euro Filter smoothing, jawline/neck & raised-hand occlusion, and room lighting adaptation.
   - Includes a `CameraExtension/` (`CMIOExtensionProviderSource`) for Xcode packaging.
   - See [macos-app/README_MACOS.md](macos-app/README_MACOS.md).
2. **`src/` — Cross-Platform Python App (macOS + Windows)**
   - **Python + OpenCV + MediaPipe (Pose + Segmentation + FaceMesh) + `pyvirtualcam`**
   - Threaded capture, One-Euro Filter smoothing, 3-point affine torso warping, chin/jawline/hand occlusion, and lighting match.

---

## Cross-Platform Python Setup (macOS & Windows)

### Prerequisites
1. **Python 3.10 – 3.12** (recommended for MediaPipe compatibility)
2. **OBS Studio** (provides the Virtual Camera driver):
   - **macOS:** `brew install --cask obs` (open once and start/stop Virtual Camera)
   - **Windows:** Install [OBS Studio](https://obsproject.com/)

### Install & Run
```bash
# macOS
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python assets/generate_suit.py
python src/suit_cam.py --preset navy --preview --show-fps
```

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python assets\generate_suit.py
python src\suit_cam.py --preset navy --preview --show-fps
```

Select **OBS Virtual Camera** in **Microsoft Teams** (**Settings → Devices → Camera**) or **Google Meet** (**Settings → Video → Camera**).
