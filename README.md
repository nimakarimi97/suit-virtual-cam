# Suit & Tie Virtual Camera (macOS Apple Silicon + Windows)

Real-time formal suit & tie overlay for **Microsoft Teams**, **Google Meet**, and **Zoom** without needing IT admin approval.

This repository provides **two implementations**:
1. **`macos-app/` — Native Apple Silicon App (Best Performance)**
   - **Swift 6 + SwiftUI + Metal + CoreImage + Apple Vision (Neural Engine)**
   - Zero-copy GPU compositing, articulated arm sleeves, 10 preset themes + modular jacket/shirt/tie wardrobe, One-Euro Filter smoothing, jawline/neck & raised-hand occlusion, and room lighting adaptation.
   - Package `.app` & `.dmg` via `macos-app/scripts/package_dmg.sh` — see [macos-app/README_MACOS.md](macos-app/README_MACOS.md).
2. **`src/` — Cross-Platform Python App (macOS + Windows)**
   - **Python 3.10–3.14 + OpenCV + MediaPipe Tasks (`PoseLandmarker` + `FaceLandmarker`) + `pyvirtualcam`**
   - Threaded capture, articulated suit sleeves & shirt cuffs, 10 preset themes, modular `--jacket` / `--shirt` / `--tie` overrides, and live theme hotkeys (`1`–`9`, `0`).

---

## Cross-Platform Python Setup & Run (macOS & Windows)

### Prerequisites
**OBS Studio** (provides the Virtual Camera driver):
- **macOS:** `brew install --cask obs` *(open OBS once and click **Start Virtual Camera**, then stop it)*
- **Windows:** Install [OBS Studio](https://obsproject.com/)

### Easiest Run (Auto-setup launcher)

**macOS:**
```bash
chmod +x run.sh
./run.sh --theme executive_navy --preview --show-fps
```

**Windows (Command Prompt / PowerShell):**
```bat
run.bat --theme executive_navy --preview --show-fps
```

### Manual Virtual Environment Run

**macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
.venv/bin/python src/suit_cam.py --theme executive_navy
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
.\.venv\Scripts\python.exe src\suit_cam.py --theme executive_navy
```

> **Note:** On first run, MediaPipe automatically downloads `pose_landmarker_lite.task` and `face_landmarker.task` into `models/`.

### Useful CLI Options
* **List all flags & themes:** `.venv/bin/python src/suit_cam.py --help`
* **Test locally without OBS Virtual Camera:** `.venv/bin/python src/suit_cam.py --theme executive_navy --preview --no-virtual-cam --show-fps`
* **Mix & match jacket, shirt, and tie:** `.venv/bin/python src/suit_cam.py --jacket charcoal --shirt sky_blue --tie crimson`
* **Select in Teams / Meet:** Choose **OBS Virtual Camera** under **Settings → Devices → Camera** (Teams) or **Settings → Video → Camera** (Google Meet).
