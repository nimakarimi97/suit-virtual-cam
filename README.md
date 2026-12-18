# Suit & Tie Virtual Camera (macOS Apple Silicon + Windows)

Real-time formal suit & tie overlay for **Microsoft Teams**, **Google Meet**, and **Zoom** on Windows 10/11 and macOS.

> **Admin rights, honestly:** the app itself installs per-user with no admin
> prompt, but the virtual camera currently comes from **OBS Virtual Camera**,
> and installing OBS typically needs admin once. A native Windows 11
> `MFCreateVirtualCamera` helper (no OBS) is planned; Windows 10 has no
> equivalent user-space API. See `docs/IMPROVEMENT_PLAN.md`.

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

> **Note:** On first run, MediaPipe downloads the pose, face, and hand task
> bundles into `models/`; each bundle is verified against a pinned SHA-256
> digest before it is loaded.

### Useful CLI Options
* **List all flags & themes:** `.venv/bin/python src/suit_cam.py --help`
* **Test locally without OBS Virtual Camera:** `.venv/bin/python src/suit_cam.py --theme executive_navy --preview --no-virtual-cam --show-fps`
* **Mix & match jacket, shirt, and tie:** `.venv/bin/python src/suit_cam.py --jacket charcoal --shirt sky_blue --tie crimson`
* **Select in Teams / Meet:** Choose **OBS Virtual Camera** under **Settings → Devices → Camera** (Teams) or **Settings → Video → Camera** (Google Meet).


## Garment presets

![Garment presets](docs/assets/garment_presets.png)

Procedurally generated placeholder artwork (fabric weave texture, stitching,
tie patterning) — replace with photographed/PBR assets for final quality.
Presets: `--preset navy_suit|charcoal_suit|black_tuxedo|shirt_and_tie|shirt_only`,
plus the 10 `--theme` combinations and `--jacket/--shirt/--tie` overrides.

## Preview keys & options
- `1`-`9`, `0` switch themes · `P` panic (raw camera instantly) ·
  `G` garment on/off · `Q` quit
- `--profile` shows per-stage timings (pose/face/hand/composite), tracking
  state, garment opacity and hands found.
- Settings (theme/preset/fit) persist to `~/.suit-virtual-cam.json`.
- Hands/fingers are tracked with MediaPipe Hand Landmarker and always render
  in front of the garment; the garment fades out smoothly if tracking is lost.
- Camera hot-unplug/stall triggers an automatic reopen instead of a frozen frame.
- The Python collar and lapels follow shoulder width/slope and approximate
  torso rotation; custom PNGs should use the procedural artwork's layout
  (collar band at y=75/860). Real-camera fit still needs visual validation.

## Docs
- [Improvement plan & audit](docs/IMPROVEMENT_PLAN.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Benchmarks & manual test checklist](docs/BENCHMARKS.md)
- [Third-party licenses](docs/THIRD_PARTY_LICENSES.md)
- [Windows packaging](packaging/windows/README_WINDOWS.md)
- [CI/CD and PR review bot](docs/CI_CD.md)

## Ethical use
For personal presentation convenience only — not for deceiving anyone where
appearance is verified, such as identity checks or proctored interviews.
