# SuitCam Native macOS App (Apple Silicon)

Built with **Swift 6 + SwiftUI + Metal + CoreImage + Apple Vision (Neural Engine)**.

## How to Use in Microsoft Teams & Google Meet

### 1. Run `SuitCam.app` (or install from `SuitCam-AppleSilicon.dmg`)
* Open `dist/SuitCam-AppleSilicon.dmg`, drag **SuitCam** into **Applications**, and launch it.
* Grant macOS Camera permission when prompted.
* Use the sidebar to pick your suit (`Navy` / `Charcoal` / custom PNG) and fine-tune **Collar Height** and **Shoulder Width**.
* Click the **sidebar icon** in the top-right of the video to switch to a **Clean Feed** (hides controls & metrics).

### 2. Send `SuitCam` to Teams / Google Meet
Because registering a native macOS `CMIOExtension` Virtual Camera requires full Xcode + Apple Developer signing, you have two ways to route the video into Teams/Meet:
* **No Xcode required (works today via OBS):**
  1. Install OBS: `brew install --cask obs`
  2. In OBS, add a **macOS Screen Capture** (or **Window Capture**) source targeting the **SuitCam** window (with Clean Feed enabled).
  3. Click **Start Virtual Camera** in OBS.
  4. In **Microsoft Teams** (*Settings → Devices → Camera*) or **Google Meet** (*Settings → Video → Camera*), select **OBS Virtual Camera**.
* **Native System Extension (Xcode + Apple Developer ID):**
  * Add `CameraExtension/SuitCamExtension.swift` to a macOS Camera Extension target in Xcode with App Group `group.com.suitcam.shared` so **SuitCam Virtual Camera** appears directly without OBS.

## Build & Package DMG from Source
```bash
cd macos-app
swift run -c release SuitCamVerify
./scripts/package_dmg.sh
```
This outputs `dist/SuitCam.app` and `dist/SuitCam-AppleSilicon.dmg`.
