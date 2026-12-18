# Windows packaging (10 and 11)

## Build
On a Windows machine with Python 3.11/3.12:
```powershell
powershell -ExecutionPolicy Bypass -File packaging\windows\build.ps1
```
This creates `dist\SuitVirtualCam\` (PyInstaller, one-folder) and
`dist\SuitVirtualCam-portable.zip`. If Inno Setup 6 is installed, it also
builds `dist\SuitVirtualCam-Setup.exe` from `installer.iss`.

## Admin rights — honest status
- **The app installer is per-user** (`PrivilegesRequired=lowest`, installs
  under `%LOCALAPPDATA%\Programs\SuitVirtualCam`): no admin prompt for the
  app itself, uninstaller included, optional auto-start (HKCU Run key).
- **The virtual camera today is OBS Virtual Camera**, which is a separate
  OBS Studio install and typically *does* require admin once. Select
  **OBS Virtual Camera** in Teams/Meet/Zoom.
- **Windows 11 native path (planned, not yet implemented):** a small native
  helper using `MFCreateVirtualCamera` (documented from build 22000 / Windows
  11 21H2) with `CurrentUser` access, so no OBS is needed. The `AllUsers`
  scope requires admin, and packaged apps must declare webcam capability.
  Windows 10 has no equivalent user-space API and stays on the OBS route.
- The installer is **not code-signed** (no certificate configured), so
  Windows SmartScreen will warn on first run ("More info" -> "Run anyway").
  Sign `SuitVirtualCam.exe` and the installer with an OV/EV certificate
  before distributing publicly.

## Runtime notes
- First run downloads MediaPipe models (~15 MB) into `models\` next to the
  app; hashes are recorded alongside.
- Settings persist to `%USERPROFILE%\.suit-virtual-cam.json`.
- Preview keys: `1`-`9`/`0` themes, `P` panic (raw camera), `G` garment
  on/off, `Q` quit.
