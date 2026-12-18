# Build the Windows app: PyInstaller one-folder + portable ZIP (+ installer).
# Run from the repo root on Windows 10/11 with Python 3.11/3.12.
$ErrorActionPreference = "Stop"

python -m venv .venv-build
.\.venv-build\Scripts\python.exe -m pip install --upgrade pip
.\.venv-build\Scripts\python.exe -m pip install -r requirements.txt pyinstaller

.\.venv-build\Scripts\pyinstaller.exe --noconfirm --clean `
  --name SuitVirtualCam `
  --paths src --paths assets `
  --collect-all mediapipe `
  src\suit_cam.py

Compress-Archive -Force -Path dist\SuitVirtualCam -DestinationPath dist\SuitVirtualCam-portable.zip
Write-Host "Portable ZIP: dist\SuitVirtualCam-portable.zip"

$iscc = Get-Command iscc -ErrorAction SilentlyContinue
if ($iscc) {
  & $iscc.Source packaging\windows\installer.iss
  Write-Host "Installer: dist\SuitVirtualCam-Setup.exe"
} else {
  Write-Host "Inno Setup (iscc) not found; skipping installer. Install Inno Setup 6 to build it."
}
