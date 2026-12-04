# Suit & Tie Virtual Camera

Real-time formal suit & tie overlay for **Google Meet**, **Microsoft Teams**, and **Zoom**—works on **macOS (Apple Silicon)** and **Windows** without needing IT admin approval.

## Prerequisites

1. **Python 3.10 – 3.12** (recommended for MediaPipe compatibility)
2. **OBS Studio** (provides the Virtual Camera driver):
   - **macOS (Apple Silicon):**
     ```bash
     brew install --cask obs
     ```
     Open OBS once and click **Start Virtual Camera** (then stop it) so macOS registers the camera extension.
   - **Windows:**
     Download and install [OBS Studio](https://obsproject.com/). The Virtual Camera driver is included automatically.

## Setup

### macOS (Apple Silicon)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python assets/generate_suit.py
```

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python assets\generate_suit.py
```

## Usage

1. **Start the Virtual Camera:**
   ```bash
   python src/suit_cam.py
   ```
   *(Optional)* Add `--preview` to see a local preview window, or `--no-virtual-cam --preview` to test without OBS.

2. **Select in Microsoft Teams / Google Meet:**
   - **Microsoft Teams:** **Settings → Devices → Camera** → select **OBS Virtual Camera**.
   - **Google Meet:** **Settings (⋮) → Video → Camera** → select **OBS Virtual Camera**.

## Customizing the Suit

Replace `assets/suit_navy.png` (or pass `--suit path/to/your_suit.png`) with any transparent RGBA PNG of a suit/blazer.
