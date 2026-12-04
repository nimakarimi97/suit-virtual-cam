#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ ! -x ".venv/bin/python" ]]; then
  PY_BIN="$(command -v python3.14 || command -v python3.12 || command -v python3)"
  echo "Setting up Python virtual environment with $PY_BIN..."
  "$PY_BIN" -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi

exec .venv/bin/python src/suit_cam.py "$@"
