#!/bin/bash
# macOS / Linux: double-click (or run) to start FigLift.
# The first run creates a private Python environment in ~/.venvs/figlift and installs the dependencies.
cd "$(dirname "$0")" || exit 1
VENV="$HOME/.venvs/figlift"   # outside the repo
if [ ! -x "$VENV/bin/python" ]; then
  echo "Setting up FigLift for the first time - this takes about a minute..."
  mkdir -p "$(dirname "$VENV")"; python3 -m venv "$VENV" || { echo "Install Python 3.11+ (python.org or 'brew install python') and try again."; read -r; exit 1; }
fi
# Install when FigLift can't be imported: first run, an earlier install that failed (e.g. offline), or a moved folder
if ! "$VENV/bin/python" -c "import figlift, PySide6, pymupdf, openpyxl, platformdirs" 2>/dev/null; then
  echo "Installing FigLift and its dependencies - this takes about a minute..."
  "$VENV/bin/python" -m pip install --upgrade pip
  "$VENV/bin/python" -m pip install -e . || { echo "Installing dependencies failed."; read -r; exit 1; }
fi
# App icon in ~/Applications, made once (Settings > Create app icon remakes it)
[ -f "$VENV/.shortcut-made" ] || "$VENV/bin/python" -m figlift.shortcuts
exec "$VENV/bin/python" -m figlift "$@"
