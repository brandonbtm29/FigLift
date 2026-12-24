#!/bin/bash
# macOS / Linux: double-click (or run) to start FigLift.
# The first run creates a private Python environment in ~/.venvs/figlift and installs the dependencies.
cd "$(dirname "$0")" || exit 1
VENV="$HOME/.venvs/figlift"   # outside the repo
ok_python() { "$1" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; }
# FigLift needs Python 3.11+. macOS's own python3 is 3.9, so look for a newer one first (3.12 preferred).
find_python() {
  local p
  for p in python3.12 python3.13 python3.11 \
           /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.11 \
           /usr/local/bin/python3.12 /usr/local/bin/python3.13 /usr/local/bin/python3.11 \
           /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 python3; do
    if command -v "$p" >/dev/null 2>&1 && ok_python "$p"; then echo "$p"; return 0; fi
  done
  return 1
}
if [ ! -x "$VENV/bin/python" ] || ! ok_python "$VENV/bin/python"; then
  PY="$(find_python)" || { echo "FigLift needs Python 3.11 or newer. Install it (python.org, or 'brew install python@3.12') and try again."; read -r; exit 1; }
  echo "Setting up FigLift with $("$PY" --version 2>&1) - this takes about a minute..."
  mkdir -p "$(dirname "$VENV")"; "$PY" -m venv --clear "$VENV" || { echo "Could not create the environment in $VENV."; read -r; exit 1; }
fi
# Install when FigLift can't be imported: first run, an earlier install that failed (e.g. offline), or a moved folder
if ! "$VENV/bin/python" -c "import figlift, PySide6, pymupdf, openpyxl, platformdirs" 2>/dev/null; then
  echo "Installing FigLift and its dependencies - this takes about a minute..."
  "$VENV/bin/python" -m pip install --upgrade pip
  "$VENV/bin/python" -m pip install -e . || { echo "Installing dependencies failed."; read -r; exit 1; }
fi
# App icon in ~/Applications, made once (Settings > Create app icon remakes it)
[ -f "$VENV/.shortcut-made" ] || "$VENV/bin/python" -m figlift.shortcuts
# On a Mac start FigLift.app, so the Dock says FigLift; starting Python directly makes it say Python
APP="$HOME/Applications/FigLift.app"
if [ "$(uname)" = Darwin ]; then
  "$VENV/bin/python" -m figlift.shortcuts --refresh
  if [ -x "$APP/Contents/MacOS/FigLift" ]; then
    if [ $# -gt 0 ]; then open -n "$APP" --args "$@"; else open -n "$APP"; fi && exit 0
  fi
fi
exec "$VENV/bin/python" -m figlift "$@"
