@echo off
rem Double-click to start FigLift. The first run sets up a private Python environment (.venv) - about a minute.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo Setting up FigLift for the first time - this takes about a minute...
    py -3.12 -m venv .venv 2>nul || py -3 -m venv .venv 2>nul || python -m venv .venv
    if errorlevel 1 (
        echo Could not create the environment. Install Python 3.11+ from python.org and tick "Add python.exe to PATH".
        pause
        exit /b 1
    )
)
rem Install when FigLift can't be imported: first run, an earlier install that failed (e.g. offline), or a moved folder
".venv\Scripts\python.exe" -c "import figlift, PySide6, pymupdf, openpyxl, platformdirs" 2>nul
if errorlevel 1 (
    echo Installing FigLift and its dependencies - this takes about a minute...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -e .
    if errorlevel 1 (
        echo Installing dependencies failed. Check your internet connection and try again.
        pause
        exit /b 1
    )
)
rem Desktop + Start menu icon, made once (Settings > Create app icon remakes it)
if not exist ".venv\.shortcut-made" ".venv\Scripts\python.exe" -m figlift.shortcuts
rem pythonw = no console window
start "" ".venv\Scripts\pythonw.exe" -m figlift %*
