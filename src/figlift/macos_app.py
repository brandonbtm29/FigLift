"""Build or refresh ~/Applications/<App Name>.app around a compiled launcher (macOS only).

The launcher (macos_launcher.c, next to this file) runs the app inside the bundle's own
process, so the Dock, Cmd-Tab and the menu bar show the app's name and icon, not "Python".
It is compiled on this Mac against the venv's Python, so rebuild it when the venv's Python
version changes (bundle_is_current() checks that).
"""
from __future__ import annotations

import json
import plistlib
import shutil
import subprocess
import tempfile
from pathlib import Path

LAUNCHER_C = Path(__file__).with_name("macos_launcher.c")
LSREGISTER = ("/System/Library/Frameworks/CoreServices.framework/Frameworks/"
              "LaunchServices.framework/Support/lsregister")


def _python_info(python: Path) -> dict:
    code = ("import json, sys, sysconfig as s; print(json.dumps({'include': s.get_paths()['include'], "
            "'libdir': s.get_config_var('LIBDIR'), 'ldversion': s.get_config_var('LDVERSION'), "
            "'version': '%d.%d' % sys.version_info[:2]}))")
    out = subprocess.run([str(python), "-c", code], check=True, capture_output=True, text=True)
    return json.loads(out.stdout)


def can_build() -> bool:
    """True when the Xcode Command Line Tools are installed (/usr/bin/clang is only a stub without them)."""
    return subprocess.run(["xcode-select", "-p"], capture_output=True).returncode == 0


def bundle_is_current(app: Path, python: Path) -> bool:
    try:
        with open(app / "Contents" / "Info.plist", "rb") as f:
            info = plistlib.load(f)
    except OSError:
        return False
    exe = app / "Contents" / "MacOS" / info.get("CFBundleExecutable", "")
    return (exe.is_file() and info.get("LauncherPython") == str(python)
            and info.get("LauncherPythonVersion") == _python_info(python)["version"])


def build_app(*, name: str, bundle_id: str, python: Path, arguments: list[str], workdir: Path,
              version: str, icon_icns: Path | None = None, extra_info: dict | None = None,
              dest_dir: Path = Path.home() / "Applications") -> Path:
    """name: what the Dock shows. python: the venv's bin/python (not resolved).
    arguments: what follows python, e.g. ["-m", "myapp"].
    extra_info: more Info.plist keys, e.g. {"NSCameraUsageDescription": "..."}."""
    py = _python_info(python)
    app = dest_dir / f"{name}.app"
    with tempfile.TemporaryDirectory(prefix="appbuild-") as tmp:
        staged = Path(tmp) / app.name
        macos = staged / "Contents" / "MacOS"
        resources = staged / "Contents" / "Resources"
        macos.mkdir(parents=True)
        resources.mkdir(parents=True)
        subprocess.run(
            ["clang", "-O2", "-Wall", f"-I{py['include']}", f"-L{py['libdir']}", f"-lpython{py['ldversion']}",
             f"-Wl,-rpath,{py['libdir']}", "-framework", "CoreFoundation",
             "-o", str(macos / name), str(LAUNCHER_C)],
            check=True, capture_output=True, text=True)
        info = {
            "CFBundleName": name,
            "CFBundleDisplayName": name,
            "CFBundleExecutable": name,
            "CFBundleIdentifier": bundle_id,
            "CFBundlePackageType": "APPL",
            "CFBundleInfoDictionaryVersion": "6.0",
            "CFBundleShortVersionString": version,
            "CFBundleVersion": version,
            "NSHighResolutionCapable": True,
            "LauncherPython": str(python),
            "LauncherPythonVersion": py["version"],
            "LauncherArguments": list(arguments),
            "LauncherWorkingDirectory": str(workdir),
        }
        info.update(extra_info or {})
        if icon_icns and icon_icns.is_file():
            shutil.copy2(icon_icns, resources / "AppIcon.icns")
            info["CFBundleIconFile"] = "AppIcon"
        with open(staged / "Contents" / "Info.plist", "wb") as f:
            plistlib.dump(info, f)
        subprocess.run(["codesign", "--force", "--sign", "-", str(staged)], check=True, capture_output=True)
        dest_dir.mkdir(parents=True, exist_ok=True)
        if app.exists():
            shutil.rmtree(app)
        shutil.move(str(staged), str(app))
    subprocess.run([LSREGISTER, "-f", str(app)], capture_output=True)  # refresh the cached name and icon
    return app
