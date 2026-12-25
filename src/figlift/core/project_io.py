"""Saving and opening ``.figlift`` project files.

A project file is plain JSON (UTF-8, indented) so it can be read, diffed and synced like any text file.
It stores where the PDF is in two ways, because papers move around:

* ``pdf.path``: the absolute path at the time of saving;
* ``pdf.relative``: the path relative to the project file's folder, so a project kept next to its PDF
  (or in a sibling folder) still opens after the whole folder is moved or synced to another computer;
* ``pdf.sha256``: a fingerprint of the PDF's bytes, so the same paper can be found again after it was
  renamed or moved (see :func:`find_moved_pdf`).

Data values are not stored, only page positions and calibrations (see ``model.py``).

File formats: 1 is the original. 2 adds error bars to points (``[x, y, {"yerr": [[x, y], [x, y]]}]``). A
project is written as format 2 only when a point has error bars, so every other project stays readable by
older versions, and an older FigLift refuses a file with error bars instead of dropping them silently.
"""

from __future__ import annotations

import json
import os
import secrets
from datetime import datetime
from pathlib import Path

from .. import __version__
from .model import Figure, Project

FORMAT = 2          # the newest file format this version reads
FORMAT_ERRORS = 2   # points may carry error bars (their ends as page positions); written only when some do
EXTENSION = ".figlift"
APP = "FigLift"


class ProjectFormatError(ValueError):
    """The file isn't a FigLift project, is damaged, or was written by a newer FigLift."""


def _relative(pdf: Path, folder: Path) -> str:
    """`pdf` relative to `folder` with forward slashes, or "" if impossible (different drive)."""
    try:
        return Path(os.path.relpath(pdf, folder)).as_posix()
    except ValueError:
        return ""


def to_dict(project: Project, project_file: Path) -> dict:
    """The JSON content for `project` saved as `project_file`."""
    pdf_abs = Path(project.pdf_path).expanduser().resolve() if project.pdf_path else None
    if pdf_abs is not None and not project.pdf_sha256 and pdf_abs.is_file():
        from ..pdf.document import sha256

        project.pdf_sha256 = sha256(pdf_abs)
    has_errors = any(s.has_errors() for f in project.figures for s in f.series)
    return {
        "app": APP,
        "format": FORMAT_ERRORS if has_errors else 1,
        "app_version": __version__,
        "saved": datetime.now().astimezone().isoformat(timespec="seconds"),
        "pdf": {
            "path": str(pdf_abs) if pdf_abs else "",
            "relative": _relative(pdf_abs, project_file.parent) if pdf_abs else "",
            "sha256": project.pdf_sha256,
            "doi": project.doi,
            "title": project.title,
        },
        "notes": project.notes,
        "figures": [f.to_dict() for f in project.figures],
    }


def save(project: Project, path: str | Path) -> Path:
    """Save `project` to `path` (``.figlift`` is added if missing) and return the final path.

    The file is written to a temporary file in the same folder first and then swapped in, so a crash or
    full disk never leaves a half-written project behind.
    """
    path = Path(path).expanduser()
    if path.suffix.lower() != EXTENSION:
        path = path.with_name(path.name + EXTENSION)
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(to_dict(project, path), indent=2, ensure_ascii=False)
    # a normal exclusive create (not tempfile.mkstemp, whose files are private, mode 0600), so the saved
    # project gets the usual permissions and stays readable in a shared or synced folder
    tmp = path.with_name(f".{path.stem}.{secrets.token_hex(4)}.tmp")
    try:
        with open(tmp, "x", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def from_dict(data: dict, project_file: Path | None = None) -> Project:
    """Build a Project from the JSON content of a project file (checks app name and format)."""
    if not isinstance(data, dict) or data.get("app") != APP:
        raise ProjectFormatError("This file is not a FigLift project.")
    fmt = data.get("format")
    if not isinstance(fmt, int):
        raise ProjectFormatError("This FigLift project file is damaged (no format number).")
    if fmt > FORMAT:
        raise ProjectFormatError(
            f"This project was made by a newer FigLift (version {data.get('app_version', '?')}, file format "
            f"{fmt}). Update FigLift first; this version ({__version__}) understands format {FORMAT}.")
    pdf = data.get("pdf") or {}
    try:
        figures = [Figure.from_dict(f) for f in data.get("figures", [])]
    except (KeyError, TypeError, ValueError) as exc:
        raise ProjectFormatError(f"This FigLift project file is damaged (a figure can't be read: {exc}).") from exc
    return Project(pdf_path=_resolve_pdf(pdf, project_file), pdf_sha256=pdf.get("sha256", "") or "",
                   doi=pdf.get("doi", "") or "", title=pdf.get("title", "") or "", figures=figures,
                   notes=data.get("notes", "") or "")


def _resolve_pdf(pdf: dict, project_file: Path | None) -> str:
    """Absolute path if that file exists, else the relative path if that exists, else the stored path."""
    stored = pdf.get("path", "") or ""
    if stored and Path(stored).is_file():
        return stored
    rel = pdf.get("relative", "") or ""
    if rel and project_file is not None:
        candidate = (project_file.parent / rel).resolve()
        if candidate.is_file():
            return str(candidate)
    return stored  # missing: the GUI asks the user to locate it (or uses find_moved_pdf)


def load(path: str | Path) -> Project:
    """Open a ``.figlift`` project file.

    The PDF is looked up at its saved absolute path, then relative to the project file. If neither
    exists, ``pdf_path`` keeps the saved absolute path; check ``Path(project.pdf_path).is_file()``.
    """
    path = Path(path).expanduser().resolve()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProjectFormatError(f"{path.name} is not a FigLift project (it isn't readable JSON).") from exc
    return from_dict(data, path)


def find_moved_pdf(project: Project, search_dirs) -> Path | None:
    """Look for the project's PDF in `search_dirs` (not their subfolders) by its SHA-256 fingerprint.

    Finds the paper even if it was renamed. PDFs with the same file name as before are checked first.
    Returns None if the project has no fingerprint or no matching file is found.
    """
    if not project.pdf_sha256:
        return None
    from ..pdf.document import sha256

    old_name = Path(project.pdf_path).name.lower() if project.pdf_path else ""
    for folder in search_dirs:
        folder = Path(folder).expanduser()
        if not folder.is_dir():
            continue
        pdfs = [p for p in folder.iterdir() if p.suffix.lower() == ".pdf" and p.is_file()]
        pdfs.sort(key=lambda p: (p.name.lower() != old_name, p.name.lower()))
        for p in pdfs:
            try:
                if sha256(p) == project.pdf_sha256:
                    return p.resolve()
            except OSError:
                continue
    return None
