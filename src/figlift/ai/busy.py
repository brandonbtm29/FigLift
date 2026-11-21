"""Is this computer busy with other work that a model would slow down (e.g. QuantaBench's LAMMPS runs)?

Checked by process name, because a GPU job can hold little GPU memory (LAMMPS on NOVA held 0.23 GB) and
still need the GPU. The names come from ``settings.ai.busy_processes``.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

DEFAULT_BUSY_PROCESSES = ("lmp", "crest", "xtb", "psi4")


def process_names() -> set[str]:
    """Lower-case names of the running processes, without ``.exe``."""
    try:
        if sys.platform == "win32":
            out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True,  # noqa: S607
                                 timeout=20, check=False,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
            names = {line.split('","')[0].strip('"') for line in out.splitlines() if line.strip()}
        else:
            out = subprocess.run(["ps", "-axo", "comm="], capture_output=True, text=True,  # noqa: S607
                                 timeout=20, check=False).stdout
            names = {Path(line.strip()).name for line in out.splitlines() if line.strip()}
    except (OSError, subprocess.SubprocessError):
        return set()
    return {n.lower().removesuffix(".exe") for n in names}


def running(watch: Iterable[str], names: set[str] | None = None) -> list[str]:
    """The watched names that match a running process (by name or name prefix, e.g. ``lmp`` = ``lmp_mpi``)."""
    watch = [w.strip().lower() for w in watch if w and w.strip()]
    if not watch:
        return []
    procs = process_names() if names is None else names
    return sorted({p for p in procs for w in watch if p == w or p.startswith(w)})


def busy_reason(watch: Iterable[str], names: set[str] | None = None) -> str:
    """"" when free, else a short reason such as ``"lmp running"``."""
    found = running(watch, names)
    return f"{', '.join(found)} running" if found else ""
