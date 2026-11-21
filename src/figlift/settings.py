"""User settings and where they live.

Settings are one JSON file, ``settings.json``. Its folder is chosen in this order:

1. ``FIGLIFT_SETTINGS_DIR`` environment variable.
2. A pointer file ``settings_location.json`` (``{"settings_dir": "..."}``), looked up first in the
   repository root when running from a source checkout (gitignored), then in the per-user config
   folder. This is how a machine points FigLift at a synced folder, e.g.
   ``~/SyncThing/FigLift/Settings``.
3. The per-user config folder (``%APPDATA%\\FigLift`` on Windows, ``~/.config/FigLift`` on Linux).

Paths inside settings may use ``~``; they are stored portably so the same file works on every machine.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from platformdirs import user_config_dir, user_documents_dir

APP_NAME = "FigLift"
SETTINGS_FILE = "settings.json"
POINTER_FILE = "settings_location.json"
ENV_SETTINGS_DIR = "FIGLIFT_SETTINGS_DIR"


@dataclass
class AISettings:
    """Optional AI labels (Phase 3): a local vision model proposes axis titles, units and series names.

    Never a cloud service: only models on the user's own computers, this one (``ollama_url``) or others
    reached over Tailscale through a FigLift worker (``workers``, tried in order; see ``figlift.ai``). Off by
    default; FigLift works fully without it and the user types those names instead.
    """

    enabled: bool = False
    ollama_url: str = "http://127.0.0.1:11434"        # this computer's Ollama ("localhost" also works)
    model: str = ""                                    # "" = the best model available (ai.labels.PREFERRED_MODELS)
    workers: list = field(default_factory=list)        # [{"name": "NOVA", "url": "http://btm-nova...:8766"}, ...]
    use_this_computer: bool = True                     # after the workers, try this computer's own Ollama
    token: str = ""                                    # shared by the workers; made by `figlift-cli worker`. Never print it
    worker_port: int = 8766                            # `figlift-cli worker` listens here (QuantaBench's uses 8765)
    busy_processes: list = field(default_factory=lambda: ["lmp", "crest", "xtb", "psi4"])  # skip a computer running these


MAX_RECENT = 10


@dataclass
class Settings:
    projects_dir: str = ""            # "" = Documents/FigLift/Projects (.figlift files)
    exports_dir: str = ""             # "" = Documents/FigLift/Exports (.xlsx files)
    examples_dir: str = ""            # "" = Documents/FigLift/Examples (ready-made .figlift projects)
    check_updates: bool = True        # look for a newer version on GitHub when the app starts
    render_scale: float = 2.0         # pixels per PDF point when a page first opens (zoom changes it)
    recent_projects: list[str] = field(default_factory=list)
    recent_pdfs: list[str] = field(default_factory=list)
    ai: AISettings = field(default_factory=AISettings)

    # ---------------------------------------------------------------- paths
    def _folder(self, value: str, default: str) -> Path:
        if value:
            return Path(os.path.expanduser(value))
        return Path(user_documents_dir()) / APP_NAME / default

    def projects_path(self) -> Path:
        return self._folder(self.projects_dir, "Projects")

    def exports_path(self) -> Path:
        return self._folder(self.exports_dir, "Exports")

    def examples_path(self) -> Path:
        return self._folder(self.examples_dir, "Examples")

    def add_recent(self, kind: str, path: str | Path) -> None:
        """Put `path` first in recent_projects ("project") or recent_pdfs ("pdf"), stored portably."""
        attr = "recent_projects" if kind == "project" else "recent_pdfs"
        p = portable(path)
        items = [x for x in getattr(self, attr) if x != p]
        setattr(self, attr, [p, *items][:MAX_RECENT])

    # ---------------------------------------------------------------- io
    @classmethod
    def from_dict(cls, data: dict) -> Settings:
        s = cls()
        for f in fields(cls):
            if f.name not in data:
                continue
            value = data[f.name]
            current = getattr(s, f.name)
            if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
                known = {k: v for k, v in value.items() if k in current.__dataclass_fields__}
                setattr(s, f.name, type(current)(**{**asdict(current), **known}))
            else:
                setattr(s, f.name, value)
        return s

    def to_dict(self) -> dict:
        return asdict(self)


# -------------------------------------------------------------------- location
def repo_root() -> Path | None:
    """The source checkout this module runs from, if any (has pyproject.toml and src/figlift)."""
    here = Path(__file__).resolve()
    for parent in here.parents[:4]:
        if (parent / "pyproject.toml").is_file() and (parent / "src" / "figlift").is_dir():
            return parent
    return None


def default_settings_dir() -> Path:
    return Path(user_config_dir(APP_NAME, appauthor=False, roaming=True))


def _read_pointer(folder: Path) -> str:
    try:
        data = json.loads((folder / POINTER_FILE).read_text(encoding="utf-8"))
        return str(data.get("settings_dir") or "").strip()
    except (OSError, ValueError, AttributeError):
        return ""


def pointer_locations() -> list[Path]:
    places = []
    root = repo_root()
    if root is not None:
        places.append(root)
    places.append(default_settings_dir())
    return places


def settings_dir() -> Path:
    env = os.environ.get(ENV_SETTINGS_DIR, "").strip()
    if env:
        return Path(os.path.expanduser(env))
    for place in pointer_locations():
        value = _read_pointer(place)
        if value:
            return Path(os.path.expanduser(value))
    return default_settings_dir()


def portable(path: str | Path) -> str:
    """Store a path with ``~`` when it is under the home folder, so it works on every machine."""
    p = Path(path).expanduser().resolve()
    home = Path.home().resolve()
    try:
        return "~/" + p.relative_to(home).as_posix()
    except ValueError:
        return str(p)


def set_settings_dir(new_dir: str | Path | None, pointer_place: Path | None = None) -> Path:
    """Point FigLift at ``new_dir`` ('' or None = back to the default). Copies settings.json
    into the new folder if it has none, never deletes anything. Returns the folder now in use."""
    old = settings_dir()
    place = pointer_place or (repo_root() or default_settings_dir())
    place.mkdir(parents=True, exist_ok=True)
    value = portable(new_dir) if new_dir else ""
    (place / POINTER_FILE).write_text(json.dumps({"settings_dir": value}, indent=2) + "\n", encoding="utf-8")
    new = settings_dir()
    new.mkdir(parents=True, exist_ok=True)
    if (old / SETTINGS_FILE).is_file() and not (new / SETTINGS_FILE).exists():
        (new / SETTINGS_FILE).write_text((old / SETTINGS_FILE).read_text(encoding="utf-8"), encoding="utf-8")
    return new


def load() -> Settings:
    path = settings_dir() / SETTINGS_FILE
    try:
        return Settings.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return Settings()
    except (OSError, ValueError):
        return Settings()


def _keep_unknown(new: dict, old: dict) -> None:
    """Copy into `new` every key of `old` that `new` lacks, at any depth (`new` holds all known keys)."""
    for key, value in old.items():
        if key not in new:
            new[key] = value
        elif isinstance(new[key], dict) and isinstance(value, dict):
            _keep_unknown(new[key], value)


def save(settings: Settings) -> Path:
    folder = settings_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / SETTINGS_FILE
    data = settings.to_dict()
    try:
        on_disk = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        on_disk = None
    if isinstance(on_disk, dict):
        # The settings folder syncs between computers that may run different versions: keep the keys
        # this version doesn't know (a newer FigLift's), or saving here would delete them there too.
        _keep_unknown(data, on_disk)
        token = (on_disk.get("ai") or {}).get("token") if isinstance(on_disk.get("ai"), dict) else None
        if not data["ai"].get("token") and isinstance(token, str) and token:
            # a worker may have made the token while this copy was open: never write it away
            data["ai"]["token"] = settings.ai.token = token
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path
