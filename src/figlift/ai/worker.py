"""``figlift-cli worker``: label figures for FigLift on the user's other computers.

A small HTTP/JSON service (standard library only) in front of this computer's Ollama. FigLift's router
(``ai.router``) asks each worker in ``settings.ai.workers`` whether it is free and sends the figure to the
first one that is, so a busy computer (e.g. NOVA running QuantaBench) passes the work to the next.

API (version 1; every request needs ``Authorization: Bearer <settings.ai.token>``)::

    GET  /v1/status   {"api": 1, "computer", "figlift", "ollama", "models": [...], "busy": bool, "why": str}
    POST /v1/label    ai.labels.LabelRequest JSON  ->  200 LabelProposal JSON
                      409 {"busy": true, "why"} when busy; 400 bad request; 502 the model failed

Busy means: another figure is being labelled here, a process from ``settings.ai.busy_processes`` runs
(QuantaBench's ``lmp``, ``crest``, ``xtb``, ``psi4`` by default), Ollama isn't answering, or it has no
vision model.

Safety (as QuantaBench's worker): listens on this computer's Tailscale address (or loopback) only and
refuses every-network addresses unless told; the token is checked in constant time; requests are size-limited
and validated; the model's answer is cleaned to six text fields. Ollama itself stays on 127.0.0.1.
Setting up a worker on Windows and macOS (firewall, start at login): docs/WORKER.md.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import hmac
import ipaddress
import json
import logging
import platform
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .. import __version__
from .. import settings as settings_mod
from . import busy as busy_mod
from .labels import AIError, LabelRequest, Ollama

API_VERSION = 1
DEFAULT_PORT = 8766            # QuantaBench's worker uses 8765
MIN_TOKEN_LENGTH = 24
MAX_BODY = 12 * 1024 * 1024
TAILSCALE_NET4 = ipaddress.ip_network("100.64.0.0/10")
TAILSCALE_NET6 = ipaddress.ip_network("fd7a:115c:a1e0::/48")
TAILSCALE_PATHS = {
    "win32": [r"C:\Program Files\Tailscale\tailscale.exe"],
    "darwin": ["/Applications/Tailscale.app/Contents/MacOS/Tailscale"],
}

GRACE = 120.0                  # seconds to wait for what may never come: no Tailscale here, a typed --bind address
RETRY, RETRY_LATER = 5.0, 30.0  # seconds between tries: in the first GRACE seconds, then after them
REMIND = 600.0                 # while waiting, say so again this often (not on every try: it fills the log)

log = logging.getLogger("figlift.worker")


def _noop(_msg: str) -> None:
    pass


class TailscaleMissing(RuntimeError):
    """No ``tailscale`` program on this computer, so waiting for an address is unlikely to help."""


# -------------------------------------------------------------------- address and token
def tailscale_executable() -> str | None:
    found = shutil.which("tailscale")
    if found:
        return found
    for candidate in TAILSCALE_PATHS.get(sys.platform, []):
        if Path(candidate).is_file():
            return candidate
    return None


def tailscale_ipv4(timeout: float = 10.0) -> str:
    """This computer's Tailscale IPv4 address (``tailscale ip -4``)."""
    exe = tailscale_executable()
    if exe is None:
        raise TailscaleMissing("Tailscale is not installed (no `tailscale` command); install it, or use "
                               "--bind localhost for a test on this computer")
    try:
        proc = subprocess.run([exe, "ip", "-4"], capture_output=True, text=True, timeout=timeout,  # noqa: S603
                              check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"`tailscale ip -4` failed: {exc}") from None
    for word in proc.stdout.split():
        with contextlib.suppress(ValueError):
            addr = ipaddress.ip_address(word.strip())
            if addr in TAILSCALE_NET4:
                return str(addr)
    detail = (proc.stderr or proc.stdout).strip().splitlines()
    raise RuntimeError("Tailscale has no IPv4 address yet (is it running and logged in?)"
                       + (f": {detail[-1]}" if detail else ""))


def resolve_bind(bind: str, allow_any: bool = False) -> str:
    """``tailscale`` (this computer's 100.x address), ``localhost`` (127.0.0.1) or an IP address. An
    every-network address (0.0.0.0, ::) only with ``allow_any``."""
    bind = (bind or "tailscale").strip()
    if bind == "tailscale":
        return tailscale_ipv4()
    if bind == "localhost":
        return "127.0.0.1"
    try:
        addr = ipaddress.ip_address(bind.strip("[]"))
    except ValueError:
        raise ValueError(f"--bind must be tailscale, localhost or an IP address, not {bind!r}") from None
    if addr.is_unspecified and not allow_any:
        raise ValueError(f"refusing to listen on {addr} (every network, including public Wi-Fi). Use "
                         "--bind tailscale, or pass --allow-any-address if a firewall limits the port.")
    return str(addr)


def ensure_token(say: Callable[[str], None] = _noop) -> str:
    """``settings.ai.token``; made and saved on first use (the synced settings folder shares it with the other
    computers). A settings file that exists but can't be read is an error, not a first start: saving then
    would replace every setting with defaults."""
    path = settings_mod.settings_dir() / settings_mod.SETTINGS_FILE
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"can't read {path} ({exc}); fix or restore it (SyncThing keeps old versions in "
                             ".stversions) instead of letting the worker overwrite it") from None
        if not isinstance(raw, dict):
            raise ValueError(f"{path} is not a JSON object; fix or restore it")
    s = settings_mod.load()
    token = s.ai.token
    if not token:
        token = secrets.token_urlsafe(32)
        s.ai.token = token
        path = settings_mod.save(s)
        say(f"Made a worker token and saved it in {path} (the synced settings folder gives it to your other "
            "computers)")
    if len(token) < MIN_TOKEN_LENGTH:
        raise ValueError(f"settings.ai.token is shorter than {MIN_TOKEN_LENGTH} characters; clear it to have a "
                         "strong one made")
    return token


# -------------------------------------------------------------------- the service
class WorkerState:
    """What the request handlers share: the Ollama client, the busy rule and the one-at-a-time lock."""

    def __init__(self, ollama: Ollama, token: str, busy_processes=busy_mod.DEFAULT_BUSY_PROCESSES,
                 computer: str | None = None):
        self.ollama = ollama
        self.token = token.encode("utf-8")
        self.busy_processes = list(busy_processes)
        self.computer = computer or platform.node().split(".")[0] or "worker"   # short name, not the tailnet FQDN
        self.lock = threading.Lock()
        self.labelled = 0
        self._models: tuple[float, list[str]] = (0.0, [])   # (when read, vision models): re-read each minute

    def authorized(self, header: str | None) -> bool:
        given = (header or "").strip()
        if not given.lower().startswith("bearer "):
            return False
        return hmac.compare_digest(given[7:].strip().encode("utf-8"), self.token)

    def status(self) -> dict:
        why = ""
        if self.lock.locked():
            why = "labelling another figure"
        why = why or busy_mod.busy_reason(self.busy_processes)
        version, models = None, []
        try:
            version = self.ollama.version()
            when, models = self._models
            if not models or time.monotonic() - when > 60:   # models may have been pulled since
                self.ollama.forget_models()
                models = self.ollama.vision_models()
                self._models = (time.monotonic(), models)
        except AIError as exc:
            why = why or str(exc)
        if version is not None and not models:
            why = why or "Ollama has no model that reads images"
        return {"api": API_VERSION, "computer": self.computer, "figlift": __version__, "ollama": version,
                "models": models, "busy": bool(why), "why": why}


class Handler(BaseHTTPRequestHandler):
    server_version = f"FigLiftWorker/{API_VERSION}"
    state: WorkerState  # set on the subclass made by make_server

    def log_message(self, fmt, *args):  # quiet; worker.log gets one line per label instead
        pass

    def _send(self, code: int, data: dict) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _auth(self) -> bool:
        if self.state.authorized(self.headers.get("Authorization")):
            return True
        self._send(401, {"error": "missing or wrong token"})
        return False

    def do_GET(self):  # noqa: N802 (http.server's name)
        if not self._auth():
            return
        if self.path.split("?")[0] == "/v1/status":
            self._send(200, self.state.status())
        else:
            self._send(404, {"error": "no such endpoint"})

    def do_POST(self):  # noqa: N802
        if not self._auth():
            return
        if self.path.split("?")[0] != "/v1/label":
            self._send(404, {"error": "no such endpoint"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length <= 0 or length > MAX_BODY:
            self._send(400 if length <= 0 else 413, {"error": "missing or too large body"})
            return
        try:
            req = LabelRequest.from_json(json.loads(self.rfile.read(length)))
        except ValueError as exc:
            self._send(400, {"error": str(exc)})
            return
        why = busy_mod.busy_reason(self.state.busy_processes)
        if why or not self.state.lock.acquire(blocking=False):
            self._send(409, {"busy": True, "why": why or "labelling another figure"})
            return
        try:
            t0 = time.perf_counter()
            proposal = self.state.ollama.label(req)
            proposal.computer = self.state.computer
            self.state.labelled += 1
            log.info("labelled a figure with %s in %.1f s (%s JSON)", proposal.model,
                     time.perf_counter() - t0, proposal.json_mode)
            self._send(200, proposal.to_dict())
        except AIError as exc:
            log.warning("labelling failed: %s", exc)
            self._send(502, {"error": str(exc)})
        finally:
            self.state.lock.release()


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = sys.platform != "win32"   # on Windows that would let another program share the port

    def server_bind(self):
        if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def make_server(host: str, port: int, state: WorkerState) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"state": state})
    return _Server((host, port), handler)


def _address_not_ready(exc: OSError) -> bool:
    """The address isn't on a network adapter (yet): EADDRNOTAVAIL, or WinError 10049 on Windows."""
    return exc.errno == errno.EADDRNOTAVAIL or getattr(exc, "winerror", None) == 10049


def _wait_limit(exc: Exception, bind: str, wait: float | None) -> float | None:
    """How many seconds to keep trying after ``exc``: ``None`` = for as long as it takes, 0 = don't."""
    if isinstance(exc, OSError):
        if not _address_not_ready(exc):
            return 0.0                              # the port is in use, say: waiting won't help
    elif not isinstance(exc, RuntimeError):
        return 0.0                                  # a bad --bind
    if wait is not None:
        return max(0.0, wait)
    if isinstance(exc, TailscaleMissing) or (bind or "tailscale").strip() != "tailscale":
        return GRACE
    return None


def start_server(bind: str, port: int, state: WorkerState, allow_any: bool = False, wait: float | None = None,
                 say: Callable[[str], None] = _noop) -> ThreadingHTTPServer:
    """Listen on ``bind``, waiting while this computer's Tailscale address isn't there yet.

    At login Tailscale can still be starting (2026-12-09 on NOVA: no address for over 2 minutes), or know the
    address a few seconds before Windows has given it to the Tailscale adapter, when binding fails with
    WinError 10049 (2026-11-25 on NOVA). Windows doesn't start a scheduled task again after an error, so a
    worker that gives up stays off until the next login: with ``wait=None`` it keeps trying. The address is
    looked up again on every try, because it can change while waiting. What waiting won't fix (the port in
    use, a bad ``bind``) is raised at once; no Tailscale program or a typed address after ``GRACE`` seconds.
    """
    began = since = time.monotonic()                # since: when the present kind of trouble started
    trouble, told, told_at = None, "", 0.0
    while True:
        host = ""
        try:
            host = resolve_bind(bind, allow_any)
            return make_server(host, port, state)
        except (RuntimeError, ValueError, OSError) as exc:
            now = time.monotonic()
            if type(exc) is not trouble:            # e.g. Tailscale's program is away while it updates itself
                trouble, since = type(exc), now
            limit = _wait_limit(exc, bind, wait)
            if limit is not None and now - (since if wait is None else began) >= limit:
                raise
            why = f"{host} isn't on a network adapter yet ({exc})" if isinstance(exc, OSError) else str(exc)
            if why != told or now - told_at >= REMIND:
                say(f"{why}; still trying")
                told, told_at = why, now
            time.sleep(RETRY if now - began < GRACE else RETRY_LATER)


def _setup_logging() -> Path | None:
    try:
        from ..crash_log import user_log_dir

        folder = Path(user_log_dir("FigLift"))
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "worker.log"
        handler = logging.FileHandler(path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(handler)
        log.setLevel(logging.INFO)
        return path
    except Exception:  # logging must never stop the worker
        return None


def main(argv: list[str] | None = None) -> int:
    s = settings_mod.load()
    p = argparse.ArgumentParser(prog="figlift-cli worker",
                                description="Label figures for FigLift on your other computers (docs/WORKER.md).")
    p.add_argument("--bind", default="tailscale", help="tailscale (default), localhost or an IP address")
    p.add_argument("--port", type=int, default=s.ai.worker_port or DEFAULT_PORT)
    p.add_argument("--ollama", default=s.ai.ollama_url, help="this computer's Ollama (default from settings)")
    p.add_argument("--tailscale-wait", type=float, default=None, metavar="SECONDS",
                   help="give up when this computer has no Tailscale address after this long (default: keep trying)")
    p.add_argument("--allow-any-address", action="store_true", help="allow 0.0.0.0 / :: (not recommended)")
    args = p.parse_args(argv)

    def say(msg: str) -> None:
        log.info(msg)
        if sys.stdout:
            print(msg, flush=True)

    logfile = _setup_logging()
    try:
        token = ensure_token(say)
        state = WorkerState(Ollama(args.ollama), token, s.ai.busy_processes or busy_mod.DEFAULT_BUSY_PROCESSES)
        server = start_server(args.bind, args.port, state, args.allow_any_address, args.tailscale_wait, say)
    except (RuntimeError, ValueError, OSError) as exc:
        say(f"FigLift worker didn't start: {exc}")
        return 2
    except KeyboardInterrupt:                 # Ctrl+C while waiting for Tailscale
        say("FigLift worker stopped")
        return 0
    host = server.server_address[0]
    st = state.status()
    say(f"FigLift worker {__version__} on http://{host}:{args.port} for {state.computer}; Ollama "
        f"{st['ollama'] or 'not answering'}; models: {', '.join(st['models']) or 'none'}"
        + (f"; busy now: {st['why']}" if st["busy"] else "") + (f"; log: {logfile}" if logfile else ""))
    with contextlib.suppress(ValueError, AttributeError):  # not in the main thread / no SIGTERM on Windows
        signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        say("FigLift worker stopped")
    return 0
