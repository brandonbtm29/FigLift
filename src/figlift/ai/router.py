"""Send a label request to the first free computer: the workers in ``settings.ai.workers``, in order, then
(if ``settings.ai.use_this_computer``) this computer's own Ollama.

Each worker is asked ``GET /v1/status`` first (a short timeout, so an asleep laptop costs a few seconds);
a busy, unreachable or model-less one is skipped with its reason, and so is one that turns busy between the
check and the request (HTTP 409). The proposal says which computer and model answered.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

from ..settings import AISettings
from . import busy as busy_mod
from .labels import AIError, LabelProposal, LabelRequest, Ollama

THIS_COMPUTER = "this computer"


def ipv4_url(url: str) -> str:
    """`url` with its host name replaced by its IPv4 address. Workers listen on the Tailscale IPv4 address
    only, and a Tailscale name also has an IPv6 address, which is tried first; on Windows a connection to
    an IPv6 address where nothing listens isn't refused but dropped, so it took the whole timeout (NOVA,
    2026-11-21). Left as it is when the name has no IPv4 address."""
    parts = urllib.parse.urlparse(url)
    host = parts.hostname or ""
    try:
        ipaddress.ip_address(host)
        return url                      # already an address
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, parts.port or 80, socket.AF_INET, socket.SOCK_STREAM)
    except OSError:
        return url
    if not infos:
        return url
    ip = infos[0][4][0]
    netloc = ip + (f":{parts.port}" if parts.port else "")
    return urllib.parse.urlunparse(parts._replace(netloc=netloc))


@dataclass
class Computer:
    name: str
    url: str = ""              # a worker's address; "" = this computer's own Ollama

    @property
    def local(self) -> bool:
        return not self.url


@dataclass
class Check:
    computer: Computer
    free: bool
    why: str = ""              # why it can't take a request now
    models: list[str] = field(default_factory=list)

    def summary(self) -> str:
        if self.free:
            return f"{self.computer.name}: free ({', '.join(self.models) or 'no models listed'})"
        return f"{self.computer.name}: {self.why}"


def parse_workers(text: str) -> list[dict]:
    """Settings-dialog text, one computer per line: ``Name = http://host:8766`` (or just the address)."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, url = line.partition("=") if "=" in line and not line.lower().startswith("http") else ("", "", line)
        url = url.strip()
        parts = urllib.parse.urlparse(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"{line!r}: the address must look like http://computer-name:8766")
        out.append({"name": name.strip() or parts.hostname.split(".")[0], "url": url.rstrip("/")})
    return out


def format_workers(workers: list[dict]) -> str:
    return "\n".join(f"{w.get('name', '')} = {w.get('url', '')}" for w in workers)


class Router:
    def __init__(self, ai: AISettings, status_timeout: float = 4.0, label_timeout: float = 300.0):
        self.ai = ai
        self.status_timeout = status_timeout
        self.label_timeout = label_timeout

    # ---------------------------------------------------------------- computers
    def computers(self) -> list[Computer]:
        out = []
        for w in self.ai.workers or []:
            if isinstance(w, dict) and w.get("url"):
                out.append(Computer(str(w.get("name") or w["url"]), str(w["url"]).rstrip("/")))
        if self.ai.use_this_computer:
            out.append(Computer(THIS_COMPUTER))
        return out

    def _worker_call(self, c: Computer, path: str, body: dict | None, timeout: float) -> dict:
        url = ipv4_url(c.url) + path
        if urllib.parse.urlparse(url).scheme not in ("http", "https"):
            raise AIError(f"{c.name}: {c.url!r} isn't an http:// address")
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.ai.token}"}
        req = urllib.request.Request(url, data=data, headers=headers)  # noqa: S310 (scheme checked above)
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (scheme checked above)
            return json.loads(r.read() or b"{}")

    def check(self, c: Computer) -> Check:
        if c.local:
            why = busy_mod.busy_reason(self.ai.busy_processes)
            if why:
                return Check(c, False, f"busy ({why})")
            try:
                models = Ollama(self.ai.ollama_url, timeout=self.status_timeout).vision_models(self.status_timeout)
            except AIError as exc:
                return Check(c, False, str(exc))
            return Check(c, bool(models), "" if models else "Ollama has no model that reads images", models)
        if not self.ai.token:
            return Check(c, False, "no worker token in the settings yet (start the worker once to make one)")
        try:
            st = self._worker_call(c, "/v1/status", None, self.status_timeout)
        except urllib.error.HTTPError as exc:
            why = "the worker token doesn't match" if exc.code == 401 else f"answered HTTP {exc.code}"
            return Check(c, False, why)
        except (urllib.error.URLError, OSError, TimeoutError, ValueError, AIError) as exc:
            return Check(c, False, f"not reachable ({getattr(exc, 'reason', exc)})")
        models = [m for m in st.get("models") or [] if isinstance(m, str)]
        if st.get("busy"):
            return Check(c, False, f"busy ({st.get('why') or 'busy'})", models)
        return Check(c, True, "", models)

    def check_all(self) -> list[Check]:
        return [self.check(c) for c in self.computers()]

    # ---------------------------------------------------------------- labelling
    def label(self, req: LabelRequest) -> tuple[LabelProposal, list[Check]]:
        """The proposal from the first free computer, and the computers skipped on the way (with reasons).
        Raises AIError naming every computer's reason when none could do it."""
        if not req.model:
            req.model = self.ai.model
        skipped: list[Check] = []
        computers = self.computers()
        if not computers:
            raise AIError("No computer is set up for AI labels: add your computers in Settings > AI labels, "
                          "or allow this computer.")
        for c in computers:
            chk = self.check(c)
            if not chk.free:
                skipped.append(chk)
                continue
            try:
                if c.local:
                    p = Ollama(self.ai.ollama_url, timeout=self.label_timeout).label(req)
                    p.computer = THIS_COMPUTER
                else:
                    p = LabelProposal.from_dict(self._worker_call(c, "/v1/label", req.to_json(), self.label_timeout))
                    p.computer = c.name           # the name the user gave it in Settings
                return p, skipped
            except urllib.error.HTTPError as exc:
                detail = ""
                with contextlib.suppress(Exception):
                    detail = json.loads(exc.read() or b"{}").get("why") or ""
                skipped.append(Check(c, False, f"busy ({detail})" if exc.code == 409 else f"failed (HTTP {exc.code})"))
            except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
                skipped.append(Check(c, False, f"not reachable ({getattr(exc, 'reason', exc)})"))
            except AIError as exc:
                skipped.append(Check(c, False, str(exc)))
        raise AIError("No computer could label this figure:\n" + "\n".join(f"- {s.summary()}" for s in skipped))

