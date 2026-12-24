"""AI labels: the Ollama client, the worker and the router (a fake Ollama on localhost; no real model)."""

from __future__ import annotations

import base64
import errno
import json
import socket
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from figlift import settings
from figlift.ai import busy as busy_mod
from figlift.ai import labels, router, worker
from figlift.ai.labels import AIError, LabelProposal, LabelRequest, NoModel, Ollama

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
ANSWER = {"chart_type": "scatter", "x_title": "Ce", "x_unit": "(μg L⁻¹)", "y_title": "qe", "y_unit": "μg g⁻¹",
          "legend_entries": ["Data", "Langmuir fitting"]}
TOKEN = "t" * 40


@pytest.fixture(autouse=True)
def _nothing_busy(monkeypatch):
    """Tests must not depend on what runs on the test machine (NOVA often runs LAMMPS)."""
    monkeypatch.setattr(busy_mod, "process_names", lambda: set())


# ---------------------------------------------------------------------- a fake Ollama
class FakeOllama:
    def __init__(self, models=None, no_format=(), answer=None, prompt_text="Here it is:\n```json\n{json}\n```"):
        self.models = models or {"qwen3-vl:8b": ["completion", "vision"], "gemma4:12b": ["completion", "vision"],
                                 "llama3:8b": ["completion"]}
        self.no_format = set(no_format)
        self.answer = answer or ANSWER
        self.prompt_text = prompt_text
        self.chats: list[dict] = []
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, data):
                body = json.dumps(data).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                if self.path == "/api/version":
                    self._send(200, {"version": "0.40.16"})
                elif self.path == "/api/tags":
                    self._send(200, {"models": [{"name": n} for n in fake.models]})
                else:
                    self._send(404, {})

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/show":
                    self._send(200, {"capabilities": fake.models.get(body["model"], [])})
                elif self.path == "/api/chat":
                    fake.chats.append(body)
                    if "format" in body and body["model"] in fake.no_format:
                        self._send(501, {"error": "structured output is unavailable"})
                    elif "format" in body:
                        self._send(200, {"message": {"content": json.dumps(fake.answer)}})
                    else:
                        self._send(200, {"message": {"content": fake.prompt_text.replace(
                            "{json}", json.dumps(fake.answer))}})
                else:
                    self._send(404, {})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def ollama():
    fakes = []

    def make(**kw):
        f = FakeOllama(**kw)
        fakes.append(f)
        return f

    yield make
    for f in fakes:
        f.close()


def serve_worker(fake_url, name="NOVA", token=TOKEN):
    state = worker.WorkerState(Ollama(fake_url), token, computer=name)
    srv = worker.make_server("127.0.0.1", 0, state)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, state, f"http://127.0.0.1:{srv.server_address[1]}"


def call(url, path, body=None, token=TOKEN):
    data = None if body is None else json.dumps(body).encode()
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    req = urllib.request.Request(url + path, data=data, headers=headers)  # noqa: S310 (local test server)
    with urllib.request.urlopen(req, timeout=10) as r:  # noqa: S310 (local test server)
        return r.status, json.loads(r.read())


def closed_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


# ---------------------------------------------------------------------- labels
def test_units_come_out_in_one_notation():
    # what gemma4:12b wrote in the 2026-11-25 label tests, and what FigLift shows instead
    for got, want in [("g/cm^3", "g/cm³"), ("mg.g-1", "mg·g⁻¹"), ("N.mm-2", "N·mm⁻²"), ("◦C", "°C"),
                      ("cm$^{-1}$", "cm⁻¹"), ("kWh m–3 per order", "kWh m⁻³ per order"), ("s^(-1)", "s⁻¹"),
                      ("a.u.", "a.u."), ("a.u", "a.u"), ("μg g⁻¹", "μg g⁻¹"), ("wt%", "wt%"), ("(nm)", "nm")]:
        assert labels._unit(got) == want, got
    c = labels.clean({"x_title": "ppm", "x_unit": "", "y_title": "(%)", "y_unit": "", "chart_type": "line"})
    assert (c["x_title"], c["x_unit"], c["y_title"], c["y_unit"]) == ("", "ppm", "", "%")
    c = labels.clean({"x_title": "Time", "x_unit": "", "y_title": "Q", "y_unit": "%"})
    assert (c["x_title"], c["x_unit"], c["y_title"], c["y_unit"]) == ("Time", "", "Q", "%")


def test_clean_fixes_types_units_and_latex():
    c = labels.clean({"chart_type": "pie", "x_title": "$\\bar{v}$  time", "x_unit": "[min]", "y_title": 5,
                      "y_unit": "(g/mol)", "legend_entries": ["a", 3, " ", "b"], "extra": "dropped"})
    assert c == {"chart_type": "other", "x_title": "\\bar{v} time", "x_unit": "min", "y_title": "",
                 "y_unit": "g/mol", "legend_entries": ["a", "b"]}
    assert labels.clean("not a dict")["chart_type"] == "other"


def test_request_round_trip_and_validation():
    req = LabelRequest(PNG, "Fig. 2 caption", "qe Ce", "gemma4:12b")
    assert LabelRequest.from_json(json.loads(json.dumps(req.to_json()))) == req
    for bad in ({}, {"image_png_b64": base64.b64encode(b"GIF89a").decode()},
                {"image_png_b64": "!!!"}, {**req.to_json(), "model": "rm -rf /;"}, {**req.to_json(), "caption": 3}):
        with pytest.raises(ValueError):
            LabelRequest.from_json(bad)


def test_schema_answer(ollama):
    f = ollama()
    p = Ollama(f.url).label(LabelRequest(PNG, model="qwen3-vl:8b"))
    assert (p.x_title, p.x_unit, p.y_unit, p.legend_entries) == ("Ce", "μg L⁻¹", "μg g⁻¹", ["Data", "Langmuir fitting"])
    assert p.model == "qwen3-vl:8b" and p.json_mode == "schema"
    body = f.chats[0]
    assert body["format"] == labels.SCHEMA and body["think"] is False
    assert body["options"]["num_predict"] == labels.MAX_ANSWER_TOKENS
    assert body["messages"][1]["images"] == [base64.b64encode(PNG).decode()]


def test_prompt_fallback_when_the_model_has_no_structured_output(ollama):
    f = ollama(no_format={"gemma4:12b"})
    p = Ollama(f.url).label(LabelRequest(PNG, model="gemma4:12b"))
    assert p.json_mode == "prompt" and p.y_title == "qe"
    assert "format" in f.chats[0] and "format" not in f.chats[1]
    assert labels.PROMPT_JSON in f.chats[1]["messages"][1]["content"]


def test_broken_json_is_an_error_not_a_label(ollama):
    f = ollama(no_format={"gemma4:12b"}, prompt_text="I can't read this figure.")
    with pytest.raises(AIError, match="JSON"):
        Ollama(f.url).label(LabelRequest(PNG, model="gemma4:12b"))


def test_pick_model_prefers_known_good_vision_models(ollama):
    f = ollama(models={"llama3:8b": ["completion"], "qwen3-vl:4b": ["vision"], "gemma4:12b": ["vision"]})
    o = Ollama(f.url)
    assert o.pick_model() == "gemma4:12b"
    assert o.pick_model("qwen3-vl:4b") == "qwen3-vl:4b"
    assert o.pick_model("llama3:8b") == "gemma4:12b"       # not a vision model: ignored
    f2 = ollama(models={"llama3:8b": ["completion"]})
    with pytest.raises(NoModel):
        Ollama(f2.url).pick_model()


def test_localhost_means_ipv4():
    assert Ollama("http://localhost:11434").url == "http://127.0.0.1:11434"
    assert Ollama("http://LocalHost:8080/").url == "http://127.0.0.1:8080"
    assert Ollama("http://btm-nova.tailnet.ts.net:11434").url == "http://btm-nova.tailnet.ts.net:11434"
    assert settings.AISettings().ollama_url == "http://127.0.0.1:11434"


def test_ollama_not_running_is_a_plain_message():
    with pytest.raises(AIError, match="isn't answering"):
        Ollama(f"http://127.0.0.1:{closed_port()}").version(timeout=2)
    with pytest.raises(AIError):
        Ollama("file:///etc/passwd")


# ---------------------------------------------------------------------- worker
def test_worker_status_label_and_token(ollama):
    f = ollama()
    srv, _state, url = serve_worker(f.url)
    try:
        for token in ("", "wrong-" + TOKEN):
            with pytest.raises(urllib.error.HTTPError) as e:
                call(url, "/v1/status", token=token)
            assert e.value.code == 401
        code, st = call(url, "/v1/status")
        assert code == 200 and st["busy"] is False and st["computer"] == "NOVA"
        assert st["models"] == ["qwen3-vl:8b", "gemma4:12b"]
        code, p = call(url, "/v1/label", LabelRequest(PNG).to_json())
        assert code == 200 and p["computer"] == "NOVA" and p["model"] == "gemma4:12b" and p["x_unit"] == "μg L⁻¹"
        with pytest.raises(urllib.error.HTTPError) as e:
            call(url, "/v1/label", {"image_png_b64": "nope"})
        assert e.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_worker_says_busy_while_quantabench_runs(ollama, monkeypatch):
    f = ollama()
    srv, _state, url = serve_worker(f.url)
    try:
        monkeypatch.setattr(busy_mod, "process_names", lambda: {"lmp", "explorer"})
        _code, st = call(url, "/v1/status")
        assert st["busy"] is True and st["why"] == "lmp running"
        with pytest.raises(urllib.error.HTTPError) as e:
            call(url, "/v1/label", LabelRequest(PNG).to_json())
        assert e.value.code == 409 and json.loads(e.value.read())["why"] == "lmp running"
        assert f.chats == []
    finally:
        srv.shutdown()
        srv.server_close()


def test_worker_refuses_every_network_address():
    assert worker.resolve_bind("localhost") == "127.0.0.1"
    assert worker.resolve_bind("100.64.0.1") == "100.64.0.1"
    with pytest.raises(ValueError, match="every network"):
        worker.resolve_bind("::")
    with pytest.raises(ValueError):
        worker.resolve_bind("my-laptop")


class Clock:
    """Stands in for ``time`` in the worker, so waiting hours takes no time."""

    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(worker, "time", c)
    return c


NO_ADDRESS = "Tailscale has no IPv4 address yet (is it running and logged in?): NoState"


def test_worker_waits_while_its_address_is_not_ready(monkeypatch, clock):
    # NOVA 2026-11-25: at login Tailscale knew the address before Windows had put it on the adapter
    calls, said = [], []
    def fake_make_server(host, port, state):
        calls.append(host)
        if len(calls) < 3:
            raise OSError(errno.EADDRNOTAVAIL, "The requested address is not valid in its context")
        return "server"
    monkeypatch.setattr(worker, "tailscale_ipv4", lambda: "100.64.0.1" if len(calls) < 2 else "100.64.0.2")
    monkeypatch.setattr(worker, "make_server", fake_make_server)
    assert worker.start_server("tailscale", 8766, None, say=said.append) == "server"
    assert calls == ["100.64.0.1", "100.64.0.1", "100.64.0.2"]      # looked up again on every try
    assert len(said) == 1 and "100.64.0.1 isn't on a network adapter yet" in said[0]


def test_worker_keeps_waiting_for_a_slow_tailscale(monkeypatch, clock):
    # NOVA 2026-12-09: Tailscale had no address 2 minutes after login; the worker quit and stayed off for 20 hours
    said, up_at = [], clock.now + 3 * 3600
    def tailscale_ipv4():
        if clock.now < up_at:
            raise RuntimeError(NO_ADDRESS)
        return "100.64.0.1"
    monkeypatch.setattr(worker, "tailscale_ipv4", tailscale_ipv4)
    monkeypatch.setattr(worker, "make_server", lambda host, port, state: host)
    assert worker.start_server("tailscale", 8766, None, say=said.append) == "100.64.0.1"
    assert clock.now - up_at < worker.RETRY_LATER + 1
    assert clock.sleeps[0] == worker.RETRY and clock.sleeps[-1] == worker.RETRY_LATER
    assert 10 <= len(said) <= 20 and "NoState" in said[0]           # a reminder now and then, not every try


def test_worker_gives_up_when_waiting_will_not_help(monkeypatch, clock):
    def fails(exc):
        def make_server(host, port, state):
            raise exc
        return make_server
    monkeypatch.setattr(worker, "tailscale_ipv4", lambda: "100.64.0.1")
    monkeypatch.setattr(worker, "make_server", fails(OSError(errno.EADDRINUSE, "Address already in use")))
    with pytest.raises(OSError) as e:                               # at once
        worker.start_server("tailscale", 8766, None)
    assert e.value.errno == errno.EADDRINUSE and clock.sleeps == []
    with pytest.raises(ValueError, match="every network"):          # at once
        worker.start_server("::", 8766, None)
    assert clock.sleeps == []

    monkeypatch.setattr(worker, "make_server", fails(OSError(errno.EADDRNOTAVAIL, "not valid")))
    with pytest.raises(OSError):                                    # a typed address: may be a typo
        worker.start_server("100.64.0.9", 8766, None)
    assert worker.GRACE <= sum(clock.sleeps) <= worker.GRACE + worker.RETRY_LATER
    clock.sleeps.clear()
    with pytest.raises(OSError):                                    # --tailscale-wait 20
        worker.start_server("tailscale", 8766, None, wait=20)
    assert 20 <= sum(clock.sleeps) <= 25


def test_worker_gives_up_without_tailscale(monkeypatch, clock):
    monkeypatch.setattr(worker, "tailscale_executable", lambda: None)
    with pytest.raises(worker.TailscaleMissing, match="not installed"):
        worker.start_server("tailscale", 8766, None)
    assert worker.GRACE <= sum(clock.sleeps) <= worker.GRACE + worker.RETRY_LATER


def test_worker_survives_tailscale_updating_itself_while_it_waits(monkeypatch, clock):
    began = clock.now
    def tailscale_ipv4():                 # an hour without an address, a minute without the program, then up
        waited = clock.now - began
        if waited < 3600:
            raise RuntimeError(NO_ADDRESS)
        if waited < 3660:
            raise worker.TailscaleMissing("Tailscale is not installed")
        return "100.64.0.1"
    monkeypatch.setattr(worker, "tailscale_ipv4", tailscale_ipv4)
    monkeypatch.setattr(worker, "make_server", lambda host, port, state: host)
    assert worker.start_server("tailscale", 8766, None) == "100.64.0.1"


def test_windows_address_error_counts_as_not_ready():
    win = OSError(errno.EINVAL, "x")
    win.winerror = 10049
    assert worker._address_not_ready(win)


def test_stopping_a_waiting_worker_is_not_an_error(monkeypatch, capsys):
    def ctrl_c(*_a, **_k):
        raise KeyboardInterrupt
    monkeypatch.setattr(worker, "start_server", ctrl_c)
    monkeypatch.setattr(worker, "_setup_logging", lambda: None)
    assert worker.main([]) == 0
    assert "FigLift worker stopped" in capsys.readouterr().out


def test_token_is_made_once_and_never_saved_away():
    token = worker.ensure_token()
    assert len(token) >= worker.MIN_TOKEN_LENGTH and worker.ensure_token() == token
    stale = settings.Settings()           # e.g. the app, opened before the worker made the token
    assert stale.ai.token == ""
    settings.save(stale)
    assert settings.load().ai.token == token



def test_saving_keeps_settings_a_newer_version_wrote():
    # the settings folder syncs between computers: an older FigLift must not delete a newer one's keys
    path = settings.settings_dir() / settings.SETTINGS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"render_scale": 3.0, "future_option": [1, 2],
                                "ai": {"enabled": True, "future_ai_option": {"x": 1}}}), encoding="utf-8")
    s = settings.load()
    s.render_scale = 2.5
    settings.save(s)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["render_scale"] == 2.5 and data["future_option"] == [1, 2]
    assert data["ai"]["future_ai_option"] == {"x": 1} and data["ai"]["enabled"] is True


# ---------------------------------------------------------------------- router
def ai_settings(**kw) -> settings.AISettings:
    base = {"enabled": True, "token": TOKEN, "use_this_computer": False}
    return settings.AISettings(**{**base, **kw})


def test_router_skips_a_busy_and_an_unreachable_computer(ollama):
    f = ollama()
    srv1, state1, url1 = serve_worker(f.url, "NOVA")
    srv2, _s2, url2 = serve_worker(f.url, "MacBook")
    try:
        state1.lock.acquire()                     # NOVA is labelling another figure
        ai = ai_settings(workers=[{"name": "Lab PC", "url": f"http://127.0.0.1:{closed_port()}"},
                                  {"name": "NOVA", "url": url1}, {"name": "MacBook", "url": url2}])
        p, skipped = router.Router(ai, status_timeout=2).label(LabelRequest(PNG))
        assert p.computer == "MacBook" and p.y_title == "qe"
        assert [c.computer.name for c in skipped] == ["Lab PC", "NOVA"]
        assert "not reachable" in skipped[0].why and "labelling another figure" in skipped[1].why
        state1.lock.release()
    finally:
        for s in (srv1, srv2):
            s.shutdown()
            s.server_close()


def test_router_falls_back_to_this_computer_and_explains_when_nothing_is_free(ollama, monkeypatch):
    f = ollama()
    ai = ai_settings(workers=[{"name": "NOVA", "url": f"http://127.0.0.1:{closed_port()}"}],
                     use_this_computer=True, ollama_url=f.url)
    p, skipped = router.Router(ai).label(LabelRequest(PNG))
    assert p.computer == router.THIS_COMPUTER and [c.computer.name for c in skipped] == ["NOVA"]
    monkeypatch.setattr(busy_mod, "process_names", lambda: {"crest"})
    with pytest.raises(AIError) as e:
        router.Router(ai).label(LabelRequest(PNG))
    assert "NOVA: not reachable" in str(e.value) and "this computer: busy (crest running)" in str(e.value)


def test_router_connects_to_the_ipv4_address():
    assert router.ipv4_url("http://localhost:8766") == "http://127.0.0.1:8766"
    assert router.ipv4_url("http://100.64.0.1:8766") == "http://100.64.0.1:8766"
    assert router.ipv4_url("http://no-such-computer.invalid:8766") == "http://no-such-computer.invalid:8766"


def test_router_needs_the_token_for_workers():
    chk = router.Router(ai_settings(token="", workers=[{"name": "NOVA", "url": "http://127.0.0.1:9"}])).check_all()
    assert not chk[0].free and "token" in chk[0].why


def test_parse_and_format_workers():
    text = "NOVA = http://btm-nova.tailnet.ts.net:8766\n# a comment\n\nhttp://brandons-macbook-pro.tailnet.ts.net:8766/\n"
    w = router.parse_workers(text)
    assert w == [{"name": "NOVA", "url": "http://btm-nova.tailnet.ts.net:8766"},
                 {"name": "brandons-macbook-pro", "url": "http://brandons-macbook-pro.tailnet.ts.net:8766"}]
    assert router.parse_workers(router.format_workers(w)) == w
    with pytest.raises(ValueError):
        router.parse_workers("NOVA = btm-nova:8766")


def test_old_settings_files_get_the_new_ai_defaults(tmp_path):
    s = settings.Settings.from_dict({"ai": {"enabled": True, "model": "qwen3-vl:8b"}})
    assert s.ai.enabled and s.ai.model == "qwen3-vl:8b" and s.ai.workers == [] and s.ai.use_this_computer
    assert s.ai.busy_processes == ["lmp", "crest", "xtb", "psi4"] and s.ai.worker_port == 8766


def test_cli_ai_status_without_computers(capsys):
    s = settings.Settings()
    s.ai.use_this_computer = False
    settings.save(s)
    from figlift.cli import main

    assert main(["ai", "status"]) == 1
    out = capsys.readouterr().out
    assert "AI labels are off" in out and "No computers set up" in out


def test_proposal_from_a_worker_is_cleaned():
    p = LabelProposal.from_dict({**ANSWER, "legend_entries": "not a list", "model": "m", "computer": "NOVA",
                                 "seconds": "x", "json_mode": "weird"})
    assert p.legend_entries == [] and p.x_unit == "μg L⁻¹" and p.seconds == 0.0 and p.json_mode == "schema"
