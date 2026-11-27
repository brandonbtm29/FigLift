"""Ask a local vision model (Ollama) to name a figure's parts: chart type, axis titles and units, legend.

The model gets a crop of the figure, its caption and the PDF text inside the box. It answers JSON. Where
Ollama can constrain the answer to a JSON schema it does (``format``); some models can't (Ollama answers
HTTP 501 "structured output is unavailable", e.g. Gemma 4 in Ollama 0.40), and then the same JSON is asked
for in the prompt and parsed. Answers are capped at ``MAX_ANSWER_TOKENS``: an uncapped model once wrote for
170 s and produced broken JSON. Numbers in the answer are never used as data.

The model order in ``PREFERRED_MODELS`` comes from the 2026-11-21 label test on 23 real panels (MacBook,
Ollama 0.40.16): gemma4:12b 18/23 names and units right at ~4 s/panel, qwen3-vl:8b 12/23, qwen3-vl:4b 11/23.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field

CHART_TYPES = ("scatter", "line", "line+markers", "bar", "other")
PREFERRED_MODELS = ("gemma4:12b", "qwen3-vl:8b", "qwen3-vl:4b")
MAX_ANSWER_TOKENS = 512
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_TEXT = 4000
MAX_LEGEND = 40

SCHEMA = {
    "type": "object",
    "properties": {
        "chart_type": {"type": "string", "enum": list(CHART_TYPES)},
        "x_title": {"type": "string"}, "x_unit": {"type": "string"},
        "y_title": {"type": "string"}, "y_unit": {"type": "string"},
        "legend_entries": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["chart_type", "x_title", "x_unit", "y_title", "y_unit", "legend_entries"],
}

SYSTEM = ("You read chart panels from research papers and report the words printed on them. Name things only: "
          "never estimate or report data values.")

RULES = (
    "Rules:\n"
    "- Write text as printed, in plain Unicode (no LaTeX, no Markdown), e.g. qe, μg g⁻¹, g/cm³, Å: exponents as "
    "superscripts (⁻¹ ² ³), not ^ or -1.\n"
    "- Put each axis unit only in its unit field, without brackets, and leave it out of the title. Use an empty "
    "string when an axis has no unit. If an axis label is only a unit (such as ppm or %), put it in the unit "
    "field and leave the title empty.\n"
    "- legend_entries: only the names inside a legend, in order. A legend entry has a small marker, line or colour "
    "sample next to its name. Names written next to a curve, spectrum or point without such a sample, bar "
    "categories, panel letters or panel names, and notes such as 'CV = 1.8%' are not legend entries. Use [] when "
    "there is no legend.\n"
)

PROMPT_JSON = ("Answer with only a JSON object with these keys: chart_type (one of scatter, line, line+markers, "
               "bar, other), x_title, x_unit, y_title, y_unit (strings), legend_entries (list of strings).")


class AIError(RuntimeError):
    """Something went wrong asking a model; the message is meant for the user."""


class NoModel(AIError):
    """The model server has no model that reads images."""


@dataclass
class LabelRequest:
    image_png: bytes
    caption: str = ""
    text_in_box: str = ""
    model: str = ""            # "" = the best model available (PREFERRED_MODELS)

    def to_json(self) -> dict:
        return {"image_png_b64": base64.b64encode(self.image_png).decode("ascii"), "caption": self.caption,
                "text_in_box": self.text_in_box, "model": self.model}

    @classmethod
    def from_json(cls, data) -> LabelRequest:
        """Validate a request that came over the network (raises ValueError with a short reason)."""
        if not isinstance(data, dict):
            raise ValueError("the request must be a JSON object")
        img = data.get("image_png_b64")
        if not isinstance(img, str) or not img:
            raise ValueError("image_png_b64 is missing")
        if len(img) > MAX_IMAGE_BYTES * 4 // 3 + 4:
            raise ValueError("the image is too large")
        try:
            png = base64.b64decode(img, validate=True)
        except (binascii.Error, ValueError):
            raise ValueError("image_png_b64 is not base64") from None
        if not png.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("the image is not a PNG")
        texts = {}
        for key in ("caption", "text_in_box", "model"):
            value = data.get(key, "")
            if not isinstance(value, str):
                raise ValueError(f"{key} must be text")
            texts[key] = value[:MAX_TEXT]
        if len(texts["model"]) > 100 or not re.fullmatch(r"[A-Za-z0-9._:/@-]*", texts["model"]):
            raise ValueError("model is not a model name")
        return cls(image_png=png, **texts)


@dataclass
class LabelProposal:
    chart_type: str = "other"
    x_title: str = ""
    x_unit: str = ""
    y_title: str = ""
    y_unit: str = ""
    legend_entries: list[str] = field(default_factory=list)
    model: str = ""            # which model answered
    computer: str = ""         # which computer ran it ("NOVA", "MacBook", "this computer")
    seconds: float = 0.0
    json_mode: str = "schema"  # "schema" (constrained by Ollama) or "prompt" (asked for in the prompt)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> LabelProposal:
        c = clean(data)
        p = cls(**c)
        p.model = str(data.get("model", ""))[:100]
        p.computer = str(data.get("computer", ""))[:100]
        try:
            p.seconds = float(data.get("seconds", 0.0))
        except (TypeError, ValueError):
            p.seconds = 0.0
        p.json_mode = "prompt" if data.get("json_mode") == "prompt" else "schema"
        return p


# -------------------------------------------------------------------- cleaning
_BRACKETS = "()[]{}"


def _text(value, limit: int = 300) -> str:
    if not isinstance(value, str):
        return ""
    s = value.replace("$", "").replace("\\mathrm", "").replace("\\text", "")
    s = " ".join(s.split())
    return s[:limit]


_SUPERSCRIPT = str.maketrans("0123456789-−–", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁻⁻")
_UNIT_LETTER = "A-Za-zµμΩÅ°"
UNIT_ONLY_LABELS = {"%", "ppm", "a.u.", "a.u", "a. u.", "arb. units", "arb. u."}  # an axis label that is only a unit


def _unit(value) -> str:
    """A unit in one notation: no brackets around it, exponents as superscripts (g/cm^3, cm-1, m–2 → g/cm³, cm⁻¹,
    m⁻²), ° for the look-alikes some PDFs use (◦, º), and · for a dot between units (mg.g⁻¹ → mg·g⁻¹, not a.u.)."""
    s = _text(value, 100)
    while len(s) >= 2 and s[0] in "([{" and s[-1] in ")]}":
        s = s[1:-1].strip()
    s = s.replace("◦", "°").replace("º", "°")
    s = re.sub(r"\^\{?\(?([-−–]?\d+)\)?\}?", lambda m: m.group(1).translate(_SUPERSCRIPT), s)
    s = re.sub(rf"(?<=[{_UNIT_LETTER}])([-−–]\d+)(?=$|[\s·/)\]])", lambda m: m.group(1).translate(_SUPERSCRIPT), s)
    return re.sub(rf"(?<=[{_UNIT_LETTER}])\.(?=[{_UNIT_LETTER}]+[⁻⁰¹²³⁴⁵⁶⁷⁸⁹])", "·", s)


def _axis(title, unit) -> tuple[str, str]:
    """Title and unit of one axis; a title that is only a unit (ppm, %) moves to the unit field."""
    t, u = _text(title), _unit(unit)
    if not u and _unit(t) in UNIT_ONLY_LABELS:
        t, u = "", _unit(t)
    return t, u


def clean(answer) -> dict:
    """The six label fields from a model's JSON answer, with types fixed, LaTeX dollars removed and units in one
    notation (:func:`_unit`). Anything else in the answer is dropped."""
    a = answer if isinstance(answer, dict) else {}
    chart = a.get("chart_type")
    legend = a.get("legend_entries")
    entries = [_text(x, 120) for x in legend if isinstance(x, str) and x.strip()] if isinstance(legend, list) else []
    x_title, x_unit = _axis(a.get("x_title"), a.get("x_unit"))
    y_title, y_unit = _axis(a.get("y_title"), a.get("y_unit"))
    return {"chart_type": chart if chart in CHART_TYPES else "other",
            "x_title": x_title, "x_unit": x_unit, "y_title": y_title, "y_unit": y_unit,
            "legend_entries": entries[:MAX_LEGEND]}


def prompt_for(req: LabelRequest, json_in_prompt: bool) -> str:
    text = (f"Caption of the figure: {req.caption.strip() or '(none found)'}\n"
            f"Text the PDF has inside this panel (empty for image figures): {req.text_in_box.strip() or '(none)'}\n"
            "Report this panel's chart type, the x and y axis titles and units as printed, and the legend's "
            "series names as printed, in order.\n" + RULES)
    return text + (PROMPT_JSON if json_in_prompt else "")


def parse_json(text: str) -> dict:
    """The JSON object in a model's answer (which may have words or a code fence around it)."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise AIError("the model didn't answer with JSON")
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        raise AIError("the model's JSON answer was broken") from None
    if not isinstance(data, dict):
        raise AIError("the model's answer wasn't a JSON object")
    return data


# -------------------------------------------------------------------- Ollama
def _check_url(url: str) -> str:
    """An http(s) address, with ``localhost`` written as 127.0.0.1: Ollama listens on IPv4 only, and on Windows
    each failed try of localhost's IPv6 address costs about 2 s (a worker's status took 11 s that way)."""
    parts = urllib.parse.urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise AIError(f"{url!r} isn't an http:// address")
    if (parts.hostname or "").lower() == "localhost":
        parts = parts._replace(netloc=parts.netloc.lower().replace("localhost", "127.0.0.1", 1))
    return urllib.parse.urlunparse(parts).rstrip("/")


class Ollama:
    """A small client for an Ollama server (``/api/...``)."""

    def __init__(self, url: str = "http://127.0.0.1:11434", timeout: float = 300.0):
        self.url = _check_url(url)
        self.timeout = timeout
        self._vision: list[str] | None = None

    def call(self, path: str, body: dict | None = None, timeout: float | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.url + path, data=data,  # noqa: S310 (http(s) only, see _check_url)
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:  # noqa: S310 (checked above)
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            reason = getattr(exc, "reason", exc)
            raise AIError(f"Ollama isn't answering at {self.url} ({reason})") from None
        except ValueError:
            raise AIError(f"Ollama at {self.url} sent something that isn't JSON") from None

    def version(self, timeout: float = 3.0) -> str:
        return str(self.call("/api/version", timeout=timeout).get("version", ""))

    def models(self, timeout: float = 5.0) -> list[str]:
        return [m.get("name", "") for m in self.call("/api/tags", timeout=timeout).get("models", [])]

    def forget_models(self) -> None:
        """Read the model list again next time (models may have been pulled or removed)."""
        self._vision = None

    def vision_models(self, timeout: float = 5.0) -> list[str]:
        """Installed models that read images (Ollama's ``capabilities`` include ``vision``)."""
        if self._vision is None:
            found = []
            for name in self.models(timeout):
                try:
                    caps = self.call("/api/show", {"model": name}, timeout=timeout).get("capabilities") or []
                except (AIError, urllib.error.HTTPError):
                    continue
                if "vision" in caps:
                    found.append(name)
            self._vision = found
        return list(self._vision)

    def pick_model(self, wanted: str = "") -> str:
        have = self.vision_models()
        if wanted and wanted in have:
            return wanted
        for m in PREFERRED_MODELS:
            if m in have:
                return m
        if have:
            return have[0]
        raise NoModel(f"Ollama at {self.url} has no model that reads images (try `ollama pull {PREFERRED_MODELS[0]}`)")

    def label(self, req: LabelRequest) -> LabelProposal:
        model = self.pick_model(req.model)
        img = base64.b64encode(req.image_png).decode("ascii")
        t0 = time.perf_counter()
        for mode in ("schema", "prompt"):
            body = {"model": model, "stream": False, "think": False, "keep_alive": "5m",
                    "options": {"temperature": 0, "num_ctx": 8192, "num_predict": MAX_ANSWER_TOKENS},
                    "messages": [{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": prompt_for(req, mode == "prompt"), "images": [img]}]}
            if mode == "schema":
                body["format"] = SCHEMA
            try:
                r = self.call("/api/chat", body)
            except urllib.error.HTTPError as exc:
                detail = exc.read()[:300].decode("utf-8", "replace")
                if mode == "schema" and exc.code == 501 and "structured output" in detail:
                    continue  # this model can't be held to a schema here: ask for the JSON in the prompt
                raise AIError(f"{model} refused the request (HTTP {exc.code}: {detail.strip()})") from None
            answer = parse_json((r.get("message") or {}).get("content") or "")
            p = LabelProposal(**clean(answer))
            p.model, p.seconds, p.json_mode = model, round(time.perf_counter() - t0, 1), mode
            return p
        raise AIError(f"{model} gave no answer")  # not reached


def figure_request(doc, figure, model: str = "") -> LabelRequest:
    """The request for one boxed figure of an open :class:`figlift.pdf.document.PdfDocument`: its crop, its
    caption (the one stored on the figure, else read from the PDF) and the PDF text inside the box."""
    box = tuple(figure.rect.to_list())
    caption = figure.caption or ""
    if not caption:
        try:
            caption = doc.caption_for(figure.page, box)
        except Exception:  # a caption is a help, never required
            caption = ""
    try:
        inside = doc.text_in(figure.page, box)
    except Exception:
        inside = ""
    return LabelRequest(image_png=doc.render_png(figure.page, box), caption=caption[:MAX_TEXT],
                        text_in_box=inside[:MAX_TEXT], model=model)
