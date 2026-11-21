"""Read-only access to a PDF with PyMuPDF: page sizes, rendering, text near a figure, DOI.

Everything here uses PDF page coordinates in points, origin top-left (PyMuPDF's convention), the same
space as the data model. FigLift never writes to the PDF.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]+)", re.I)
CAPTION_RE = re.compile(r"^\s*(fig\.?|figure)\s*\d+", re.I)


@dataclass
class RenderedImage:
    """RGB pixels of a rendered page area. `scale` = pixels per point."""

    samples: bytes
    width: int
    height: int
    stride: int
    scale: float
    origin: tuple[float, float]  # page coordinates of the image's top-left pixel


class PdfDocument:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._doc = pymupdf.open(str(self.path))

    def close(self) -> None:
        self._doc.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ pages
    @property
    def page_count(self) -> int:
        return self._doc.page_count

    def page_size(self, page: int) -> tuple[float, float]:
        r = self._doc[page].rect
        return (r.width, r.height)

    def render(self, page: int, scale: float = 2.0,
               clip: tuple[float, float, float, float] | None = None) -> RenderedImage:
        """Render `page` (or the `clip` rectangle x0, y0, x1, y1 of it) at `scale` pixels per point."""
        pg = self._doc[page]
        rect = pymupdf.Rect(*clip) & pg.rect if clip else pg.rect
        pix = pg.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=rect, alpha=False)
        # the pixmap covers `rect` rounded out to whole pixels: its true origin is (pix.x, pix.y) / scale,
        # not rect's corner (up to one pixel off, which would shift what the user clicks on)
        return RenderedImage(bytes(pix.samples), pix.width, pix.height, pix.stride, scale,
                             (pix.x / scale, pix.y / scale))

    def render_png(self, page: int, clip: tuple[float, float, float, float], long_edge: int = 1100,
                   pad: float = 4.0, max_scale: float = 6.0) -> bytes:
        """PNG of the `clip` rectangle (plus `pad` points around it), its long edge about `long_edge`
        pixels: what the AI labeler is shown (``figlift.ai``)."""
        pg = self._doc[page]
        x0, y0, x1, y1 = clip
        rect = pymupdf.Rect(x0 - pad, y0 - pad, x1 + pad, y1 + pad) & pg.rect
        side = max(rect.width, rect.height, 1.0)
        scale = max(0.5, min(max_scale, long_edge / side))
        return pg.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=rect, alpha=False).tobytes("png")

    # ------------------------------------------------------------------ text
    # PyMuPDF's text extraction works in the *unrotated* page space, while page.rect, rendering and
    # FigLift's model use the page as displayed. On a rotated page (/Rotate 90, common for landscape
    # figures) text positions are mapped with the page's rotation_matrix (identity when not rotated).
    def text_in(self, page: int, rect: tuple[float, float, float, float]) -> str:
        """Text inside a rectangle, in reading order."""
        pg = self._doc[page]
        return pg.get_text("text", clip=pymupdf.Rect(*rect) * pg.derotation_matrix).strip()

    def words_in(self, page: int, rect: tuple[float, float, float, float]) -> list[tuple[float, float, float, float, str]]:
        """Words (x0, y0, x1, y1, text) inside a rectangle; vector figures carry tick labels as real text."""
        pg = self._doc[page]
        r, m = pymupdf.Rect(*rect), pg.rotation_matrix
        out = []
        for w in pg.get_text("words"):
            wr = pymupdf.Rect(w[:4]) * m
            if wr.intersects(r):
                out.append((wr.x0, wr.y0, wr.x1, wr.y1, w[4]))
        return out

    def caption_for(self, page: int, rect: tuple[float, float, float, float]) -> str:
        """The caption ("Figure N. ...") of the figure in a box, as one line of text; "" if none.

        Captions are told from body text that merely mentions a figure ("Fig. 1 shows ...") by their
        label: "Fig. N" / "Figure N" followed by ".", ":", "|" or a capitalised description, printed bold
        or in another font or size than the body text, or starting a paragraph (see `_captions`). The
        caption of the figure holding the box wins: the nearest one below the figure (a panel box inside
        a bigger picture uses the whole picture), with no body text in between, in the same column; else
        the nearest above; else one beside it.
        """
        pg = self._doc[page]
        caps = _captions(pg)
        if not caps:
            return ""
        x0, y0, x1, y1 = rect
        ex0, ey0, ex1, ey1 = _figure_extent(pg, rect)
        lines = _visual_lines(pg)
        body = _body_style(lines)

        def body_between(top: float, bottom: float) -> bool:
            for ln in lines:
                if ln.style == body and top + 1 < ln.cy < bottom - 1 and \
                        min(ln.x1, x1) - max(ln.x0, x0) > 0.3 * min(ln.x1 - ln.x0, x1 - x0):
                    return True
            return False

        below, above, beside = [], [], []
        for cap in caps:
            overlap = max(min(cx1, x1) - max(cx0, x0) for cx0, _, cx1, _ in cap.parts)
            if overlap < 0.3 * min(min(cx1 - cx0 for cx0, _, cx1, _ in cap.parts), x1 - x0):
                continue                     # not in the figure's column
            if cap.y0 >= ey1 - 5:
                if not body_between(ey1, cap.y0):
                    below.append((cap.y0 - ey1, cap.text))
            elif cap.y1 <= ey0 + 5:
                if not body_between(cap.y1, ey0):
                    above.append((ey0 - cap.y1, cap.text))
            else:
                beside.append((abs(cap.y0 - y0), cap.text))
        for group in (below, above, beside):
            if group:
                return min(group)[1]
        return ""

    def doi(self) -> str:
        """DOI from the metadata, else the first one printed on the first two pages."""
        meta = self._doc.metadata or {}
        for key in ("doi", "subject", "keywords", "title"):
            m = DOI_RE.search(str(meta.get(key) or ""))
            if m:
                return m.group(1).rstrip(".,;)")
        for i in range(min(2, self.page_count)):
            m = DOI_RE.search(self._doc[i].get_text("text"))
            if m:
                return m.group(1).rstrip(".,;)")
        return ""

    def title(self) -> str:
        return str((self._doc.metadata or {}).get("title") or "").strip()


# ---------------------------------------------------------------------- captions
_CAPTION_START = re.compile(r"^\s*(?P<label>(?:fig(?:ure)?|FIG(?:URE)?)\.?\s*S?\d+[A-Za-z]?)"
                            r"(?P<sep>\s*[.:|]|\s+(?=[A-Z(\[]))", re.I)
_BOLD_FONT = re.compile(r"bold|black|heavy|smbd|semi|demi|bd\b", re.I)
_SOFT_HYPHEN = "\u00ad"


@dataclass
class _Line:
    """One printed line of text (fragments split off by superscripts joined back), page coordinates."""

    x0: float
    y0: float
    x1: float
    y1: float
    spans: list                      # [(text, font, size, bold, x0, x1)] left to right

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def text(self) -> str:
        out = ""
        prev_x1 = None
        for t, _f, size, _b, sx0, sx1 in self.spans:
            gap = prev_x1 is not None and sx0 - prev_x1 > 0.15 * size
            if gap and not out.endswith(" ") and not t.startswith(" "):
                out += " "
            out += t
            prev_x1 = sx1
        return out

    @property
    def size(self) -> float:
        """The size most of the characters are printed in."""
        sizes: dict[float, int] = {}
        for t, _f, s, _b, _x0, _x1 in self.spans:
            sizes[round(s, 1)] = sizes.get(round(s, 1), 0) + len(t.strip())
        return max(sizes, key=sizes.get) if sizes else 0.0

    @property
    def style(self) -> tuple[str, float]:
        """(font, size) most of the characters are printed in."""
        styles: dict[tuple[str, float], int] = {}
        for t, f, s, _b, _x0, _x1 in self.spans:
            key = (f, round(s, 1))
            styles[key] = styles.get(key, 0) + len(t.strip())
        return max(styles, key=styles.get) if styles else ("", 0.0)


def _visual_lines(pg) -> list[_Line]:
    """Every horizontal text line on the page in displayed coordinates. A superscript or a symbol in
    another font can end up in a block of its own: pieces side by side on one baseline are joined."""
    m = pg.rotation_matrix
    raw: list[_Line] = []
    for b in pg.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        for ln in b["lines"]:
            d = pymupdf.Point(ln["dir"]) * pymupdf.Matrix(m.a, m.b, m.c, m.d, 0, 0)
            if abs(d.y) > 0.2 * max(abs(d.x), 1e-9) or d.x <= 0:
                continue                 # vertical text (axis titles)
            spans = []
            for s in ln["spans"]:
                if not s["text"]:
                    continue
                r = pymupdf.Rect(s["bbox"]) * m
                bold = bool(s["flags"] & 16) or bool(_BOLD_FONT.search(s["font"]))
                spans.append((s["text"], s["font"], float(s["size"]), bold, r.x0, r.x1))
            if not spans:
                continue
            r = pymupdf.Rect(ln["bbox"]) * m
            raw.append(_Line(r.x0, r.y0, r.x1, r.y1, sorted(spans, key=lambda t: t[4])))
    raw.sort(key=lambda a: (round(a.cy), a.x0))
    out: list[_Line] = []
    for a in sorted(raw, key=lambda q: q.x0):
        for b in out:
            ov = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ov > 0.5 * min(a.h, b.h) and -1.0 < a.x0 - b.x1 < 3.0:
                b.spans += a.spans
                b.x1 = max(b.x1, a.x1)
                b.y0, b.y1 = min(a.y0, b.y0), max(a.y1, b.y1)
                break
        else:
            out.append(_Line(a.x0, a.y0, a.x1, a.y1, list(a.spans)))
    out.sort(key=lambda q: (q.y0, q.x0))
    return out


def _body_style(lines: list[_Line]) -> tuple[str, float]:
    """The (font, size) most of the page's text is printed in."""
    count: dict[tuple[str, float], int] = {}
    for ln in lines:
        for t, f, s, _b, _x0, _x1 in ln.spans:
            count[(f, round(s, 1))] = count.get((f, round(s, 1)), 0) + len(t.strip())
    return max(count, key=count.get) if count else ("", 0.0)


@dataclass
class _Caption:
    text: str
    parts: list                      # column pieces: (x0, y0, x1, y1)
    y0: float
    y1: float


def _join_lines(texts: list[str]) -> str:
    """Lines of a paragraph as one string: soft hyphens removed, words broken at a line end joined
    ("poly-" + "mer" -> "polymer"), compound words keep their hyphen ("PFOA-" + "free" stays)."""
    out = ""
    for t in texts:
        t = " ".join(t.split())
        if not t:
            continue
        if not out:
            out = t
        elif out.endswith(_SOFT_HYPHEN):
            out = out[:-1] + t
        elif out.endswith(("-", "\u2010")) and len(out) > 1:
            if out[-2].islower() and t[0].islower():
                out = out[:-1] + t
            else:
                out += t
        elif out.endswith(("\u2013", "/")):       # "Brunauer–Emmett–" + "Teller", "and/" + "or"
            out += t
        else:
            out += " " + t
    return " ".join(out.replace(_SOFT_HYPHEN, "").split())


def _captions(pg) -> list[_Caption]:
    """Figure captions on a page (see PdfDocument.caption_for)."""
    lines = _visual_lines(pg)
    body = _body_style(lines)
    caps: list[_Caption] = []
    starts = set()
    for i, ln in enumerate(lines):
        m = _CAPTION_START.match(ln.text)
        if not m:
            continue
        # the spans holding the label ("Fig. 2" may be one span or "Fig." + " " + "2.")
        need, covering = len(m.group("label").replace(" ", "")), []
        for sp in ln.spans:
            if need <= 0:
                break
            if sp[0].strip():
                covering.append(sp)
                need -= len(sp[0].replace(" ", ""))
        label_bold = bool(covering) and all(sp[3] for sp in covering)
        other_style = ln.style != body and (ln.style[0] != body[0] or abs(ln.style[1] - body[1]) >= 0.4)
        sep = m.group("sep").strip()
        above = [o for o in lines[:i] if 0 <= ln.y0 - o.y1 < 0.8 * ln.h and
                 min(o.x1, ln.x1) - max(o.x0, ln.x0) > 0.3 * (ln.x1 - ln.x0) and abs(o.size - ln.size) < 0.4]
        if label_bold or other_style or (sep in (".", ":", "|") and not above):
            starts.add(i)
    for i in sorted(starts):
        start = lines[i]
        size = start.size
        col = [start.x0, start.x1]
        texts = [start.text]
        parts = []
        top = start.y0
        cur = start
        bottom = cur.y1

        def next_line(cur: _Line, col, size: float = size) -> int | None:
            best = None
            for k, o in enumerate(lines):
                if k in starts or o is cur or o.y0 < cur.y0 + 0.5 * cur.h:
                    continue
                if not (o.y0 - cur.y1 < 0.8 * max(cur.h, o.h) and abs(o.size - size) < 0.6):
                    continue
                if not (col[0] - 3 <= o.x0 <= col[0] + 30 and o.x1 <= col[1] + 40):
                    continue
                if best is None or o.y0 < lines[best].y0:
                    best = k
            return best

        while True:
            k = next_line(cur, col)
            if k is None:
                break
            cur = lines[k]
            col[1] = max(col[1], cur.x1)
            texts.append(cur.text)
            bottom = cur.y1
        parts.append((col[0], top, col[1], bottom))
        # a caption printed across two columns (Nature): it goes on at the top of the next column
        if start.style != body:
            for k, o in enumerate(lines):
                if k in starts or o.x0 <= col[1] + 3 or abs(o.y0 - start.y0) > 2 or abs(o.size - size) > 0.3 \
                        or o.style == body:
                    continue
                cont, ccol, ctop = [o.text], [o.x0, o.x1], o.y0
                cur = o
                while True:
                    k2 = next_line(cur, ccol)
                    if k2 is None:
                        break
                    cur = lines[k2]
                    ccol[1] = max(ccol[1], cur.x1)
                    cont.append(cur.text)
                texts += cont
                parts.append((ccol[0], ctop, ccol[1], cur.y1))
                bottom = max(bottom, cur.y1)
                break
        caps.append(_Caption(_join_lines(texts), parts, top, bottom))
    return caps


def _figure_extent(pg, rect) -> tuple[float, float, float, float]:
    """The box, grown to the pictures it lies on (a panel of a multi-panel image is the whole image)."""
    x0, y0, x1, y1 = rect
    m = pg.rotation_matrix
    page_h = pg.rect.height
    for info in pg.get_image_info():
        r = pymupdf.Rect(info["bbox"]) * m
        if r.is_empty or r.height > 0.9 * page_h:
            continue
        ov_w = min(r.x1, rect[2]) - max(r.x0, rect[0])
        ov_h = min(r.y1, rect[3]) - max(r.y0, rect[1])
        if ov_w > 0.5 * (rect[2] - rect[0]) and ov_h > 0.5 * (rect[3] - rect[1]):
            x0, y0, x1, y1 = min(x0, r.x0), min(y0, r.y0), max(x1, r.x1), max(y1, r.y1)
    return (x0, y0, x1, y1)


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
