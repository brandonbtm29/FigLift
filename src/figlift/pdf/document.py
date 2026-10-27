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
        """The "Figure N ..." caption closest to a figure box: below it first, then above. "" if none."""
        x0, y0, x1, y1 = rect
        best, best_d = "", float("inf")
        pg = self._doc[page]
        for b in pg.get_text("blocks"):
            if b[6] != 0 or not CAPTION_RE.match(b[4]):
                continue
            bx0, by0, bx1, by1 = pymupdf.Rect(b[:4]) * pg.rotation_matrix
            overlap = min(bx1, x1) - max(bx0, x0)
            if overlap < 0.3 * min(bx1 - bx0, x1 - x0):  # not in the figure's column
                continue
            if y0 - 5 <= by0 <= y1 + 5:
                d = 0.0                      # the box includes the caption, or it starts right below
            elif by0 > y1:
                d = by0 - y1                 # below the figure (the usual place)
            elif by1 < y0:
                d = (y0 - by1) * 1.5         # above it; slightly less likely
            else:
                continue
            if d < best_d:
                best, best_d = " ".join(b[4].split()), d
        return best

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


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
