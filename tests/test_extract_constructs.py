"""Drawing constructs seen in real papers' vector figures, rebuilt with PyMuPDF in the test.

Each PDF here mimics how a plotting program writes one thing (no publisher PDFs are used):

* Excel error bars: the upper and the lower half of each bar are separate paths that start at the
  marker's centre, with caps at their far ends; a zero x-error still writes 0.2 pt bars with caps;
* Mathematica tick marks and frame lines drawn as thin filled rectangles, and dotted lines drawn as a
  row of tiny filled squares;
* Nature-style "outlined strokes": every line is a thin filled outline instead of a stroked path, and
  open symbols are filled rings.
"""

from __future__ import annotations

import math

import numpy as np
import pymupdf
import pytest

from figlift.extract.base import LINE, MARKERS
from figlift.extract.vector import find_series
from figlift.pdf.document import PdfDocument

GREY = (0x59 / 255, 0x59 / 255, 0x59 / 255)
ORANGE = (0xE4 / 255, 0x6C / 255, 0x0A / 255)
BLUE = (0x4F / 255, 0x81 / 255, 0xBD / 255)
BLACK = (0, 0, 0)

FRAME = (60.0, 30.0, 280.0, 170.0)     # plot area (x0, y0, x1, y1), page points


def _frame(page, ticks: str = "lines") -> None:
    """Axes frame with tick marks: stroked lines (Excel) or thin filled rectangles (Mathematica)."""
    x0, y0, x1, y1 = FRAME
    sh = page.new_shape()
    if ticks == "lines":
        sh.draw_rect(pymupdf.Rect(*FRAME))
        sh.finish(color=BLACK, width=0.6)
        for k in range(6):
            x = x0 + k * (x1 - x0) / 5
            sh.draw_line((x, y1), (x, y1 + 2))
            sh.finish(color=BLACK, width=0.46, closePath=False)
            y = y1 - k * (y1 - y0) / 5
            sh.draw_line((x0 - 2, y), (x0, y))
            sh.finish(color=BLACK, width=0.46, closePath=False)
    else:
        t = 0.75
        for r in ((x0, y1 - t / 2, x1, y1 + t / 2), (x0, y0 - t / 2, x1, y0 + t / 2),
                  (x0 - t / 2, y0, x0 + t / 2, y1), (x1 - t / 2, y0, x1 + t / 2, y1)):
            sh.draw_rect(pymupdf.Rect(*r))
            sh.finish(fill=(0.34, 0.34, 0.34), color=None)
        for k in range(21):          # major and minor ticks, inside the frame, on all four sides
            ln = 1.6 if k % 5 == 0 else 1.0
            x = x0 + k * (x1 - x0) / 20
            y = y1 - k * (y1 - y0) / 20
            for r in ((x - t / 2, y1 - ln, x + t / 2, y1), (x - t / 2, y0, x + t / 2, y0 + ln),
                      (x0, y - t / 2, x0 + ln, y + t / 2), (x1 - ln, y - t / 2, x1, y + t / 2)):
                sh.draw_rect(pymupdf.Rect(*r))
                sh.finish(fill=(0.34, 0.34, 0.34), color=None)
    sh.commit()


def _excel_error_bars(sh, cx: float, cy: float, err: float, cap: float = 2.8) -> None:
    """Excel's error bars: two halves from the centre outwards, caps at the far ends, and a zero
    x-error drawn as two 0.2 pt halves with vertical caps."""
    for d in (err, -err):
        sh.draw_line((cx, cy), (cx, cy + d))
        sh.finish(color=GREY, width=0.46, closePath=False)
    for d in (err, -err):
        sh.draw_line((cx - cap / 2, cy + d), (cx + cap / 2, cy + d))
        sh.finish(color=GREY, width=0.46, closePath=False)
    for d in (-0.2, 0.2):
        sh.draw_line((cx, cy), (cx + d, cy))
        sh.finish(color=GREY, width=0.46, closePath=False)
    for d in (-0.2, 0.2):
        sh.draw_line((cx + d, cy - 1.45), (cx + d, cy + 1.45))
        sh.finish(color=GREY, width=0.46, closePath=False)


def _excel_pdf(path, series) -> None:
    """series: [(colour, symbol "circle"/"square", [(cx, cy, err), ...])]; bars first, then symbols."""
    doc = pymupdf.open()
    page = doc.new_page(width=320, height=200)
    _frame(page)
    sh = page.new_shape()
    for _color, _sym, pts in series:
        for cx, cy, err in pts:
            _excel_error_bars(sh, cx, cy, err)
    for color, sym, pts in series:
        for cx, cy, _err in pts:
            if sym == "circle":
                sh.draw_circle((cx, cy), 2.2)
            else:
                sh.draw_rect(pymupdf.Rect(cx - 2.15, cy - 2.15, cx + 2.15, cy + 2.15))
            sh.finish(fill=color, color=None)
    sh.commit()
    doc.save(str(path))
    doc.close()


def _run(path, rect=None):
    with PdfDocument(path) as doc:
        if rect is None:
            w, h = doc.page_size(0)
            rect = (0, 0, w, h)
        return find_series(doc, 0, rect)


def test_excel_error_bars_starting_at_the_marker_keep_the_markers(tmp_path):
    """Militao 2023 Fig. 2 / 7a: the bars start at each marker's centre, so the marker centres are bar
    ends; every marker used to be thrown away as an error-bar cap (and tiny bars came back as a grey
    line)."""
    orange = [(70 + 25 * k, 150 - 14 * k, 3 + k) for k in range(8)]
    orange[0] = (70, 150, 0.1)                     # a near-zero error: 0.1 pt halves
    blue = [(75 + 25 * k, 120 - 9 * k, 4.0) for k in range(8)]
    _excel_pdf(tmp_path / "excel.pdf", [(ORANGE, "circle", orange), (BLUE, "square", blue)])
    cands = _run(tmp_path / "excel.pdf")
    assert len(cands) == 2, [(c.name, c.kind, len(c.points)) for c in cands]
    by_color = {c.color: c for c in cands}
    for color, sym, pts in (("#E46C0A", "circle", orange), ("#4F81BD", "square", blue)):
        c = by_color[color]
        assert c.kind == MARKERS and c.marker == sym
        assert np.allclose(sorted(c.points), sorted((x, y) for x, y, _ in pts), atol=0.01)
        assert f"error bars read on {len(pts)} points" in c.notes
        # each half starts at the symbol's centre: its far end is the bar's end, also for the 0.1 pt halves
        for (x, y), e, (_, _, err) in zip(c.points, c.errors, sorted(pts)):
            assert e.x == [] and sorted(q[1] for q in e.y) == pytest.approx([y - err, y + err], abs=0.01)
            assert all(q[0] == pytest.approx(x, abs=0.01) for q in e.y)


def test_matplotlib_style_caps_are_still_dropped(tmp_path):
    """Bars through the centre with "_" caps drawn as symbols at the far ends: the caps are not data."""
    doc = pymupdf.open()
    page = doc.new_page(width=320, height=200)
    _frame(page)
    sh = page.new_shape()
    pts = [(80 + 30 * k, 140 - 12 * k) for k in range(6)]
    for cx, cy in pts:
        sh.draw_line((cx, cy + 6), (cx, cy - 6))
        sh.finish(color=(0.17, 0.63, 0.17), width=1.5, closePath=False)
        for d in (6, -6):
            sh.draw_line((cx - 3, cy + d), (cx + 3, cy + d))
            sh.finish(color=(0.17, 0.63, 0.17), fill=(0.17, 0.63, 0.17), width=1.0, closePath=False)
    for cx, cy in pts:
        sh.draw_circle((cx, cy), 3)
        sh.finish(color=(0.17, 0.63, 0.17), fill=(0.17, 0.63, 0.17), width=1.0)
    sh.commit()
    doc.save(str(tmp_path / "mpl.pdf"))
    doc.close()
    cands = _run(tmp_path / "mpl.pdf")
    assert len(cands) == 1
    assert cands[0].kind == MARKERS and np.allclose(sorted(cands[0].points), pts, atol=0.01)


# ---------------------------------------------------------------------- tick marks and dotted lines
def test_filled_rectangle_ticks_are_not_markers(tmp_path):
    """Singh 2024 (Mathematica): frame and tick marks are thin filled rectangles, inside the frame on all
    four sides; they came back as "Grey square markers"."""
    doc = pymupdf.open()
    page = doc.new_page(width=320, height=200)
    _frame(page, ticks="rects")
    sh = page.new_shape()
    xs = np.linspace(FRAME[0] + 2, FRAME[2] - 2, 40)
    sh.draw_polyline([(x, 150 - 0.4 * (x - 60)) for x in xs])
    sh.finish(color=(1, 0, 0), width=0.95, closePath=False)
    sh.commit()
    doc.save(str(tmp_path / "ticks.pdf"))
    doc.close()
    cands = _run(tmp_path / "ticks.pdf")
    assert [(c.kind, c.color) for c in cands] == [(LINE, "#FF0000")]
    assert len(cands[0].points) == 40


def _dots(sh, pts, size, color):
    """A dotted line drawn the Mathematica way: one path of tiny rotated squares along the polyline,
    the first dot at the start, then the rest from the far end backwards."""
    p = np.asarray(pts, dtype=float)
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    s = np.arange(0.0, cum[-1], 2 * size)            # one dot every two dot sizes along the line
    centres = list(zip(np.interp(s, cum, p[:, 0]), np.interp(s, cum, p[:, 1])))
    centres = centres[:1] + centres[1:][::-1]
    r = size / 2
    for cx, cy in centres:
        quad = [(cx - r, cy - 0.1), (cx + 0.1, cy - r), (cx + r, cy + 0.1), (cx - 0.1, cy + r)]
        sh.draw_polyline(quad + quad[:1])
    sh.finish(fill=color, color=None)
    return centres


def _plus(sh, cx, cy, color, arm=2.0, t=0.5):
    sh.draw_rect(pymupdf.Rect(cx - arm, cy - t, cx + arm, cy + t))
    sh.draw_rect(pymupdf.Rect(cx - t, cy - arm, cx + t, cy + arm))
    sh.finish(fill=color, color=None)


def test_dotted_line_drawn_as_dots_is_one_line(tmp_path):
    """Singh 2024 Fig. 7: dotted lines drawn as hundreds of separate dots came back as "diamond
    markers"; the "+" symbols (two filled bars) were mixed into them."""
    # the first stretch runs up the y axis (x = 0 and 0.05 in Singh's Fig. 7): its dots sit on the axis line
    data = [(60.0, 165.0), (61.5, 60.0), (110.0, 120.0), (160.0, 125.0), (200.0, 110.0), (270.0, 130.0)]
    curve = [(x, 40 + 0.0012 * (x - 165) ** 2) for x in np.linspace(65, 275, 60)]
    doc = pymupdf.open()
    page = doc.new_page(width=320, height=200)
    _frame(page, ticks="rects")
    sh = page.new_shape()
    _dots(sh, data, 0.9, (1, 0, 0))
    for cx, cy in data:
        _plus(sh, cx, cy, (1, 0, 0))
    _dots(sh, curve, 0.9, (0, 0, 1))          # a dotted curve without symbols
    _dots(sh, [(60.0, 160.0), (60.0, 100.0), (120.0, 90.0)], 0.9, (0, 0.5, 0))   # up the y axis first
    sh.commit()
    doc.save(str(tmp_path / "dots.pdf"))
    doc.close()
    cands = _run(tmp_path / "dots.pdf")
    kinds = sorted((c.color, c.kind) for c in cands)
    assert kinds == [("#0000FF", LINE), ("#008000", LINE), ("#FF0000", MARKERS)], [c.name for c in cands]
    on_axis = np.asarray(next(c for c in cands if c.color == "#008000").points)
    assert np.allclose(on_axis[np.argmax(on_axis[:, 1])], (60.0, 160.0), atol=0.05)   # its dots are not ticks
    plus = next(c for c in cands if c.kind == MARKERS)
    assert plus.marker == "plus" and np.allclose(sorted(plus.points), sorted(data), atol=0.01)
    assert "joined by a line" in plus.notes                 # the dotted line through the symbols
    dotted = next(c for c in cands if c.kind == LINE)
    assert "dotted" in dotted.notes and dotted.name == "Blue dotted line"
    pts = np.asarray(dotted.points)
    assert abs(pts[:, 0].min() - 65) < 0.5 and abs(pts[:, 0].max() - 275) < 2.0   # last dot within a spacing
    assert np.max(np.abs(pts[:, 1] - (40 + 0.0012 * (pts[:, 0] - 165) ** 2))) < 0.2


# ---------------------------------------------------------------------- outlined strokes
H = 200.0          # page height of the raw-operator PDFs (PDF space is y-up)


def _raw_pdf(path, ops: list[str], texts=()) -> None:
    """A one-page PDF whose drawing is exactly `ops` (PDF operators, y up), plus `texts`: (x, y, text)
    with (x, y) the centre of the text in page points (y down)."""
    doc = pymupdf.open()
    page = doc.new_page(width=320, height=H)
    sh = page.new_shape()
    sh.draw_line((0, 0), (1, 1))
    sh.finish(color=(1, 1, 1))
    sh.commit()
    doc.update_stream(page.get_contents()[0], "\n".join(ops).encode())
    for cx, cy, text in texts:
        w = pymupdf.get_text_length(text, fontname="helv", fontsize=7)
        page.insert_text((cx - w / 2, cy + 2.5), text, fontname="helv", fontsize=7)
    doc.save(str(path))
    doc.close()


def _path_ops(poly, close=True) -> str:
    out = [f"{poly[0][0]:.4f} {H - poly[0][1]:.4f} m"]
    out += [f"{x:.4f} {H - y:.4f} l" for x, y in poly[1:]]
    return " ".join(out) + (" h" if close else "")


def _ribbon(pts, w: float, cap_steps: int = 8) -> list[tuple[float, float]]:
    """The outline of a polyline stroked `w` wide with round caps and mitred joins (what "outline
    stroke" makes of it)."""
    p = np.asarray(pts, dtype=float)
    seg = np.diff(p, axis=0)
    nrm = np.column_stack([-seg[:, 1], seg[:, 0]]) / np.hypot(*seg.T)[:, None]
    vn = np.vstack([nrm[:1], (nrm[:-1] + nrm[1:]) / 2, nrm[-1:]])
    vn /= (vn * np.vstack([nrm[:1], nrm, ])[:len(vn)]).sum(axis=1)[:, None].clip(0.5)
    left, right = p + vn * w / 2, p - vn * w / 2

    def cap(c, n0):
        a0 = math.atan2(n0[1], n0[0])
        return [(c[0] + w / 2 * math.cos(a0 - math.pi * k / cap_steps),
                 c[1] + w / 2 * math.sin(a0 - math.pi * k / cap_steps)) for k in range(1, cap_steps)]

    return (list(map(tuple, left)) + cap(p[-1], vn[-1]) + list(map(tuple, right[::-1]))
            + cap(p[0], -vn[0]))


def _ring(cx, cy, s=3.4, t=0.26) -> list[tuple[float, float]]:
    """A square ring symbol as one subpath (inner square, then the outer one with rounded corners)."""
    a, b = s / 2 - t, s / 2
    inner = [(cx - a, cy - a), (cx + a, cy - a), (cx + a, cy + a), (cx - a, cy + a), (cx - a, cy - a)]
    r = 0.25
    outer = [(cx - a, cy - b), (cx - b + r, cy - b), (cx - b, cy - b + r), (cx - b, cy + b - r),
             (cx - b + r, cy + b), (cx + b - r, cy + b), (cx + b, cy + b - r), (cx + b, cy - b + r),
             (cx + b - r, cy - b), (cx - a, cy - b)]
    return inner + outer + [(cx - a, cy - a)]


def test_outlined_strokes_are_read_as_lines(tmp_path):
    """Alsbaiee 2016 (Nature): every line is a thin filled outline. Segment by segment (Fig. 2a), as one
    long outline (Fig. 1b), or running past the axes under a clip (Fig. 1c); the axes are an L-shaped
    outline and open symbols are filled rings. These gave no series, or lines through both sides of
    the outline."""
    x0, y0, x1, y1 = FRAME
    w = 0.5
    # the last segment is nearly flat: its outline is under 1.5 pt tall, but it is no axis-parallel bar
    seg_series = [(62.0, 165.0), (64.0, 70.0), (80.0, 62.0), (120.0, 58.0), (200.0, 55.0), (276.0, 54.3)]
    xs = np.linspace(65, 270, 120)
    curve = np.column_stack([xs, 150 - 60 * (1 - np.exp(-(xs - 60) / 40)) - 0.002 * (xs - 60) ** 2])
    xr = np.linspace(80, 330, 200)                       # runs past the right edge of the axes
    runaway = np.column_stack([xr, 160 - 0.35 * (xr - 80)])
    rings = [(100.0 + 35 * k, 95.0 - 3 * k) for k in range(5)]
    axes_l = [(x0, y1 + 0.25), (x1, y1 + 0.25), (x1, y1 - 0.25), (x0 + 0.25, y1 - 0.25), (x0 + 0.25, y0),
              (x0 - 0.25, y0), (x0 - 0.25, y1 + 0.25)]
    ops = ["0.137 0.122 0.125 rg", _path_ops(axes_l) + " f"]
    ops.append(f"{0x25 / 255:.6f} {0x5A / 255:.6f} {0xA9 / 255:.6f} rg")
    for a, b in zip(seg_series[:-1], seg_series[1:]):
        ops.append(_path_ops(_ribbon([a, b], w)) + " f")
    ops.append(f"{0x79 / 255:.6f} {0x29 / 255:.6f} {0x83 / 255:.6f} rg")
    ops.append(_path_ops(_ribbon(curve, w)) + " f")
    ops.append(f"q {x0} {H - y1} {x1 - x0} {y1 - y0} re W n "
               f"{0x1A / 255:.6f} {0x98 / 255:.6f} {0x47 / 255:.6f} rg")
    ops.append(_path_ops(_ribbon(runaway, w)) + " f Q")
    ops.append(f"{0x25 / 255:.6f} {0x5A / 255:.6f} {0xA9 / 255:.6f} rg")
    for cx, cy in rings:
        ops.append(_path_ops(_ring(cx, cy)) + " f*")
    _raw_pdf(tmp_path / "outlined.pdf", ops)

    cands = _run(tmp_path / "outlined.pdf")
    lines = {c.color: c for c in cands if c.kind == LINE}
    marks = [c for c in cands if c.kind == MARKERS]
    assert sorted(lines) == ["#1A9847", "#255AA9", "#792983"], [(c.name, c.color) for c in cands]
    # segment by segment: one vertex per data point, on it
    seg = np.asarray(lines["#255AA9"].points)
    assert len(seg) == len(seg_series) and np.allclose(seg, seg_series, atol=0.1)
    # one long outline: the centreline stays on the curve from end to end
    cv = np.asarray(lines["#792983"].points)
    assert np.hypot(*(cv[0] - curve[0])) < 0.15 and np.hypot(*(cv[-1] - curve[-1])) < 0.15
    on_curve = np.interp(cv[:, 0], curve[:, 0], curve[:, 1])
    assert np.max(np.abs(cv[:, 1] - on_curve)) < 0.1
    # under a clip: only the part inside the axes, cut at the edge
    rw = np.asarray(lines["#1A9847"].points)
    assert abs(rw[:, 0].max() - x1) < 0.6 and rw[:, 0].min() == pytest.approx(80, abs=0.15)
    assert np.max(np.abs(rw[:, 1] - (160 - 0.35 * (rw[:, 0] - 80)))) < 0.1
    # ring symbols: squares at their centres
    assert len(marks) == 1 and marks[0].marker == "square"
    assert np.allclose(sorted(marks[0].points), sorted(rings), atol=0.01)


def test_ticks_drawn_as_filled_shapes_give_exact_tick_positions(tmp_path):
    """Alsbaiee 2016: the axes are one L-shaped filled outline (0.5 pt thick), the y ticks are filled
    rectangles 1.48 x 0.5 pt (read as vertical before), and the labels sit a little off their ticks. The
    proposed ticks used to land on the outline's outer edge or on the label centres, 0.2-0.4 pt off."""
    from figlift.extract.axes import propose_calibration

    x0, y0, x1, y1 = FRAME
    t = 0.5
    ops = ["0.137 0.122 0.125 rg",
           _path_ops([(x0 - t / 2, y1 + t / 2), (x1, y1 + t / 2), (x1, y1 - t / 2), (x0 + t / 2, y1 - t / 2),
                      (x0 + t / 2, y0), (x0 - t / 2, y0)]) + " f"]
    xt = [x0 + k * (x1 - x0) / 5 for k in range(6)]
    yt = [y1 - k * (y1 - y0) / 4 for k in range(5)]
    for x in xt:                                   # x ticks: thin filled rectangles below the axis
        ops.append(f"{x - t / 2:.3f} {H - (y1 + 1.8):.3f} {t} 1.8 re f")
    for y in yt:                                   # y ticks: 1.48 x 0.5 rectangles left of the axis
        ops.append(f"{x0 - 1.48:.3f} {H - (y + t / 2):.3f} 1.48 {t} re f")
    texts = [(x + 0.3, y1 + 7, f"{20 * k}") for k, x in enumerate(xt)]
    texts += [(x0 - 9, y - 0.35, f"{0.5 * k:.1f}") for k, y in enumerate(yt)]
    _raw_pdf(tmp_path / "ticks.pdf", ops, texts)
    with PdfDocument(tmp_path / "ticks.pdf") as doc:
        prop = propose_calibration(doc, 0, (20, 10, 300, 195))
    assert prop is not None
    assert len(prop.x_ticks) == 6 and len(prop.y_ticks) == 5
    assert "6 tick marks found" in prop.notes and "5 tick marks found" in prop.notes
    for tk, x in zip(prop.x_ticks, xt):
        assert tk.x == pytest.approx(x, abs=0.01) and tk.y == pytest.approx(y1, abs=0.01)
    for tk, y in zip(prop.y_ticks, yt):
        assert tk.y == pytest.approx(y, abs=0.01) and tk.x == pytest.approx(x0, abs=0.01)


# ---------------------------------------------------------------------- when to trace the image too
def _picture(color=(200, 30, 30), size=(40, 30)) -> pymupdf.Pixmap:
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, *size), False)
    pix.set_rect(pix.irect, color)
    return pix


def test_image_check_says_when_to_trace_the_image_too(tmp_path):
    """Find series used to stop at the drawing's result even when the plot is a picture with a few
    vector annotations on top, or when the symbols are pictures (Alsbaiee 2016)."""
    from figlift.extract.vector import image_check

    x0, y0, x1, y1 = FRAME
    doc = pymupdf.open()
    # 1: a picture of a plot, with a vector frame and an arrow drawn over it
    page = doc.new_page(width=320, height=200)
    page.insert_image(pymupdf.Rect(x0, y0, x1, y1), pixmap=_picture())
    _frame(page)
    sh = page.new_shape()
    sh.draw_line((150, 60), (180, 90))
    sh.finish(color=(0, 0, 0), width=0.5, closePath=False)
    sh.commit()
    # 2: a vector line, its symbols pasted in as tiny pictures
    page = doc.new_page(width=320, height=200)
    _frame(page)
    pts = [(80 + 30 * k, 150 - 15 * k) for k in range(6)]
    sh = page.new_shape()
    sh.draw_polyline(pts)
    sh.finish(color=(0.15, 0.35, 0.66), width=0.5, closePath=False)
    sh.commit()
    for cx, cy in pts:
        page.insert_image(pymupdf.Rect(cx - 1.7, cy - 1.7, cx + 1.7, cy + 1.7),
                          pixmap=_picture(size=(10, 10)))
    # 3: an ordinary vector plot
    page = doc.new_page(width=320, height=200)
    _frame(page)
    sh = page.new_shape()
    sh.draw_polyline(pts)
    sh.finish(color=(0.15, 0.35, 0.66), width=0.5, closePath=False)
    sh.commit()
    doc.save(str(tmp_path / "pictures.pdf"))
    doc.close()
    box = (20, 10, 300, 195)
    with PdfDocument(tmp_path / "pictures.pdf") as d:
        reasons = [image_check(d, k, box, find_series(d, k, box)) for k in range(3)]
        junk_only = find_series(d, 0, box)
    assert reasons[0] == "the plot is partly or wholly a picture"
    assert reasons[1] == "some symbols are pictures"
    assert reasons[2] == ""
    assert all(c.confidence < 0.5 or len(c.points) < 3 for c in junk_only)   # only the arrow, if anything


def test_outlined_frame_ticks_and_inset_are_not_data(tmp_path):
    """Lin 2016: frame lines and ticks are outlined strokes with round ends (the ticks on two sides have
    zero length: just a dot on the frame), and an inset plot's frame is long enough to pass for a grid
    line. Ticks used to come back as square markers mixed with the data, and frame lines as lines."""
    x0, y0, x1, y1 = FRAME
    w = 0.5
    ops = ["0 0 0 rg"]
    for a, b in (((x0, y1), (x1, y1)), ((x0, y0), (x0, y1)), ((x0, y0), (x1, y0)), ((x1, y0), (x1, y1))):
        ops.append(_path_ops(_ribbon([a, b], w)) + " f")
    for k in range(11):
        x = x0 + k * (x1 - x0) / 10
        y = y1 - k * (y1 - y0) / 10
        ln = 3.4 if k % 2 == 0 else 2.0
        ops.append(_path_ops(_ribbon([(x, y1), (x, y1 - ln)], w)) + " f")     # bottom: inward ticks
        ops.append(_path_ops(_ribbon([(x0, y), (x0 + ln, y)], w)) + " f")     # left
        ops.append(_path_ops(_ribbon([(x, y0), (x + 1e-3, y0)], w)) + " f")   # top, right: zero length
        ops.append(_path_ops(_ribbon([(x1, y), (x1, y + 1e-3)], w)) + " f")
    ix0, iy0, ix1, iy1 = 90.0, 40.0, 200.0, 110.0                             # an inset with its own ticks
    for a, b in (((ix0, iy1), (ix1, iy1)), ((ix0, iy0), (ix0, iy1)), ((ix0, iy0), (ix1, iy0)),
                 ((ix1, iy0), (ix1, iy1))):
        ops.append(_path_ops(_ribbon([a, b], 0.35)) + " f")
    for k in range(6):
        ops.append(_path_ops(_ribbon([(ix0 + 20 * k, iy1), (ix0 + 20 * k, iy1 - 2.2)], 0.35)) + " f")
        ops.append(_path_ops(_ribbon([(ix0, iy1 - 12 * k), (ix0 + 2.2, iy1 - 12 * k)], 0.35)) + " f")
    ops.append(_path_ops(_ribbon([(95, 105), (120, 50), (190, 100)], 0.35)) + " f")      # inset curve
    data = [(70.0 + 15 * k, 165 - 0.012 * (15 * k) ** 1.6) for k in range(14)]   # clear of the inset
    for cx, cy in data:                                                       # the data: square symbols
        ops.append(f"{cx - 2:.3f} {H - cy - 2:.3f} 4 4 re f")
    _raw_pdf(tmp_path / "frame.pdf", ops)
    cands = _run(tmp_path / "frame.pdf", (20, 10, 300, 195))
    assert len(cands) == 1, [(c.name, len(c.points)) for c in cands]
    assert cands[0].kind == MARKERS and np.allclose(sorted(cands[0].points), sorted(data), atol=0.01)
