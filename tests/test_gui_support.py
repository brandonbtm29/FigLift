"""Helpers for the GUI tests: a PDF with a plot whose tick and data positions on the page are known.

Imported by the other ``test_gui_*`` modules (``from test_gui_support import make_figure_pdf``).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

CAPTION = "Figure 3. Tensile stress versus strain for two gels."
SERIES = {
    "A": [(5.0, 20.0), (15.0, 40.0), (25.0, 60.0), (35.0, 80.0), (45.0, 100.0)],
    "B": [(10.0, 70.0), (20.0, 60.0), (30.0, 50.0), (40.0, 40.0)],
}


def make_figure_pdf(path: Path) -> dict:
    """Two pages: text on page 1, a scatter plot with a caption on page 2.

    Returns page positions (points, origin top-left) of ticks, data points and the figure area.
    """
    matplotlib.rcParams["pdf.fonttype"] = 42  # real text in the PDF (tick labels, caption)
    w_in, h_in = 6.0, 4.5
    H = h_in * 72
    truth: dict = {"page": 1, "page_size": (w_in * 72, H)}
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(w_in, h_in), dpi=72)
        fig.text(0.1, 0.8, "Introduction", fontsize=16)
        fig.text(0.1, 0.7, "This page has text only. The figure is on the next page.", fontsize=10)
        pdf.savefig(fig)
        plt.close(fig)

        fig = plt.figure(figsize=(w_in, h_in), dpi=72)
        ax = fig.add_axes((0.14, 0.25, 0.8, 0.68))
        for name, pts in SERIES.items():
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o" if name == "A" else "s", label=name)
        ax.set_xlim(0, 50)
        ax.set_ylim(0, 120)
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.set_yticks([0, 20, 40, 60, 80, 100, 120])
        ax.set_xlabel("Strain (%)")
        ax.set_ylabel("Stress (kPa)")
        fig.text(0.14, 0.05, CAPTION, fontsize=9)

        def page(x, y):
            dx, dy = ax.transData.transform((x, y))
            return (float(dx), float(H - dy))

        truth["x_ticks"] = {v: page(v, 0) for v in (0, 10, 20, 30, 40, 50)}
        truth["y_ticks"] = {v: page(0, v) for v in (0, 20, 40, 60, 80, 100, 120)}
        truth["series"] = {name: [(x, y, *page(x, y)) for x, y in pts] for name, pts in SERIES.items()}
        x0, y1 = page(0, 0)
        x1, y0 = page(50, 120)
        truth["axes_box"] = (x0, y0, x1, y1)
        truth["figure_box"] = (x0 - 45, y0 - 10, x1 + 10, y1 + 40)  # with the tick labels
        pdf.savefig(fig)
        plt.close(fig)
    return truth


def test_helper_pdf_has_text(tmp_path):
    from figlift.pdf.document import PdfDocument

    truth = make_figure_pdf(tmp_path / "paper.pdf")
    with PdfDocument(tmp_path / "paper.pdf") as doc:
        assert doc.page_count == 2
        assert "Figure 3" in doc.text_in(1, (0, 0, *truth["page_size"]))


class DialogRecorder:
    """Stands in for QMessageBox's static functions: records each call and answers `answer`."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []
        self.answer = None  # None: the dialog's default button

    def install(self, monkeypatch):
        from PySide6.QtWidgets import QMessageBox

        def make(kind):
            def fake(parent, title, text, buttons=None, default=None):
                self.calls.append((kind, text))
                if self.answer is not None:
                    return self.answer
                if default is not None and default != QMessageBox.StandardButton.NoButton:
                    return default
                return QMessageBox.StandardButton.Ok
            return fake

        for kind in ("question", "warning", "information", "critical"):
            monkeypatch.setattr(QMessageBox, kind, staticmethod(make(kind)))
        monkeypatch.setattr(QMessageBox, "about", staticmethod(lambda *a: self.calls.append(("about", a[2]))))
        return self

    def kinds(self) -> list[str]:
        return [k for k, _ in self.calls]
