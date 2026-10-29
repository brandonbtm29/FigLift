"""Figure captions (PdfDocument.caption_for) on page layouts that mimic real papers, made in the test.

Each layout reproduces a case where the caption used to come out wrong: body text starting "Fig. 1
shows ...", the neighbouring figure's caption for a panel box, a caption cut at a superscript, soft hyphens
and broken words left in, and a Nature caption that continues in the next column.
"""

from __future__ import annotations

import os

import pymupdf
import pytest

from figlift.pdf.document import PdfDocument

mpl = pytest.importorskip("matplotlib")
FONTS = os.path.join(mpl.get_data_path(), "fonts", "ttf")
FILES = {"cap": "DejaVuSans.ttf", "capb": "DejaVuSans-Bold.ttf", "body": "DejaVuSerif.ttf"}


def _page(doc):
    page = doc.new_page(width=600, height=800)
    for name, file in FILES.items():
        page.insert_font(fontname=name, fontfile=os.path.join(FONTS, file))
    return page


def _put(page, x, y, parts, size=8.0):
    """Write (text, font[, size, rise]) pieces one after another on the baseline y, starting at x."""
    for part in parts:
        text, font = part[0], part[1]
        s = part[2] if len(part) > 2 else size
        rise = part[3] if len(part) > 3 else 0.0
        page.insert_text((x, y - rise), text, fontname=font, fontsize=s)
        x += pymupdf.Font(fontfile=os.path.join(FONTS, FILES[font])).text_length(text, s)


BODY = ("The coatings were exposed to ultraviolet light for several weeks and their friction was "
        "measured afterwards with a ball on disc tester under the same load in every run so that the "
        "results can be compared directly with each other and with the unexposed reference coating.").split()


def _body(page, x, y, n, first="", width=230, size=9.0):
    """n lines of body text in a column; the first line starts with `first`."""
    words = (first.split() if first else []) + BODY * 4
    k = 0
    for i in range(n):
        line = []
        while k < len(words) and pymupdf.get_text_length(" ".join(line + [words[k]]), fontsize=size) < width:
            line.append(words[k])
            k += 1
        _put(page, x, y + 11 * i, [(" ".join(line), "body")], size)
    return y + 11 * n


def _picture(page, rect):
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 40), False)
    pix.set_rect(pix.irect, (120, 160, 200))
    page.insert_image(pymupdf.Rect(*rect), pixmap=pix)


@pytest.fixture(scope="module")
def paper(tmp_path_factory):
    path = tmp_path_factory.mktemp("captions") / "paper.pdf"
    doc = pymupdf.open()

    # page 1 (Konar 2024): the previous figure's caption sits right above a 2 x 2 picture whose own
    # caption is below the whole picture; superscript, soft hyphen and a word broken at a line end
    page = _page(doc)
    _picture(page, (60, 40, 540, 150))
    _put(page, 60, 165, [("Figure 5.", "capb"),
                         (" Cyclic and linear polymer gels by macroscopic gelation.", "cap")])
    _picture(page, (60, 180, 540, 420))
    _put(page, 60, 437, [("Figure 6.", "capb"),
                         (" (a) Values of Q for both gels against the band at 1650 cm", "cap"),
                         ("\u22121", "cap", 5.5, 3.0), ("; (b) values of the mono\u00ad", "cap")])
    _put(page, 60, 447, [("disperse cross-linking density of the poly-", "cap")])
    _put(page, 60, 457, [("mer networks made from PFOA-", "cap")])
    _put(page, 60, 467, [("free monomers.", "cap")])
    _body(page, 60, 490, 22)
    _body(page, 310, 490, 22)

    # page 2 (Fernandez-Alvarez 2021): body text "Fig. 1 shows ..." above the figure in the same column,
    # a wrapped body line starting "Fig. 2." in the other column, the caption below both panels
    page = _page(doc)
    _body(page, 40, 60, 5, first="Fig. 1 shows some representative images of the coatings.")
    _picture(page, (40, 120, 290, 260))
    _picture(page, (40, 265, 290, 400))
    _put(page, 40, 415, [("Fig. 2.", "capb", 7.2),
                         (" a) COF evolution of the exposed coatings. b) Time", "cap", 7.2)])
    _put(page, 40, 424, [("required to reach a COF of 0.2.", "cap", 7.2)])
    y = _body(page, 310, 60, 6)
    _put(page, 310, y, [("Fig. 2. The time required to reach a friction of 0.2 is", "body", 9.0)])
    _body(page, 310, y + 11, 12)
    _body(page, 40, 450, 20)

    # page 3 (Alsbaiee 2016, Nature): the caption starts under the left panel and goes on at the top of
    # the right column, under the right panel
    page = _page(doc)
    _picture(page, (40, 60, 290, 200))
    sh = page.new_shape()
    sh.draw_rect(pymupdf.Rect(330, 60, 540, 200))
    sh.draw_polyline([(340, 190), (400, 120), (530, 90)])
    sh.finish(color=(0.15, 0.35, 0.66), width=0.6, closePath=False)
    sh.commit()
    _put(page, 40, 225, [("Figure 1 |", "capb", 8.3),
                         (" Polymer networks and their sorption. a, Synthesis", "cap", 8.3)])
    _put(page, 40, 235, [("of the porous polymer. b, Nitrogen adsorption isotherm of", "cap", 8.3)])
    _put(page, 40, 245, [("the polymer at 77 K. The line is a guide to the eye.", "cap", 8.3)])
    _put(page, 310, 225, [("c, Cumulative pore volume of the polymer from the", "cap", 8.3)])
    _put(page, 310, 235, [("density functional analysis.", "cap", 8.3)])
    _body(page, 40, 280, 30, size=9.4)
    _body(page, 310, 280, 30, size=9.4)

    doc.save(str(path))
    doc.close()
    return path


def test_panel_box_gets_its_own_figures_caption_joined_and_cleaned(paper):
    with PdfDocument(paper) as doc:
        cap = doc.caption_for(0, (60, 180, 300, 300))          # panel (a) of the 2 x 2 picture
        assert cap == ("Figure 6. (a) Values of Q for both gels against the band at 1650 cm−1; (b) values "
                       "of the monodisperse cross-linking density of the polymer networks made from "
                       "PFOA-free monomers.")
        assert doc.caption_for(0, (60, 40, 540, 150)).startswith("Figure 5. Cyclic")


def test_body_text_mentioning_a_figure_is_not_its_caption(paper):
    with PdfDocument(paper) as doc:
        for box in ((40, 120, 290, 260), (40, 265, 290, 400)):  # Fig. 2a and 2b
            assert doc.caption_for(1, box) == ("Fig. 2. a) COF evolution of the exposed coatings. b) Time "
                                               "required to reach a COF of 0.2.")
        # a box in the other column: only body text there (one wrapped line starts "Fig. 2.")
        assert doc.caption_for(1, (310, 60, 540, 120)) == ""


def test_caption_continued_in_the_next_column(paper):
    with PdfDocument(paper) as doc:
        cap = doc.caption_for(2, (330, 60, 540, 200))
    assert cap == ("Figure 1 | Polymer networks and their sorption. a, Synthesis of the porous polymer. "
                   "b, Nitrogen adsorption isotherm of the polymer at 77 K. The line is a guide to the eye. "
                   "c, Cumulative pore volume of the polymer from the density functional analysis.")
