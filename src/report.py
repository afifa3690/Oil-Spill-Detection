"""
One-page PDF summary for an analysed SAR tile.

Built with fpdf2 (pure Python, no system dependencies) so the Streamlit app can
hand the user a file they can attach to a notification. The page answers four
questions in order: what was found, what it looks like, what the models said and
what to do next. Everything beyond that (per-pixel class shares, checkpoint
paths, training notes) is left out on purpose: the page is meant to be readable
at a glance, not to be an appendix.

Nothing is sent anywhere: the bytes are built in memory and handed to the
browser's download button.
"""

from __future__ import annotations

import datetime as _dt
import io

import numpy as np
from fpdf import FPDF
from PIL import Image

PAGE_WIDTH_MM = 210.0
MARGIN_MM = 15.0
CONTENT_MM = PAGE_WIDTH_MM - 2 * MARGIN_MM   # 180 mm

INK = (48, 44, 66)
MUTED = (108, 104, 126)
LILAC = (108, 90, 158)
LILAC_LIGHT = (245, 241, 255)
LILAC_LINE = (226, 217, 248)

_ASCII_MAP = {
    "\u2014": "-", "\u2013": "-", "\u2019": "'", "\u2018": "'",
    "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u00b2": "2",
    "\u2265": ">=", "\u2264": "<=", "\u00b7": "-", "\u00d7": "x",
    "\u2192": "->", "\u2022": "-",
}


def _pdf_text(value) -> str:
    """Helvetica (a core PDF font) only encodes latin-1: normalise first."""
    text = str(value)
    for source, target in _ASCII_MAP.items():
        text = text.replace(source, target)
    return text.encode("latin-1", "replace").decode("latin-1")


def _png_bytes(array: np.ndarray) -> io.BytesIO:
    """Encode an RGB / grey uint8 array as PNG for fpdf."""
    mode = "L" if array.ndim == 2 else "RGB"
    image = Image.fromarray(array.astype(np.uint8), mode=mode)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    buffer.seek(0)
    return buffer


class _Report(FPDF):
    def __init__(self) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.set_margins(MARGIN_MM, MARGIN_MM, MARGIN_MM)
        self.set_auto_page_break(auto=False)
        self.set_title("SAR oil spill analysis")

    # -- small layout helpers ------------------------------------------- #
    def banner(self, title: str, subtitle: str) -> None:
        self.set_fill_color(*LILAC_LIGHT)
        self.set_draw_color(*LILAC_LINE)
        top = self.get_y()
        self.rect(MARGIN_MM, top, CONTENT_MM, 17, style="DF")
        self.set_xy(MARGIN_MM + 5, top + 2.6)
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(*INK)
        self.cell(CONTENT_MM - 10, 6.5, _pdf_text(title))
        self.set_xy(MARGIN_MM + 5, top + 9.4)
        self.set_font("Helvetica", "", 8.6)
        self.set_text_color(*MUTED)
        self.cell(CONTENT_MM - 10, 4.6, _pdf_text(subtitle))
        self.set_y(top + 21)

    def section(self, title: str) -> None:
        self.set_font("Helvetica", "B", 10.2)
        self.set_text_color(*LILAC)
        self.cell(0, 5.4, _pdf_text(title), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*LILAC_LINE)
        y = self.get_y() + 0.6
        self.line(MARGIN_MM, y, MARGIN_MM + CONTENT_MM, y)
        self.set_y(y + 2.4)

    def verdict_card(self, label: str, detail: str) -> None:
        """The headline result in a light card, so the page has one obvious answer."""
        pad = 5.0
        inner = CONTENT_MM - 2 * pad - 2.0
        self.set_font("Helvetica", "B", 15.5)
        label_h = self.multi_cell(inner, 7.6, _pdf_text(label), dry_run=True,
                                  output="HEIGHT")
        detail_h = 0.0
        if detail:
            self.set_font("Helvetica", "", 9.8)
            detail_h = self.multi_cell(inner, 5.1, _pdf_text(detail), dry_run=True,
                                       output="HEIGHT")
        box_h = pad + label_h + (2.0 + detail_h if detail else 0.0) + pad
        top = self.get_y()
        self.set_fill_color(250, 247, 255)
        self.set_draw_color(*LILAC_LINE)
        self.rect(MARGIN_MM, top, CONTENT_MM, box_h, style="DF")
        self.set_fill_color(*LILAC)
        self.rect(MARGIN_MM, top, 1.8, box_h, style="F")
        self.set_xy(MARGIN_MM + pad + 1.0, top + pad)
        self.set_font("Helvetica", "B", 15.5)
        self.set_text_color(*INK)
        self.multi_cell(inner, 7.6, _pdf_text(label), new_x="LMARGIN", new_y="NEXT")
        if detail:
            self.set_y(self.get_y() + 2.0)
            self.set_font("Helvetica", "", 9.8)
            self.set_text_color(*MUTED)
            self.multi_cell(inner, 5.1, _pdf_text(detail), new_x="LMARGIN", new_y="NEXT")
        self.set_y(top + box_h + 6.0)

    def line_item(self, label: str, value: str, label_mm: float = 46.0) -> None:
        self.set_font("Helvetica", "", 9.2)
        self.set_text_color(*MUTED)
        self.cell(label_mm, 4.9, _pdf_text(label))
        self.set_text_color(*INK)
        self.multi_cell(CONTENT_MM - label_mm, 4.9, _pdf_text(value),
                        new_x="LMARGIN", new_y="NEXT")

    def image_row(self, items: list[tuple[str, np.ndarray]],
                  width_mm: float = 55.0, gap_mm: float = 7.5) -> None:
        """Captioned images side by side in a single row."""
        items = [(caption, array) for caption, array in items if array is not None]
        if not items:
            return
        top = self.get_y()
        tallest = 0.0
        for index, (caption, array) in enumerate(items):
            x = MARGIN_MM + index * (width_mm + gap_mm)
            self.set_xy(x, top)
            self.set_font("Helvetica", "", 8)
            self.set_text_color(*MUTED)
            self.cell(width_mm, 4.2, _pdf_text(caption))
            self.image(_png_bytes(array), x=x, y=top + 4.2, w=width_mm)
            tallest = max(tallest, width_mm * array.shape[0] / array.shape[1])
        self.set_y(top + 4.2 + tallest + 2.0)

    def footnote(self) -> None:
        self.set_y(-16)
        self.set_draw_color(*LILAC_LINE)
        baseline = self.get_y()
        self.line(MARGIN_MM, baseline, MARGIN_MM + CONTENT_MM, baseline)
        self.set_y(baseline + 1.6)
        self.set_font("Helvetica", "", 7.8)
        self.set_text_color(*MUTED)
        self.multi_cell(
            CONTENT_MM, 4.0,
            _pdf_text(
                "Model output, not proof of a spill. Wind, rain and ship wakes look "
                "like slicks in SAR. A person must confirm the scene before anything "
                "is reported. This file was generated offline."
            ),
            align="C", new_x="LMARGIN", new_y="NEXT",
        )


def build_report_pdf(
    *,
    image_name: str,
    generated_at: _dt.datetime,
    fused: dict,
    seg_verdict: dict,
    scene: dict | None,
    class_rows: list[dict],
    images: dict[str, np.ndarray],
    model_info: dict,
    next_steps: list[dict],
    notes: list[str] | None = None,
) -> bytes:
    """Render the one-page report and return the PDF as bytes.

    ``class_rows``, ``notes`` and most of ``model_info`` are accepted so callers
    do not have to change, but the page keeps only the two headline model scores.
    """
    del class_rows, notes  # per-pixel detail is not printed on the summary page

    pdf = _Report()
    pdf.add_page()
    pdf.banner(
        "SAR oil spill analysis",
        f"{image_name}  -  {generated_at:%d %b %Y, %H:%M}",
    )

    # 1. What was found -------------------------------------------------- #
    pdf.verdict_card(fused.get("label", "n/a"), fused.get("detail", ""))

    # 2. What it looks like ---------------------------------------------- #
    pdf.section("What it looks like")
    pdf.image_row([
        ("Original SAR tile", images.get("input")),
        ("Slick probability", images.get("probability")),
        ("Overlay on the tile", images.get("overlay")),
    ])
    pdf.set_y(pdf.get_y() + 4.0)

    # 3. What the models said -------------------------------------------- #
    pdf.section("What the models said")
    if scene is None:
        cnn_value = "checkpoint not available for this run"
    else:
        cnn_value = (
            f"{scene.get('label', '?')}  ({scene.get('confidence', 0):.0%} confident)"
        )
    pdf.line_item("Stage 1 - CNN", cnn_value)
    pdf.line_item(
        "Stage 2 - U-Net",
        f"slick on {seg_verdict.get('coverage', 0):.1%} of the tile, "
        f"largest patch {seg_verdict.get('patch_share', 0):.1%}",
    )
    pdf.line_item("Pixel confidence", f"{seg_verdict.get('mean_confidence', 0):.0%}")
    pdf.set_y(pdf.get_y() + 4.0)

    # 4. What to do next ------------------------------------------------- #
    pdf.section("What to do next")
    for index, step in enumerate(next_steps, start=1):
        pdf.set_font("Helvetica", "B", 9.2)
        pdf.set_text_color(*INK)
        pdf.multi_cell(CONTENT_MM, 4.9, _pdf_text(f"{index}. {step['title']}"),
                       new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 8.8)
        pdf.set_text_color(*MUTED)
        pdf.multi_cell(CONTENT_MM, 4.6, _pdf_text(step["body"]),
                       new_x="LMARGIN", new_y="NEXT")
        pdf.set_y(pdf.get_y() + 1.6)

    # Compressed run details, one muted line instead of a table.
    details = [str(value) for key, value in model_info.items()
               if "epochs" in key.lower()]
    if details:
        pdf.set_y(pdf.get_y() + 1.2)
        pdf.set_font("Helvetica", "", 7.8)
        pdf.set_text_color(*MUTED)
        pdf.multi_cell(CONTENT_MM, 4.0,
                       _pdf_text("Trained on the project dataset - " + "; ".join(details)),
                       new_x="LMARGIN", new_y="NEXT")

    pdf.footnote()
    return bytes(pdf.output())
