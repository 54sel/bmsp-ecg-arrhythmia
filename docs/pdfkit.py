"""Small ReportLab toolkit: a document builder with numbered figures/tables,
academic typography and running headers, used by both PDF deliverables.
"""
from __future__ import annotations

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Flowable, Frame,
                                Image, KeepTogether, NextPageTemplate,
                                PageBreak, PageTemplate, Paragraph, Spacer,
                                Table, TableStyle)

# --------------------------------------------------------------------------- #
# palette
# --------------------------------------------------------------------------- #
NAVY = colors.HexColor("#1F3B57")
ACCENT = colors.HexColor("#2F6DB5")
RULE = colors.HexColor("#C9D3DE")
MUTED = colors.HexColor("#5A6B7B")
LIGHT = colors.HexColor("#F2F5F9")
CODEBG = colors.HexColor("#F6F8FA")


def _register_fonts() -> str:
    """Use DejaVu Serif/Sans when available, else Times/Helvetica."""
    import matplotlib
    from matplotlib import font_manager as fm

    base = Path(matplotlib.get_data_path())
    pairs = {
        "Body": ("DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf", "DejaVuSerif-Italic.ttf"),
        "Sans": ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf"),
        "Mono": ("DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf", None),
    }
    try:
        for family, (reg, bold, ital) in pairs.items():
            r = base / "fonts" / "ttf" / reg
            if not r.exists():
                raise FileNotFoundError(r)
            pdfmetrics.registerFont(TTFont(family, str(r)))
            pdfmetrics.registerFont(TTFont(family + "-Bold", str(base / "fonts" / "ttf" / bold)))
            if ital:
                pdfmetrics.registerFont(TTFont(family + "-Italic", str(base / "fonts" / "ttf" / ital)))
            pdfmetrics.registerFontFamily(family, normal=family, bold=family + "-Bold",
                                          italic=family + "-Italic" if ital else family,
                                          boldItalic=family + "-Bold")
        return "ok"
    except Exception:                                   # noqa: BLE001
        return "fallback"


FONT_OK = _register_fonts()
SERIF = "Body" if FONT_OK == "ok" else "Times-Roman"
SANS = "Sans" if FONT_OK == "ok" else "Helvetica"
MONO = "Mono" if FONT_OK == "ok" else "Courier"


def styles() -> dict:
    ss = getSampleStyleSheet()
    s = {
        "body": ParagraphStyle("body", fontName=SERIF, fontSize=10.2, leading=14.6,
                               alignment=TA_JUSTIFY, spaceAfter=6.5,
                               textColor=colors.HexColor("#1A1A1A")),
        "body_first": ParagraphStyle("body_first", parent=ss["BodyText"], fontName=SERIF,
                                     fontSize=10.2, leading=14.6, alignment=TA_JUSTIFY,
                                     spaceAfter=6.5, firstLineIndent=0),
        "abstract": ParagraphStyle("abstract", fontName=SERIF, fontSize=9.6, leading=14,
                                   alignment=TA_JUSTIFY, textColor=colors.HexColor("#243447")),
        "h1": ParagraphStyle("h1", fontName=SANS, fontSize=14.5, leading=18,
                             textColor=NAVY, spaceBefore=13, spaceAfter=7),
        "h2": ParagraphStyle("h2", fontName=SANS, fontSize=11.4, leading=15,
                             textColor=NAVY, spaceBefore=10, spaceAfter=4.5),
        "h3": ParagraphStyle("h3", fontName=SANS, fontSize=10, leading=13.5,
                             textColor=colors.HexColor("#33475B"), spaceBefore=7,
                             spaceAfter=3, fontStyle="bold" if FONT_OK != "ok" else "normal"),
        "caption": ParagraphStyle("caption", fontName=SERIF, fontSize=8.6, leading=11.6,
                                  alignment=TA_LEFT, textColor=MUTED, spaceBefore=3),
        "caption_c": ParagraphStyle("caption_c", fontName=SERIF, fontSize=8.6, leading=11.6,
                                    alignment=TA_CENTER, textColor=MUTED, spaceBefore=3),
        "bullet": ParagraphStyle("bullet", fontName=SERIF, fontSize=10.2, leading=14.2,
                                 alignment=TA_JUSTIFY, leftIndent=14, bulletIndent=4,
                                 spaceAfter=3.5),
        "table_head": ParagraphStyle("th", fontName=SANS, fontSize=8.3, leading=10.5,
                                     textColor=colors.white, alignment=TA_CENTER),
        "table_cell": ParagraphStyle("tc", fontName=SERIF, fontSize=8.3, leading=10.8,
                                     alignment=TA_CENTER),
        "table_left": ParagraphStyle("tl", fontName=SERIF, fontSize=8.3, leading=10.8,
                                     alignment=TA_LEFT),
        "code": ParagraphStyle("code", fontName=MONO, fontSize=7.9, leading=10.6,
                               textColor=colors.HexColor("#22303C"), alignment=TA_LEFT),
        "title_big": ParagraphStyle("title_big", fontName=SANS, fontSize=23, leading=30,
                                    textColor=NAVY, alignment=TA_LEFT),
        "cover_sub": ParagraphStyle("cover_sub", fontName=SERIF, fontSize=12.5, leading=18,
                                    textColor=colors.HexColor("#33475B")),
    }
    return s


# --------------------------------------------------------------------------- #
class Rule(Flowable):
    """Thin horizontal rule."""

    def __init__(self, width: float, thickness: float = 0.7,
                 color=RULE, space_before: float = 0, space_after: float = 6):
        super().__init__()
        self.width = width
        self.thickness = thickness
        self.color = color
        self.sb = space_before
        self.sa = space_after
        self.height = thickness + space_before + space_after

    def draw(self):
        self.canv.setStrokeColor(self.color)
        self.canv.setLineWidth(self.thickness)
        self.canv.line(0, self.sa, self.width, self.sa)


class Callout(Flowable):
    """Left-bordered shaded box containing flowables."""

    def __init__(self, flowables, width: float, bg=LIGHT, bar=ACCENT, pad=8):
        super().__init__()
        self.fs = flowables
        self.width = width
        self.bg = bg
        self.bar = bar
        self.pad = pad
        self._h = 0

    def wrap(self, aw, ah):
        self.width = aw
        inner = aw - 2 * self.pad - 3
        h = 0
        for f in self.fs:
            _, fh = f.wrap(inner, ah)
            h += fh
        self._h = h + 2 * self.pad
        return aw, self._h

    def draw(self):
        c = self.canv
        c.setFillColor(self.bg)
        c.setStrokeColor(self.bg)
        c.rect(0, 0, self.width, self._h, stroke=0, fill=1)
        c.setFillColor(self.bar)
        c.rect(0, 0, 2.4, self._h, stroke=0, fill=1)
        y = self._h - self.pad
        for f in self.fs:
            w, h = f.wrap(self.width - 2 * self.pad - 3, self._h)
            f.drawOn(c, self.pad + 3, y - h)
            y -= h


def equation_png(expr: str, size: float = 14.5, dpi: int = 300):
    """Render a mathtext expression to a PNG on disk.

    Returns ``(path, width_pt, height_pt)``. Files are cached by content hash.
    """
    import hashlib
    from matplotlib.font_manager import FontProperties
    from matplotlib.mathtext import math_to_image
    from PIL import Image as PILImage

    src = expr if expr.strip().startswith("$") else f"${expr}$"
    cache = Path(__file__).parent / ".eqcache"
    cache.mkdir(exist_ok=True)
    key = hashlib.md5(f"{src}|{size}|{dpi}".encode()).hexdigest()[:12]
    out = cache / f"eq_{key}.png"
    if not out.exists():
        math_to_image(src, str(out), prop=FontProperties(size=size), dpi=dpi,
                      format="png", color="#111111")
    w, h = PILImage.open(out).size
    return out, w * 72.0 / dpi, h * 72.0 / dpi


# --------------------------------------------------------------------------- #
class Report:
    def __init__(self, path: Path, title: str, subtitle: str = "",
                 author: str = "", header_right: str = ""):
        self.path = str(path)
        self.title = title
        self.subtitle = subtitle
        self.author = author
        self.header_right = header_right
        self.S = styles()
        self.fig_no = 0
        self.tab_no = 0
        self.eq_no = 0
        self.sec_no = 0
        self.sub_no = 0
        self.story: list = []
        self.doc = BaseDocTemplate(
            self.path, pagesize=A4,
            leftMargin=2.3 * cm, rightMargin=2.3 * cm,
            topMargin=2.2 * cm, bottomMargin=2.0 * cm,
            title=title, author=author,
            subject="BMSP course project report")
        fw = A4[0] - 4.6 * cm
        cover = Frame(2.6 * cm, 2.2 * cm, A4[0] - 5.2 * cm, A4[1] - 4.4 * cm, id="cover")
        body = Frame(2.3 * cm, 2.0 * cm, fw, A4[1] - 4.2 * cm, id="body")
        self.doc.addPageTemplates([
            PageTemplate(id="cover", frames=[cover], onPage=self._cover_page),
            PageTemplate(id="body", frames=[body], onPage=self._body_page),
        ])
        self.width = fw
        self.cover_footer = ""      # small line printed at the bottom of the cover

    # ------------------------------------------------------------------ pages
    def _cover_page(self, canv, doc):
        canv.saveState()
        canv.setFillColor(NAVY)
        canv.rect(0, A4[1] - 0.9 * cm, A4[0], 0.9 * cm, stroke=0, fill=1)
        canv.setFillColor(ACCENT)
        canv.rect(0, A4[1] - 1.06 * cm, A4[0], 0.16 * cm, stroke=0, fill=1)
        canv.setFillColor(colors.HexColor("#EEF2F7"))
        canv.rect(0, 0, A4[0], 1.1 * cm, stroke=0, fill=1)
        if self.cover_footer:
            canv.setFont(SANS, 8.2)
            canv.setFillColor(MUTED)
            canv.drawString(2.6 * cm, 1.55 * cm, self.cover_footer)
            canv.drawRightString(A4[0] - 2.6 * cm, 1.55 * cm, self.author or "")
        canv.restoreState()

    def _body_page(self, canv, doc):
        canv.saveState()
        canv.setStrokeColor(RULE)
        canv.setLineWidth(0.6)
        y = A4[1] - 1.55 * cm
        canv.line(2.3 * cm, y, A4[0] - 2.3 * cm, y)
        canv.setFont(SANS, 7.8)
        canv.setFillColor(MUTED)
        canv.drawString(2.3 * cm, y + 0.22 * cm, self.title[:70])
        canv.drawRightString(A4[0] - 2.3 * cm, y + 0.22 * cm, self.header_right)
        canvas_y = 1.15 * cm
        canv.line(2.3 * cm, canvas_y + 0.42 * cm, A4[0] - 2.3 * cm, canvas_y + 0.42 * cm)
        canv.setFont(SANS, 8.2)
        canv.drawCentredString(A4[0] / 2, canvas_y, f"{doc.page}")
        canv.restoreState()

    # ------------------------------------------------------------- structure
    def h1(self, text: str) -> None:
        if self.story:
            self.story.append(Spacer(1, 2))
        self.sec_no += 1
        self.sub_no = 0
        self.story.append(CondPageBreak(4 * cm))
        self.story.append(Paragraph(f"{self.sec_no}.&nbsp;&nbsp;{text}", self.S["h1"]))
        self.story.append(Rule(self.width, 0.8, RULE, 0, 7))

    def h2(self, text: str, numbered: bool = True) -> None:
        self.sub_no += 1
        label = f"{self.sec_no}.{self.sub_no}&nbsp;&nbsp;{text}" if numbered else text
        self.story.append(CondPageBreak(5.2 * cm))
        self.story.append(Paragraph(label, self.S["h2"]))

    def h3(self, text: str) -> None:
        self.story.append(Paragraph(text, self.S["h3"]))

    def p(self, text: str, style: str = "body") -> None:
        self.story.append(Paragraph(text, self.S[style]))

    def bullets(self, items: list[str]) -> None:
        for it in items:
            self.story.append(Paragraph(it, self.S["bullet"], bulletText="•"))
        self.story.append(Spacer(1, 3))

    def eq(self, expr: str, caption: str | None = None, number: bool = True) -> None:
        """Centred display equation with an optional right-aligned number."""
        buf, w, h = equation_png(expr)
        maxw = self.width * 0.72
        if w > maxw:
            h *= maxw / w
            w = maxw
        img = Image(str(buf), width=w, height=h)
        if number:
            self.eq_no += 1
            label = Paragraph(f"({self.eq_no})", self.S["table_cell"])
            t = Table([["", img, label]],
                      colWidths=[self.width * 0.14, self.width * 0.72, self.width * 0.14])
            t.setStyle(TableStyle([("ALIGN", (0, 0), (0, 0), "LEFT"),
                                   ("ALIGN", (1, 0), (1, 0), "CENTER"),
                                   ("ALIGN", (2, 0), (2, 0), "RIGHT"),
                                   ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                   ("TOPPADDING", (0, 0), (-1, -1), 5),
                                   ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                   ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
        else:
            t = Table([[img]], colWidths=[self.width])
            t.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                   ("TOPPADDING", (0, 0), (-1, -1), 5),
                                   ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        self.story.append(t)
        if caption:
            self.story.append(Paragraph(caption, self.S["caption_c"]))
        self.story.append(Spacer(1, 2))

    def figure(self, path: Path, caption: str, width_frac: float = 0.94) -> None:
        from PIL import Image as PILImage
        self.fig_no += 1
        path = Path(path)
        iw, ih = PILImage.open(path).size
        w = self.width * width_frac
        h = w * ih / iw
        max_h = 15.5 * cm
        if h > max_h:
            h = max_h
            w = h * iw / ih
        self.story.append(KeepTogether([
            Image(str(path), width=w, height=h),
            Paragraph(f"<b>Figure {self.fig_no}.</b>&nbsp; {caption}", self.S["caption"]),
            Spacer(1, 7),
        ]))

    def table(self, header: list[str], rows: list[list], caption: str,
              col_ratios: list[float] | None = None, align_left_first: bool = True,
              font_size: float | None = None, highlight_rows: list[int] | None = None) -> None:
        self.tab_no += 1
        data = [[Paragraph(str(h), self.S["table_head"]) for h in header]]
        for r in rows:
            cells = []
            for i, c in enumerate(r):
                st = "table_left" if (i == 0 and align_left_first) else "table_cell"
                cells.append(Paragraph(str(c), self.S[st]))
            data.append(cells)

        n = len(header)
        ratios = col_ratios or [2.0] + [1.0] * (n - 1)
        tot = sum(ratios)
        widths = [self.width * r / tot for r in ratios]
        t = Table(data, colWidths=widths, repeatRows=1, hAlign="CENTER")
        style = [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3.2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("LINEBELOW", (0, 0), (-1, 0), 0.6, NAVY),
            ("LINEBELOW", (0, -1), (-1, -1), 0.8, NAVY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ]
        for i in highlight_rows or []:
            style.append(("BACKGROUND", (0, i + 1), (-1, i + 1), colors.HexColor("#DCEEF9")))
            style.append(("LINEABOVE", (0, i + 1), (-1, i + 1), 0.5, ACCENT))
            style.append(("LINEBELOW", (0, i + 1), (-1, i + 1), 0.5, ACCENT))
        t.setStyle(TableStyle(style))
        self.story.append(KeepTogether([
            Paragraph(f"<b>Table {self.tab_no}.</b>&nbsp; {caption}", self.S["caption"]),
            Spacer(1, 3),
            t,
            Spacer(1, 9),
        ]))

    def code(self, text: str, caption: str | None = None) -> None:
        lines = text.strip("\n").split("\n")
        paras = [Paragraph(l.replace(" ", "&nbsp;").replace("<", "&lt;").replace(">", "&gt;")
                           or "&nbsp;", self.S["code"]) for l in lines]
        inner = [[x] for x in paras]
        t = Table(inner, colWidths=[self.width - 2])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), CODEBG),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 0.6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0.6),
            ("TOPPADDING", (0, 0), (-1, 0), 6),
            ("BOTTOMPADDING", (0, -1), (-1, -1), 6),
            ("LINEBEFORE", (0, 0), (0, -1), 2, RULE),
        ]))
        self.story.append(KeepTogether([t] + (
            [Paragraph(caption, self.S["caption"])] if caption else []) + [Spacer(1, 8)]))

    def callout(self, text: str, title: str | None = None) -> None:
        fs = []
        if title:
            fs.append(Paragraph(f"<b>{title}</b>", self.S["h3"]))
        fs.append(Paragraph(text, self.S["abstract"]))
        self.story.append(Callout(fs, self.width))
        self.story.append(Spacer(1, 8))

    def page_break(self) -> None:
        self.story.append(PageBreak())

    # ------------------------------------------------------------------ build
    def build(self) -> None:
        self.doc.build(self.story)
        print(f"  PDF written: {self.path}")
