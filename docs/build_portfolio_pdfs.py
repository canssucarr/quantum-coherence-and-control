"""Build the report and brief from their editable Markdown sources."""

from argparse import ArgumentParser
from os.path import relpath
from pathlib import Path
from urllib.parse import quote
from xml.sax.saxutils import escape
import re

from PIL import Image as RasterImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "pdf"
INK = colors.HexColor("#182b3c")
ACCENT = colors.HexColor("#17566b")
MUTED = colors.HexColor("#4e6270")
FONTS = {
    "ResearchText": "DejaVuSerif.ttf",
    "ResearchSans": "DejaVuSans.ttf",
    "ResearchBold": "DejaVuSans-Bold.ttf",
    "ResearchMono": "DejaVuSansMono.ttf",
}

BODY = ParagraphStyle("body", fontName="ResearchText", fontSize=10.5, leading=15.3, textColor=INK, spaceAfter=9)
TITLE = ParagraphStyle("title", parent=BODY, fontName="ResearchBold", fontSize=23, leading=28, spaceAfter=13)
HEADING = ParagraphStyle("section", parent=BODY, fontName="ResearchBold", fontSize=17, leading=22, textColor=ACCENT, spaceBefore=6, spaceAfter=11, keepWithNext=True)
SMALL_HEADING = ParagraphStyle("subsection", parent=HEADING, fontSize=11, leading=15, spaceBefore=4, spaceAfter=5)
FORMULA = ParagraphStyle("formula", parent=BODY, fontName="ResearchSans", fontSize=10.6, leading=15, alignment=TA_CENTER, spaceBefore=3, spaceAfter=12)
CAPTION = ParagraphStyle("caption", parent=BODY, fontName="ResearchSans", fontSize=8.3, leading=11.4, textColor=MUTED, spaceBefore=5, spaceAfter=9)
SOURCE = ParagraphStyle("sources", parent=CAPTION, fontSize=8, leading=11, spaceBefore=2, spaceAfter=6)


def inline(text, source_dir, output_dir):
    def render_link(match):
        label, url = match.groups()
        if not url.startswith(("https://", "http://")):
            path, fragment, anchor = url.partition("#")
            relative = Path(relpath(source_dir / path, output_dir)).as_posix()
            url = quote(relative) + fragment + anchor
        return f'<link href="{url}" color="#17566b">{label}</link>'

    text = escape(text).replace("&lt;sub&gt;", "<sub>").replace("&lt;/sub&gt;", "</sub>")
    text = text.replace("  \n", "<br/>").replace("\n", " ")
    text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', render_link, text)
    text = re.sub(r"\*\*(.+?)\*\*", r'<font name="ResearchBold">\1</font>', text)
    return re.sub(r"`([^`]+)`", r'<font name="ResearchMono" size="8.1">\1</font>', text)


def figure(line, base_dir, output_dir, width):
    label, relative = re.fullmatch(r"!\[([^\]]+)\]\(([^)]+)\)", line).groups()
    file = base_dir / relative
    with RasterImage.open(file) as raster:
        ratio = raster.height / raster.width
    graphic = Image(str(file), width=width, height=width * ratio)
    return KeepTogether([graphic, Paragraph(inline(label, base_dir, output_dir), CAPTION)])


def build(source, destination, brief=False):
    width = A4[0] - 42 * mm
    document = SimpleDocTemplate(
        str(destination), pagesize=A4, leftMargin=21 * mm, rightMargin=21 * mm,
        topMargin=21 * mm, bottomMargin=19 * mm, title=source.read_text(encoding="utf-8").splitlines()[0][2:],
        author="Cansu Uçar",
        subject="Independent undergraduate computational project",
    )
    # The tiny Markdown subset makes the same source readable in GitHub and editable in any text editor.
    story = []
    for block in re.split(r"\n\s*\n", source.read_text(encoding="utf-8").strip()):
        text = block.strip()
        if text == "<!-- pagebreak -->":
            story.append(PageBreak())
        elif text.startswith("!["):
            story.append(figure(text, source.parent, destination.parent, width))
        else:
            style, prefix = next(
                ((style, prefix) for prefix, style in (
                    ("# ", TITLE), ("## ", HEADING), ("### ", SMALL_HEADING),
                    ("> ", FORMULA), ("Source: ", SOURCE), ("Sources: ", SOURCE)
                ) if text.startswith(prefix)), (BODY, "")
            )
            story.append(Paragraph(inline(text[len(prefix):], source.parent, destination.parent), style))

    def frame(canvas, doc):
        page_width, page_height = doc.pagesize
        left, right = doc.leftMargin, page_width - doc.rightMargin
        canvas.setStrokeColor(colors.HexColor("#a8b9c0"))
        canvas.setLineWidth(0.5)
        canvas.line(left, page_height - 14 * mm, right, page_height - 14 * mm)
        canvas.line(left, 15 * mm, right, 15 * mm)
        canvas.setFont("ResearchSans", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(left, page_height - 11 * mm, "QUANTUM COHERENCE AND CONTROL")
        canvas.drawString(left, 10 * mm, "Independent computational investigation  /  26 November 2026")
        canvas.drawRightString(right, 10 * mm, "Research brief" if brief else f"{doc.page}")

    document.build(story, onFirstPage=frame, onLaterPages=frame)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--font-dir", type=Path, help="Optional path to Matplotlib's mpl-data/fonts/ttf directory")
    args = parser.parse_args()
    if args.font_dir is None:
        import matplotlib
        args.font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name, file in FONTS.items():
        pdfmetrics.registerFont(TTFont(name, str(args.font_dir / file)))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    build(ROOT / "docs" / "FINAL_REPORT.md", OUTPUT / "research-report.pdf")
    build(ROOT / "docs" / "RESEARCH_BRIEF.md", OUTPUT / "research-brief.pdf", brief=True)
