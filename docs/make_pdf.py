"""make_pdf.py — turn one of the docs in this folder into a PDF.

Written rather than reached for because there is no LaTeX engine on this
machine and pandoc needs one, so `pandoc -o x.pdf` fails here. reportlab
needs no external anything.

It handles the subset of Markdown these documents actually use: headings,
paragraphs, bullet lists, fenced code blocks, tables, block quotes,
horizontal rules, and inline bold, italic, code and links. It is not a
general Markdown implementation and is not trying to be.

Run:

    python docs/make_pdf.py docs/STUDY_DATA.md
    python docs/make_pdf.py docs/STUDY_DATA.md --out "D:/Thesis Writing/Study_Data_Guide.pdf"
"""

import argparse
import html
import os
import re
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate, Frame, HRFlowable, Image, KeepTogether, PageTemplate,
    Paragraph, Preformatted, Spacer, Table, TableStyle,
)

INK = colors.HexColor("#0C2440")
BODY = colors.HexColor("#2C4B6E")
MUTED = colors.HexColor("#5B7699")
LINE = colors.HexColor("#CBD9EA")
TINT = colors.HexColor("#EDF3FA")
ACCENT = colors.HexColor("#2563EB")
CODE_BG = colors.HexColor("#F4F7FB")


def styles():
    s = getSampleStyleSheet()
    base = dict(textColor=BODY, alignment=TA_LEFT)
    return {
        "h1": ParagraphStyle("h1", alignment=TA_LEFT, fontSize=20, leading=25,
                             spaceBefore=18, spaceAfter=8,
                             fontName="Helvetica-Bold", textColor=INK),
        "h2": ParagraphStyle("h2", alignment=TA_LEFT, fontSize=14.5, leading=19,
                             spaceBefore=16, spaceAfter=6,
                             fontName="Helvetica-Bold", textColor=INK),
        "h3": ParagraphStyle("h3", alignment=TA_LEFT, fontSize=11.5, leading=15,
                             spaceBefore=12, spaceAfter=4,
                             fontName="Helvetica-Bold", textColor=INK),
        "body": ParagraphStyle("body", **base, fontName="Helvetica",
                               fontSize=9.6, leading=14.5, spaceAfter=7),
        "bullet": ParagraphStyle("bullet", **base, fontName="Helvetica",
                                 fontSize=9.6, leading=14.5,
                                 leftIndent=12, bulletIndent=2, spaceAfter=3),
        "quote": ParagraphStyle("quote", fontName="Helvetica",
                                alignment=TA_LEFT, fontSize=9.6, leading=14.5,
                                leftIndent=10, rightIndent=6,
                                spaceBefore=3, spaceAfter=3, textColor=INK),
        "code": ParagraphStyle("code", fontName="Courier", fontSize=8.3,
                               leading=11.5, textColor=INK, leftIndent=8),
        "cell": ParagraphStyle("cell", **base, fontName="Helvetica",
                               fontSize=8.6, leading=12),
        "cellhead": ParagraphStyle("cellhead", fontName="Helvetica-Bold",
                                   fontSize=8.6, leading=12, textColor=INK),
        "footer": ParagraphStyle("footer", alignment=TA_LEFT,
                                 fontName="Helvetica", fontSize=7.6,
                                 leading=10, textColor=MUTED),
    }


def inline(text: str) -> str:
    """Markdown inline markup to reportlab's mini HTML."""
    out = html.escape(text)
    out = re.sub(r"`([^`]+)`",
                 r'<font face="Courier" size="8.6" color="#0C2440">\1</font>', out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", out)
    out = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", out)
    out = re.sub(r"\[([^\]]+)\]\(([^)]+)\)",
                 r'<link href="\2" color="#2563EB">\1</link>', out)
    out = re.sub(r"(?<!href=\")(?<!>)(https?://[^\s<)]+)",
                 r'<link href="\1" color="#2563EB">\1</link>', out)
    return out


def split_row(line: str):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def build_table(rows, st, width):
    head, body_rows = rows[0], rows[1:]
    data = [[Paragraph(inline(c), st["cellhead"]) for c in head]]
    for r in body_rows:
        r = r + [""] * (len(head) - len(r))
        data.append([Paragraph(inline(c), st["cell"]) for c in r[:len(head)]])

    n = len(head)
    # First column carries the label in every table in these documents, so
    # it gets the room and the rest share what is left.
    first = width * (0.30 if n > 2 else 0.34)
    rest = (width - first) / max(1, n - 1)
    widths = [first] + [rest] * (n - 1)

    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TINT),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, LINE),
        ("LINEBELOW", (0, 1), (-1, -2), 0.4, colors.HexColor("#E4EBF4")),
        ("BOX", (0, 0), (-1, -1), 0.6, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t


def code_block(lines, st, width):
    body = "\n".join(lines) or " "
    inner = Preformatted(body, st["code"])
    t = Table([[inner]], colWidths=[width], hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), CODE_BG),
        ("BOX", (0, 0), (-1, -1), 0.6, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    return t


def quote_block(lines, st, width):
    para = Paragraph(inline(" ".join(lines)), st["quote"])
    t = Table([[para]], colWidths=[width], hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF8E6")),
        ("LINEBEFORE", (0, 0), (0, -1), 2.4, colors.HexColor("#E0A32E")),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    return t


# Set by main() so a relative image path resolves against the document
# rather than against whatever directory the script was run from.
args_source = [os.getcwd()]


def convert(md: str, st, width):
    story, i = [], 0
    lines = md.replace("\r\n", "\n").split("\n")
    while i < len(lines):
        line = lines[i]

        # A picture on a line of its own. Scaled to the text column and
        # never taller than half a page, so a wide chart cannot push
        # everything after it onto the next sheet.
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", line.strip())
        if m:
            alt, src = m.group(1), m.group(2)
            path = src if os.path.isabs(src) else os.path.join(
                os.path.dirname(os.path.abspath(args_source[0])), src)
            if os.path.exists(path):
                from reportlab.lib.utils import ImageReader
                iw, ih = ImageReader(path).getSize()
                w = min(width, iw)
                h = w * ih / iw
                cap_h = 0.5 * (A4[1] - 36 * mm)
                if h > cap_h:
                    h = cap_h
                    w = h * iw / ih
                story.append(Image(path, width=w, height=h))
                if alt:
                    story.append(Spacer(1, 4))
                    story.append(Paragraph(inline(alt), st["footer"]))
                story.append(Spacer(1, 12))
            else:
                story.append(Paragraph(inline(f"[missing image: {src}]"),
                                       st["body"]))
            i += 1
            continue

        if line.startswith("```"):
            j = i + 1
            buf = []
            while j < len(lines) and not lines[j].startswith("```"):
                buf.append(lines[j])
                j += 1
            story.append(code_block(buf, st, width))
            story.append(Spacer(1, 8))
            i = j + 1
            continue

        if line.startswith("|") and i + 1 < len(lines) and re.match(
                r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            rows = [split_row(line)]
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                rows.append(split_row(lines[j]))
                j += 1
            story.append(build_table(rows, st, width))
            story.append(Spacer(1, 10))
            i = j
            continue

        if line.startswith(">"):
            buf, j = [], i
            while j < len(lines) and lines[j].startswith(">"):
                buf.append(lines[j].lstrip(">").strip())
                j += 1
            story.append(quote_block(buf, st, width))
            story.append(Spacer(1, 8))
            i = j
            continue

        if re.match(r"^-{3,}$", line.strip()):
            story.append(Spacer(1, 4))
            story.append(HRFlowable(width="100%", thickness=0.7, color=LINE))
            story.append(Spacer(1, 6))
            i += 1
            continue

        m = re.match(r"^(#{1,3})\s+(.*)$", line)
        if m:
            level = len(m.group(1))
            key = {1: "h1", 2: "h2", 3: "h3"}[level]
            para = Paragraph(inline(m.group(2)), st[key])
            # A heading alone at the foot of a page is worse than a short
            # page, so it travels with whatever follows it.
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if nxt.strip() and not nxt.startswith(("|", "```", "#")):
                story.append(KeepTogether([para, Paragraph(inline(nxt), st["body"])]))
                i += 2
                continue
            story.append(para)
            i += 1
            continue

        m = re.match(r"^\s*[-*]\s+(.*)$", line)
        if m:
            story.append(Paragraph(inline(m.group(1)), st["bullet"],
                                   bulletText="\u2022"))
            i += 1
            continue

        m = re.match(r"^\s*(\d+)\.\s+(.*)$", line)
        if m:
            story.append(Paragraph(inline(m.group(2)), st["bullet"],
                                   bulletText=m.group(1) + "."))
            i += 1
            continue

        if line.strip():
            buf, j = [line.strip()], i + 1
            while (j < len(lines) and lines[j].strip()
                   and not re.match(r"^(#{1,3}\s|\||```|>|\s*[-*]\s|\s*\d+\.\s|-{3,}$)",
                                    lines[j])):
                buf.append(lines[j].strip())
                j += 1
            story.append(Paragraph(inline(" ".join(buf)), st["body"]))
            i = j
            continue

        i += 1
    return story


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", help="the .md file to convert")
    ap.add_argument("--out", default=None, help="output .pdf (default: alongside)")
    ap.add_argument("--title", default=None, help="title shown in the footer")
    args = ap.parse_args()

    args_source[0] = args.source
    out = args.out or os.path.splitext(args.source)[0] + ".pdf"
    with open(args.source, encoding="utf-8") as fh:
        md = fh.read()

    first = next((l for l in md.split("\n") if l.startswith("# ")), "# Document")
    title = args.title or first[2:].strip()

    st = styles()
    margin = 20 * mm
    page_w, page_h = A4
    width = page_w - 2 * margin

    doc = BaseDocTemplate(out, pagesize=A4,
                          leftMargin=margin, rightMargin=margin,
                          topMargin=18 * mm, bottomMargin=18 * mm,
                          title=title, author="Md. Imdadul Hoque",
                          subject="Master's thesis, University of Bremen")

    def furniture(canvas, _doc):
        canvas.saveState()
        canvas.setStrokeColor(LINE)
        canvas.setLineWidth(0.6)
        canvas.line(margin, 14 * mm, page_w - margin, 14 * mm)
        canvas.setFont("Helvetica", 7.6)
        canvas.setFillColor(MUTED)
        canvas.drawString(margin, 10 * mm, title)
        canvas.drawRightString(page_w - margin, 10 * mm, str(canvas.getPageNumber()))
        canvas.restoreState()

    frame = Frame(margin, 18 * mm, width, page_h - 36 * mm, id="body",
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="page", frames=[frame],
                                       onPage=furniture)])
    try:
        doc.build(convert(md, st, width))
    except PermissionError:
        # Windows locks an open PDF, and the traceback for that is four
        # frames of reportlab internals that say nothing about the cause.
        print("Cannot write %s because it is open in another program."
              % out)
        print("Close the PDF viewer and run this again, or pass --out with "
              "a different name.")
        return 1
    print("wrote %s (%.0f KB)" % (out, os.path.getsize(out) / 1024))


if __name__ == "__main__":
    raise SystemExit(main())
