#!/usr/bin/env python3
"""Render the blog Markdown to a Word .docx (tables + embedded images).

Deliberately small: it handles exactly the Markdown the blog uses — ATX headings,
pipe tables, bullet lists, images, and inline **bold** / *italic* / `code` / [links].
No external binaries (no pandoc); only python-docx.

    python blog/md_to_docx.py                       # blog/*.md -> same-name .docx
    python blog/md_to_docx.py path/to/post.md out.docx
"""
import os
import re
import sys

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\)|\*[^*]+?\*)")
LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
SEP_ROW = re.compile(r"^:?-{2,}:?$")


def add_hyperlink(paragraph, url, text):
    part = paragraph.part
    r_id = part.relate_to(
        url, docx.opc.constants.RELATIONSHIP_TYPE.HYPERLINK, is_external=True
    )
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    rpr.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    rpr.append(underline)
    run.append(rpr)
    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    link.append(run)
    paragraph._p.append(link)


def add_runs(paragraph, text, bold=False, italic=False):
    """Emit text into `paragraph`, honoring nested inline markdown."""
    pos = 0
    for m in INLINE.finditer(text):
        pre = text[pos : m.start()]
        if pre:
            r = paragraph.add_run(pre)
            r.bold, r.italic = bold, italic
        tok = m.group(1)
        if tok.startswith("**"):
            add_runs(paragraph, tok[2:-2], bold=True, italic=italic)
        elif tok.startswith("`"):
            r = paragraph.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.bold, r.italic = bold, italic
        elif tok.startswith("["):
            lm = LINK.match(tok)
            add_hyperlink(paragraph, lm.group(2), lm.group(1))
        elif tok.startswith("*"):
            add_runs(paragraph, tok[1:-1], bold=bold, italic=True)
        pos = m.end()
    tail = text[pos:]
    if tail:
        r = paragraph.add_run(tail)
        r.bold, r.italic = bold, italic


def split_row(line):
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return cells


def build(md_path, out_path):
    base = os.path.dirname(os.path.abspath(md_path))
    lines = open(md_path, encoding="utf-8").read().split("\n")
    doc = docx.Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)

    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            continue

        # heading
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            text = line[level:].strip()
            h = doc.add_heading("", level=0 if level == 1 else min(level - 1, 4))
            add_runs(h, text)
            i += 1
            continue

        # image
        if line.lstrip().startswith("!["):
            m = re.match(r"!\[[^\]]*\]\(([^)]+)\)", line.strip())
            path = os.path.join(base, m.group(1))
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(path, width=Inches(5.8))
            i += 1
            continue

        # table
        if line.lstrip().startswith("|"):
            block = []
            while i < n and lines[i].lstrip().startswith("|"):
                block.append(lines[i])
                i += 1
            rows = [split_row(r) for r in block]
            rows = [r for r in rows if not all(SEP_ROW.match(c or "-") for c in r)]
            ncols = max(len(r) for r in rows)
            t = doc.add_table(rows=0, cols=ncols)
            t.style = "Light Grid Accent 1"
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for ri, row in enumerate(rows):
                cells = t.add_row().cells
                for ci in range(ncols):
                    val = row[ci] if ci < len(row) else ""
                    para = cells[ci].paragraphs[0]
                    add_runs(para, val, bold=(ri == 0))
            continue

        # bullet list
        if line.lstrip().startswith("- "):
            while i < n and (
                lines[i].lstrip().startswith("- ")
                or (lines[i].startswith("  ") and lines[i].strip())
            ):
                if lines[i].lstrip().startswith("- "):
                    item = [lines[i].lstrip()[2:].strip()]
                    i += 1
                    while i < n and lines[i].startswith("  ") and lines[i].strip() \
                            and not lines[i].lstrip().startswith("- "):
                        item.append(lines[i].strip())
                        i += 1
                    p = doc.add_paragraph(style="List Bullet")
                    add_runs(p, " ".join(item))
                else:
                    i += 1
            continue

        # paragraph (gather until blank or a block starter)
        buf = []
        while i < n and lines[i].strip() and not re.match(
            r"^\s*(#|!\[|\||- )", lines[i]
        ):
            buf.append(lines[i].strip())
            i += 1
        p = doc.add_paragraph()
        add_runs(p, " ".join(buf))

    doc.save(out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        build(sys.argv[1], sys.argv[2])
    elif len(sys.argv) == 2:
        src = sys.argv[1]
        build(src, os.path.splitext(src)[0] + ".docx")
    else:
        here = os.path.dirname(os.path.abspath(__file__))
        src = os.path.join(here, "fine-tuning-a-decision-model.md")
        build(src, os.path.splitext(src)[0] + ".docx")
