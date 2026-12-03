#!/usr/bin/env python3
"""
Convert report/report.md into report/report.docx (uses python-docx).

Run inside the project venv:
    ./.venv/bin/python code/make_report.py
"""
import re
import sys
from pathlib import Path
from docx import Document
from docx.shared import Pt

BASE = Path(__file__).resolve().parent.parent
MD = BASE / "report" / "report.md"
OUT = BASE / "report" / "report.docx"

INLINE = re.compile(r"(\*\*.+?\*\*|`.+?`)")


def add_runs(paragraph, text):
    for tok in INLINE.split(text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = paragraph.add_run(tok[2:-2])
            r.bold = True
        elif tok.startswith("`") and tok.endswith("`"):
            r = paragraph.add_run(tok[1:-1])
            r.font.name = "Courier New"
        else:
            paragraph.add_run(tok)


def main():
    doc = Document()
    lines = MD.read_text().split("\n")
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        # table
        if line.strip().startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            rows = [[c.strip() for c in r.strip("|").split("|")]
                    for r in tbl_lines if not re.fullmatch(r"\|[\s\-:|]+\|", r)]
            ncols = max(len(r) for r in rows)
            table = doc.add_table(rows=0, cols=ncols)
            table.style = "Light Grid Accent 1"
            for r in rows:
                cells = table.add_row().cells
                for c, val in enumerate(r):
                    cells[c].text = val.replace("**", "")
            i += 0
            continue
        # headings
        if line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=3)
        elif line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=2)
        elif line.startswith("# "):
            doc.add_heading(line[2:].strip(), level=1)
        # bullet
        elif line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            add_runs(p, line[2:].strip())
        else:
            p = doc.add_paragraph()
            add_runs(p, line.strip())
        i += 1

    doc.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
