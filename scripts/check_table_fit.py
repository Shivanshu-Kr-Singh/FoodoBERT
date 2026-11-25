"""Estimate rendered table heights and report overlap with shapes below (python-pptx tables grow with content)."""
import math
import sys

from pptx import Presentation
from pptx.util import Emu

prs = Presentation(sys.argv[1] if len(sys.argv) > 1 else "reports/FoodoBERT_final_slides.pptx")
for n, slide in enumerate(prs.slides, 1):
    for sh in slide.shapes:
        if not sh.has_table:
            continue
        t = sh.table
        total = 0.0
        for r in t.rows:
            row_h = 0.0
            for ci, c in enumerate(r.cells):
                size = c.text_frame.paragraphs[0].runs[0].font.size.pt
                w = Emu(t.columns[ci].width).inches * 72 - 14
                lines = max(1, math.ceil(len(c.text_frame.text) / max(1, w / (size * 0.5))))
                row_h = max(row_h, lines * size * 1.2 / 72 + 0.12)
            total += max(row_h, Emu(r.height).inches)
        top = Emu(sh.top).inches
        below = [Emu(o.top).inches for o in slide.shapes if o is not sh and Emu(o.top).inches > top + 0.3
                 and Emu(o.left).inches < Emu(sh.left + sh.width).inches and Emu(o.left + o.width).inches > Emu(sh.left).inches]
        nxt = min(below) if below else 7.5
        flag = "OVERLAP" if top + total > nxt else "ok"
        print(f"slide {n}: table top {top:.2f} est bottom {top + total:.2f} next shape {nxt:.2f} -> {flag}")
