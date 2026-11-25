"""Rough text-overflow check for the generated deck (no renderer available): estimates wrapped height per textbox."""
import math
import sys

from pptx import Presentation
from pptx.util import Emu

prs = Presentation(sys.argv[1] if len(sys.argv) > 1 else "reports/FoodoBERT_final_slides.pptx")
bad = 0
for n, slide in enumerate(prs.slides, 1):
    for sh in slide.shapes:
        if not sh.has_text_frame or not sh.text_frame.text.strip():
            continue
        w_in, h_in = Emu(sh.width).inches, Emu(sh.height).inches
        need = 0.0
        for p in sh.text_frame.paragraphs:
            if not p.runs:
                continue
            size = p.runs[0].font.size.pt
            chars_per_line = max(1, (w_in * 72 - 14) / (size * 0.5))  # Calibri avg char ~0.5 em
            lines = max(1, math.ceil(len(p.text) / chars_per_line)) + p.text.count("\n")
            need += lines * size * 1.2 / 72 + (p.space_after.pt if p.space_after else 0) / 72
        if need > h_in + 0.05:
            bad += 1
            print(f"slide {n}: needs ~{need:.2f}in, box {h_in:.2f}in :: {sh.text_frame.text[:60]!r}")
print("overflow candidates:", bad)
