"""Remove the original lettering from the vector diagram before re-typesetting it."""
from pathlib import Path
from pypdf import PdfReader, PdfWriter

assets = Path(__file__).resolve().parents[1] / 'paper_assets'
base = assets / '05_figures/fig_structure/preview/fig2_text_aligned_final.pdf'
writer = PdfWriter()
writer.add_page(PdfReader(base).pages[0])
writer.remove_text()
assert not writer.pages[0].extract_text().strip()
writer.write(assets / '04_manuscript/acl2027/system.pdf')
