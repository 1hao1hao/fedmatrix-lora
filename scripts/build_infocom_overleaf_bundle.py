#!/usr/bin/env python3
"""Build a minimal, self-contained Overleaf bundle for the INFOCOM paper."""

from __future__ import annotations

import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper_assets/04_manuscript"
OUT = PAPER / "overleaf_package"

FIGURES = {
    f"paper_assets/04_manuscript/figures/{name}":
        f"figures/{name}"
    for name in (
        "fig1_matrix_motivation.pdf",
        "fig2_method_overview.pdf",
        "fig3_main_results.pdf",
        "fig4_budget_curves.pdf",
        "fig5_time_curves.pdf",
    )
}

LOCAL_FONT_BLOCK = r"""\setmainfont[
  Path=/share/home/202520143645/texlive/2026/texmf-dist/fonts/opentype/public/tex-gyre/,
  UprightFont=texgyretermes-regular.otf,
  BoldFont=texgyretermes-bold.otf,
  ItalicFont=texgyretermes-italic.otf,
  BoldItalicFont=texgyretermes-bolditalic.otf
]{TeX Gyre Termes}
\setCJKmainfont[
  Path=/share/home/202520143645/texlive/2026/texmf-dist/fonts/opentype/public/fandol/,
  UprightFont=FandolSong-Regular.otf,
  BoldFont=FandolSong-Bold.otf,
  ItalicFont=FandolKai-Regular.otf
]{FandolSong}"""

PORTABLE_FONT_BLOCK = r"""\setmainfont{texgyretermes-regular.otf}[
  BoldFont=texgyretermes-bold.otf,
  ItalicFont=texgyretermes-italic.otf,
  BoldItalicFont=texgyretermes-bolditalic.otf
]
\setCJKmainfont{FandolSong-Regular.otf}[
  BoldFont=FandolSong-Bold.otf,
  ItalicFont=FandolKai-Regular.otf
]"""


def prepare_source(source: Path, destination: Path) -> None:
    text = source.read_text(encoding="utf-8")
    for project_path, bundle_path in FIGURES.items():
        text = text.replace(project_path, bundle_path)
    destination.write_text(text, encoding="utf-8")


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "figures").mkdir(parents=True)

    prepare_source(PAPER / "main.tex", OUT / "main.tex")
    prepare_source(PAPER / "main_zh.tex", OUT / "main_zh.tex")
    shutil.copy2(PAPER / "IEEEtran.cls", OUT / "IEEEtran.cls")
    shutil.copy2(PAPER / "infocom_2027/reference_doi_registry.csv", OUT / "reference_doi_registry.csv")
    shutil.copy2(PAPER / "infocom_2027/reference_doi_registry.md", OUT / "reference_doi_registry.md")

    for project_path, bundle_path in FIGURES.items():
        shutil.copy2(ROOT / project_path, OUT / bundle_path)

    readme = """INFOCOM 2027 Overleaf bundle

Main submission reconstruction: main.tex (compile with pdfLaTeX)
Chinese reading copy: main_zh.tex (compile with XeLaTeX)

The bibliography is embedded in each TeX source, so no .bib file is required.
reference_doi_registry.csv lists publication and arXiv DOIs for verification.
Set main.tex as the Overleaf Main document.
Generated PDFs, auxiliary files, experiment logs, and raw results are intentionally excluded.
"""
    (OUT / "README.txt").write_text(readme, encoding="utf-8")

    archive = shutil.make_archive(str(PAPER / "overleaf_package"), "zip", OUT)
    print(OUT.relative_to(ROOT))
    print(Path(archive).relative_to(ROOT))


if __name__ == "__main__":
    main()
