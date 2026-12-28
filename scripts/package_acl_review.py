"""Build and check a single-editor-file Overleaf archive."""
from pathlib import Path
import os
import re
import subprocess
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1] / "paper_assets/04_manuscript/acl2027"


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def embedded(name):
    return (f"\\begin{{filecontents*}}[overwrite]{{{name}}}\n"
            + read(name).rstrip() + "\n\\end{filecontents*}\n")


def build():
    text = read("main.tex").replace(r"\input{architecture}", read("architecture.tex").rstrip())
    text = re.sub(r"\\csname @@input\\endcsname (\w+\.tex) *",
                  lambda match: "\n" + read(match[1]), text)
    figures = re.findall(r"\\includegraphics\[.*?\]\{([^{}]+\.pdf)\}", text)
    for name in set(figures):
        text = text.replace("{" + name + "}", "{figures/" + name + "}")
    text = text.replace(r"\usepackage[review]{acl}",
                        "% ACL template (fold this block). Search for \\title to edit the paper.\n"
                        + embedded("acl.sty") + r"\usepackage[review]{acl}")
    text = text.replace(r"\end{document}", "% Bibliography data and ACL style for BibTeX\n"
                        + embedded("fedmatrix_acl.bib") + embedded("acl_natbib.bst")
                        + r"\end{document}")
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        path = Path(folder)
        archive = path / "acl_review_source.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("main.tex", text)
            for name in sorted(set(figures)):
                z.write(ROOT / name, "figures/" + name)
        with zipfile.ZipFile(archive) as z:
            z.extractall(path)
        subprocess.run(["latexmk", "-pdf", "-halt-on-error", "-interaction=nonstopmode",
                        "main.tex"], cwd=path, check=True)
        log = (path / "main.log").read_text(errors="replace")
        if re.search(r"undefined on input|undefined references|multiply defined|Overfull", log):
            raise RuntimeError("Check references and layout before replacing the archive")
        def pages(directory):
            raw = subprocess.check_output(["pdftotext", "-raw", directory / "main.pdf", "-"])
            return [p.split() for p in raw.split(b"\f")]

        new, old = pages(path), pages(ROOT)
        if new != old:
            raise RuntimeError("Review PDF text or pagination changed")
        os.replace(archive, ROOT / archive.name)


if __name__ == "__main__":
    build()
