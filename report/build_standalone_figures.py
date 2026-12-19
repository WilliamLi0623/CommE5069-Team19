"""Compile tight-cropped pure-vector PDFs (fig1_discrim.pdf, fig2_rl_mt3.pdf) from main.tex.

Uses standard `article` + exact 5.5in NeurIPS textwidth (requiring zero extra LaTeX packages
such as `standalone`) and trims the PDF CropBox/MediaBox losslessly via PyMuPDF (`pymupdf`)
to the exact vector drawing bounding box. Reduces `main.tex` compile time from ~18s to ~2.5s.
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import tempfile

import pymupdf

PREAMBLE = r"""\documentclass{article}
\usepackage[preprint]{neurips_2026}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\renewcommand{\ttdefault}{lmtt}
\usepackage{amsmath,amsfonts}
\usepackage{xcolor}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\definecolor{cnone}{HTML}{7F8C8D}
\definecolor{cgen0}{HTML}{56B4E9}
\definecolor{cgen1}{HTML}{0072B2}
\definecolor{cdir}{HTML}{009E73}
\definecolor{cact}{HTML}{14213D}
\definecolor{chn0}{HTML}{F4A582}
\definecolor{chn}{HTML}{D55E00}
\newcommand{\sftrl}{\texttt{SFT$\to$RL}}
\pagestyle{empty}
\begin{document}
\noindent\begin{minipage}{\textwidth}
\centering
"""

POSTAMBLE = r"""
\end{minipage}
\end{document}
"""

TIKZ_RE = re.compile(r"(\\begin\{tikzpicture\}.*?\\end\{tikzpicture\})", re.DOTALL)


def crop_pdf_vector(src_pdf: pathlib.Path, dst_pdf: pathlib.Path, pad_pt: float = 1.5) -> None:
    doc = pymupdf.open(str(src_pdf))
    page = doc[0]
    rect = pymupdf.Rect()
    for b in page.get_text("blocks"):
        rect |= pymupdf.Rect(b[:4])
    for d in page.get_drawings():
        if d.get("rect"):
            rect |= d["rect"]
    rect = pymupdf.Rect(
        max(0.0, rect.x0 - pad_pt),
        max(0.0, rect.y0 - pad_pt),
        min(page.rect.x1, rect.x1 + pad_pt),
        min(page.rect.y1, rect.y1 + pad_pt),
    )
    page.set_cropbox(rect)
    doc.save(str(dst_pdf), garbage=4, deflate=True)
    doc.close()


def build_all(report_dir: pathlib.Path) -> list[pathlib.Path]:
    main_tex = (report_dir / "main.tex").read_text(encoding="utf-8")
    matches = TIKZ_RE.findall(main_tex)
    if len(matches) < 2:
        raise RuntimeError(f"Expected >=2 tikzpicture blocks in main.tex, found {len(matches)}")

    src_dir = report_dir / "figures_src"
    out_dir = report_dir / "figures"
    src_dir.mkdir(exist_ok=True)
    out_dir.mkdir(exist_ok=True)
    sty_src = report_dir / "neurips_2026.sty"

    names = ["fig1_discrim", "fig2_rl_mt3"]
    built: list[pathlib.Path] = []
    for name, tikz_code in zip(names, matches[:2]):
        tex_content = PREAMBLE + tikz_code.strip() + POSTAMBLE
        src_path = src_dir / f"{name}.tex"
        src_path.write_text(tex_content, encoding="utf-8", newline="\n")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            (tmp_p / "neurips_2026.sty").write_bytes(sty_src.read_bytes())
            (tmp_p / f"{name}.tex").write_text(tex_content, encoding="utf-8", newline="\n")
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"],
                cwd=tmp_p,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            pdf_out = out_dir / f"{name}.pdf"
            crop_pdf_vector(tmp_p / f"{name}.pdf", pdf_out)
            built.append(pdf_out)
            print(f"Built {pdf_out} ({pdf_out.stat().st_size:,} bytes)")
    return built


if __name__ == "__main__":
    here = pathlib.Path(__file__).resolve().parent
    build_all(here)
