# CommE5069 Team 19 Final Report (NeurIPS 2026 Template)

Canonical Git-tracked LaTeX source for the **CommE5069 Reinforcement Learning (Fall 2026)** final report, *"One Feedback Program, Three Uses: Action-Withholding Guidance, Distillation, and RL in Meta-World"*.

## Directory contents

- `main.tex`: Self-contained NeurIPS 2026 `[preprint]` manuscript (`9` pages main text, `20` pages total including `35`-entry bibliography and Appendices A--H). Uses **100% inline TikZ / `pgfplots`** (zero external `\includegraphics` files) and conditionally loads `inputenc` only under pdfLaTeX so both pdfLaTeX and LuaLaTeX/XeLaTeX compile with zero warnings (`Overfull=0`, `Underfull=0`, `InputencWarn=0`, `BibWarn=0`, `LaTeXWarn=0`).
- `references.bib`: `35` verified BibTeX entries (zero BibTeX warnings).
- `neurips_2026.sty`: Official NeurIPS 2026 LaTeX style file.
- `checklist.tex`: NeurIPS paper checklist (included automatically by `make_blind_submission.py`).
- `make_blind_submission.py`: Builds the `27`-page double-blind submission file (`main_blind.tex`, appending `checklist.tex` and removing author/affiliation/course identifiers) with automated zero-anonymity-leak assertions.
- `figures/`, `figures_src/`, `build_standalone_figures.py`: Optional standalone vector PDF figure sources retained for archive/slide export (not required to compile `main.tex`).
- `sync_overleaf.py`: Two-way CLI synchronization (`status`, `pull`, `push`) with Overleaf Free Tier via `pyoverleaf` session cookies.

## Local compilation

```bash
cd report

# Standard [preprint] build (9 pages main text, 20 pages total)
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex

# Optional: generate double-blind submission source and run leak check
python make_blind_submission.py
```

`lualatex` also compiles `main.tex` cleanly with zero `inputenc` or box warnings on TeX Live 2026 (including Overleaf).

## Two-way sync with Overleaf (`sync_overleaf.py`)

Install `pyoverleaf` inside a local virtual environment:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\pip install pyoverleaf
# macOS / Linux:
.venv/bin/pip install pyoverleaf
```

Provide your Overleaf project ID and session cookie in a git-ignored `.env` file at the repository root (never commit cookies or tokens):

```ini
OVERLEAF_PROJECT_ID=6b212397c3b1694d967971d5
OVERLEAF_COOKIE="overleaf_session2=s%3A..."
```

Then run:

```bash
.venv/bin/python report/sync_overleaf.py status
.venv/bin/python report/sync_overleaf.py pull
.venv/bin/python report/sync_overleaf.py push
```
