# CommE5069 Team 19 — Final Report (NeurIPS 2026 Template)

Canonical Git-tracked LaTeX source for the **CommE5069 Reinforcement Learning (Fall 2026)** final report, synced with Overleaf project `6b212397c3b1694d967971d5`.

Keeping the LaTeX source in `report/` gives all four team members full Git version history, pull-request diffs, and unlimited collaboration without hitting Overleaf Free Tier's 1-collaborator limit or compile-time cap.

## Directory Contents

- `main.tex` — Self-contained NeurIPS 2026 `[preprint]` manuscript (`<= 9.0` pages main text, `13` pages total including verified bibliography and Appendices A–F). Uses pre-compiled vector PDFs in `figures/` when present (`~2.5s` compile) with an automatic `\IfFileExists` inline `pgfplots` fallback.
- `references.bib` — Programmatically verified BibTeX entries (22 entries cross-checked against arXiv, CrossRef, and OpenAlex).
- `neurips_2026.sty` — Official NeurIPS 2026 LaTeX style file.
- `checklist.tex` — Standalone NeurIPS paper checklist file from the Overleaf project.
- `figures/` & `figures_src/` — Standalone vector PDFs (`fig1_discrim.pdf`, `fig2_rl_mt3.pdf`) compiled at exact `5.5in` NeurIPS `\textwidth` by `build_standalone_figures.py` so Overleaf compiles in `< 3s`.
- `sync_overleaf.py` — Two-way CLI synchronization (`status`, `pull`, `push`) with Overleaf Free Tier via `pyoverleaf` session cookies (no paid Overleaf Git Bridge required).

## 1. Local Compilation

```bash
cd report

# Optional: rebuild standalone vector PDF figures after editing tikzpicture source
python build_standalone_figures.py

# Compile manuscript (verifies <= 9.0 pages main text via \label{end:maintext})
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

## 2. Two-Way Sync with Overleaf Free Tier (`sync_overleaf.py`)

Set up a local virtual environment once (never install globally):

```bash
python -m venv .venv
# Windows:
.venv\Scripts\pip install pyoverleaf
# macOS / Linux:
.venv/bin/pip install pyoverleaf
```

Provide your Overleaf browser session cookie in a git-ignored `.env` file at the repository root (never commit cookies or tokens):

```ini
OVERLEAF_PROJECT_ID=6b212397c3b1694d967971d5
OVERLEAF_COOKIE="overleaf_session2=s%3A..."
```

*(Alternatively, pass `--from-browser` if logged into Overleaf in local Chrome/Firefox supported by `pyoverleaf`.)*

Then run:

```bash
# 1. Compare local Git working tree against live Overleaf files (read-only)
.venv/bin/python report/sync_overleaf.py status

# 2. Pull any edits made in the Overleaf web UI into report/ (then inspect with `git diff`)
.venv/bin/python report/sync_overleaf.py pull

# 3. Push local Git-tracked LaTeX & vector PDF figures up to Overleaf
.venv/bin/python report/sync_overleaf.py push
```
