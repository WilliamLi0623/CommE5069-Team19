"""Generate a verified double-blind NeurIPS submission build (`main_blind.tex`) from `report/main.tex`
without altering the `[preprint]` course-report source.

Transformations:
  1. Replace `\\usepackage[preprint]{neurips_2026}` -> `\\usepackage{neurips_2026}`
  2. Replace `\\author{...}` block -> `\\author{Anonymous Author(s)}`
  3. Replace the `[preprint]` anonymity sentence in Appendix G
  4. Insert `\\newpage\\input{checklist}` before `\\end{document}`
  5. Assert ZERO anonymity leaks across both `main_blind.tex` and `checklist.tex`
"""
from __future__ import annotations

import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
SRC_MAIN = HERE / "main.tex"
SRC_CHECK = HERE / "checklist.tex"
OUT_DIR = pathlib.Path(r"c:\Users\William Li\Desktop\LLF-Feedback-Project\report\overleaf")
OUT_BLIND = OUT_DIR / "main_blind.tex"

LEAK_PATTERNS = [
    r"\bWilliam\b",
    r"CommE5069",
    r"Team\s*19",
    r"\bWaterloo\b",
    r"National\s+Taiwan",
    r"\bNTU\b",
    r"x366li",
    r"WilliamLi0623",
    r"\bwatgpu\b",
    r"waitingweng",
]


def strip_author_block(tex: str) -> str:
    idx = tex.find(r"\author{")
    if idx < 0:
        raise ValueError(r"\author{ not found in main.tex")
    depth = 0
    pos = idx + len(r"\author")
    while pos < len(tex):
        ch = tex[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return tex[:idx] + r"\author{Anonymous Author(s)}" + tex[pos + 1 :]
        pos += 1
    raise ValueError(r"Unbalanced braces in \author{...}")


def main() -> int:
    tex = SRC_MAIN.read_text(encoding="utf-8")
    check = SRC_CHECK.read_text(encoding="utf-8")

    if r"\usepackage[preprint]{neurips_2026}" not in tex:
        raise ValueError("Expected \\usepackage[preprint]{neurips_2026}")
    blind = tex.replace(r"\usepackage[preprint]{neurips_2026}", r"\usepackage{neurips_2026}", 1)
    blind = strip_author_block(blind)

    old_anon = "This manuscript uses \\texttt{[preprint]} for a course final report (team/institution visible) and will be anonymized before any double-blind submission."
    new_anon = "This manuscript is compiled in double-blind submission format; code and audit scripts are scheduled for anonymized release (Checklist Item~5)."
    if old_anon not in blind:
        raise ValueError("Expected [preprint] anonymity sentence in Appendix G")
    blind = blind.replace(old_anon, new_anon, 1)

    if r"\end{document}" not in blind:
        raise ValueError("Missing \\end{document}")
    blind = blind.replace(r"\end{document}", "\\newpage\n\\input{checklist}\n\n\\end{document}", 1)

    # Also drop obvious non-identifying course wording? Check leaks strictly first.
    leaks = []
    for fname, content in (("main_blind.tex", blind), ("checklist.tex", check)):
        # Strip LaTeX comments before checking
        body = "\n".join(l for l in content.splitlines() if not l.lstrip().startswith("%"))
        for pat in LEAK_PATTERNS:
            for m in re.finditer(pat, body, flags=re.I):
                ln = body[: m.start()].count("\n") + 1
                leaks.append(f"{fname}:{ln}: matched /{pat}/ -> {m.group(0)!r}")

    if leaks:
        print("ANONYMITY_LEAK_DETECTED:", file=sys.stderr)
        for lk in leaks:
            print("  " + lk, file=sys.stderr)
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_BLIND.write_text(blind, encoding="utf-8")
    (OUT_DIR / "checklist.tex").write_text(check, encoding="utf-8")
    print(f"BLIND_TEX_OK: {OUT_BLIND} ({len(blind)} bytes), ZERO anonymity leaks detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
