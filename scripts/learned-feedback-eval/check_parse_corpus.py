"""check_parse_corpus.py - replay the reply parser over stored runs (no simulator, no GPU).

    python check_parse_corpus.py runs_fresh32 [more roots ...] [--expect-changes 12]

For every stored reply (steps.jsonl with raw_reply, under any <root>/.../run_*/):

1. Reproduction. The parser that wrote the run (the registered one, or the one with the arithmetic rule if
   meta.json says parse_arithmetic) must give the stored action; an invalid step must parse to nothing.
2. Changes. Replies whose parse differs between the registered parser and the arithmetic rule are listed.
3. Replies that hold an operator between two numbers inside a bracket but are not changed by the rule are
   listed too. The pattern for this list is loose on purpose and decides nothing; it only shows what the
   rule leaves alone (for example a space-separated list such as "[0.03  0.628 0.15 -1.0]").

Exit status 1 if no run is found, if any stored action is not reproduced, or if --expect-changes is given and
the number of changed replies is another one.
"""
import argparse
import collections
import json
import pathlib
import re
import sys

from action_parser import parse_action

_OPERATOR_LIKE = re.compile(r"\d\s*[-+*/x×^%]\s*[-+]?[\d.(]")


def looks_like_arithmetic(text):
    return any(_OPERATOR_LIKE.search(g) for g in re.findall(r"\[([^\[\]]*)\]", text or ""))


def episodes(root):
    """(arm, task, seed, flag, step rows) of every run under root."""
    root = pathlib.Path(root)
    for f in sorted(root.rglob("run_*/steps.jsonl")):
        run = f.parent
        try:
            meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        rel = run.relative_to(root).parts
        arm = "/".join(rel[:-3]) or root.name
        task = run.parent.name.replace("llf-metaworld-", "").replace("-v2", "")
        rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
        yield arm, task, meta.get("seed"), bool(meta.get("parse_arithmetic")), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--expect-changes", type=int, default=None)
    a = ap.parse_args()

    total, per_arm = 0, collections.Counter()
    mismatches, changes, outside = [], [], []
    n_runs = 0
    for root in a.roots:
        for arm, task, seed, flag, rows in episodes(root):
            n_runs += 1
            for r in rows:
                text = r.get("raw_reply")
                if text is None:
                    continue
                total += 1
                per_arm[arm] += 1
                registered, ruled = parse_action(text, False), parse_action(text, True)
                own = ruled if flag else registered
                where = f"{arm} | {task} | seed {seed} | step {r.get('t')}"
                if (own is None) != bool(r.get("invalid")) or (own is not None and own != r.get("action")):
                    mismatches.append(f"{where} | reply {text!r} | stored {r.get('action')!r} | parsed {own!r}")
                if registered != ruled:
                    changes.append(f"{where} | reply {text!r} | registered {registered} | with the rule {ruled}")
                elif looks_like_arithmetic(text):
                    outside.append(f"{where} | reply {text!r} | read as {registered}")

    if n_runs == 0:
        print("no steps.jsonl found under: " + ", ".join(a.roots))
        return 1
    print(f"runs: {n_runs}")
    print(f"replies checked: {total}")
    for arm, n in sorted(per_arm.items()):
        print(f"  {arm}: {n}")
    for title, rows in ((f"stored action not reproduced: {len(mismatches)}", mismatches),
                        (f"parse changes with the rule: {len(changes)}", changes),
                        (f"operator-like form outside the grammar: {len(outside)}", outside)):
        print(title)
        for row in rows:
            print("  " + row)
    bad = bool(mismatches)
    if a.expect_changes is not None and len(changes) != a.expect_changes:
        print(f"FAILED: {len(changes)} changed replies, expected {a.expect_changes}")
        bad = True
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
