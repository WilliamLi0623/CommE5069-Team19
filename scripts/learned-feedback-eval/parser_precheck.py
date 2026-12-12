#!/usr/bin/env python3
"""Checks of a parser re-run root that EXTENSION-PARSER.md allows before the results are read.

Prints NO success count and reads no reward. Per run root: episodes started (meta.json) and finished
(summary.json), the totals of finished_normally, invalid_replies, steps and wall_s, the meta.json fields
parse_corrected, evaluator_sha, parser_sha, code_commit, the program hash and the model tag, the number of step
records with a reply, with parse_changed true and without a parse_changed field, replies with a think tag, the
seeds and the episodes per task. A file that a running job has not finished writing is counted as unreadable and
skipped (for steps.jsonl: the line).

usage: parser_precheck.py <run_root> [<run_root> ...]
"""
import glob
import json
import os
import sys


def read_json(path):
    """Parsed JSON object of a file, or None while the file is empty or not completely written."""
    try:
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
    except (OSError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def check(root):
    metas = sorted(glob.glob(os.path.join(root, "*", "*", "run_*", "meta.json")))
    out = dict(root=root, episodes_started=len(metas), episodes_finished=0, finished_normally=0, steps=0,
               invalid_replies=0, wall_s=0.0, parse_corrected_true=0, replies=0, parse_changed_true=0,
               parse_changed_missing=0, think_replies=0, unreadable=0)
    ev, pa, commits, shas, models, seeds, tasks = set(), set(), set(), set(), set(), set(), {}
    for mp in metas:
        d = os.path.dirname(mp)
        m = read_json(mp)
        if m is None:
            out["unreadable"] += 1
            continue
        out["parse_corrected_true"] += m.get("parse_corrected") is True
        ev.add(m.get("evaluator_sha"))
        pa.add(m.get("parser_sha"))
        commits.add(m.get("code_commit"))
        shas.add(m.get("feedback_program_sha"))
        models.add(m.get("model"))
        seeds.add(m.get("seed"))
        sp = os.path.join(d, "summary.json")
        s = read_json(sp) if os.path.exists(sp) else None
        if os.path.exists(sp) and s is None:
            out["unreadable"] += 1
        if s is not None:
            out["episodes_finished"] += 1
            out["finished_normally"] += bool(s.get("finished_normally"))
            out["steps"] += int(s.get("steps") or 0)
            out["invalid_replies"] += int(s.get("invalid_replies") or 0)
            out["wall_s"] += float(s.get("wall_s") or 0.0)
            task = os.path.basename(os.path.dirname(d))
            tasks[task] = tasks.get(task, 0) + 1
        stp = os.path.join(d, "steps.jsonl")
        if os.path.exists(stp):
            for line in open(stp, encoding="utf-8"):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    out["unreadable"] += 1
                    continue
                raw = rec.get("raw_reply")
                if not isinstance(raw, str):
                    continue
                out["replies"] += 1
                if "parse_changed" not in rec:
                    out["parse_changed_missing"] += 1
                elif rec["parse_changed"] is True:
                    out["parse_changed_true"] += 1
                if "<think>" in raw or "</think>" in raw:
                    out["think_replies"] += 1
    out["invalid_share_of_steps"] = round(out["invalid_replies"] / max(out["steps"], 1), 4)
    out["mean_wall_s_per_episode"] = round(out["wall_s"] / max(out["episodes_finished"], 1), 2)
    out["wall_s"] = round(out["wall_s"], 1)
    out["evaluator_sha"] = sorted(str(x) for x in ev)
    out["parser_sha"] = sorted(str(x) for x in pa)
    out["code_commit"] = sorted(str(x) for x in commits)
    out["program_sha"] = sorted(str(x) for x in shas)
    out["model_tag"] = sorted(str(x) for x in models)
    out["n_seeds"] = len(seeds)
    out["seeds"] = sorted(x for x in seeds if x is not None)
    out["episodes_per_task"] = dict(sorted(tasks.items()))
    return out


if __name__ == "__main__":
    for r in sys.argv[1:]:
        print(json.dumps(check(r)))
