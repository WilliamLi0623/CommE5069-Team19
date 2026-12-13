"""check_parse_corpus.py - the registered and the corrected action parser on stored replies.

Walks run roots laid out as <root>/facts/<task>/run_XX/steps.jsonl (one root per arm; the arm is the folder name).
With the flag off it checks that parse_action gives the stored action for every reply (None for a reply stored as
invalid) and exits 1 if not. With the flag on it counts, per arm: the replies whose parse changes, by rule; the
replies that become invalid, split by whether the reply reached the token limit (completion_tokens of the step
>= max_tokens of meta.json); the replies in which no four-number list ends its line (read as the last list, or
invalid at the token limit); the replies with two or more differing four-number lists; and the episodes without a
changed reply. Reads replies, stored actions, invalid flags, token counts, and the seed and max_tokens of meta.json;
no success field.

    python check_parse_corpus.py <root> [<root> ...] [--list]
"""
import argparse
import json
import pathlib
import sys

from action_parser import list_candidates, parse_action, parse_changes, parse_corrected_step

RULES = ("minus", "arithmetic", "list", "no action")


def replies(root):
    """Yield (task, seed, step, reply, stored action, stored invalid, episode id, cut) for every reply of one root.
    cut is None when the step record has no completion_tokens (records written before the field existed)."""
    for task_dir in sorted((pathlib.Path(root) / "facts").glob("*")):
        for run in sorted(task_dir.glob("run_*")):
            try:
                meta = json.load(open(run / "meta.json", encoding="utf-8"))
            except (OSError, ValueError):
                meta = {}
            seed, max_tokens = meta.get("seed"), meta.get("max_tokens") or 256
            try:
                f = open(run / "steps.jsonl", encoding="utf-8")
            except OSError:
                continue
            with f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if isinstance(rec.get("raw_reply"), str):
                        tokens = rec.get("completion_tokens")
                        yield (task_dir.name, seed, rec.get("t"), rec["raw_reply"], rec.get("action"),
                               bool(rec.get("invalid")), (task_dir.name, run.name),
                               None if tokens is None else tokens >= max_tokens)


def check_arm(root, show_list=False):
    c = dict(replies=0, mismatch=0, changed=0, invalid_after=0, invalid_after_cut=0, multi=0, multi_changed=0,
             multi_step2=0, multi_not_last=0, multi_none_final=0, none_final_read=0, none_final_cut=0, at_limit=0,
             no_tokens=0, longest=0,
             rules={r: 0 for r in RULES}, episodes=set(), changed_episodes=set())
    examples = []
    for task, seed, step, reply, action, invalid, ep, cut in replies(root):
        c["replies"] += 1
        c["no_tokens"] += cut is None
        c["longest"] = max(c["longest"], len(reply))
        cut = bool(cut)                      # a reply without a token count is taken as not at the limit
        c["at_limit"] += cut
        c["episodes"].add(ep)
        registered = parse_action(reply)
        if registered != (None if invalid else action):
            c["mismatch"] += 1
            if len(examples) < 5:
                examples.append((task, seed, step, registered, action, invalid))
        _, corrected, rule = parse_changes(reply, cut)
        cands = list_candidates(reply)
        multi = len(set(cands)) >= 2
        c["multi"] += multi
        how = parse_corrected_step(reply, cut)[1]
        none_final = how in ("list", "list-arith", "cut") and not list_candidates(reply, ends_line=True)
        c["none_final_read"] += none_final and how != "cut"
        c["none_final_cut"] += how == "cut"
        if multi and how in ("list", "list-arith", "cut"):
            c["multi_step2"] += 1
            c["multi_not_last"] += corrected is not None and corrected != cands[-1]
            c["multi_none_final"] += none_final
        if rule is not None:
            c["changed"] += 1
            c["rules"][rule] += 1
            c["changed_episodes"].add(ep)
            c["multi_changed"] += multi
            c["invalid_after"] += corrected is None
            c["invalid_after_cut"] += corrected is None and cut
            if show_list:
                head = " ".join(reply.split())[:80]
                print(f"  {task} seed {seed} step {step} [{rule}] registered {registered} corrected {corrected} | {head}")
    return c, examples


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--list", action="store_true", help="print every changed reply")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    bad = 0
    empty = []
    for root in a.roots:
        name = pathlib.Path(root).name
        if a.list:
            print(f"## {name}: changed replies")
        c, examples = check_arm(root, a.list)
        bad += c["mismatch"]
        if c["replies"] == 0:
            empty.append(str(root))
        n_ep = len(c["episodes"])
        print(f"{name}: {c['replies']} replies in {n_ep} episodes; {c['at_limit']} replies reached the token limit"
              + (f" (completion_tokens not recorded for {c['no_tokens']} replies, taken as not at the limit; the "
                 f"longest reply has {c['longest']} characters)" if c["no_tokens"] else ""))
        print(f"  flag off: {c['mismatch']} replies differ from the stored action"
              + ("" if not c["mismatch"] else f" (first: {examples})"))
        print(f"  flag on: {c['changed']} replies change (" + ", ".join(f"{r} {c['rules'][r]}" for r in RULES) + ")")
        print(f"    become invalid: {c['invalid_after']} (reached the token limit: {c['invalid_after_cut']}, "
              f"did not: {c['invalid_after'] - c['invalid_after_cut']})")
        print(f"    no four-number list ends its line: read as the last list {c['none_final_read']}, "
              f"invalid at the token limit {c['none_final_cut']}")
        print(f"    replies with two or more differing four-number lists: {c['multi']} (of them changed: "
              f"{c['multi_changed']}); handled by step 2: {c['multi_step2']}; the list read is not the last list: "
              f"{c['multi_not_last']}; no list ends its line: {c['multi_none_final']}")
        print(f"    episodes with no changed reply: {n_ep - len(c['changed_episodes'])} of {n_ep}")
    if empty:
        print("FAIL: no replies found under " + ", ".join(empty))
        sys.exit(1)
    if bad:
        print(f"FAIL: {bad} replies differ from the stored action with the flag off")
        sys.exit(1)
    print("OK: the registered parser reproduces every stored action")


if __name__ == "__main__":
    main()
