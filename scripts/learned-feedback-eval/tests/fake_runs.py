"""Small synthetic run trees in the layout run_vllm_meta.py writes (test helper, no simulator)."""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from action_parser import parse_reply  # noqa: E402
from summarize_gen2 import FRESH_SEEDS, SHA, TASKS  # noqa: E402

HOLD = "[0.0, 0.6, 0.2, 0.0]"
ARITH = {("drawer-close", s): "[0.006, 0.58, 0.14 - 0.05, 0.0]"
         for s in (205, 206, 218, 233, 248, 257, 258, 267, 283, 326, 355)}
ARITH[("reach", 201)] = "[0.036, 0.836, 0.159 + 0.04, -1]"


def write_run(root, arm, task, k, seed, replies, success, sha, arithmetic=False, finished=True):
    d = pathlib.Path(root) / arm / "facts" / f"llf-metaworld-{task}-v2" / f"run_{k:02d}"
    d.mkdir(parents=True, exist_ok=True)
    meta = dict(env=f"llf-metaworld-{task}-v2", run=k, seed=seed, feedback_program_sha=sha)
    if arithmetic:
        meta["parse_arithmetic"] = True
    (d / "meta.json").write_text(json.dumps(meta))
    steps = [dict(t=0, raw_reply=None, action=None, invalid=False)]
    for t, reply in enumerate(replies, 1):
        action, extra = parse_reply(reply, arithmetic)
        steps.append(dict(t=t, raw_reply=reply, action=action or HOLD, invalid=action is None, **extra))
    (d / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in steps))
    (d / "summary.json").write_text(json.dumps(dict(
        run=k, seed=seed, steps=len(replies), success=bool(success), finished_normally=finished)))
    return d


def plain_replies(task, seed, n=3):
    base = (TASKS.index(task) + 1) / 20
    return [f"[{base}, 0.{seed % 100:02d}, 0.{t}, 1]" for t in range(1, n + 1)]


def write_arm(root, arm, program, arithmetic=False, solved=lambda task, seed: False, replies=None):
    """One complete arm: nine tasks x 32 fresh seeds. Gen-1 holds the 12 arithmetic first replies."""
    for task in TASKS:
        for k, seed in enumerate(FRESH_SEEDS, 1):
            r = plain_replies(task, seed)
            if program == "Gen-1" and (task, seed) in ARITH:
                r[0] = ARITH[(task, seed)]
            if replies:
                r = replies(task, seed, r)
            write_run(root, arm, task, k, seed, r, solved(task, seed), SHA[program], arithmetic)
