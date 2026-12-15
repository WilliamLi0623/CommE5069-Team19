"""Gen-4 feedback program for Qwen4-35B-A3B-FP8: per plan family, the position-stage state line of Gen-1 or of Gen-3.

Gen-3 (feedback_mw_gen3.py) is Gen-1 (feedback_mw_gen1.py) with the position-stage state line stated from the hand's
side. On the 27 external tasks (seeds 401, 403-421) across three replicate runs per text of Qwen4-35B-A3B-FP8, the
mean per-family differences (Gen-3 minus Gen-1) on the position tasks of each plan family are:
  push -6.00 of 60, press +0.33 of 120, linear -1.67 of 80, rotate +8.33 of 80.
The rule registered in results/learned-feedback-eval/gen2/FOLLOWUPS.md takes Gen-3's line for a plan family when that
sum is positive and keeps Gen-1's line otherwise (a tie keeps Gen-1). For Qwen4-35B-A3B-FP8 that selects:
{press, rotate}.

This file has no text of its own. It writes exactly Gen-3's text for a task whose plan family (spec.family, as the
program runs it) is in FAMILIES and exactly Gen-1's text for every other task, by calling the two frozen programs,
and it refuses to load if either file differs from its registered sha256. The planner, the knowledge files, the
instruction and the direction and action lines are Gen-1's; Gen-3 does not change them.

Level rule: unchanged. The facts level has no action vector and no movement command.
"""
import hashlib
import pathlib

import feedback_mw_gen1 as _gen1
import feedback_mw_gen3 as _gen3
from feedback_mw_gen1 import *  # noqa: F401,F403

FAMILIES = frozenset({"press", "rotate"})

GEN1_SHA256 = "5356fb6a3d514ad09079d01f20747ca5c1c7335f2eaec1eb4a066a111c726bc0"
GEN3_SHA256 = "3450d61bfd17e881ba4c229107a03aabfba1b99a2e3985c36c17c8100565817b"
for _mod, _sha in ((_gen1, GEN1_SHA256), (_gen3, GEN3_SHA256)):
    if hashlib.sha256(pathlib.Path(_mod.__file__).read_bytes()).hexdigest() != _sha:
        raise RuntimeError(f"{_mod.__file__} is not the frozen program (sha256 {_sha[:12]}...)")
if not FAMILIES or not FAMILIES <= {"push", "press", "linear", "rotate"}:
    raise RuntimeError(f"FAMILIES must name plan families with a position stage, not {sorted(FAMILIES)!r}")


def make_feedback(task_spec, state, info, trajectory, level="action") -> str:
    prog = _gen3 if task_spec.family in FAMILIES else _gen1
    return prog.make_feedback(task_spec, state, info, trajectory, level=level)
