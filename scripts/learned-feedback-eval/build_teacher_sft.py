"""build_teacher_sft.py - turn the successful episodes of a teacher model into a multi-turn SFT dataset.

The program-taught students (results/learned-feedback-eval/gen2/DISTILL-MATCHED.md) were trained on demonstrations that
feedback_mw.py produced itself. This script builds the matching dataset for a MODEL teacher: episodes that an LLM ran
with run_vllm_meta.py (eval style team, feedback level facts) on the same (task, seed) pairs, written in the same
conversation format as collect_matched_sft.py:

    system     the environment's instruction + FORMAT_HINT_MW
    user       "Observation: <observation before the step>"
    assistant  "Action: [x, y, z, g]"      the action that was executed at that step, three decimals

Rules (registered in results/learned-feedback-eval/gen2/FOLLOWUPS.md):
  - only (task, seed) pairs listed in --pairs-from are used, and every such pair must have exactly one finished episode;
  - an episode is used only if it ended in success and has no invalid reply;
  - nothing of the teacher's prompt, feedback or reply text enters the dataset, only observations and executed actions;
  - with --max-cost-ratio R the dataset is refused when its training cost is more than R times that of the
    --pairs-from dataset. The cost of a dataset is the number of characters a trainer with one example per assistant
    turn reads: the sum, over the assistant turns, of the length of the conversation up to and including that turn.

    python build_teacher_sft.py --runs runs_teacher27b/stay24 runs_teacher27b/orig8 \
        --pairs-from sft_matched/sft_matched_32tasks.jsonl --out sft_teacher27b/sft_teacher27b_32tasks.jsonl \
        --expect-program-sha 5356fb6a3d51 --expect-commit <40 hex> --min-conversations 100 --max-cost-ratio 1.2

Exit status 1 when a check fails or fewer than --min-conversations episodes remain; the output file is then not kept.
Standard library only (plus fresh_layout_seeds.py from --work-dir).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import pathlib
import sys

FORMAT_HINT_MW = (
    "Reply with at most two sentences of reasoning, then a final line of the form\n"
    "Action: [x, y, z, g]\n"
    "with four numbers: the target gripper position x, y, z in the same "
    "coordinates as the observation, and g = 0 to open or 1 to close the gripper."
)


def read_json(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def read_steps(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_rows(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_pairs(path):
    """The (env, seed) pairs of a dataset written by collect_matched_sft.py, in file order."""
    pairs = [(r["env"], int(r["seed"])) for r in load_rows(path)]
    if len(set(pairs)) != len(pairs):
        raise ValueError(f"{path} lists a (task, seed) pair twice")
    return pairs


def training_cost(rows):
    """Characters read by a trainer that makes one example per assistant turn (the prefix up to that turn)."""
    total = 0
    for r in rows:
        seen = 0
        for m in r["messages"]:
            seen += len(m["content"])
            if m["role"] == "assistant":
                total += seen
    return total


def action_text(action):
    a = action if isinstance(action, list) else json.loads(action)
    if len(a) != 4:
        raise ValueError(f"action does not have four numbers: {action!r}")
    nums = [float(x) for x in a]
    if not all(math.isfinite(x) for x in nums):
        raise ValueError(f"action has non-finite number: {action!r}")
    v = [round(max(-1.0, min(1.0, x)), 3) for x in nums]
    return f"Action: [{v[0]:.3f}, {v[1]:.3f}, {v[2]:.3f}, {v[3]:.3f}]"


def conversation(meta, steps):
    """The messages of one episode: one user and one assistant turn per executed step, ending with the last action."""
    if not steps or steps[0].get("t") != 0 or steps[0].get("action") is not None:
        raise ValueError("steps.jsonl does not start with the reset row t = 0")
    if [s.get("t") for s in steps] != list(range(len(steps))):
        raise ValueError("steps.jsonl rows are not numbered 0, 1, 2, ...")
    messages = [{"role": "system", "content": str(meta["env_instruction"]).strip() + "\n\n" + FORMAT_HINT_MW}]
    for prev, cur in zip(steps, steps[1:]):
        messages.append({"role": "user", "content": "Observation: " + prev["observation"]})
        messages.append({"role": "assistant", "content": action_text(cur["action"])})
    return messages


def scan(run_roots, level):
    """Every finished or unfinished episode folder under <root>/<level>/<env>/run_*: (env, seed) -> list of folders."""
    found = collections.defaultdict(list)
    for root in run_roots:
        for summary in sorted(pathlib.Path(root).glob(f"{level}/*/run_*/summary.json")):
            run_dir = summary.parent
            s = read_json(summary)
            found[(run_dir.parent.name, int(s["seed"]))].append(run_dir)
    return found


def build(run_roots, level, pairs, expect_sha, expect_commit, layout_index):
    """(rows, stats, problems). rows are the dataset records; problems is empty when every check passed."""
    problems = []
    found = scan(run_roots, level)
    per_task = collections.OrderedDict()
    rows = []
    for env, seed in pairs:
        task = env[len("llf-metaworld-"):-len("-v2")]
        st = per_task.setdefault(task, dict(pairs=0, finished=0, success=0, with_invalid=0, conversations=0,
                                            assistant_turns=0))
        st["pairs"] += 1
        dirs = found.get((env, seed), [])
        if len(dirs) != 1:
            problems.append(f"{env} seed {seed}: {len(dirs)} episode folders, expected 1")
            continue
        run_dir = dirs[0]
        summary, meta = read_json(run_dir / "summary.json"), read_json(run_dir / "meta.json")
        if not summary.get("finished_normally"):
            problems.append(f"{run_dir}: not finished normally")
            continue
        st["finished"] += 1
        for key, want in (("env", env), ("seed", seed), ("eval_style", "team"), ("feedback_level", level),
                          ("feedback_program_sha", expect_sha), ("code_commit", expect_commit)):
            if want is not None and meta.get(key) != want:
                problems.append(f"{run_dir}: meta {key} is {meta.get(key)!r}, expected {want!r}")
        if not summary.get("success"):
            continue
        st["success"] += 1
        if int(summary.get("invalid_replies") or 0) > 0:
            st["with_invalid"] += 1
            continue
        steps = read_steps(run_dir / "steps.jsonl")
        try:
            messages = conversation(meta, steps)
        except (ValueError, KeyError, TypeError) as e:
            problems.append(f"{run_dir}: {e}")
            continue
        n_turns = sum(1 for m in messages if m["role"] == "assistant")
        if n_turns != int(summary["steps"]) or n_turns < 1:
            problems.append(f"{run_dir}: {n_turns} assistant turns for {summary['steps']} steps")
            continue
        obs0_hash = hashlib.sha256(steps[0]["observation"].encode("utf-8")).hexdigest()
        rows.append({
            "env": env, "task": task, "seed": seed, "layout_index": layout_index(seed), "goal": [obs0_hash],
            "num_steps": n_turns, "success": True, "teacher": meta.get("model"), "messages": messages,
        })
        st["conversations"] += 1
        st["assistant_turns"] += n_turns
    extra = sorted(k for k in found if k not in set(pairs))
    stats = {
        "pairs_listed": len(pairs),
        "episodes_outside_the_pair_list": len(extra),
        "teacher_finished": sum(s["finished"] for s in per_task.values()),
        "teacher_success": sum(s["success"] for s in per_task.values()),
        "dropped_with_invalid_reply": sum(s["with_invalid"] for s in per_task.values()),
        "total_conversations": len(rows),
        "total_assistant_turns": sum(s["assistant_turns"] for s in per_task.values()),
        "tasks_listed": len(per_task),
        "tasks_with_conversations": sum(1 for s in per_task.values() if s["conversations"]),
        "tasks_without_conversations": [t for t, s in per_task.items() if not s["conversations"]],
        "per_task": per_task,
    }
    return rows, stats, problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True, help="one or more run roots of the teacher")
    ap.add_argument("--level", default="facts")
    ap.add_argument("--pairs-from", required=True, help="dataset whose (env, seed) pairs define what may be used")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-program-sha", default=None, help="feedback_program_sha every episode must record")
    ap.add_argument("--expect-commit", default=None, help="code_commit every episode must record")
    ap.add_argument("--min-conversations", type=int, default=100)
    ap.add_argument("--max-cost-ratio", type=float, default=None,
                    help="refuse a dataset whose training cost exceeds this multiple of the --pairs-from dataset")
    ap.add_argument("--work-dir", default=".", help="directory holding fresh_layout_seeds.py")
    a = ap.parse_args(argv)

    sys.path.insert(0, str(pathlib.Path(a.work_dir).resolve()))
    from fresh_layout_seeds import layout_index

    out = pathlib.Path(a.out)
    if out.exists():
        print(f"REFUSED: {out} already exists")
        return 1
    pairs = load_pairs(a.pairs_from)
    rows, stats, problems = build(a.runs, a.level, pairs, a.expect_program_sha, a.expect_commit, layout_index)
    for p in problems[:40]:
        print("PROBLEM:", p)
    if problems:
        print(f"{len(problems)} problems; nothing written")
        return 1
    if len(rows) < a.min_conversations:
        print(f"only {len(rows)} conversations, fewer than --min-conversations {a.min_conversations}; nothing written")
        return 1
    if a.max_cost_ratio is not None:
        reference = training_cost(load_rows(a.pairs_from))
        stats["training_cost_chars"] = training_cost(rows)
        stats["reference_training_cost_chars"] = reference
        stats["training_cost_ratio"] = round(stats["training_cost_chars"] / reference, 4)
        print(f"training cost: {stats['training_cost_chars']} characters, {stats['training_cost_ratio']:.4f} times "
              f"the {reference} of {a.pairs_from}")
        if stats["training_cost_ratio"] > a.max_cost_ratio:
            print(f"training cost ratio above --max-cost-ratio {a.max_cost_ratio}; nothing written")
            return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    stats["jsonl_sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    stats["runs"] = [str(r) for r in a.runs]
    stats["pairs_from"] = str(a.pairs_from)
    pathlib.Path(str(out) + ".stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"teacher episodes: {stats['teacher_finished']} finished, {stats['teacher_success']} solved, "
          f"{stats['dropped_with_invalid_reply']} solved but dropped for an invalid reply")
    for task, s in stats["per_task"].items():
        print(f"  {task:28s} solved {s['success']:2d}/{s['pairs']:2d}  kept {s['conversations']:2d}  "
              f"turns {s['assistant_turns']:3d}")
    print(f"WROTE {out}: {len(rows)} conversations, {stats['total_assistant_turns']} assistant turns, "
          f"{stats['tasks_with_conversations']} of {stats['tasks_listed']} tasks, sha256 {stats['jsonl_sha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
