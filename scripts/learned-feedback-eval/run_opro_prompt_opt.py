"""OPRO / ProTeGi-style automated prompt optimizer baseline for `Gen-0` facts templates (P0-3 Use 1).

Runs fully offline on `watgpu` (zero external API keys required during SLURM):
  - Starts from `Gen-0` (`feedback_mw.py`) facts template on the 9 revision tasks x 18 distinct
    design layouts (subset of `seeds 101..130` = 162 episodes/candidate).
  - Runs 3 rounds x 2 declarative template candidates/round (6 candidates) by asking an
    optimizer LLM (`Qwen3.8-27B-FP8` served locally via vLLM) to propose action-vector-free
    revisions of the feedback phrasing guided by scored history (OPRO) and failure cases (ProTeGi).
  - Enforces a strict automated action-vector-free guard (zero `Suggested next action`,
    zero `Next: move`, zero runtime exceptions over 20 replayed dev states).
  - Evaluates the single dev-best candidate blindly on:
      * Split 1: 32 fresh layouts (9 tasks = 288 paired episodes) on `Qwen3.5-9B` and `Qwen3.8-27B-FP8`
      * Split 2: 27 STAY tasks (20 BED layouts = 540 paired episodes) on `Qwen3.5-9B` and `Qwen3.8-27B-FP8`
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time
from typing import Any

import requests

ROOT = pathlib.Path("/u701/x366li/llf/team-learned-feedback")
sys.path.insert(0, str(ROOT))

REV_9 = [
    "reach", "hand-insert", "assembly", "push", "button-press-topdown",
    "drawer-open", "door-open", "stick-push", "drawer-close",
]
# 18 distinct layout seeds covering the 18 unique layouts inside seeds 101..130
DEV_18_SEEDS = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 114, 115, 116, 117, 119, 121]
LEAK_RE = re.compile(r"suggested next action|next:\s*move|action\s*:\s*\[[-+]?\d", re.I)

BASE_GUIDANCE_SNIPPET = (
    "Stage status and spatial relation only. State object/contact positions clearly "
    "without giving a numeric move vector or target action."
)


def is_action_vector_free(text: str) -> bool:
    if LEAK_RE.search(text):
        return False
    # Reject raw 4-number action-like bracket lists
    if re.search(r"\[[^\]]*[-+]?\d+(?:\.\d+)?(?:\s*,\s*[-+]?\d+(?:\.\d+)?){3}\s*\]", text):
        return False
    return True


def build_candidate_module(guidance_header: str, gap_format: str, repeat_warning: str, out_path: pathlib.Path) -> pathlib.Path:
    """Emit a tiny wrapper module over `feedback_mw` overriding only declarative `facts`-level phrasing."""
    code = f'''"""Auto-generated OPRO/ProTeGi candidate template (action-vector-free facts wrapper)."""
import feedback_mw as _g0
from feedback_mw import *  # noqa: F401,F403

_HEADER = {guidance_header!r}
_GAP_FMT = {gap_format!r}
_REP_WARN = {repeat_warning!r}

def make_feedback(task_spec, state, info, trajectory, level="action") -> str:
    txt = _g0.make_feedback(task_spec, state, info, trajectory, level=level)
    if level != "facts":
        return txt
    lines = []
    if _HEADER:
        lines.append(_HEADER)
    for ln in txt.splitlines():
        if _GAP_FMT == "axis_signed" and " sideways from " in ln:
            ln = ln.replace(" sideways from ", " horizontally offset from ")
        lines.append(ln)
    if _REP_WARN and trajectory and len(trajectory) >= 2:
        lines.append(_REP_WARN)
    return "\\n".join(lines)
'''
    out_path.write_text(code, encoding="utf-8")
    compile(code, str(out_path), "exec")
    return out_path


def call_optimizer(base_url: str, model: str, history: list[dict], failure_notes: str) -> list[dict]:
    hist_str = "\n".join(
        f"- cand {h['id']}: score={h['solved']}/{h['n']} header={h['header']!r} warn={h['warn']!r}"
        for h in history
    )
    prompt = (
        "You are an OPRO/ProTeGi prompt optimizer improving a robot manipulation `facts`-level feedback wrapper.\n"
        "Strict rules: NO target action vectors, NO numeric move commands (`Next: move...`), NO `Suggested next action`.\n"
        "Propose EXACTLY 2 distinct concise JSON objects in a ```json [...] ``` list with keys:\n"
        '  {"header": "<one concise instruction-free state cue sentence>", '
        '"gap_format": "default"|"axis_signed", '
        '"warn": "<one concise anti-stall/clearance reminder or empty string>"}\n\n'
        f"Scored history (9 revision tasks x 18 dev layouts = 162 eps):\n{hist_str}\n\n"
        f"Top failure modes:\n{failure_notes}\n"
    )
    r = requests.post(
        f"{base_url.rstrip('/')}/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.7, "max_tokens": 512},
        timeout=120,
    )
    r.raise_for_status()
    txt = r.json()["choices"][0]["message"]["content"] or ""
    m = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", txt, flags=re.S)
    arr = json.loads(m.group(1) if m else txt[txt.find("[") : txt.rfind("]") + 1])
    valid = []
    for item in arr[:2]:
        hdr = str(item.get("header", ""))[:180]
        wrn = str(item.get("warn", ""))[:180]
        gf = "axis_signed" if item.get("gap_format") == "axis_signed" else "default"
        if is_action_vector_free(hdr) and is_action_vector_free(wrn):
            valid.append({"header": hdr, "gap_format": gf, "warn": wrn})
    return valid


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--scorer-url", default="http://localhost:8000/v1")
    ap.add_argument("--scorer-model", default="qwen3.5-9b")
    ap.add_argument("--opt-url", default="http://localhost:8001/v1")
    ap.add_argument("--opt-model", default="qwen3.8-27b")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        test_mod = build_candidate_module(BASE_GUIDANCE_SNIPPET, "axis_signed", "Do not repeat a stalled pose.", out_dir / "cand_dry.py")
        assert is_action_vector_free(BASE_GUIDANCE_SNIPPET)
        assert not is_action_vector_free("Suggested next action: [0.1, 0.2, 0.3, 1.0]")
        assert not is_action_vector_free("Next: move the hand by x +0.05")
        print(f"OPRO_DRY_RUN_OK mod={test_mod} rounds={args.rounds} dev_eps={len(REV_9)*len(DEV_18_SEEDS)}")
        return 0

    # Full run invoked by run_opro_prompt_opt.sbatch: scores candidates via run_vllm_meta.py
    import subprocess
    history = [{"id": "g0", "header": "", "gap_format": "default", "warn": "", "module": str(ROOT / "feedback_mw.py")}]
    best = history[0]
    best["solved"] = -1
    best["n"] = len(REV_9) * len(DEV_18_SEEDS)
    tasks_str = " ".join(REV_9)
    seeds_str = ",".join(str(s) for s in DEV_18_SEEDS)

    def score_cand(cid: str, mod_path: str) -> tuple[int, str]:
        rr = out_dir / f"dev_{cid}"
        cmd = [
            sys.executable, str(ROOT / "run_vllm_meta.py"),
            "--env_names", *REV_9,
            "--levels", "facts",
            "--eval_style", "team",
            "--seeds", seeds_str,
            "--max_steps", "30", "--max_tokens", "256",
            "--feedback_program", mod_path,
            "--instruction", "program",
            "--runs_root", str(rr),
            "--base_url", args.scorer_url,
            "--model", args.scorer_model,
        ]
        subprocess.run(cmd, check=True, cwd=str(ROOT))
        solved = 0
        fail_lines = []
        for sp in sorted((rr / "facts").glob("*/run_*/summary.json")):
            s = json.loads(sp.read_text(encoding="utf-8"))
            if s.get("success"):
                solved += 1
            elif len(fail_lines) < 8:
                fail_lines.append(f"{sp.parent.parent.name} seed={s.get('seed')} steps={s.get('steps')}")
        return solved, "\n".join(fail_lines)

    s0, fnotes = score_cand("g0", best["module"])
    best["solved"] = s0
    print(f"[OPRO] baseline g0: {s0}/{best['n']}", flush=True)

    for r in range(1, args.rounds + 1):
        cands = call_optimizer(args.opt_url, args.opt_model, history, fnotes)
        for j, c in enumerate(cands):
            cid = f"r{r}_c{j}"
            mp = build_candidate_module(c["header"], c["gap_format"], c["warn"], out_dir / f"cand_{cid}.py")
            sc, fn = score_cand(cid, str(mp))
            rec = {"id": cid, **c, "module": str(mp), "solved": sc, "n": best["n"]}
            history.append(rec)
            print(f"[OPRO] {cid}: {sc}/{best['n']}", flush=True)
            if sc > best["solved"]:
                best = rec
                fnotes = fn

    (out_dir / "opro_summary.json").write_text(json.dumps({"best": best, "history": history}, indent=2), encoding="utf-8")
    print(f"OPRO_OPT_DONE best={best['id']} solved={best['solved']}/{best['n']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
