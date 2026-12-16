"""Blind One-Shot LLM Python Script Synthesis via Claude Opus 5.5 on All 50 Meta-World Tasks.

Given ONLY each task's native instruction and a single t=0 Observation JSON from seed=1
(zero environment source code, zero knowledge_mw constants, zero trial-and-error interaction),
asks Claude Opus 5.5 in ONE shot to write:
  1. OneShot_Universal : a single Python module `universal_policy.py` covering all 50 Meta-World tasks
  2. OneShot_PerTask   : 50 independent one-shot Python modules `per_task/<task>.py` (1 call/task)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import re
import subprocess
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_POL_DIR = HERE / "oneshot_policies_all50"

_LOCK = threading.Lock()
_CREDITS = 0.0
_CALLS = 0


def extract_python(text: str) -> str:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return max(m, key=len).strip() + "\n"
    return text.strip() + "\n"


def delete_session(kiro_exe: str, agent_cwd: str, sid: str | None) -> None:
    if not sid:
        return
    try:
        subprocess.run([kiro_exe, "chat", "--delete-session", sid], cwd=agent_cwd, capture_output=True, timeout=20)
    except Exception:
        pass


def call_kiro_once(kiro_exe: str, agent_cwd: str, agent_name: str, prompt: str, timeout_s: int = 420, effort: str = "medium") -> tuple[str, float]:
    global _CREDITS, _CALLS
    last_err = "unknown"
    for attempt in range(2):
        eff = effort if attempt == 0 else "low"
        sid = None
        try:
            p = subprocess.run(
                [
                    kiro_exe, "chat",
                    "--agent", agent_name,
                    "--model", "claude-opus-5.5",
                    "--effort", eff,
                    "--no-interactive",
                    "--trust-workspace",
                    "--trust-tools=",
                    "--output-format", "stream-json",
                ],
                cwd=agent_cwd,
                input=prompt,
                text=True,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
        except Exception as e:
            last_err = str(e)
            time.sleep(3)
            continue

        cred = 0.0
        status = None
        final_text = None
        truncated = False
        err_msg = None
        for line in p.stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            t = obj.get("type")
            d = obj.get("data") or {}
            if not sid and d.get("sessionId"):
                sid = d.get("sessionId")
            if t == "metadata":
                mu = d.get("meteringUsage")
                if isinstance(mu, list) and mu:
                    try:
                        cred = float(mu[0].get("value") or 0.0)
                    except (ValueError, TypeError):
                        pass
            elif t == "runFinished":
                status = d.get("status")
                final_text = d.get("finalText")
                truncated = bool(d.get("finalTextTruncated"))
                if d.get("error"):
                    err_msg = str(d.get("error"))

        delete_session(kiro_exe, agent_cwd, sid)
        with _LOCK:
            _CREDITS += cred
            _CALLS += 1
        if p.returncode == 0 and status == "success" and final_text and not truncated:
            code = extract_python(str(final_text).strip())
            try:
                compile(code, "<oneshot>", "exec")
                return code, cred
            except SyntaxError as se:
                last_err = f"SyntaxError: {se}"
                time.sleep(2)
                continue
        last_err = f"rc={p.returncode} status={status} truncated={truncated} err={err_msg} stderr={p.stderr[:200]!r}"
        time.sleep(3)
    raise RuntimeError(f"kiro call failed: {last_err}")


def gen_universal(kiro_exe: str, agent_cwd: str, agent_name: str, pol_dir: pathlib.Path, specs: dict) -> dict:
    out_p = pol_dir / "universal_policy.py"
    if out_p.is_file():
        existing = out_p.read_text(encoding="utf-8")
        try:
            compile(existing, str(out_p), "exec")
            if "def act(" in existing and len(existing) > 500:
                return {"task": "__universal__", "chars": len(existing), "credits": 0.0, "compile_ok": True, "error": ""}
        except SyntaxError:
            pass

    task_lines = []
    for t, info in sorted(specs.items()):
        first_line = info["instruction"].splitlines()[0].strip()
        task_lines.append(f"- `{t}`: {first_line} | sample obs0: `{json.dumps(info['obs0'])}`")
    listing = "\n".join(task_lines)
    prompt = (
        "Write ONE standalone Python module (`import math`, `import re`, `import numpy as np`) that solves ALL 50 "
        "Meta-World Sawyer robot arm tasks listed below in closed-loop over at most 30 steps.\n\n"
        "Interface requirement:\n"
        "Define `def act(task_name: str, obs: dict, step: int, history: list) -> list[float]:`\n"
        "- `task_name`: short task name such as `'reach'`, `'reach-wall'`, `'assembly'`, `'bin-picking'`, `'door-close'`, `'stick-push'`, etc.\n"
        "- `obs`: dictionary mapping observation keys to stringified numpy vectors/scalars exactly like the sample obs0 below "
        "(e.g. `{'hand_pos': '[0.006 0.6   0.194]', 'gripper': '1.000', ...}`). Write a helper to parse float vectors/scalars.\n"
        "- `step`: integer `0..29` (0 is the initial step before any action).\n"
        "- `history`: list of previous `(obs_dict, action_list, reward_float)` tuples in this episode (empty at `step == 0`).\n"
        "- Return `[x, y, z, gripper]` (4 floats clipped to `[-1.0, 1.0]`), where `x, y, z` is the ABSOLUTE target 3D position "
        "for the Sawyer end-effector (driven by a P-controller each step) and `gripper` controls the gripper "
        "(`-1.0` opens fully, `1.0` closes firmly).\n\n"
        "All 50 Meta-World tasks (task goal + actual `t=0` observation dictionary):\n\n"
        f"{listing}\n\n"
        "IMPORTANT architecture instruction to prevent truncation: Keep the entire module clean, complete, and concise "
        "(strictly ~250-420 lines total) by defining 6-8 shared closed-loop control primitives (reach, pick-and-place / insert, "
        "push / sweep / slide, button/handle press, linear pull/push, hinge/arc rotate, tool grasp-and-use) driven by a compact "
        "50-entry `TASK_CONFIG` dictionary mapping every one of the 50 task names to its primitive and offsets/targets.\n"
        "Return ONLY the complete Python module inside a single ```python ... ``` block."
    )
    t0 = time.time()
    code, cred = call_kiro_once(kiro_exe, agent_cwd, agent_name, prompt, timeout_s=720, effort="low")
    out_p.write_text(code, encoding="utf-8")
    print(f"[Universal-50] wrote {len(code)} chars in {time.time()-t0:.1f}s cred={cred:.4f} compile_ok=True", flush=True)
    return {"task": "__universal__", "chars": len(code), "credits": cred, "compile_ok": True, "error": ""}


def gen_one_task(kiro_exe: str, agent_cwd: str, agent_name: str, pol_dir: pathlib.Path, task: str, info: dict) -> dict:
    out_p = pol_dir / "per_task" / f"{task}.py"
    if out_p.is_file():
        existing = out_p.read_text(encoding="utf-8")
        try:
            compile(existing, str(out_p), "exec")
            if "def act(" in existing and len(existing) > 150:
                return {"task": task, "chars": len(existing), "credits": 0.0, "compile_ok": True, "error": ""}
        except SyntaxError:
            pass

    prompt = (
        f"Write a standalone Python control policy (`import math`, `import re`, `import numpy as np`) to solve the "
        f"Meta-World task `{task}` (`{info['env_name']}`) within 30 steps.\n\n"
        "Interface requirement:\n"
        "Define `def act(obs: dict, step: int, history: list) -> list[float]:`\n"
        "- `obs`: current observation dict mapping keys to stringified float arrays/scalars (exact format shown below).\n"
        "- `step`: integer `0..29`.\n"
        "- `history`: list of prior `(obs_dict, action_list, reward_float)` tuples in this episode.\n"
        "- Return `[x, y, z, gripper]` (4 floats in `[-1.0, 1.0]`), where `x, y, z` is the ABSOLUTE target pose for the robot hand "
        "(moved by a P-controller) and `gripper` is in `[-1.0, 1.0]` (`-1.0` opens fully, `1.0` closes firmly).\n\n"
        f"Task instruction:\n{info['instruction']}\n\n"
        f"Sample t=0 observation:\n{json.dumps(info['obs0'], indent=2)}\n\n"
        "Keep the module self-contained and concise (~60-140 lines). "
        "Return ONLY the Python code inside a single ```python ... ``` block."
    )
    t0 = time.time()
    code, cred = call_kiro_once(kiro_exe, agent_cwd, agent_name, prompt, timeout_s=360, effort="medium")
    out_p.write_text(code, encoding="utf-8")
    print(f"[PerTask {task:25s}] {len(code):5d} chars {time.time()-t0:5.1f}s cred={cred:.4f} compile_ok=True", flush=True)
    return {"task": task, "chars": len(code), "credits": cred, "compile_ok": True, "error": ""}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kiro-bin", default=os.environ.get("KIRO_CLI_BIN", "kiro-cli"))
    ap.add_argument("--agent-cwd", default=os.environ.get("KIRO_AGENT_CWD", "."))
    ap.add_argument("--agent-name", default="llf-coder-opus55")
    ap.add_argument("--policies-dir", default=str(DEFAULT_POL_DIR))
    ap.add_argument("--specs", default=None, help="Path to all50_seed1_specs.json")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    pol_dir = pathlib.Path(args.policies_dir).resolve()
    pol_dir.mkdir(parents=True, exist_ok=True)
    (pol_dir / "per_task").mkdir(parents=True, exist_ok=True)
    specs_path = pathlib.Path(args.specs).resolve() if args.specs else (pol_dir / "all50_seed1_specs.json")
    specs = json.loads(specs_path.read_text(encoding="utf-8"))

    meta = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        fut_map = {ex.submit(gen_universal, args.kiro_bin, args.agent_cwd, args.agent_name, pol_dir, specs): "__universal__"}
        for t in sorted(specs):
            fut_map[ex.submit(gen_one_task, args.kiro_bin, args.agent_cwd, args.agent_name, pol_dir, t, specs[t]): t] = t
        for f in concurrent.futures.as_completed(fut_map):
            name = fut_map[f]
            try:
                meta.append(f.result())
            except Exception as e:
                print(f"[ERROR {name}] {e}", flush=True)
                meta.append({"task": name, "chars": 0, "credits": 0.0, "compile_ok": False, "error": str(e)})

    summary = {
        "total_calls": _CALLS,
        "total_credits": round(_CREDITS, 4),
        "compile_ok_count": sum(1 for m in meta if m["compile_ok"]),
        "total_modules": len(meta),
        "modules": sorted(meta, key=lambda x: x["task"]),
    }
    (pol_dir / "generation_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("ONESHOT_ALL50_GEN_DONE", json.dumps({k: v for k, v in summary.items() if k != "modules"}), flush=True)


if __name__ == "__main__":
    main()
