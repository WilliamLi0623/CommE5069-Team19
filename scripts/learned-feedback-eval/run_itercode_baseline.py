"""IterCode_4x interaction-matched iterative code synthesis baseline (P0-3 Use 0).

Starts from `OneShot_Universal` (`r0`, 744/1,000 clean / 492/1,000 noisy on BED_SEEDS) and runs
4 iterative refinement rounds strictly on calibration seeds `101..105` (50 tasks x 5 seeds =
250 clean + 250 noisy = 500 eps/round, 2,000 total calibration episodes; ZERO contact with
BED_SEEDS 401..421).

Each round:
  1. Runs fast 12-core CPU calibration on `watgpu` (`seeds 101..105`).
  2. Extracts compact per-task scores + failure traces for the 10 worst failing tasks.
  3. Calls local `claude.exe` (`claude-opus-5-5@high`, OAuth, ANTHROPIC_API_KEY stripped)
     to propose an improved self-contained `universal_policy.py` with identical `act(...)` API.
  4. Syntax-checks & calibrates candidate on `watgpu`; accepts best-so-far for next round.

After Round 4, blindly evaluates the calibration-selected best policy (plus r1..r4 for the
learning curve) on the exact `eval_oneshot_scripts.py` `BED_SEEDS` (1,000 clean + 1,000 noisy)
harness on `watgpu` CPU.
"""
from __future__ import annotations

import base64
import csv
import json
import os
import pathlib
import re
import subprocess
import sys
import time

REPO = pathlib.Path(r"c:\Users\William Li\Desktop\LLF-Feedback-Project\team-repo\CommE5069-Team19")
WORK = pathlib.Path(r"c:\Users\William Li\Desktop\LLF-Feedback-Project\scratch\itercode_runs")
CLAUDE_EXE = r"C:\Users\William Li\AppData\Local\Microsoft\WinGet\Links\claude.exe"
MODEL = "claude-opus-5-5"
EFFORT = "medium"

CAL_SCRIPT = r"""
import concurrent.futures, json, pathlib, sys, numpy as np
ROOT = pathlib.Path("/u701/x366li/llf/team-learned-feedback")
sys.path.insert(0, str(ROOT))
import importlib.util, mw_env, mw_tasks

POL_PATH = pathlib.Path(sys.argv[1])
SEEDS = [int(x) for x in sys.argv[2].split(",")]
ALL50 = sorted(mw_tasks.short(p.stem) for p in (ROOT / "knowledge_mw").glob("*.json"))

def eval_one(task):
    spec = importlib.util.spec_from_file_location("pol_mod", str(POL_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    env = mw_env.make(f"llf-metaworld-{task}-v2", visual=False, text=True)
    res = {"task": task, "clean": 0, "noisy": 0, "errors": 0, "traces": []}
    try:
        for mode, noise in (("clean", 0.0), ("noisy", 0.02)):
            for sd in SEEDS:
                rng = np.random.default_rng(10000 + sd * 31 + (0 if mode == "clean" else 7))
                obs, info = mw_env.reset(env, sd)
                history = []
                ok = False
                snap = []
                for step in range(30):
                    raw_o = obs["observation"]
                    od = json.loads(raw_o) if isinstance(raw_o, str) else dict(raw_o)
                    try:
                        raw_a = mod.act(task, od, step, list(history))
                        a = np.asarray(raw_a, dtype=float).reshape(-1)
                        if a.shape[0] != 4 or not np.all(np.isfinite(a)):
                            raise ValueError(f"bad action {raw_a!r}")
                        a = np.clip(a, -1.0, 1.0)
                    except Exception:
                        res["errors"] += 1
                        a = np.zeros(4, dtype=float)
                    if noise > 0:
                        a = a.copy()
                        a[:3] += rng.normal(0.0, noise, 3)
                        if rng.random() < 0.10:
                            a[3] = 1 - round(a[3])
                        a = np.clip(a, -1.0, 1.0)
                    a_list = [round(float(x), 3) for x in a]
                    if step in (0, 5, 10, 29) and mode == "clean" and sd == SEEDS[0]:
                        snap.append({"t": step, "obs": {k: str(v)[:45] for k, v in list(od.items())[:4]}, "act": a_list})
                    obs, r, term, trunc, info = env.step(str(a_list))
                    history.append((od, a_list, float(r)))
                    if info.get("success"):
                        ok = True
                        break
                    if term or trunc:
                        break
                if ok:
                    res[mode] += 1
                elif mode == "clean" and sd == SEEDS[0]:
                    res["traces"].append({"seed": sd, "snaps": snap})
    finally:
        env.close()
    return res

rows = []
with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
    for r in ex.map(eval_one, ALL50):
        rows.append(r)

clean = sum(r["clean"] for r in rows)
noisy = sum(r["noisy"] for r in rows)
errs = sum(r["errors"] for r in rows)
n_tot = len(ALL50) * len(SEEDS)
print(json.dumps({"clean": clean, "noisy": noisy, "n": n_tot, "errors": errs, "per_task": rows}))
"""


def ssh_bash(script: str, timeout: int = 180) -> str:
    b64 = base64.b64encode(script.replace("\r\n", "\n").encode("utf-8")).decode("ascii")
    p = subprocess.run(
        ["ssh", "-o", "ConnectTimeout=15", "watgpu", f"echo {b64} | base64 -d | bash -s"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
    )
    if p.returncode != 0:
        raise RuntimeError(f"ssh rc={p.returncode}\nSTDERR: {p.stderr[-800:]}\nSTDOUT: {p.stdout[-800:]}")
    return p.stdout


def eval_policy_on_watgpu(local_py: pathlib.Path, seeds: list[int], tag: str) -> dict:
    remote_py = f"/tmp/itercode_{tag}.py"
    remote_ev = "/tmp/itercode_cal_eval.py"
    subprocess.run(["scp", "-o", "ConnectTimeout=15", str(local_py), f"watgpu:{remote_py}"], check=True)
    seed_str = ",".join(str(s) for s in seeds)
    b64_ev = base64.b64encode(CAL_SCRIPT.encode("utf-8")).decode("ascii")
    out = ssh_bash(
        f"echo {b64_ev} | base64 -d > {remote_ev}\n"
        f"source /opt/anaconda3/etc/profile.d/conda.sh\n"
        f"conda activate llf\n"
        f"env -u MUJOCO_GL python {remote_ev} {remote_py} {seed_str}\n",
        timeout=240,
    )
    # Last JSON line
    for line in reversed(out.strip().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"No JSON in output: {out[-500:]}")


def call_opus(prompt: str) -> tuple[str, dict]:
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    empty_cwd = WORK / "_empty_cwd"
    empty_cwd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p = subprocess.run(
        [CLAUDE_EXE, "-p", "--no-session-persistence", "--model", MODEL, "--effort", EFFORT, "--output-format", "json"],
        cwd=empty_cwd, env=env, input=prompt, text=True, capture_output=True, encoding="utf-8", errors="replace", timeout=360,
    )
    if p.returncode != 0:
        raise RuntimeError(f"claude rc={p.returncode} stderr={p.stderr[:400]} stdout={p.stdout[:400]}")
    obj = json.loads(p.stdout.strip().splitlines()[-1])
    if obj.get("is_error"):
        raise RuntimeError(f"claude error: {obj}")
    return str(obj["result"]), {"elapsed_s": round(time.time() - t0, 1), "cost_usd": obj.get("total_cost_usd")}


def apply_edits(cur_code: str, txt: str) -> str:
    m = re.findall(r"```json\s*\n(.*?)```", txt, flags=re.S)
    raw = m[-1] if m else txt[txt.find("[") : txt.rfind("]") + 1]
    edits = json.loads(raw)
    if not isinstance(edits, list) or not edits:
        raise ValueError("Expected non-empty JSON list of {target, replacement} edits")
    out = cur_code
    applied = 0
    for e in edits:
        tgt = e.get("target", "")
        rep = e.get("replacement", "")
        if tgt and tgt in out:
            out = out.replace(tgt, rep, 1)
            applied += 1
    if applied == 0:
        raise ValueError("Zero edits matched current policy code")
    return out


def make_prompt(cur_code: str, cal: dict, round_idx: int, history_scores: list[dict]) -> str:
    worst = sorted(cal["per_task"], key=lambda r: (r["clean"] + r["noisy"], r["clean"]))[:12]
    summary_lines = [f"- {r['task']}: clean={r['clean']}/5 noisy={r['noisy']}/5 err={r['errors']}" for r in worst]
    trace_lines = []
    for r in worst[:8]:
        if r["traces"]:
            trace_lines.append(f"  {r['task']}: {json.dumps(r['traces'][0]['snaps'])}")
    hist_str = "\n".join(f"  r{h['round']}: clean={h['clean']}/{h['n']} noisy={h['noisy']}/{h['n']} err={h['errors']}" for h in history_scores)
    return (
        f"You are improving a self-contained closed-loop Meta-World controller `universal_policy.py` "
        f"(Round {round_idx}/4 of interaction-matched iterative code synthesis).\n\n"
        f"STRICT RULES:\n"
        f"1. Preserve the exact function signature `act(task, obs_dict, step, history)` returning a 4-element `[x, y, z, gripper]` in `[-1, 1]`.\n"
        f"2. Do NOT use Meta-World scripted policies, simulator internals, or external packages beyond stdlib + numpy.\n"
        f"3. Do NOT hardcode seed numbers. Improve general geometry, grasping, clearance, hinge/push/press offsets, dwell/recovery, and noise robustness.\n"
        f"4. Respond concisely with ONE ```json ... ``` list of 3-8 surgical edits: `[{{\"target\": \"exact old substring\", \"replacement\": \"new substring\"}}]`.\n\n"
        f"Calibration history (seeds 101..105, 50 tasks x 5 = 250 clean + 250 noisy):\n{hist_str}\n\n"
        f"Worst 12 tasks on current best policy:\n" + "\n".join(summary_lines) + "\n\n"
        f"Sample clean failure traces (seed 101):\n" + "\n".join(trace_lines) + "\n\n"
        f"Current `universal_policy.py`:\n```python\n{cur_code}\n```\n"
    )


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    r0_path = WORK / "policy_r0.py"
    if not r0_path.exists():
        subprocess.run(
            ["scp", "-o", "ConnectTimeout=15",
             "watgpu:/u701/x366li/llf/team-learned-feedback/gen3_check/prof_ablations/oneshot_policies_all50/universal_policy.py",
             str(r0_path)],
            check=True,
        )

    cal_seeds = [101, 102, 103, 104, 105]
    bed_seeds = [401, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417, 418, 419, 420, 421]

    print("Evaluating r0 (OneShot_Universal) on calibration seeds 101..105...", flush=True)
    cal0 = eval_policy_on_watgpu(r0_path, cal_seeds, "r0")
    best_score = cal0["clean"] + cal0["noisy"]
    best_round = 0
    best_path = r0_path
    best_cal = cal0
    history = [{"round": 0, "clean": cal0["clean"], "noisy": cal0["noisy"], "n": cal0["n"], "errors": cal0["errors"], "kept": True, "cost_usd": 0.0}]
    print(f"  r0: clean={cal0['clean']}/250 noisy={cal0['noisy']}/250 err={cal0['errors']}", flush=True)

    for r in range(1, 5):
        print(f"Round {r}/4: calling {MODEL}@{EFFORT}...", flush=True)
        cand_path = WORK / f"policy_r{r}.py"
        cur_text = best_path.read_text(encoding="utf-8")
        prompt = make_prompt(cur_text, best_cal, r, history)
        txt, meta = call_opus(prompt)
        code = apply_edits(cur_text, txt)
        cand_path.write_text(code, encoding="utf-8")
        # Local syntax check
        compile(code, str(cand_path), "exec")
        cal_r = eval_policy_on_watgpu(cand_path, cal_seeds, f"r{r}")
        sc = cal_r["clean"] + cal_r["noisy"]
        kept = sc >= best_score
        print(f"  r{r}: clean={cal_r['clean']}/250 noisy={cal_r['noisy']}/250 err={cal_r['errors']} kept={kept} cost=${meta['cost_usd']} ({meta['elapsed_s']}s)", flush=True)
        history.append({"round": r, "clean": cal_r["clean"], "noisy": cal_r["noisy"], "n": cal_r["n"], "errors": cal_r["errors"], "kept": kept, "cost_usd": meta["cost_usd"], "elapsed_s": meta["elapsed_s"]})
        if kept:
            best_score = sc
            best_round = r
            best_path = cand_path
            best_cal = cal_r

    print(f"Calibration complete! Best round=r{best_round} ({best_score}/500). Blind evaluating r0..r4 on BED_SEEDS (1,000 clean + 1,000 noisy)...", flush=True)
    bed_results = {}
    for r in range(0, 5):
        pp = WORK / f"policy_r{r}.py"
        if not pp.exists():
            continue
        br = eval_policy_on_watgpu(pp, bed_seeds, f"bed_r{r}")
        bed_results[f"r{r}"] = {"clean": br["clean"], "noisy": br["noisy"], "n": br["n"], "errors": br["errors"]}
        print(f"  BED r{r}: clean={br['clean']}/1000 noisy={br['noisy']}/1000 err={br['errors']}", flush=True)
        if r == best_round:
            best_bed_detail = br

    # Compute 27-task clean and >=18/20 and family breakdown for best round
    stay27 = {
        "reach-wall", "bin-picking", "shelf-place", "pick-out-of-hole", "peg-insert-side",
        "push-back", "sweep", "sweep-into", "plate-slide", "plate-slide-back",
        "plate-slide-side", "plate-slide-back-side", "coffee-push",
        "button-press", "button-press-topdown-wall", "button-press-wall", "coffee-button",
        "handle-press", "handle-press-side",
        "window-open", "window-close", "handle-pull", "handle-pull-side",
        "door-close", "door-lock", "faucet-open", "faucet-close",
    }
    stay_clean = sum(x["clean"] for x in best_bed_detail["per_task"] if x["task"] in stay27)
    ge18 = sum(1 for x in best_bed_detail["per_task"] if x["clean"] >= 18)

    out_dir = REPO / "results" / "learned-feedback-eval" / "gen2"
    summary = {
        "calibration_seeds": cal_seeds,
        "bed_seeds": bed_seeds,
        "best_round": best_round,
        "best_bed_clean_all50": best_bed_detail["clean"],
        "best_bed_noisy_all50": best_bed_detail["noisy"],
        "best_bed_clean_stay27": stay_clean,
        "best_bed_ge18_of_50": ge18,
        "best_bed_errors": best_bed_detail["errors"],
        "calibration_history": history,
        "bed_curve": bed_results,
        "total_opus_cost_usd": round(sum(float(h.get("cost_usd") or 0) for h in history), 4),
    }
    (out_dir / "itercode_all50_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "itercode_all50_eval_per_task.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["task", "clean", "noisy", "errors"], lineterminator="\n")
        w.writeheader()
        for x in best_bed_detail["per_task"]:
            w.writerow({k: x[k] for k in ("task", "clean", "noisy", "errors")})
    best_dest = REPO / "scripts" / "learned-feedback-eval" / "itercode_best_policy.py"
    best_dest.write_text(best_path.read_text(encoding="utf-8"), encoding="utf-8")
    print("ITERCODE_ALL_DONE:", json.dumps({k: summary[k] for k in ("best_round", "best_bed_clean_all50", "best_bed_noisy_all50", "best_bed_clean_stay27", "best_bed_ge18_of_50", "total_opus_cost_usd")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
