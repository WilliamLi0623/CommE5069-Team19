"""Pure-CPU main-track audits closing Round-5 Mythos Red-Team items (Exp 3).

Runs on watgpu inside `conda activate llf; env -u MUJOCO_GL` (12 CPU workers):
  1. Unified-harness 7-controller benchmark (All-50, Gate-27, NonGate-23, clean + noisy,
     exact Table 1 verification + paired stats for CL_Full vs IterCode_4x + harness cross-check)
  2. Standalone program ceiling on MT3 (60 ep) and Clean LLF-8 (160 ep) for Gen-0 & Gen-1
  3. Multi-tolerance & cosine gap-vs-direction leak audit + numerator reconciliation (7,078 vs 8,644)
  4. Direct per-step facts fidelity audit (text vs controller internal state/waypoints)
  5. Re-timed mw_play.py CPU cost estimate for 96,101 episodes + knowledge_mw count verification
"""
from __future__ import annotations

import collections
import concurrent.futures
import importlib.util
import json
import math
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = pathlib.Path(os.environ.get("LLF_ROOT", "/u701/x366li/llf/team-learned-feedback")).resolve()
OUT_PATH = pathlib.Path(os.environ.get("AUDIT_OUT", "/tmp/cpu_audits_unified_summary.json"))

STAY_27 = [
    "reach-wall", "bin-picking", "shelf-place", "pick-out-of-hole", "peg-insert-side",
    "push-back", "sweep", "sweep-into", "plate-slide", "plate-slide-back",
    "plate-slide-side", "plate-slide-back-side", "coffee-push",
    "button-press", "button-press-topdown-wall", "button-press-wall", "coffee-button",
    "handle-press", "handle-press-side",
    "window-open", "window-close", "handle-pull", "handle-pull-side",
    "door-close", "door-lock", "faucet-open", "faucet-close",
]
STAY_SET = set(STAY_27)
REV_9 = [
    "reach", "hand-insert", "assembly", "push", "button-press-topdown",
    "drawer-open", "door-open", "stick-push", "drawer-close",
]
MT3 = ["reach", "push", "pick-place"]
LLF8 = [
    "reach", "push", "pick-place", "button-press-wall",
    "bin-picking", "hand-insert", "faucet-open", "assembly",
]
BED_SEEDS = [
    401, 403, 404, 405, 406, 407, 408, 409, 410, 411,
    412, 413, 414, 415, 416, 417, 418, 419, 420, 421,
]
EXPECTED_TABLE1 = {
    "OneShot_PerTask": (631, 579),
    "OneShot_Universal": (744, 492),
    "OL_Direct": (687, 449),
    "OL_InternalSim": (790, 514),
    "CL_NoRecovery": (864, 757),
    "CL_Full": (925, 775),
}
TOLS = (0.005, 0.01, 0.02, 0.05)
COS_THRS = (0.90, 0.95, 0.99)
Z_ALPHA = 1.959963984540054

AXIS_TRIPLE_RE = re.compile(
    r"([-+]?\d+(?:\.\d+)?)\s+in\s+x,\s*([-+]?\d+(?:\.\d+)?)\s+in\s+y,\s*and\s*([-+]?\d+(?:\.\d+)?)\s+in\s+z"
)
DIR_RE = re.compile(r"Next:\s*(keep the hand where it is|move the hand by ([^;]+?)\s+from hand_pos)")
DIR_AXIS_RE = re.compile(r"([xyz])\s*([-+]\d+(?:\.\d+)?)")
STAGE_RE = re.compile(r"^Stage\s+(\d+)/(\d+)\s*-\s*([a-z_]+):")
GRIP_RE = re.compile(r"gripper reading\s+([-+]?\d+(?:\.\d+)?)")
STEPS_LEFT_RE = re.compile(r"Steps left:\s*(\d+)\.")
GRASP_ABOVE_RE = re.compile(r"([-+]?\d+(?:\.\d+)?)\s+above it;")
POS_DIST_RE = re.compile(r"is\s+([-+]?\d+(?:\.\d+)?)\s+from\s+")
CONTACT_PAREN_RE = re.compile(r"from the contact point \(([^)]+)\);")
NUM_LIST_RE = re.compile(r"Suggested next action:\s*\[([^\]]+)\]")


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n))


def exact_sign_flip_p(deltas: list[float], max_exact_n: int = 20, mc_draws: int = 200000, seed: int = 20261222) -> float:
    nz = [d for d in deltas if d != 0]
    n = len(nz)
    if n == 0:
        return 1.0
    obs = abs(sum(nz))
    if n <= max_exact_n:
        ge = 0
        total = 1 << n
        for mask in range(total):
            s = 0.0
            for i, d in enumerate(nz):
                s += d if (mask >> i) & 1 else -d
            if abs(s) >= obs - 1e-12:
                ge += 1
        return ge / total
    rng = random.Random(seed)
    ge = 0
    for _ in range(mc_draws):
        s = sum(d if rng.getrandbits(1) else -d for d in nz)
        if abs(s) >= obs - 1e-12:
            ge += 1
    return (ge + 1) / (mc_draws + 1)


def wilson_ci(k: int, n: int, z: float = Z_ALPHA) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def newcombe_paired_ci(a: int, b: int, c: int, d: int, z: float = Z_ALPHA) -> tuple[float, float]:
    n = a + b + c + d
    p1 = (a + b) / n
    p2 = (a + c) / n
    l1, u1 = wilson_ci(a + b, n, z)
    l2, u2 = wilson_ci(a + c, n, z)
    den = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    if den == 0:
        phi = 0.0
    else:
        num = a * d - b * c
        if num > n / 2.0:
            num -= n / 2.0
        elif num < -n / 2.0:
            num += n / 2.0
        else:
            num = 0.0
        phi = num / den
    delta = p1 - p2
    lo_t = (p1 - l1) ** 2 - 2.0 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2
    hi_t = (u1 - p1) ** 2 - 2.0 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2
    return max(-1.0, delta - math.sqrt(max(0.0, lo_t))), min(1.0, delta + math.sqrt(max(0.0, hi_t)))


def cohens_h(p1: float, p2: float) -> float:
    return 2.0 * math.asin(math.sqrt(p1)) - 2.0 * math.asin(math.sqrt(p2))


def load_mod(path: pathlib.Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def paired_summary(vec_a: dict[tuple[str, int], int], vec_b: dict[tuple[str, int], int], tasks: list[str]) -> dict[str, Any]:
    tset = set(tasks)
    keys = sorted(k for k in vec_a if k[0] in tset)
    assert len(keys) == len(tasks) * len(BED_SEEDS)
    a_cnt = b_cnt = c_cnt = d_cnt = 0
    by_task_delta = collections.defaultdict(int)
    for k in keys:
        va = int(vec_a[k])
        vb = int(vec_b[k])
        by_task_delta[k[0]] += va - vb
        if va and vb:
            a_cnt += 1
        elif va and not vb:
            b_cnt += 1
        elif not va and vb:
            c_cnt += 1
        else:
            d_cnt += 1
    n = len(keys)
    sa = a_cnt + b_cnt
    sb = a_cnt + c_cnt
    deltas = [float(by_task_delta[t]) for t in tasks]
    lo, hi = newcombe_paired_ci(a_cnt, b_cnt, c_cnt, d_cnt)
    return {
        "n_episodes": n,
        "n_tasks": len(tasks),
        "a_solved": sa,
        "b_solved": sb,
        "diff": sa - sb,
        "a_pct": round(100.0 * sa / n, 2),
        "b_pct": round(100.0 * sb / n, 2),
        "diff_pp": round(100.0 * (sa - sb) / n, 2),
        "only_a": b_cnt,
        "only_b": c_cnt,
        "mcnemar_p": exact_mcnemar_p(b_cnt, c_cnt),
        "task_sign_flip_p": exact_sign_flip_p(deltas),
        "tasks_up_down_eq": [
            sum(1 for d in deltas if d > 0),
            sum(1 for d in deltas if d < 0),
            sum(1 for d in deltas if d == 0),
        ],
        "newcombe_95ci_pp": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
        "cohens_h": round(cohens_h(sa / n, sb / n), 4),
    }


# ---------------------------------------------------------------------------
# 1. Unified-harness 7-controller benchmark
# ---------------------------------------------------------------------------
def _eval_task_controllers(args: tuple[str, str]) -> dict[str, Any]:
    root_str, task = args
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    prof_dir = str(pathlib.Path(root_str) / "gen3_check" / "prof_ablations")
    if prof_dir not in sys.path:
        sys.path.insert(0, prof_dir)

    import eval_feedback_oracle as E
    import feedback_mw as prog
    import mw_env
    oc_repo = pathlib.Path("/tmp/run_open_vs_closed_ablation_repo.py")
    if oc_repo.is_file():
        oc = load_mod(oc_repo, "oc_repo_mod")
    else:
        import run_open_vs_closed_ablation as oc

    pol_dir = pathlib.Path(root_str) / "gen3_check" / "prof_ablations" / "oneshot_policies_all50"
    itercode_py = pathlib.Path(root_str) / "gen3_check" / "prof_ablations" / "itercode_best_policy.py"
    env_name = f"llf-metaworld-{task}-v2"
    env_alt = mw_env.make(env_name, visual=False, text=True)

    uni_path = pol_dir / "universal_policy.py"
    pt_path = pol_dir / "per_task" / f"{task}.py"

    arms = [
        "OneShot_PerTask", "OneShot_Universal", "IterCode_4x",
        "OL_Direct", "OL_InternalSim", "CL_NoRecovery", "CL_Full",
    ]
    out: dict[str, Any] = {
        "task": task,
        "split": "STAY_27" if task in STAY_SET else "OTHER_23",
        "outcomes": {},
        "steps": {},
        "errors": {},
        "alt_harness": {},
    }

    def run_py_ep(e, mod_path: pathlib.Path, mod_name: str, is_uni: bool, seed: int, noise: float, rng, reset_fn):
        m_ep = load_mod(mod_path, mod_name)
        fn = (lambda od, st, hi, _m=m_ep: _m.act(task, od, st, hi)) if is_uni else m_ep.act
        obs, info = reset_fn(e, seed)
        history = []
        errs = 0
        for step in range(30):
            od = json.loads(obs["observation"]) if isinstance(obs["observation"], str) else dict(obs["observation"])
            try:
                raw_a = fn(od, step, list(history))
                arr = np.asarray(raw_a, dtype=float).reshape(-1)
                if arr.shape[0] != 4 or not np.all(np.isfinite(arr)):
                    raise ValueError(f"bad action {raw_a!r}")
                a = np.clip(arr, -1.0, 1.0)
            except Exception:
                errs += 1
                a = np.zeros(4, dtype=float)
            if noise > 0:
                a = a.copy()
                a[:3] += rng.normal(0.0, noise, 3)
                if rng.random() < 0.1:
                    a[3] = 1 - round(a[3])
                a = np.clip(a, -1.0, 1.0)
            a_list = [round(float(x), 3) for x in a]
            obs, r, term, trunc, info = e.step(str(a_list))
            history.append((od, a_list, float(r)))
            if info.get("success"):
                return 1, step + 1, errs
            if term or trunc:
                break
        return 0, 30, errs

    try:
        # Canonical Table 1 harness: fresh env per (arm, mode), env.reset(seed=sd), rng = default_rng(0)
        for arm in arms:
            for mode, noise in (("clean", 0.0), ("noisy", 0.02)):
                env_arm = mw_env.make(env_name)
                try:
                    rng = np.random.default_rng(0)
                    ok_map, stp_map, err_cnt = {}, {}, 0
                    for sd in BED_SEEDS:
                        if arm == "OneShot_PerTask":
                            ok, stp, errs = run_py_ep(env_arm, pt_path, f"pt_{mode}_{sd}", False, sd, noise, rng, lambda e, s: e.reset(seed=s))
                        elif arm == "OneShot_Universal":
                            ok, stp, errs = run_py_ep(env_arm, uni_path, f"uni_{mode}_{sd}", True, sd, noise, rng, lambda e, s: e.reset(seed=s))
                        elif arm == "IterCode_4x":
                            ok, stp, errs = run_py_ep(env_arm, itercode_py, f"ic_{mode}_{sd}", True, sd, noise, rng, lambda e, s: e.reset(seed=s))
                        else:
                            ok_b, stp = oc.run_episode_arm(prog, E, env_arm, env_name, sd, arm, noise, rng, 30)
                            ok, errs = int(ok_b), 0
                        ok_map[str(sd)] = ok
                        stp_map[str(sd)] = stp
                        err_cnt += errs
                    out["outcomes"][f"{arm}_{mode}"] = ok_map
                    out["steps"][f"{arm}_{mode}"] = sum(stp_map.values())
                    out["errors"][f"{arm}_{mode}"] = err_cnt
                finally:
                    env_arm.close()

        # Cross-check harness matching run_itercode_baseline.py: mw_env.reset(env, sd) + per-seed RNG
        for arm in ("OneShot_Universal", "IterCode_4x", "CL_Full"):
            for mode, noise in (("clean", 0.0), ("noisy", 0.02)):
                ok_cnt = 0
                for sd in BED_SEEDS:
                    rng = np.random.default_rng(10000 + sd * 31 + (0 if mode == "clean" else 7))
                    if arm == "OneShot_Universal":
                        ok, _, _ = run_py_ep(env_alt, uni_path, f"alt_uni_{mode}_{sd}", True, sd, noise, rng, lambda e, s: mw_env.reset(e, s))
                    elif arm == "IterCode_4x":
                        ok, _, _ = run_py_ep(env_alt, itercode_py, f"alt_ic_{mode}_{sd}", True, sd, noise, rng, lambda e, s: mw_env.reset(e, s))
                    else:
                        obs, info = mw_env.reset(env_alt, sd)
                        spec = prog.make_spec(env_name, 30)
                        st = prog.parse_state(obs["observation"], spec)
                        traj = [prog.Record(state=st, info=info, stage=prog.infer_stage(spec, st, info))]
                        ok = 0
                        for _ in range(30):
                            fb = prog.make_feedback(spec, st, info, traj, level="action")
                            a = E.suggested_action(fb).copy()
                            if noise > 0:
                                a[:3] += rng.normal(0.0, noise, 3)
                                if rng.random() < 0.1:
                                    a[3] = 1 - round(a[3])
                            a = np.clip(a, -1.0, 1.0)
                            obs, r, term, trunc, info = env_alt.step(str([round(float(x), 3) for x in a]))
                            st = prog.parse_state(obs["observation"], spec)
                            traj.append(prog.Record(state=st, info=info, action=a, reward=r, stage=prog.infer_stage(spec, st, info)))
                            if info.get("success"):
                                ok = 1
                                break
                            if term or trunc:
                                break
                    ok_cnt += ok
                out["alt_harness"][f"{arm}_{mode}"] = ok_cnt
    finally:
        env_alt.close()
    return out


def run_unified_controllers() -> dict[str, Any]:
    sys.path.insert(0, str(ROOT))
    import mw_tasks

    all50 = sorted(mw_tasks.short(p.stem) for p in (ROOT / "knowledge_mw").glob("*.json"))
    other23 = [t for t in all50 if t not in STAY_SET]
    assert len(all50) == 50 and len(STAY_27) == 27 and len(other23) == 23

    # Fail fast if the open_vs_closed module signature mismatches
    import inspect
    oc_repo = pathlib.Path("/tmp/run_open_vs_closed_ablation_repo.py")
    oc_check = load_mod(oc_repo if oc_repo.is_file() else (ROOT / "gen3_check" / "prof_ablations" / "run_open_vs_closed_ablation.py"), "oc_sig_check")
    sig = inspect.signature(oc_check.run_episode_arm)
    assert len(sig.parameters) >= 9, f"Unexpected run_episode_arm signature: {sig}"

    t0 = time.time()
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
        for i, r in enumerate(ex.map(_eval_task_controllers, [(str(ROOT), t) for t in all50]), 1):
            rows.append(r)
            if i % 10 == 0 or i == len(all50):
                print(f"    controllers {i}/50 ({time.time() - t0:.1f}s)", flush=True)
    elapsed = round(time.time() - t0, 1)

    arms = [
        "OneShot_PerTask", "OneShot_Universal", "IterCode_4x",
        "OL_Direct", "OL_InternalSim", "CL_NoRecovery", "CL_Full",
    ]
    vecs: dict[tuple[str, str], dict[tuple[str, int], int]] = {}
    totals: dict[str, Any] = {}
    errors: dict[str, int] = {}
    for arm in arms:
        totals[arm] = {}
        for mode in ("clean", "noisy"):
            key = f"{arm}_{mode}"
            m: dict[tuple[str, int], int] = {}
            err_sum = 0
            for r in rows:
                for sd_s, val in r["outcomes"][key].items():
                    m[(r["task"], int(sd_s))] = int(val)
                err_sum += int(r["errors"][key])
            vecs[(arm, mode)] = m
            errors[key] = err_sum
            totals[arm][mode] = {
                "all50": sum(m.values()),
                "gate27": sum(v for (t, _), v in m.items() if t in STAY_SET),
                "nongate23": sum(v for (t, _), v in m.items() if t not in STAY_SET),
                "ge_18_20": sum(1 for t in all50 if sum(m[(t, s)] for s in BED_SEEDS) >= 18),
                "mean_steps": round(sum(r["steps"][key] for r in rows) / 1000.0, 2),
            }

    # Verify exact reproduction of published Table 1 counts
    repro_mismatches = {}
    for arm, (exp_c, exp_n) in EXPECTED_TABLE1.items():
        got_c = totals[arm]["clean"]["all50"]
        got_n = totals[arm]["noisy"]["all50"]
        if (got_c, got_n) != (exp_c, exp_n):
            repro_mismatches[arm] = {"expected": [exp_c, exp_n], "got": [got_c, got_n]}

    # Paired contrasts
    contrasts = {}
    for b_arm in ("IterCode_4x", "OneShot_Universal", "OneShot_PerTask", "CL_NoRecovery"):
        for mode in ("clean", "noisy"):
            for sp_name, tlist in (("all50", all50), ("gate27", STAY_27), ("nongate23", other23)):
                contrasts[f"CL_Full_vs_{b_arm}_{mode}_{sp_name}"] = paired_summary(
                    vecs[("CL_Full", mode)], vecs[(b_arm, mode)], tlist
                )

    # Alternate harness totals (run_itercode_baseline.py harness)
    alt_totals = {}
    for arm in ("OneShot_Universal", "IterCode_4x", "CL_Full"):
        alt_totals[arm] = {}
        for mode in ("clean", "noisy"):
            k = f"{arm}_{mode}"
            alt_totals[arm][mode] = {
                "all50": sum(r["alt_harness"][k] for r in rows),
                "gate27": sum(r["alt_harness"][k] for r in rows if r["split"] == "STAY_27"),
                "nongate23": sum(r["alt_harness"][k] for r in rows if r["split"] == "OTHER_23"),
            }

    # Per-task compact table
    per_task = []
    for r in sorted(rows, key=lambda x: x["task"]):
        entry = {"task": r["task"], "split": r["split"]}
        for arm in arms:
            entry[f"{arm}_clean"] = sum(r["outcomes"][f"{arm}_clean"].values())
            entry[f"{arm}_noisy"] = sum(r["outcomes"][f"{arm}_noisy"].values())
        per_task.append(entry)

    return {
        "wall_s": elapsed,
        "harness": "canonical Table 1: mw_env.make(env_name), env.reset(seed=sd), default_rng(0) per (task, arm, mode), 30 steps, N(0,0.02)+10% flip, round 3 dec",
        "repro_mismatches_vs_published_table1": repro_mismatches,
        "runtime_errors": errors,
        "totals": totals,
        "contrasts": contrasts,
        "alt_harness_crosscheck": alt_totals,
        "per_task": per_task,
    }


# ---------------------------------------------------------------------------
# 2. Standalone program ceiling on MT3 (60 ep) and Clean LLF-8 (160 ep)
# ---------------------------------------------------------------------------
def run_rl_program_ceilings() -> dict[str, Any]:
    sys.path.insert(0, str(ROOT))
    import eval_feedback_oracle as E
    import mw_env

    out: dict[str, Any] = {}
    for pname, pfile in (("gen0", "feedback_mw.py"), ("gen1", "feedback_mw_gen1.py")):
        prog = load_mod(ROOT / f"{pfile}", f"prog_{pname}")
        per_task: dict[str, Any] = {}
        for task in LLF8:
            env_name = f"llf-metaworld-{task}-v2"
            env = mw_env.make(env_name, visual=False, text=True)
            spec = prog.make_spec(env_name, 30)
            solved = 0
            steps_ok = []
            try:
                for sd in BED_SEEDS:
                    obs, info = mw_env.reset(env, sd)
                    st = prog.parse_state(obs["observation"], spec)
                    traj = [prog.Record(state=st, info=info, stage=prog.infer_stage(spec, st, info))]
                    ok = False
                    for t in range(1, 31):
                        fb = prog.make_feedback(spec, st, info, traj, level="action")
                        a = E.suggested_action(fb)
                        a = np.clip(a, -1.0, 1.0)
                        obs, r, term, trunc, info = env.step(str([round(float(x), 3) for x in a]))
                        st = prog.parse_state(obs["observation"], spec)
                        traj.append(prog.Record(state=st, info=info, action=a, reward=r, stage=prog.infer_stage(spec, st, info)))
                        if info.get("success"):
                            ok = True
                            steps_ok.append(t)
                            break
                        if term or trunc:
                            break
                    solved += int(ok)
            finally:
                env.close()
            per_task[task] = {
                "solved": solved,
                "n": len(BED_SEEDS),
                "mean_solved_steps": round(float(np.mean(steps_ok)), 2) if steps_ok else None,
            }
        mt3_s = sum(per_task[t]["solved"] for t in MT3)
        llf8_s = sum(per_task[t]["solved"] for t in LLF8)
        out[pname] = {
            "mt3_solved": mt3_s,
            "mt3_n": 60,
            "mt3_pct": round(100.0 * mt3_s / 60.0, 2),
            "llf8_solved": llf8_s,
            "llf8_n": 160,
            "llf8_pct": round(100.0 * llf8_s / 160.0, 2),
            "per_task": per_task,
        }
    return out


# ---------------------------------------------------------------------------
# 3. Multi-tolerance & cosine gap-vs-direction leak audit + numerator recon
# ---------------------------------------------------------------------------
def load_team_run(run_root: pathlib.Path, sub: str) -> dict[tuple[str, int], tuple[dict, list[dict]]]:
    out = {}
    base = run_root / sub
    if not base.is_dir():
        return out
    for tdir in sorted(base.iterdir()):
        if not tdir.is_dir():
            continue
        task = tdir.name.removeprefix("llf-metaworld-").removesuffix("-v2")
        for rdir in sorted(tdir.glob("run_*")):
            sp = rdir / "summary.json"
            if not sp.is_file():
                continue
            s = json.loads(sp.read_text(encoding="utf-8"))
            if not s.get("finished_normally", False):
                continue
            stp = rdir / "steps.jsonl"
            rows = [json.loads(l) for l in stp.read_text(encoding="utf-8").splitlines() if l.strip()] if stp.is_file() else []
            out[(task, int(s["seed"]))] = (s, rows)
    return out


def parse_facts_gap(fb: str) -> tuple[float, float, float] | None:
    m = AXIS_TRIPLE_RE.search(fb)
    if not m:
        return None
    return (float(m.group(1)), float(m.group(2)), float(m.group(3)))


def parse_dir_vec(fb: str) -> tuple[float, float, float] | None:
    m = DIR_RE.search(fb)
    if not m:
        return None
    if m.group(1).startswith("keep"):
        return (0.0, 0.0, 0.0)
    v = {"x": 0.0, "y": 0.0, "z": 0.0}
    for ax, num in DIR_AXIS_RE.findall(m.group(2)):
        v[ax] = float(num)
    return (v["x"], v["y"], v["z"])


def _cos_stats(cos_vals: list[float]) -> dict[str, Any]:
    if not cos_vals:
        return {"n": 0, "ge_90_pct": None, "ge_95_pct": None, "ge_99_pct": None, "median": None, "mean": None}
    arr = np.asarray(cos_vals, dtype=float)
    return {
        "n": int(len(arr)),
        "ge_90_cnt": int(np.sum(arr >= 0.90)),
        "ge_95_cnt": int(np.sum(arr >= 0.95)),
        "ge_99_cnt": int(np.sum(arr >= 0.99)),
        "ge_90_pct": round(100.0 * float(np.mean(arr >= 0.90)), 1),
        "ge_95_pct": round(100.0 * float(np.mean(arr >= 0.95)), 1),
        "ge_99_pct": round(100.0 * float(np.mean(arr >= 0.99)), 1),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
    }


def audit_gap_dir_suite(prog, run_root: pathlib.Path, tasks: list[str]) -> dict[str, Any]:
    eps = load_team_run(run_root, "facts")
    total_all_nonterm = 0
    skipped_no_gap_or_dir = 0
    skipped_by_stage = collections.Counter()
    n_parsed = 0
    n_clamped = 0
    n_unclamped = 0
    n_zero_norm = 0

    neg_tol = {t: 0 for t in TOLS}
    pos_tol = {t: 0 for t in TOLS}
    uncl_neg_tol = {t: 0 for t in TOLS}
    uncl_pos_tol = {t: 0 for t in TOLS}
    cos_neg: list[float] = []
    cos_pos: list[float] = []
    dom_neg = dom_pos = dom_n = 0
    allsign_neg = allsign_pos = allsign_n = 0

    by_stage: dict[str, dict[str, Any]] = collections.defaultdict(
        lambda: {"n": 0, "neg_01": 0, "pos_01": 0, "cos_neg": [], "cos_pos": [], "dom_neg": 0, "dom_n": 0}
    )

    for (t, sd), (s, rows) in sorted(eps.items()):
        if t not in tasks:
            continue
        env_name = f"llf-metaworld-{t}-v2"
        spec = prog.make_spec(env_name, 30)
        traj = []
        for idx, r in enumerate(rows):
            obs_raw = r.get("observation")
            if not obs_raw:
                continue
            obs_obj = json.loads(obs_raw) if isinstance(obs_raw, str) else obs_raw
            info = r.get("info") or {}
            st = prog.parse_state(obs_obj, spec)
            traj.append(prog.Record(state=st, info=info, stage=prog.infer_stage(spec, st, info)))
            if info.get("success") or idx == len(rows) - 1:
                continue
            total_all_nonterm += 1
            fb_f = prog.make_feedback(spec, st, info, traj, level="facts")
            fb_d = prog.make_feedback(spec, st, info, traj, level="direction")
            stage = traj[-1].stage
            g = parse_facts_gap(fb_f)
            d = parse_dir_vec(fb_d)
            if g is None or d is None:
                skipped_no_gap_or_dir += 1
                skipped_by_stage[stage] += 1
                continue
            _, tgt, _, _ = prog.decide(spec, st, traj)
            is_clamped = bool(np.any(np.abs(tgt) > 1.0))
            n_parsed += 1
            if is_clamped:
                n_clamped += 1
            else:
                n_unclamped += 1

            linf_neg = max(abs(gi + di) for gi, di in zip(g, d))
            linf_pos = max(abs(gi - di) for gi, di in zip(g, d))
            for tol in TOLS:
                if linf_neg <= tol:
                    neg_tol[tol] += 1
                    if not is_clamped:
                        uncl_neg_tol[tol] += 1
                if linf_pos <= tol:
                    pos_tol[tol] += 1
                    if not is_clamped:
                        uncl_pos_tol[tol] += 1

            st_rec = by_stage[stage]
            st_rec["n"] += 1
            if linf_neg <= 0.01:
                st_rec["neg_01"] += 1
            if linf_pos <= 0.01:
                st_rec["pos_01"] += 1

            gv = np.asarray(g, dtype=float)
            dv = np.asarray(d, dtype=float)
            gn = float(np.linalg.norm(gv))
            dn = float(np.linalg.norm(dv))
            if gn > 1e-6 and dn > 1e-6:
                c_pos = float(np.dot(gv, dv) / (gn * dn))
                c_neg = -c_pos
                cos_neg.append(c_neg)
                cos_pos.append(c_pos)
                st_rec["cos_neg"].append(c_neg)
                st_rec["cos_pos"].append(c_pos)
                # Dominant-axis sign match
                dom_i = int(np.argmax(np.abs(gv)))
                dom_j = int(np.argmax(np.abs(dv)))
                dom_n += 1
                st_rec["dom_n"] += 1
                if dom_i == dom_j and (gv[dom_i] * dv[dom_j] < 0):
                    dom_neg += 1
                    st_rec["dom_neg"] += 1
                if dom_i == dom_j and (gv[dom_i] * dv[dom_j] > 0):
                    dom_pos += 1
                # All-axis sign match on axes where either >= 0.01
                active = [i for i in range(3) if abs(gv[i]) >= 0.01 or abs(dv[i]) >= 0.01]
                if active:
                    allsign_n += 1
                    if all(np.sign(gv[i]) == -np.sign(dv[i]) for i in active):
                        allsign_neg += 1
                    if all(np.sign(gv[i]) == np.sign(dv[i]) for i in active):
                        allsign_pos += 1
            else:
                n_zero_norm += 1

    stage_out = {}
    for sk, v in sorted(by_stage.items()):
        stage_out[sk] = {
            "n": v["n"],
            "neg_01_cnt": v["neg_01"],
            "neg_01_pct": round(100.0 * v["neg_01"] / max(v["n"], 1), 1),
            "pos_01_pct": round(100.0 * v["pos_01"] / max(v["n"], 1), 1),
            "cos_neg_ge_95_pct": _cos_stats(v["cos_neg"])["ge_95_pct"],
            "dom_neg_pct": round(100.0 * v["dom_neg"] / max(v["dom_n"], 1), 1) if v["dom_n"] else None,
        }

    return {
        "total_all_nonterm_states": total_all_nonterm,
        "skipped_no_gap_or_dir": skipped_no_gap_or_dir,
        "skipped_by_stage": dict(skipped_by_stage),
        "n_parsed_states": n_parsed,
        "n_clamped": n_clamped,
        "n_unclamped": n_unclamped,
        "n_zero_norm": n_zero_norm,
        "linf_neg_by_tol": {
            f"{t}": {"cnt": neg_tol[t], "pct": round(100.0 * neg_tol[t] / max(n_parsed, 1), 1)} for t in TOLS
        },
        "linf_pos_by_tol": {
            f"{t}": {"cnt": pos_tol[t], "pct": round(100.0 * pos_tol[t] / max(n_parsed, 1), 1)} for t in TOLS
        },
        "unclamped_linf_neg_by_tol": {
            f"{t}": {"cnt": uncl_neg_tol[t], "pct": round(100.0 * uncl_neg_tol[t] / max(n_unclamped, 1), 1)} for t in TOLS
        },
        "unclamped_linf_pos_by_tol": {
            f"{t}": {"cnt": uncl_pos_tol[t], "pct": round(100.0 * uncl_pos_tol[t] / max(n_unclamped, 1), 1)} for t in TOLS
        },
        "cos_neg": _cos_stats(cos_neg),
        "cos_pos": _cos_stats(cos_pos),
        "dom_axis_neg": {"cnt": dom_neg, "n": dom_n, "pct": round(100.0 * dom_neg / max(dom_n, 1), 1)},
        "dom_axis_pos": {"cnt": dom_pos, "n": dom_n, "pct": round(100.0 * dom_pos / max(dom_n, 1), 1)},
        "all_axis_sign_neg": {"cnt": allsign_neg, "n": allsign_n, "pct": round(100.0 * allsign_neg / max(allsign_n, 1), 1)},
        "all_axis_sign_pos": {"cnt": allsign_pos, "n": allsign_n, "pct": round(100.0 * allsign_pos / max(allsign_n, 1), 1)},
        "by_stage": stage_out,
    }


def run_leak_audits() -> dict[str, Any]:
    g1 = load_mod(ROOT / "feedback_mw_gen1.py", "fb_g1_leak")
    g3 = load_mod(ROOT / "feedback_mw_gen3.py", "fb_g3_leak")
    g4_q9b = load_mod(ROOT / "feedback_mw_gen4_q9b.py", "fb_g4_leak")
    suites = {
        "rev9_q9b_gen1": (g1, ROOT / "runs_fresh32" / "qwen3.5-9b-gen1", REV_9),
        "rev9_q27b_gen1": (g1, ROOT / "runs_models32" / "qwen3.8-27b-gen1", REV_9),
        "stay27_q27b_gen1": (g1, ROOT / "runs_newtasks" / "qwen3.8-27b-gen1", STAY_27),
        "stay27_q27b_gen3": (g3, ROOT / "runs_newtasks" / "qwen3.8-27b-gen3", STAY_27),
        "stay27_q9b_gen4_fresh": (g4_q9b, ROOT / "runs_followups" / "qwen3.5-9b-gen4-fresh", STAY_27),
    }
    return {k: audit_gap_dir_suite(p, rr, ts) for k, (p, rr, ts) in suites.items()}


# ---------------------------------------------------------------------------
# 4. Direct per-step facts fidelity audit (text vs controller internal state)
# ---------------------------------------------------------------------------
def audit_facts_fidelity_suite(prog, run_root: pathlib.Path, tasks: list[str]) -> dict[str, Any]:
    eps = load_team_run(run_root, "facts")
    checks = collections.defaultdict(lambda: {"n": 0, "ok_005": 0, "ok_010": 0, "max_err": 0.0, "fail_tasks": collections.Counter()})
    stage_checks = {"n": 0, "ok": 0}
    steps_left_checks = {"n": 0, "ok": 0}
    no_leak_cmd_checks = {"n": 0, "ok": 0}
    # Target point residual vs info['obj_to_target'] (when present and scaled)
    tgt_resid_by_task: dict[str, list[float]] = collections.defaultdict(list)
    scale_anomalies: dict[str, Any] = {}

    for (t, sd), (s, rows) in sorted(eps.items()):
        if t not in tasks:
            continue
        env_name = f"llf-metaworld-{t}-v2"
        spec = prog.make_spec(env_name, 30)
        sc = np.asarray(spec.K["target"].get("scale", [1.0, 1.0, 1.0]), dtype=float)
        if float(np.max(np.abs(sc))) > 5.0:
            scale_anomalies[t] = [round(float(x), 3) for x in sc]
        traj = []
        for idx, r in enumerate(rows):
            obs_raw = r.get("observation")
            if not obs_raw:
                continue
            obs_obj = json.loads(obs_raw) if isinstance(obs_raw, str) else obs_raw
            info = r.get("info") or {}
            st = prog.parse_state(obs_obj, spec)
            traj.append(prog.Record(state=st, info=info, stage=prog.infer_stage(spec, st, info)))
            if info.get("success") or idx == len(rows) - 1:
                continue
            import copy
            traj_copy = copy.deepcopy(traj)
            stage, tgt, gact, x = prog.decide(spec, st, traj_copy)
            fb = prog.make_feedback(spec, st, info, traj, level="facts")
            first = traj_copy[0].state
            T = prog.target_point(spec, st, first, traj_copy)
            mp = prog.mover_pos(spec, st)
            held = prog.held_obj(spec, st) if spec.family in ("grasp", "insert", "tool") else None

            # 1) No Next: / Suggested next action: leak
            no_leak_cmd_checks["n"] += 1
            if "Suggested next action" not in fb and "\nNext:" not in fb and not fb.startswith("Next:"):
                no_leak_cmd_checks["ok"] += 1

            # 2) Stage header match
            ms = STAGE_RE.search(fb.splitlines()[0])
            stage_checks["n"] += 1
            if ms and ms.group(3) == stage and int(ms.group(1)) == prog.STAGES[spec.family].index(stage) + 1:
                stage_checks["ok"] += 1

            # 3) Steps left match
            ml = STEPS_LEFT_RE.search(fb)
            steps_left_checks["n"] += 1
            if ml and int(ml.group(1)) == (spec.max_steps - (len(traj) - 1)):
                steps_left_checks["ok"] += 1

            # 4) Gripper reading match
            mg = GRIP_RE.search(fb)
            if st.gripper is not None and mg is not None:
                err = abs(float(mg.group(1)) - float(st.gripper))
                c = checks["gripper_reading"]
                c["n"] += 1
                c["ok_005"] += int(err <= 0.0055)
                c["ok_010"] += int(err <= 0.0105)
                c["max_err"] = max(c["max_err"], err)
                if err > 0.0055:
                    c["fail_tasks"][t] += 1

            # 5) 3D gap or grasp z-clearance vs internal state vector
            if stage == "grasp":
                ma = GRASP_ABOVE_RE.search(fb)
                if ma and held is not None:
                    err = abs(float(ma.group(1)) - float(st.hand[2] - held[2]))
                    c = checks["grasp_above_z"]
                    c["n"] += 1
                    c["ok_005"] += int(err <= 0.0055)
                    c["ok_010"] += int(err <= 0.0105)
                    c["max_err"] = max(c["max_err"], err)
                    if err > 0.0055:
                        c["fail_tasks"][t] += 1
            else:
                if stage == "reach":
                    exp_v = mp - T
                elif stage == "approach":
                    exp_v = st.hand - held
                elif stage == "position":
                    eff = st.tool if spec.family == "tool" else st.hand
                    exp_v = eff - x["P"]
                else:
                    exp_v = mp - T
                parsed_g = parse_facts_gap(fb)
                if parsed_g is not None:
                    err = float(np.max(np.abs(np.asarray(parsed_g) - exp_v)))
                    c = checks["axis_gap_linf"]
                    c["n"] += 1
                    c["ok_005"] += int(err <= 0.0055)
                    c["ok_010"] += int(err <= 0.0105)
                    c["max_err"] = max(c["max_err"], err)
                    if err > 0.0055:
                        c["fail_tasks"][t] += 1

            # 6) In position stage, check stated mover-to-target distance (tdist)
            if stage == "position":
                line2 = fb.splitlines()[1] if len(fb.splitlines()) > 1 else ""
                m_semi = re.search(r";\s*[^;]*?\s+is\s+([-+]?\d+(?:\.\d+)?)\s+from\s+", line2)
                if m_semi:
                    exp_d = float(prog.tdist(spec, mp - T))
                    err = abs(float(m_semi.group(1)) - exp_d)
                    c = checks["position_mover_to_target_dist"]
                    c["n"] += 1
                    c["ok_005"] += int(err <= 0.0055)
                    c["ok_010"] += int(err <= 0.0105)
                    c["max_err"] = max(c["max_err"], err)
                    if err > 0.0055:
                        c["fail_tasks"][t] += 1

            # 7) Internal target_point residual vs simulator info['obj_to_target']
            if (
                spec.K["success"].get("distance_source") == "obj_to_target"
                and spec.family != "tool"
                and "obj_to_target" in info
                and st.obj is not None
            ):
                pred = float(np.linalg.norm(sc * (st.obj - T)))
                actual = float(info["obj_to_target"])
                tgt_resid_by_task[t].append(abs(pred - actual))

    out_checks = {}
    for k, v in sorted(checks.items()):
        out_checks[k] = {
            "n": v["n"],
            "ok_005": v["ok_005"],
            "ok_005_pct": round(100.0 * v["ok_005"] / max(v["n"], 1), 3),
            "ok_010": v["ok_010"],
            "ok_010_pct": round(100.0 * v["ok_010"] / max(v["n"], 1), 3),
            "max_err": round(float(v["max_err"]), 6),
            "fail_tasks": dict(v["fail_tasks"]),
        }

    resid_summary = {}
    for t, vals in sorted(tgt_resid_by_task.items()):
        resid_summary[t] = {
            "n": len(vals),
            "mean_err": round(float(np.mean(vals)), 4),
            "median_err": round(float(np.median(vals)), 4),
            "p95_err": round(float(np.quantile(vals, 0.95)), 4),
            "max_err": round(float(np.max(vals)), 4),
        }

    return {
        "no_leak_cmd_checks": no_leak_cmd_checks,
        "stage_checks": stage_checks,
        "steps_left_checks": steps_left_checks,
        "numeric_text_vs_internal_state": out_checks,
        "scale_anomalies": scale_anomalies,
        "target_point_vs_obj_to_target_residuals": resid_summary,
    }


def run_facts_fidelity() -> dict[str, Any]:
    g1 = load_mod(ROOT / "feedback_mw_gen1.py", "fb_g1_fid")
    return {
        "stay27_q27b_gen1": audit_facts_fidelity_suite(g1, ROOT / "runs_newtasks" / "qwen3.8-27b-gen1", STAY_27),
        "rev9_q9b_gen1": audit_facts_fidelity_suite(g1, ROOT / "runs_fresh32" / "qwen3.5-9b-gen1", REV_9),
    }


# ---------------------------------------------------------------------------
# 5. Re-timed mw_play.py CPU cost estimate + knowledge_mw count verification
# ---------------------------------------------------------------------------
def run_play_retime_audit() -> dict[str, Any]:
    # 1) Verify knowledge_mw episode & transition totals
    tot_ep = 0
    tot_tr = 0
    per_fam = collections.defaultdict(lambda: {"tasks": 0, "episodes": 0, "transitions": 0})
    for kp in sorted((ROOT / "knowledge_mw").glob("*.json")):
        k = json.loads(kp.read_text(encoding="utf-8"))
        ne = int(k.get("n_episodes", 0))
        nt = int(k.get("n_transitions", 0))
        fam = str(k.get("family", "unknown"))
        tot_ep += ne
        tot_tr += nt
        per_fam[fam]["tasks"] += 1
        per_fam[fam]["episodes"] += ne
        per_fam[fam]["transitions"] += nt

    # 2) Timed sample across 8 representative tasks (1 per family)
    # 20 explore + 20 program-guided (noise 0.02) episodes per task = 320 eps total
    rep_tasks = ["reach", "pick-place", "assembly", "push", "button-press", "drawer-open", "door-open", "stick-push"]
    tmp_dir = pathlib.Path("/tmp/retime_play_audit")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    play_script = ROOT / "mw_play.py"
    env_vars = {k: v for k, v in os.environ.items() if k != "MUJOCO_GL"}
    # Write directly inside tmp_dir via symlinked play_mw or --out? Check cwd
    samples = []
    try:
        # Use a temp workdir with symlinks to root files + its own play_mw dir so we don't pollute ROOT
        work = tmp_dir / "work"
        work.mkdir()
        for item in ROOT.iterdir():
            if item.name == "play_mw":
                continue
            (work / item.name).symlink_to(item)
        (work / "play_mw").mkdir()

        for task in rep_tasks:
            for mode in ("explore", "prog_noisy"):
                cmd = [
                    sys.executable, str(play_script),
                    "--env", task,
                    "--episodes", "20",
                    "--seed_start", "9001",
                    "--tag", f"retime_{mode}",
                ]
                if mode == "prog_noisy":
                    cmd += ["--program", str(ROOT / "feedback_mw.py"), "--noise", "0.02"]
                t0 = time.perf_counter()
                p = subprocess.run(cmd, cwd=work, env=env_vars, capture_output=True, text=True, timeout=180)
                dt = time.perf_counter() - t0
                if p.returncode != 0:
                    raise RuntimeError(f"mw_play failed for {task}/{mode}: {p.stderr[-400:]}")
                out_f = work / "play_mw" / f"llf-metaworld-{task}-v2" / f"play_retime_{mode}.jsonl"
                n_lines = sum(1 for _ in out_f.open("r", encoding="utf-8")) if out_f.is_file() else 0
                samples.append({
                    "task": task,
                    "mode": mode,
                    "episodes": 20,
                    "steps": n_lines,
                    "wall_s": round(dt, 3),
                    "s_per_ep": round(dt / 20.0, 4),
                    "ms_per_step": round(1000.0 * dt / max(n_lines, 1), 3),
                })
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    explore_s_ep = [r["s_per_ep"] for r in samples if r["mode"] == "explore"]
    prog_s_ep = [r["s_per_ep"] for r in samples if r["mode"] == "prog_noisy"]
    all_s_ep = [r["s_per_ep"] for r in samples]
    all_ms_st = [r["ms_per_step"] for r in samples]
    mean_s_ep = float(np.mean(all_s_ep))
    mean_exp_s = float(np.mean(explore_s_ep))
    mean_prg_s = float(np.mean(prog_s_ep))
    min_s_ep = float(np.min(all_s_ep))
    max_s_ep = float(np.max(all_s_ep))
    total_eps_ref = 96101
    return {
        "knowledge_mw_totals": {
            "n_tasks": 50,
            "sum_n_episodes": tot_ep,
            "sum_n_transitions": tot_tr,
            "by_family": dict(sorted(per_fam.items())),
        },
        "play_mw_dir_exists_on_watgpu": (ROOT / "play_mw").exists(),
        "timed_sample_total_episodes": 320,
        "timed_samples": samples,
        "timing_summary": {
            "explore_mean_s_per_ep": round(mean_exp_s, 4),
            "prog_noisy_mean_s_per_ep": round(mean_prg_s, 4),
            "overall_mean_s_per_ep": round(mean_s_ep, 4),
            "overall_min_s_per_ep": round(min_s_ep, 4),
            "overall_max_s_per_ep": round(max_s_ep, 4),
            "overall_mean_ms_per_step": round(float(np.mean(all_ms_st)), 3),
        },
        "extrapolated_for_96101_episodes": {
            "single_core_cpu_h_mean": round(total_eps_ref * mean_s_ep / 3600.0, 2),
            "single_core_cpu_h_range": [
                round(total_eps_ref * min_s_ep / 3600.0, 2),
                round(total_eps_ref * max_s_ep / 3600.0, 2),
            ],
            "wall_h_12cores_mean": round(total_eps_ref * mean_s_ep / (3600.0 * 12), 2),
            "explore_rate_cpu_h": round(total_eps_ref * mean_exp_s / 3600.0, 2),
            "prog_noisy_rate_cpu_h": round(total_eps_ref * mean_prg_s / 3600.0, 2),
        },
        "note": "Re-timed on watgpu CPU node; excludes one-time env startup amortization across longer runs (20 ep/call upper-bounds startup overhead slightly) and excludes offline analyze_mw.py fitting time.",
    }


def main() -> int:
    t_all = time.time()
    print("[1/5] Running unified-harness 7-controller benchmark (14,000 eps + alt cross-check)...", flush=True)
    res_ctrl = run_unified_controllers()
    print(f"  Done in {res_ctrl['wall_s']}s; mismatches={res_ctrl['repro_mismatches_vs_published_table1']}", flush=True)
    for arm, d in res_ctrl["totals"].items():
        print(f"    {arm:18s}: clean={d['clean']['all50']}/1000 (g27={d['clean']['gate27']}, ng23={d['clean']['nongate23']}) | noisy={d['noisy']['all50']}/1000 (g27={d['noisy']['gate27']}, ng23={d['noisy']['nongate23']})", flush=True)

    print("[2/5] Running standalone program ceilings on MT3 & Clean LLF-8...", flush=True)
    res_ceil = run_rl_program_ceilings()
    for p, d in res_ceil.items():
        print(f"    {p}: MT3={d['mt3_solved']}/60 ({d['mt3_pct']}%) | LLF8={d['llf8_solved']}/160 ({d['llf8_pct']}%)", flush=True)

    print("[3/5] Running multi-tolerance & cosine gap-vs-direction leak audit...", flush=True)
    res_leak = run_leak_audits()
    for k, d in res_leak.items():
        print(f"    {k}: all_nt={d['total_all_nonterm_states']} parsed={d['n_parsed_states']} neg@0.01={d['linf_neg_by_tol']['0.01']['pct']}% cos>=0.95={d['cos_neg']['ge_95_pct']}% dom_neg={d['dom_axis_neg']['pct']}%", flush=True)

    print("[4/5] Running direct per-step facts fidelity audit...", flush=True)
    res_fid = run_facts_fidelity()
    for k, d in res_fid.items():
        ag = d["numeric_text_vs_internal_state"].get("axis_gap_linf", {})
        print(f"    {k}: stage={d['stage_checks']} no_leak={d['no_leak_cmd_checks']} axis_gap@0.005={ag.get('ok_005')}/{ag.get('n')} (max_err={ag.get('max_err')})", flush=True)

    print("[5/5] Running mw_play.py re-timing & knowledge_mw count audit...", flush=True)
    res_play = run_play_retime_audit()
    print(f"    knowledge_mw sum_ep={res_play['knowledge_mw_totals']['sum_n_episodes']} sum_tr={res_play['knowledge_mw_totals']['sum_n_transitions']} est_cpu_h={res_play['extrapolated_for_96101_episodes']['single_core_cpu_h_mean']}", flush=True)

    payload = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_wall_s": round(time.time() - t_all, 1),
        "unified_controllers": res_ctrl,
        "rl_program_ceilings": res_ceil,
        "gap_vs_direction_multitol_cosine": res_leak,
        "facts_fidelity_audit": res_fid,
        "play_retime_cost_audit": res_play,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"WROTE {OUT_PATH} ({OUT_PATH.stat().st_size} bytes) in {payload['total_wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
