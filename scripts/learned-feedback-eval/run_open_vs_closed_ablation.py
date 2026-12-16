"""Open-Loop Step-Slicing at t=0 vs. Closed-Loop Re-planning Ablation on All 50 Meta-World Tasks.

Evaluates 4 arms across all 50 Meta-World tasks x 20 held-out BED_SEEDS (1,000 episodes per arm;
also reports the 27 external STAY tasks = 540 episodes and remaining 23 tasks = 460 episodes),
under both clean (noise=0.0) and noisy (noise=0.02 + 10% gripper flip) execution:
  1. OL_Direct      : t=0 multi-stage geometric waypoint slicing using knowledge_mw constants
  2. OL_InternalSim : t=0 30-step rollout of feedback_mw.decide() on its learned kinematic model
  3. CL_NoRecovery  : closed-loop state reading every step, with multi-step recovery/triangulation stripped
  4. CL_Full        : full closed-loop feedback_mw.py (level='action')
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import dataclasses
import json
import os
import pathlib
import sys
import numpy as np

STAY_TASKS = [
    "reach-wall", "bin-picking", "shelf-place", "pick-out-of-hole", "peg-insert-side",
    "push-back", "sweep", "sweep-into", "plate-slide", "plate-slide-back",
    "plate-slide-side", "plate-slide-back-side", "coffee-push",
    "button-press", "button-press-topdown-wall", "button-press-wall", "coffee-button",
    "handle-press", "handle-press-side",
    "window-open", "window-close", "handle-pull", "handle-pull-side",
    "door-close", "door-lock", "faucet-open", "faucet-close",
]
STAY_SET = set(STAY_TASKS)
BED_SEEDS = [401, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417, 418, 419, 420, 421]


def slice_segment(p_start: np.ndarray, p_end: np.ndarray, step_size: float, g_val: float, max_n: int = 12) -> list[np.ndarray]:
    out = []
    cur = p_start.copy()
    step_size = max(float(step_size), 0.03)
    for _ in range(max_n):
        diff = p_end - cur
        dist = float(np.linalg.norm(diff))
        if dist <= 1e-4:
            break
        nxt = p_end.copy() if dist <= step_size else cur + diff * (step_size / dist)
        out.append(np.append(np.clip(nxt, -1.0, 1.0), g_val))
        cur = nxt
        if dist <= step_size:
            break
    return out


def plan_open_loop_direct(prog, spec, s0, info0, max_steps: int = 30) -> list[np.ndarray]:
    """Slice multi-stage waypoints from t=0 state s0 using learned knowledge_mw parameters."""
    K = spec.K
    fam = spec.family
    gk = K["gripper"]
    g_open, g_close = float(gk["open_value"]), float(gk["close_value"])
    step_cap = min(float(K["controller"]["max_move_per_step"]), 0.12)
    t0_rec = [prog.Record(state=s0, info=info0, stage=prog.infer_stage(spec, s0, info0))]
    T0 = prog.target_point(spec, s0, s0, t0_rec)

    acts: list[np.ndarray] = []
    cur = s0.hand.copy()

    w_list = prog.walls(spec)
    wall_z = max([w["top"] + prog.WALL_CLEAR + 0.01 for w in w_list], default=None)

    if fam == "reach":
        if wall_z is not None and cur[2] < wall_z:
            hi = np.array([cur[0], cur[1], wall_z])
            acts.extend(slice_segment(cur, hi, step_cap, g_open))
            cur = hi
            across = np.array([T0[0], T0[1], wall_z])
            acts.extend(slice_segment(cur, across, step_cap, g_open))
            cur = across
        acts.extend(slice_segment(cur, T0, step_cap, g_open))
    elif fam in ("grasp", "insert"):
        o0 = prog.held_obj(spec, s0)
        hover = np.array([o0[0], o0[1], o0[2] + max(K["grasp"]["hover_dz"], 0.06)])
        grasp_pt = np.array([o0[0], o0[1], o0[2] + K["grasp"]["best_target_dz"]])
        acts.extend(slice_segment(cur, hover, step_cap, g_open, max_n=6))
        acts.extend(slice_segment(hover, grasp_pt, 0.05, g_open, max_n=3))
        acts.append(np.append(np.clip(grasp_pt, -1.0, 1.0), g_close))
        acts.append(np.append(np.clip(grasp_pt, -1.0, 1.0), g_close))
        cur = grasp_pt
        carry_step = min(float(K["carry"]["max_step_kept"]), 0.10)
        hand_off = grasp_pt - o0
        dest_hand = T0 + hand_off
        lift_z = max(wall_z or 0.0, float(K["carry"].get("best_carry_z") or 0.0), dest_hand[2] + 0.04, cur[2] + 0.06)
        lift_z = min(lift_z, 0.35)
        up = np.array([cur[0], cur[1], lift_z])
        acts.extend(slice_segment(cur, up, carry_step, g_close, max_n=4))
        over_dest = np.array([dest_hand[0], dest_hand[1], lift_z])
        acts.extend(slice_segment(up, over_dest, carry_step, g_close, max_n=10))
        acts.extend(slice_segment(over_dest, dest_hand, carry_step, g_close, max_n=6))
    elif fam == "tool":
        t_obj = prog.held_obj(spec, s0)
        hover = np.array([t_obj[0], t_obj[1], t_obj[2] + max(K["grasp"]["hover_dz"], 0.06)])
        grasp_pt = np.array([t_obj[0], t_obj[1], t_obj[2] + K["grasp"]["best_target_dz"]])
        acts.extend(slice_segment(cur, hover, step_cap, g_open, max_n=5))
        acts.extend(slice_segment(hover, grasp_pt, 0.05, g_open, max_n=3))
        acts.append(np.append(np.clip(grasp_pt, -1.0, 1.0), g_close))
        acts.append(np.append(np.clip(grasp_pt, -1.0, 1.0), g_close))
        cur = grasp_pt
        hand_off = grasp_pt - t_obj
        carry_step = min(float(K["carry"]["max_step_kept"]), 0.10)
        P0, _ = prog.contact_point(spec, s0, T0, t_obj)
        P0_hand = P0 + hand_off
        above_z = max(P0_hand[2] + prog.CLEAR, cur[2] + 0.04, wall_z or 0.0)
        up = np.array([cur[0], cur[1], above_z])
        above_p = np.array([P0_hand[0], P0_hand[1], above_z])
        acts.extend(slice_segment(cur, up, carry_step, g_close, max_n=3))
        acts.extend(slice_segment(up, above_p, carry_step, g_close, max_n=6))
        acts.extend(slice_segment(above_p, P0_hand, 0.05, g_close, max_n=3))
        obj_step = max(float(K["contact"]["obj_step"]), 0.04)
        end_hand = P0_hand + (T0 - s0.obj)
        acts.extend(slice_segment(P0_hand, end_hand, obj_step, g_close, max_n=10))
    else:
        cg = float(prog.contact_g(spec))
        P0, _ = prog.contact_point(spec, s0, T0, cur)
        above_p = np.array([P0[0], P0[1], max(P0[2] + prog.CLEAR, wall_z or 0.0)])
        up = np.array([cur[0], cur[1], above_p[2]])
        if cur[2] < above_p[2] - 0.02:
            acts.extend(slice_segment(cur, up, step_cap, cg, max_n=4))
            cur = up
        acts.extend(slice_segment(cur, above_p, step_cap, cg, max_n=6))
        acts.extend(slice_segment(above_p, P0, 0.06, cg, max_n=4))
        cur = P0
        obj_step = max(float(K["contact"]["obj_step"]), 0.04)
        hg = K.get("hinge") or {}
        if fam == "rotate" and hg.get("circle"):
            o_sim = s0.obj.copy()
            for _ in range(16):
                if float(np.linalg.norm(T0 - o_sim)) <= float(K["success"]["radius"]) * 0.5:
                    break
                hd = prog.hinge_dir(hg, o_sim, T0, s0.obj)
                if hd is None:
                    hd = prog.movable(spec, T0 - o_sim)
                    hd = hd / (np.linalg.norm(hd) + 1e-9)
                adv = min(obj_step, float(np.linalg.norm(T0 - o_sim)))
                o_sim = o_sim + hd * adv
                p_sim = P0 + (o_sim - s0.obj)
                acts.append(np.append(np.clip(p_sim, -1.0, 1.0), cg))
        else:
            end_hand = P0 + (T0 - s0.obj)
            acts.extend(slice_segment(cur, end_hand, obj_step, cg, max_n=16))

    if not acts:
        acts.append(np.append(np.clip(T0, -1.0, 1.0), g_open))
    while len(acts) < max_steps:
        acts.append(acts[-1].copy())
    return acts[:max_steps]


def plan_open_loop_internal_sim(prog, E, spec, s0, info0, max_steps: int = 30) -> list[np.ndarray]:
    """Run feedback_mw.decide() for 30 steps at t=0 against an internal kinematic model."""
    K = spec.K
    fam = spec.family
    gk = K["gripper"]
    step_cap = float(K["controller"]["max_move_per_step"])
    floor_z = float((K.get("floor") or {}).get("hand_min_z") or 0.02)
    gain = float((K.get("contact") or {}).get("gain_ratio") or 0.75)

    s_hat = dataclasses.replace(
        s0,
        hand=s0.hand.copy(),
        obj=s0.obj.copy(),
        goal=s0.goal.copy(),
        tool=None if s0.tool is None else s0.tool.copy(),
    )
    traj_hat = [prog.Record(state=s_hat, info=info0, stage=prog.infer_stage(spec, s_hat, info0))]
    T0 = prog.target_point(spec, s_hat, s0, traj_hat)

    holding = False
    hold_offset = np.zeros(3)
    acts: list[np.ndarray] = []

    for _ in range(max_steps):
        fb = prog.make_feedback(spec, s_hat, {}, traj_hat, level="action")
        a = E.suggested_action(fb)
        if a is None:
            a = acts[-1].copy() if acts else np.append(s_hat.hand.copy(), float(gk["open_value"]))
        a = np.clip(a, -1.0, 1.0)
        acts.append(a.copy())

        tgt_xyz = a[:3]
        g_cmd = float(a[3])
        diff = tgt_xyz - s_hat.hand
        dist = float(np.linalg.norm(diff))
        move = diff if dist <= step_cap else diff * (step_cap / dist)
        new_hand = s_hat.hand + move
        new_hand[2] = max(new_hand[2], floor_z)
        dh = new_hand - s_hat.hand

        is_closing = g_cmd > 0.0 if gk["close_value"] > gk["open_value"] else g_cmd < 0.0
        new_g = float(gk["closed_level"] if is_closing else gk["open_level"])

        new_obj = s_hat.obj.copy()
        new_tool = None if s_hat.tool is None else s_hat.tool.copy()

        if fam in ("grasp", "insert"):
            if not is_closing:
                holding = False
            elif not holding:
                align = max(float(K["grasp"]["align_xy"]), 0.035)
                close_dz = float(K["grasp"]["close_max_start_dz"]) + 0.025
                if prog._xy(new_hand - new_obj) <= align and -0.03 <= (new_hand[2] - new_obj[2]) <= close_dz:
                    holding = True
                    hold_offset = new_obj - new_hand
            if holding:
                new_obj = new_hand + hold_offset
        elif fam == "tool" and new_tool is not None:
            if not is_closing:
                holding = False
            elif not holding:
                align = max(float(K["grasp"]["align_xy"]), 0.035)
                close_dz = float(K["grasp"]["close_max_start_dz"]) + 0.025
                if prog._xy(new_hand - new_tool) <= align and -0.03 <= (new_hand[2] - new_tool[2]) <= close_dz:
                    holding = True
                    hold_offset = new_tool - new_hand
            if holding:
                new_tool = new_hand + hold_offset
                P_cur, u_cur = prog.contact_point(spec, s_hat, T0, s_hat.tool)
                if float(np.linalg.norm(s_hat.tool - P_cur)) < 0.05:
                    proj = max(0.0, float(np.dot(dh, u_cur)))
                    new_obj = s_hat.obj + u_cur * (gain * proj)
        elif fam in ("push", "press", "linear", "rotate"):
            P_cur, u_cur = prog.contact_point(spec, s_hat, T0, s_hat.hand)
            if float(np.linalg.norm(s_hat.hand - P_cur)) < 0.05:
                hg = K.get("hinge") or {}
                if fam == "rotate" and hg.get("circle"):
                    hd = prog.hinge_dir(hg, s_hat.obj, T0, s0.obj)
                    if hd is not None:
                        proj = max(0.0, float(np.dot(dh, hd)))
                        new_obj = s_hat.obj + hd * (gain * proj)
                else:
                    proj = max(0.0, float(np.dot(dh, u_cur)))
                    new_obj = s_hat.obj + u_cur * (gain * proj)

        s_next = prog.State(
            hand=new_hand,
            gripper=new_g if s0.gripper is not None else None,
            obj=new_obj,
            goal=s_hat.goal.copy(),
            tool=new_tool,
        )
        traj_hat.append(prog.Record(state=s_next, info={}, action=a, reward=0.0, stage=prog.infer_stage(spec, s_next, {})))
        s_hat = s_next

    return acts


def run_episode_arm(prog, E, env, env_name: str, seed: int, arm: str, noise: float, rng: np.random.Generator, max_steps: int = 30) -> tuple[bool, int]:
    obs, info = env.reset(seed=seed)
    spec = prog.make_spec(env_name, max_steps)
    s0 = prog.parse_state(obs["observation"], spec)
    rec0 = prog.Record(state=s0, info=info, stage=prog.infer_stage(spec, s0, info))
    traj = [rec0]

    plan_acts = None
    if arm == "OL_Direct":
        plan_acts = plan_open_loop_direct(prog, spec, s0, info, max_steps)
    elif arm == "OL_InternalSim":
        plan_acts = plan_open_loop_internal_sim(prog, E, spec, s0, info, max_steps)

    st = s0
    for t in range(1, max_steps + 1):
        if arm in ("OL_Direct", "OL_InternalSim"):
            a = plan_acts[t - 1].copy()
        elif arm == "CL_NoRecovery":
            r0_no_tri = prog.Record(state=rec0.state, info={}, stage=rec0.stage)
            if len(traj) >= 2:
                prev_clean = prog.Record(state=traj[-2].state, info={}, action=None, stage="")
                cur_clean = prog.Record(state=st, info={}, action=traj[-1].action, stage="")
                min_traj = [r0_no_tri, prev_clean, cur_clean]
            else:
                min_traj = [r0_no_tri]
            fb = prog.make_feedback(spec, st, info, min_traj, level="action")
            a = E.suggested_action(fb)
        elif arm == "CL_Full":
            fb = prog.make_feedback(spec, st, info, traj, level="action")
            a = E.suggested_action(fb)
        else:
            raise ValueError(arm)

        a = a.copy()
        if noise > 0:
            a[:3] += rng.normal(0.0, noise, 3)
            if rng.random() < 0.1:
                a[3] = 1 - round(a[3])
        a = np.clip(a, -1.0, 1.0)
        obs, r, term, trunc, info = env.step(str([round(float(x), 3) for x in a]))
        st = prog.parse_state(obs["observation"], spec)
        traj.append(prog.Record(state=st, info=info, action=a, reward=r, stage=prog.infer_stage(spec, st, info)))
        if info.get("success"):
            return True, t
        if term or trunc:
            break
    return False, max_steps


def eval_task_worker(args: tuple[str, str]) -> dict:
    root_str, task = args
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    import eval_feedback_oracle as E
    import feedback_mw as prog
    import mw_env

    env_name = f"llf-metaworld-{task}-v2"
    env = mw_env.make(env_name)
    spec = prog.make_spec(env_name, 30)
    res = {"task": task, "family": spec.family, "split": "STAY_27" if task in STAY_SET else "OTHER_23"}
    for arm in ("OL_Direct", "OL_InternalSim", "CL_NoRecovery", "CL_Full"):
        for mode, noise in (("clean", 0.0), ("noisy", 0.02)):
            rng = np.random.default_rng(0)
            ok_cnt = 0
            steps_sum = 0
            for sd in BED_SEEDS:
                ok, stp = run_episode_arm(prog, E, env, env_name, sd, arm, noise, rng, 30)
                ok_cnt += int(ok)
                steps_sum += stp
            res[f"{arm}_{mode}"] = ok_cnt
            res[f"{arm}_{mode}_steps"] = round(steps_sum / len(BED_SEEDS), 2)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=os.environ.get("LLF_ROOT", "."), help="Directory holding feedback_mw.py and knowledge_mw/")
    ap.add_argument("--out-dir", default=None, help="Output directory (defaults to <root>/gen3_check/prof_ablations)")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    root = pathlib.Path(args.root).resolve()
    sys.path.insert(0, str(root))
    import mw_tasks

    all50_tasks = sorted(mw_tasks.short(p.stem) for p in (root / "knowledge_mw").glob("*.json"))
    out_dir = pathlib.Path(args.out_dir).resolve() if args.out_dir else (root / "gen3_check" / "prof_ablations")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(eval_task_worker, [(str(root), t) for t in all50_tasks]):
            rows.append(r)
            print(
                f"{r['task']:26s} ({r['family']:6s}, {r['split']:8s}) | "
                f"clean: OL_Dir={r['OL_Direct_clean']:2d} OL_Sim={r['OL_InternalSim_clean']:2d} "
                f"CL_NoRec={r['CL_NoRecovery_clean']:2d} CL_Full={r['CL_Full_clean']:2d} | "
                f"noisy: OL_Dir={r['OL_Direct_noisy']:2d} OL_Sim={r['OL_InternalSim_noisy']:2d} "
                f"CL_NoRec={r['CL_NoRecovery_noisy']:2d} CL_Full={r['CL_Full_noisy']:2d}",
                flush=True,
            )

    totals_all50, totals_stay27, totals_other23 = {}, {}, {}
    for arm in ("OL_Direct", "OL_InternalSim", "CL_NoRecovery", "CL_Full"):
        for mode in ("clean", "noisy"):
            k = f"{arm}_{mode}"
            totals_all50[k] = sum(r[k] for r in rows)
            totals_stay27[k] = sum(r[k] for r in rows if r["split"] == "STAY_27")
            totals_other23[k] = sum(r[k] for r in rows if r["split"] == "OTHER_23")

    summary = {
        "tasks_all50": len(all50_tasks),
        "episodes_all50": len(all50_tasks) * len(BED_SEEDS),
        "episodes_stay27": len(STAY_TASKS) * len(BED_SEEDS),
        "episodes_other23": (len(all50_tasks) - len(STAY_TASKS)) * len(BED_SEEDS),
        "totals_all50": totals_all50,
        "totals_stay27": totals_stay27,
        "totals_other23": totals_other23,
        "per_task": rows,
    }
    (out_dir / "open_vs_closed_all50_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "open_vs_closed_all50_per_task.csv").open("w", newline="", encoding="utf-8") as f:
        cols = [
            "task", "family", "split",
            "OL_Direct_clean", "OL_InternalSim_clean", "CL_NoRecovery_clean", "CL_Full_clean",
            "OL_Direct_noisy", "OL_InternalSim_noisy", "CL_NoRecovery_noisy", "CL_Full_noisy",
        ]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("OPEN_VS_CLOSED_ALL50_TOTALS:", json.dumps(totals_all50), flush=True)


if __name__ == "__main__":
    main()
