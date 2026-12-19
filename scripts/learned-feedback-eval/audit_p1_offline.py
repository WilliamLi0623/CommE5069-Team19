"""Zero-GPU P1 offline audits over raw watgpu evaluation & training logs.

Runs on watgpu with the `llf` conda environment (stdlib + numpy + mw_env/mw_feedback):
  - Audit 3.1 (P1-4.1): SFT->RL SFT-stage task/layout/obs overlap with Clean LLF-8
  - Audit 3.2 (P1-4.2): Reproduce Table 9 d_NN (0-mismatch gate), add Qwen3.8-27B & Opus-SFT,
                        add within-task median split (Closer 10 vs Farther 10 / task)
  - Audit 3.3 (P1-4.3): Paired 95% CIs (Newcombe-Wilson Method 10 + 20k cluster bootstrap)
                        and Cohen's h for all core contrasts across Uses 1-3
  - Audit 3.4 (P1-4.4): Waypoint/stage/triangulation audit (assembly 0/32 + all-50 check)
                        and unified Gen-1/Gen-3/Gen-4 gap-vs-direction reconciliation
"""
from __future__ import annotations

import collections
import csv
import importlib.util
import json
import math
import pathlib
import random
import re
import sys
from typing import Any

import numpy as np

ROOT = pathlib.Path("/u701/x366li/llf/team-learned-feedback")
OUT_DIR = pathlib.Path("/tmp/p1_audits_out")

STAY_27 = [
    "reach-wall", "bin-picking", "shelf-place", "pick-out-of-hole", "peg-insert-side",
    "push-back", "sweep", "sweep-into", "plate-slide", "plate-slide-back",
    "plate-slide-side", "plate-slide-back-side", "coffee-push",
    "button-press", "button-press-topdown-wall", "button-press-wall", "coffee-button",
    "handle-press", "handle-press-side",
    "window-open", "window-close", "handle-pull", "handle-pull-side",
    "door-close", "door-lock", "faucet-open", "faucet-close",
]
CONST3 = {"plate-slide-back", "plate-slide-side", "plate-slide-back-side"}
COV24 = [t for t in STAY_27 if t not in CONST3]
REV_9 = [
    "reach", "hand-insert", "assembly", "push", "button-press-topdown",
    "drawer-open", "door-open", "stick-push", "drawer-close",
]
LLF8 = [
    "reach", "push", "pick-place", "button-press-wall",
    "bin-picking", "hand-insert", "faucet-open", "assembly",
]
MT3 = ["reach", "push", "pick-place"]

BED_SEEDS = [
    401, 403, 404, 405, 406, 407, 408, 409, 410, 411,
    412, 413, 414, 415, 416, 417, 418, 419, 420, 421,
]
FRESH_32_SEEDS = [
    201, 202, 204, 205, 206, 209, 218, 219, 222, 223, 233, 235, 237, 238, 239, 247,
    248, 251, 253, 256, 257, 258, 267, 270, 282, 283, 300, 307, 311, 326, 355, 360,
]

VEC_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
AXIS_TRIPLE_RE = re.compile(
    r"([-+]?\d+(?:\.\d+)?)\s+in\s+x,\s*([-+]?\d+(?:\.\d+)?)\s+in\s+y,\s*and\s*([-+]?\d+(?:\.\d+)?)\s+in\s+z"
)
DIR_RE = re.compile(r"Next:\s*(keep the hand where it is|move the hand by ([^;]+?)\s+from hand_pos)")
DIR_AXIS_RE = re.compile(r"([xyz])\s*([-+]\d+(?:\.\d+)?)")
Z_ALPHA = 1.959963984540054


def parse_start_vec(obs_text: str) -> list[float]:
    return [float(x) for x in VEC_RE.findall(obs_text)]


def parse_pos_dict(obs_text: str) -> dict[str, tuple[float, float, float]]:
    out: dict[str, tuple[float, float, float]] = {}
    for m in re.finditer(r'([a-zA-Z0-9_]+)"?\s*:\s*"?\[([^\]]+)\]', obs_text):
        k = m.group(1)
        if k.startswith("_") or "rot" in k or "quat" in k:
            continue
        toks = re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", m.group(2))
        if len(toks) == 3:
            out[k] = (float(toks[0]), float(toks[1]), float(toks[2]))
    return out


def pos3d_dist(d1: dict[str, tuple[float, float, float]], d2: dict[str, tuple[float, float, float]]) -> float:
    keys = sorted(set(d1) & set(d2))
    if not keys:
        return float("inf")
    s = 0.0
    for k in keys:
        for a, b in zip(d1[k], d2[k]):
            s += (a - b) ** 2
    return math.sqrt(s)


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n))


def exact_sign_flip_p(deltas: list[float], max_exact_n: int = 20, mc_draws: int = 200000, seed: int = 20261219) -> float:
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


def newcombe_paired_ci(a_cnt: int, b_cnt: int, c_cnt: int, d_cnt: int, z: float = Z_ALPHA) -> tuple[float, float]:
    """Newcombe (1998) Method 10 paired risk-difference 95% CI.
    a=both1, b=A1B0 (only_a), c=A0B1 (only_b), d=both0.
    """
    n = a_cnt + b_cnt + c_cnt + d_cnt
    p1 = (a_cnt + b_cnt) / n
    p2 = (a_cnt + c_cnt) / n
    l1, u1 = wilson_ci(a_cnt + b_cnt, n, z)
    l2, u2 = wilson_ci(a_cnt + c_cnt, n, z)
    den = math.sqrt((a_cnt + b_cnt) * (c_cnt + d_cnt) * (a_cnt + c_cnt) * (b_cnt + d_cnt))
    if den == 0:
        phi = 0.0
    else:
        num = a_cnt * d_cnt - b_cnt * c_cnt
        if num > n / 2.0:
            num = num - n / 2.0
        elif num < -n / 2.0:
            num = num + n / 2.0
        else:
            num = 0.0
        phi = num / den
    delta = p1 - p2
    lo_term = (p1 - l1) ** 2 - 2.0 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2
    hi_term = (u1 - p1) ** 2 - 2.0 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2
    lo = max(-1.0, delta - math.sqrt(max(0.0, lo_term)))
    hi = min(1.0, delta + math.sqrt(max(0.0, hi_term)))
    return lo, hi


def cohens_h(p1: float, p2: float) -> float:
    return 2.0 * math.asin(math.sqrt(p1)) - 2.0 * math.asin(math.sqrt(p2))


def cluster_boot_ci(
    pairs_by_cluster: dict[Any, list[int]],
    n_boot: int = 20000,
    seed: int = 20261219,
) -> tuple[float, float]:
    keys = sorted(pairs_by_cluster.keys(), key=str)
    if len(keys) < 2:
        return (float("nan"), float("nan"))
    c_sums = np.array([sum(pairs_by_cluster[k]) for k in keys], dtype=np.float64)
    c_ns = np.array([len(pairs_by_cluster[k]) for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    m = len(keys)
    idx = rng.integers(0, m, size=(n_boot, m))
    diffs = c_sums[idx].sum(axis=1) / c_ns[idx].sum(axis=1)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return float(lo), float(hi)


def load_team_run(root: pathlib.Path, sub: str) -> dict[tuple[str, int], tuple[dict, list[dict]]]:
    out = {}
    base = root / sub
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
            rows = []
            if stp.is_file():
                rows = [json.loads(l) for l in stp.read_text(encoding="utf-8").splitlines() if l.strip()]
            out[(task, int(s["seed"]))] = (s, rows)
    return out


def load_team_summaries(root: pathlib.Path, sub: str) -> dict[tuple[str, int], dict]:
    out = {}
    base = root / sub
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
            if s.get("finished_normally", False):
                out[(task, int(s["seed"]))] = s
    return out


def load_rl_eps(jsonl_path: pathlib.Path) -> dict[tuple[str, int], dict]:
    eps = {}
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        eps[(r["task"], int(r["seed"]))] = r
    return eps


def load_sft_records() -> list[dict]:
    p = ROOT / "sft_matched" / "sft_matched_32tasks.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


# ---------------------------------------------------------------------------
# Audit 3.1: SFT->RL SFT-stage overlap with Clean LLF-8
# ---------------------------------------------------------------------------
def audit_sft2rl_overlap(sft_rows: list[dict]) -> dict[str, Any]:
    sft_by_task = collections.defaultdict(list)
    sft_layouts = set()
    for r in sft_rows:
        t = r["task"]
        sft_layouts.add((t, int(r["layout_index"])))
        obs_txt = r["messages"][1]["content"]
        sft_by_task[t].append((int(r["layout_index"]), parse_start_vec(obs_txt), parse_pos_dict(obs_txt)))

    sft_tasks = sorted(sft_by_task.keys())
    llf8_sft_seen = [t for t in LLF8 if t in sft_by_task]
    llf8_sft_unseen = [t for t in LLF8 if t not in sft_by_task]

    rl_dir = ROOT / "runs_rl"
    sft2rl_it0 = load_rl_eps(rl_dir / "llf8-e4b-grpo-sft2rl-none" / "iter_00" / "eval_episodes.jsonl")
    sft2rl_it8 = load_rl_eps(rl_dir / "llf8-e4b-grpo-sft2rl-none" / "iter_08" / "eval_episodes.jsonl")
    sft2rl_rep1 = load_rl_eps(rl_dir / "stage4_eval_probes" / "llf8-e4b-sft2rl_rep1" / "eval_episodes.jsonl")
    facts_it0 = load_rl_eps(rl_dir / "llf8-e4b-grpo-new-facts" / "iter_00" / "eval_episodes.jsonl")
    facts_it8 = load_rl_eps(rl_dir / "llf8-e4b-grpo-new-facts" / "iter_08" / "eval_episodes.jsonl")
    hn_it8 = load_rl_eps(rl_dir / "llf8-e4b-grpo-old-hn" / "iter_08" / "eval_episodes.jsonl")
    none_it8 = load_rl_eps(rl_dir / "llf8-e4b-grpo-old-none" / "iter_08" / "eval_episodes.jsonl")

    rl_train_layouts_sft2rl = set()
    for p in sorted((rl_dir / "llf8-e4b-grpo-sft2rl-none").glob("iter_*/rollouts.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rl_train_layouts_sft2rl.add((r["task"], int(r["layout_idx"])))
    rl_train_layouts_facts = set()
    for p in sorted((rl_dir / "llf8-e4b-grpo-new-facts").glob("iter_*/rollouts.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rl_train_layouts_facts.add((r["task"], int(r["layout_idx"])))

    # Get actual t=0 observation for Clean LLF-8 eval episodes by resetting mw_env (fast, 160 resets)
    sys.path.insert(0, str(ROOT))
    import mw_env
    eval_obs_map = {}
    for t in LLF8:
        env = mw_env.make(f"llf-metaworld-{t}-v2", visual=False, text=True)
        try:
            for sd in BED_SEEDS:
                obs, _ = mw_env.reset(env, sd)
                ot = json.dumps(obs["observation"]) if not isinstance(obs["observation"], str) else obs["observation"]
                eval_obs_map[(t, sd)] = (parse_start_vec(ot), parse_pos_dict(ot))
        finally:
            env.close()

    exact_layout_overlap = []
    exact_obs_overlap = []
    nn_bins = {"<5mm": 0, "5-20mm": 0, "20-50mm": 0, ">=50mm": 0, "unseen_task": 0}
    nn_bins_3d = {"<5mm": 0, "5-20mm": 0, "20-50mm": 0, ">=50mm": 0, "unseen_task": 0}
    per_task_overlap = {}

    subsets = {
        "all_160": [],
        "sft_unseen_task": [],
        "sft_seen_task_all": [],
        "sft_seen_task_sft_layout_overlap": [],
        "sft_seen_task_sft_layout_disjoint": [],
        "sft_layout_disjoint_all": [],
        "rl_layout_disjoint_sft2rl": [],
        "jointly_sft_and_rl_layout_disjoint": [],
        "sft_seen_and_jointly_disjoint": [],
        "d_nn_lt5mm": [],
        "d_nn_ge5mm_or_unseen": [],
    }

    for (t, sd), r in sorted(sft2rl_it8.items()):
        lidx = int(r["layout_idx"])
        in_sft_task = t in sft_by_task
        in_sft_layout = (t, lidx) in sft_layouts
        in_rl_sft2rl = (t, lidx) in rl_train_layouts_sft2rl
        ev_vec, ev_pos = eval_obs_map[(t, sd)]

        if in_sft_layout:
            exact_layout_overlap.append((t, sd, lidx))
        if in_sft_task:
            d_all = min(
                math.sqrt(sum((a - b) ** 2 for a, b in zip(ev_vec, tv)))
                for _, tv, _ in sft_by_task[t] if len(ev_vec) == len(tv)
            )
            d_3d = min(pos3d_dist(ev_pos, tpos) for _, _, tpos in sft_by_task[t])
            if d_all < 1e-6:
                exact_obs_overlap.append((t, sd, lidx))
            for dval, bdict in ((d_all, nn_bins), (d_3d, nn_bins_3d)):
                if dval < 0.005: bdict["<5mm"] += 1
                elif dval < 0.02: bdict["5-20mm"] += 1
                elif dval < 0.05: bdict["20-50mm"] += 1
                else: bdict[">=50mm"] += 1
            if d_all < 0.005:
                subsets["d_nn_lt5mm"].append((t, sd))
            else:
                subsets["d_nn_ge5mm_or_unseen"].append((t, sd))
        else:
            nn_bins["unseen_task"] += 1
            nn_bins_3d["unseen_task"] += 1
            subsets["d_nn_ge5mm_or_unseen"].append((t, sd))

        subsets["all_160"].append((t, sd))
        if in_sft_task:
            subsets["sft_seen_task_all"].append((t, sd))
            if in_sft_layout:
                subsets["sft_seen_task_sft_layout_overlap"].append((t, sd))
            else:
                subsets["sft_seen_task_sft_layout_disjoint"].append((t, sd))
        else:
            subsets["sft_unseen_task"].append((t, sd))
        if not in_sft_layout:
            subsets["sft_layout_disjoint_all"].append((t, sd))
        if not in_rl_sft2rl:
            subsets["rl_layout_disjoint_sft2rl"].append((t, sd))
        if (not in_sft_layout) and (not in_rl_sft2rl):
            subsets["jointly_sft_and_rl_layout_disjoint"].append((t, sd))
            if in_sft_task:
                subsets["sft_seen_and_jointly_disjoint"].append((t, sd))

    for t in LLF8:
        t_keys = [(tk, sd) for tk, sd in sorted(sft2rl_it8) if tk == t]
        n_sft_l = sum(1 for tk, sd in t_keys if (tk, int(sft2rl_it8[(tk, sd)]["layout_idx"])) in sft_layouts)
        n_rl_l = sum(1 for tk, sd in t_keys if (tk, int(sft2rl_it8[(tk, sd)]["layout_idx"])) in rl_train_layouts_sft2rl)
        n_jdisj = sum(
            1 for tk, sd in t_keys
            if (tk, int(sft2rl_it8[(tk, sd)]["layout_idx"])) not in sft_layouts
            and (tk, int(sft2rl_it8[(tk, sd)]["layout_idx"])) not in rl_train_layouts_sft2rl
        )
        per_task_overlap[t] = {
            "in_sft_32tasks": t in sft_by_task,
            "sft_demos": len(sft_by_task[t]) if t in sft_by_task else 0,
            "eval_eps_in_sft_layout": n_sft_l,
            "eval_eps_in_sft2rl_rl_layout": n_rl_l,
            "eval_eps_jointly_disjoint": n_jdisj,
            "sft2rl_it0": sum(int(sft2rl_it0[k]["success"]) for k in t_keys),
            "sft2rl_it8": sum(int(sft2rl_it8[k]["success"]) for k in t_keys),
            "sft2rl_rep1": sum(int(sft2rl_rep1[k]["success"]) for k in t_keys),
            "facts_it0": sum(int(facts_it0[k]["success"]) for k in t_keys),
            "facts_it8": sum(int(facts_it8[k]["success"]) for k in t_keys),
            "hn_it8": sum(int(hn_it8[k]["success"]) for k in t_keys),
            "none_it8": sum(int(none_it8[k]["success"]) for k in t_keys),
        }

    subset_stats = {}
    for name, keys in subsets.items():
        if not keys:
            continue
        s0 = sum(int(sft2rl_it0[k]["success"]) for k in keys)
        s8 = sum(int(sft2rl_it8[k]["success"]) for k in keys)
        sr = sum(int(sft2rl_rep1[k]["success"]) for k in keys)
        f0 = sum(int(facts_it0[k]["success"]) for k in keys)
        f8 = sum(int(facts_it8[k]["success"]) for k in keys)
        only_s8 = sum(1 for k in keys if sft2rl_it8[k]["success"] and not sft2rl_it0[k]["success"])
        only_s0 = sum(1 for k in keys if not sft2rl_it8[k]["success"] and sft2rl_it0[k]["success"])
        only_sf = sum(1 for k in keys if sft2rl_it8[k]["success"] and not facts_it8[k]["success"])
        only_fs = sum(1 for k in keys if not sft2rl_it8[k]["success"] and facts_it8[k]["success"])
        subset_stats[name] = {
            "n": len(keys),
            "sft2rl_it0": s0, "sft2rl_it8": s8, "sft2rl_rep1": sr,
            "sft2rl_gain_it8_minus_it0": s8 - s0,
            "sft2rl_it8_vs_it0_disc": [only_s8, only_s0],
            "sft2rl_it8_vs_it0_p": exact_mcnemar_p(only_s8, only_s0),
            "facts_it0": f0, "facts_it8": f8,
            "sft2rl_it8_vs_facts_it8_diff": s8 - f8,
            "sft2rl_it8_vs_facts_it8_disc": [only_sf, only_fs],
            "sft2rl_it8_vs_facts_it8_p": exact_mcnemar_p(only_sf, only_fs),
        }

    return {
        "sft_task_count": len(sft_tasks),
        "llf8_sft_seen_tasks": llf8_sft_seen,
        "llf8_sft_unseen_tasks": llf8_sft_unseen,
        "exact_layout_overlap_count": len(exact_layout_overlap),
        "exact_obs_overlap_count_lt_1e6": len(exact_obs_overlap),
        "exact_layout_overlap_sample": exact_layout_overlap[:10],
        "nn_bins_parsed_floats": nn_bins,
        "nn_bins_3d_pos_keys": nn_bins_3d,
        "rl_train_layout_count_sft2rl": len(rl_train_layouts_sft2rl),
        "rl_train_layout_count_facts": len(rl_train_layouts_facts),
        "subsets": subset_stats,
        "per_task": per_task_overlap,
    }


# ---------------------------------------------------------------------------
# Audit 3.2: d_NN reproduction (Table 9) + 27B + Opus SFT + within-task split
# ---------------------------------------------------------------------------
def audit_dnn(sft_rows: list[dict]) -> dict[str, Any]:
    train_vecs = collections.defaultdict(list)
    train_pos3d = collections.defaultdict(list)
    obs_dims = {}
    pos3d_dims = {}
    for r in sft_rows:
        t = r["task"]
        u0 = r["messages"][1]["content"]
        v = parse_start_vec(u0)
        p = parse_pos_dict(u0)
        train_vecs[t].append(v)
        train_pos3d[t].append(p)
        obs_dims[t] = len(v)
        pos3d_dims[t] = sorted(p.keys())

    # Load all arms on Cov-24
    arms = {
        "e4b_none": load_team_run(ROOT / "runs_distill_matched" / "gemma-4-e4b-none-stay27", "none"),
        "e4b_t27b": load_team_run(ROOT / "runs_followups" / "gemma-4-e4b-t27b-stay27", "none"),
        "e4b_opus": load_team_run(ROOT / "runs_opus_teacher" / "gemma-4-e4b-opus55-stay27", "none"),
        "e4b_m32": load_team_run(ROOT / "runs_distill_matched" / "gemma-4-e4b-m32-stay27", "none"),
        "q9b_none": load_team_run(ROOT / "runs_distill_matched" / "qwen3.5-9b-none-stay27", "none"),
        "q9b_t27b": load_team_run(ROOT / "runs_followups" / "qwen3.5-9b-t27b-stay27", "none"),
        "q9b_opus": load_team_run(ROOT / "runs_opus_teacher" / "qwen3.5-9b-opus55-stay27", "none"),
        "q9b_m32": load_team_run(ROOT / "runs_distill_matched" / "qwen3.5-9b-m32-stay27", "none"),
        "q27b_none": load_team_run(ROOT / "runs_opus_teacher" / "qwen3.8-27b-none-stay27", "none"),
        "q27b_gen1": load_team_run(ROOT / "runs_newtasks" / "qwen3.8-27b-gen1", "facts"),
        "q27b_m32": load_team_run(ROOT / "runs_opus_teacher" / "qwen3.8-27b-m32-stay27", "none"),
    }

    # Compute distances per (task, seed) on Cov-24
    ep_dists = []
    for t in COV24:
        tr_v = train_vecs[t]
        tr_p = train_pos3d[t]
        for sd in BED_SEEDS:
            _, rm = arms["e4b_m32"][(t, sd)]
            obs0 = rm[0].get("observation") or ""
            ev = parse_start_vec(obs0)
            ep = parse_pos_dict(obs0)
            dmin = min(math.sqrt(sum((a - b) ** 2 for a, b in zip(ev, tv))) for tv in tr_v)
            d3d = min(pos3d_dist(ep, tp) for tp in tr_p)
            ep_dists.append({"task": t, "seed": sd, "d_nn_raw_floats": dmin, "d_nn_3d_pos": d3d})

    bins = [(0.0, 0.005, "<5mm"), (0.005, 0.02, "5-20mm"), (0.02, 0.05, "20-50mm"), (0.05, 999.0, ">=50mm")]
    pooled_raw = {}
    for lo, hi, lbl in bins:
        keys = [(r["task"], r["seed"]) for r in ep_dists if lo <= r["d_nn_raw_floats"] < hi]
        n = len(keys)
        row = {"n": n}
        for aname, adata in arms.items():
            ok = sum(int(bool(adata[k][0]["success"])) for k in keys)
            row[aname] = ok
            row[f"{aname}_pct"] = round(100.0 * ok / max(n, 1), 1)
        pooled_raw[lbl] = row

    # Exact reproduction gate vs Table 9 (z3_nn_curve.csv)
    expected_t9 = {
        "<5mm": (63, 41.3, 49.2, 92.1, 38.1, 50.8, 85.7),
        "5-20mm": (190, 35.8, 51.6, 85.3, 36.8, 55.8, 94.7),
        "20-50mm": (159, 27.7, 53.5, 79.9, 27.7, 50.9, 89.3),
        ">=50mm": (68, 10.3, 32.4, 76.5, 11.8, 29.4, 83.8),
    }
    t9_mismatches = []
    for lbl, exp in expected_t9.items():
        r = pooled_raw[lbl]
        got = (r["n"], r["e4b_none_pct"], r["e4b_t27b_pct"], r["e4b_m32_pct"], r["q9b_none_pct"], r["q9b_t27b_pct"], r["q9b_m32_pct"])
        if got != exp:
            t9_mismatches.append({"bin": lbl, "expected": exp, "got": got})

    # Clean 3D position-key pooled bins
    pooled_3d = {}
    for lo, hi, lbl in bins:
        keys = [(r["task"], r["seed"]) for r in ep_dists if lo <= r["d_nn_3d_pos"] < hi]
        n = len(keys)
        row = {"n": n}
        for aname, adata in arms.items():
            ok = sum(int(bool(adata[k][0]["success"])) for k in keys)
            row[aname] = ok
            row[f"{aname}_pct"] = round(100.0 * ok / max(n, 1), 1)
        pooled_3d[lbl] = row

    # Within-task median split (10 closest vs 10 farthest per task = 240 each)
    def within_task_split(dist_key: str) -> dict[str, Any]:
        closer_keys, farther_keys = [], []
        per_task_delta = {aname: [] for aname in arms}
        for t in COV24:
            tr = sorted([r for r in ep_dists if r["task"] == t], key=lambda x: (x[dist_key], x["seed"]))
            ck = [(x["task"], x["seed"]) for x in tr[:10]]
            fk = [(x["task"], x["seed"]) for x in tr[10:]]
            closer_keys.extend(ck)
            farther_keys.extend(fk)
            for aname, adata in arms.items():
                c_ok = sum(int(bool(adata[k][0]["success"])) for k in ck)
                f_ok = sum(int(bool(adata[k][0]["success"])) for k in fk)
                per_task_delta[aname].append(f_ok - c_ok)
        res = {"closer_n": len(closer_keys), "farther_n": len(farther_keys), "arms": {}}
        for aname, adata in arms.items():
            c_ok = sum(int(bool(adata[k][0]["success"])) for k in closer_keys)
            f_ok = sum(int(bool(adata[k][0]["success"])) for k in farther_keys)
            ds = per_task_delta[aname]
            res["arms"][aname] = {
                "closer_solved": c_ok, "closer_pct": round(100.0 * c_ok / len(closer_keys), 1),
                "farther_solved": f_ok, "farther_pct": round(100.0 * f_ok / len(farther_keys), 1),
                "diff_farther_minus_closer": f_ok - c_ok,
                "diff_pp": round(100.0 * (f_ok - c_ok) / len(closer_keys), 1),
                "tasks_far_gt_close": sum(1 for d in ds if d > 0),
                "tasks_far_lt_close": sum(1 for d in ds if d < 0),
                "tasks_eq": sum(1 for d in ds if d == 0),
                "task_sign_flip_p": round(exact_sign_flip_p(ds), 5),
            }
        return res

    return {
        "table9_repro_mismatches": t9_mismatches,
        "obs_float_dims_range": [min(obs_dims.values()), max(obs_dims.values())],
        "obs_float_dims_by_task": dict(sorted(obs_dims.items())),
        "pos3d_keys_by_task": dict(sorted(pos3d_dims.items())),
        "pooled_raw_floats": pooled_raw,
        "pooled_3d_pos_keys": pooled_3d,
        "within_task_median_split_raw_floats": within_task_split("d_nn_raw_floats"),
        "within_task_median_split_3d_pos_keys": within_task_split("d_nn_3d_pos"),
    }


# ---------------------------------------------------------------------------
# Audit 3.3: Paired 95% CIs & Cohen's h across all core contrasts
# ---------------------------------------------------------------------------
def compute_contrast_row(
    group: str,
    label: str,
    pairs_a: dict[tuple[str, int], bool],
    pairs_b: dict[tuple[str, int], bool],
    cluster_type: str,  # "task" or "layout" or "none"
    seed_to_layout: dict[int, int] | None = None,
) -> dict[str, Any]:
    keys = sorted(set(pairs_a) & set(pairs_b))
    n = len(keys)
    a_cnt = b_cnt = c_cnt = d_cnt = 0
    clusters = collections.defaultdict(list)
    for k in keys:
        sa, sb = bool(pairs_a[k]), bool(pairs_b[k])
        if sa and sb: a_cnt += 1
        elif sa and not sb: b_cnt += 1
        elif not sa and sb: c_cnt += 1
        else: d_cnt += 1
        if cluster_type == "task":
            clusters[k[0]].append(int(sa) - int(sb))
        elif cluster_type == "layout":
            cl = seed_to_layout[k[1]] if seed_to_layout else k[1]
            clusters[cl].append(int(sa) - int(sb))
    a_tot = a_cnt + b_cnt
    b_tot = a_cnt + c_cnt
    p1 = a_tot / n
    p2 = b_tot / n
    diff_pp = 100.0 * (p1 - p2)
    nlo, nhi = newcombe_paired_ci(a_cnt, b_cnt, c_cnt, d_cnt)
    if cluster_type in ("task", "layout"):
        clo, chi = cluster_boot_ci(clusters, n_boot=20000, seed=20261219)
    else:
        clo, chi = float("nan"), float("nan")
    return {
        "group": group,
        "contrast": label,
        "n_pairs": n,
        "arm_a": a_tot,
        "arm_b": b_tot,
        "diff_ep": a_tot - b_tot,
        "only_a": b_cnt,
        "only_b": c_cnt,
        "diff_pp": round(diff_pp, 2),
        "newcombe_ci_lo_pp": round(100.0 * nlo, 2),
        "newcombe_ci_hi_pp": round(100.0 * nhi, 2),
        "cluster_type": cluster_type,
        "cluster_n": len(clusters) if cluster_type != "none" else 0,
        "cluster_boot_lo_pp": round(100.0 * clo, 2) if not math.isnan(clo) else "",
        "cluster_boot_hi_pp": round(100.0 * chi, 2) if not math.isnan(chi) else "",
        "cohens_h": round(cohens_h(p1, p2), 3),
        "mcnemar_p": f"{exact_mcnemar_p(b_cnt, c_cnt):.4g}",
    }


def audit_paired_cis() -> list[dict[str, Any]]:
    def succ_map(root: pathlib.Path, sub: str) -> dict[tuple[str, int], bool]:
        return {k: bool(s["success"]) for k, s in load_team_summaries(root, sub).items()}

    def rl_succ_map(path: pathlib.Path) -> dict[tuple[str, int], bool]:
        return {k: bool(r["success"]) for k, r in load_rl_eps(path).items()}

    rows = []
    # Table 2: 32 fresh layouts (cluster = layout seed)
    for model, base, a_dir, b_dir in [
        ("E4B-it", ROOT / "runs_fresh32", "gemma-4-e4b-gen1", "gemma-4-e4b-gen0"),
        ("Qwen3.5-9B", ROOT / "runs_fresh32", "qwen3.5-9b-gen1", "qwen3.5-9b-gen0"),
        ("Qwen3-14B", ROOT / "runs_models32", "qwen3-14b-gen1", "qwen3-14b-gen0"),
        ("Qwen3.8-27B", ROOT / "runs_models32", "qwen3.8-27b-gen1", "qwen3.8-27b-gen0"),
        ("Qwen4-35B", ROOT / "runs_models32", "qwen4-35b-gen1", "qwen4-35b-gen0"),
    ]:
        rows.append(compute_contrast_row("Use1a_32lay", f"{model} G1 vs G0", succ_map(base / a_dir, "facts"), succ_map(base / b_dir, "facts"), "layout"))

    # Table 3a/3b: 27 STAY tasks (cluster = task)
    nt = ROOT / "runs_newtasks"
    for model, pref in [
        ("E4B-it", "gemma-4-e4b"),
        ("Qwen3.5-9B", "qwen3.5-9b"),
        ("Qwen3.8-27B", "qwen3.8-27b"),
        ("Qwen4-35B-r1", "qwen4-35b"),
    ]:
        rows.append(compute_contrast_row("Use1b_27task", f"{model} G1 vs G0", succ_map(nt / f"{pref}-gen1", "facts"), succ_map(nt / f"{pref}-gen0", "facts"), "task"))
        rows.append(compute_contrast_row("Use1b_27task", f"{model} G3 vs G1", succ_map(nt / f"{pref}-gen3", "facts"), succ_map(nt / f"{pref}-gen1", "facts"), "task"))
    # Opus 5.5 API
    rows.append(compute_contrast_row("Use1b_27task", "Opus-5.5 G1 vs G0", succ_map(ROOT / "runs_api" / "claude-opus-5-5-gen1", "facts"), succ_map(ROOT / "runs_api" / "claude-opus-5-5-gen0", "facts"), "task"))

    # Table 4: Gen-4 vs Gen-1 (20 fresh layouts, cluster = task)
    fu = ROOT / "runs_followups"
    g4l = ROOT / "runs_gen4_large"
    rows.append(compute_contrast_row("Use1c_Gen4", "E4B-it G4 vs G1", succ_map(fu / "gemma-4-e4b-gen4-fresh", "facts"), succ_map(fu / "gemma-4-e4b-gen1-fresh", "facts"), "task"))
    rows.append(compute_contrast_row("Use1c_Gen4", "Qwen3.5-9B G4 vs G1", succ_map(fu / "qwen3.5-9b-gen4-fresh", "facts"), succ_map(fu / "qwen3.5-9b-gen1-fresh", "facts"), "task"))
    rows.append(compute_contrast_row("Use1c_Gen4", "Qwen3.8-27B G4 vs G1", succ_map(g4l / "qwen3.8-27b-gen4-fresh", "facts"), succ_map(g4l / "qwen3.8-27b-gen1-fresh", "facts"), "task"))
    rows.append(compute_contrast_row("Use1c_Gen4", "Qwen4-35B-r1 G4 vs G1", succ_map(g4l / "qwen4-35b-gen4-fresh-r1", "facts"), succ_map(g4l / "qwen4-35b-gen1-fresh-r1", "facts"), "task"))

    # Table 6: Gen-S / Gen-O wording ablation
    wa = ROOT / "runs_wording_ablation"
    for model, pref in [("Qwen3.5-9B", "qwen3.5-9b"), ("Qwen3.8-27B", "qwen3.8-27b")]:
        g1 = succ_map(nt / f"{pref}-gen1", "facts")
        rows.append(compute_contrast_row("Use1_Paraphrase", f"{model} Gen-S vs G1", succ_map(wa / f"{pref}-gen_s", "facts"), g1, "task"))
        rows.append(compute_contrast_row("Use1_Paraphrase", f"{model} Gen-O vs G1", succ_map(wa / f"{pref}-gen_o", "facts"), g1, "task"))

    # Table 5: Distillation (cluster = task)
    dm = ROOT / "runs_distill_matched"
    ot = ROOT / "runs_opus_teacher"
    for model, pref in [("E4B-it", "gemma-4-e4b"), ("Qwen3.5-9B", "qwen3.5-9b")]:
        m32 = succ_map(dm / f"{pref}-m32-stay27", "none")
        none_m = succ_map(dm / f"{pref}-none-stay27", "none")
        g1 = succ_map(nt / f"{pref}-gen1", "facts")
        u8 = succ_map(dm / f"{pref}-u8-stay27", "none")
        t27 = succ_map(fu / f"{pref}-t27b-stay27", "none")
        op = succ_map(ot / f"{pref}-opus55-stay27", "none")
        fa = succ_map(fu / f"{pref}-m32-gen1facts", "facts")
        rows.append(compute_contrast_row("Use2_Distill", f"{model} m32 vs none", m32, none_m, "task"))
        rows.append(compute_contrast_row("Use2_Distill", f"{model} m32 vs G1", m32, g1, "task"))
        rows.append(compute_contrast_row("Use2_Distill", f"{model} m32 vs u8", m32, u8, "task"))
        rows.append(compute_contrast_row("Use2_Distill", f"{model} m32 vs t27b", m32, t27, "task"))
        rows.append(compute_contrast_row("Use2_Distill", f"{model} m32 vs Opus-SFT", m32, op, "task"))
        rows.append(compute_contrast_row("Use2_Distill", f"{model} Opus-SFT vs none", op, none_m, "task"))
        rows.append(compute_contrast_row("Use2_Distill", f"{model} Opus-SFT vs t27b", op, t27, "task"))
        rows.append(compute_contrast_row("Use2_Distill", f"{model} m32+G1 vs m32", fa, m32, "task"))
    # 27B Distillation
    m32_27 = succ_map(ot / "qwen3.8-27b-m32-stay27", "none")
    none_27 = succ_map(ot / "qwen3.8-27b-none-stay27", "none")
    g1_27 = succ_map(nt / "qwen3.8-27b-gen1", "facts")
    rows.append(compute_contrast_row("Use2_Distill_27B", "Qwen3.8-27B m32 vs none", m32_27, none_27, "task"))
    rows.append(compute_contrast_row("Use2_Distill_27B", "Qwen3.8-27B m32 vs G1", m32_27, g1_27, "task"))
    rows.append(compute_contrast_row("Use2_Distill_27B", "Qwen3.8-27B G1 vs none", g1_27, none_27, "task"))

    # Use 3: RL (cluster = layout_idx for LLF8/MT3? cluster=task has only 8/3 tasks, use none for Newcombe + layout_idx boot)
    rl = ROOT / "runs_rl"
    pr = rl / "stage4_eval_probes"
    def rl_lay_map(path: pathlib.Path) -> dict[int, int]:
        return {int(r["seed"]): int(r["layout_idx"]) for r in load_rl_eps(path).values()}
    llf8_lay = rl_lay_map(rl / "llf8-e4b-grpo-new-facts" / "iter_08" / "eval_episodes.jsonl")
    mt3_lay = rl_lay_map(rl / "mt3-e4b-grpo-new-facts" / "iter_08" / "eval_episodes.jsonl")
    for label, a_p, b_p, lmap in [
        ("LLF8 E4B facts vs hn", rl / "llf8-e4b-grpo-new-facts/iter_08/eval_episodes.jsonl", rl / "llf8-e4b-grpo-old-hn/iter_08/eval_episodes.jsonl", llf8_lay),
        ("LLF8 E4B facts vs none", rl / "llf8-e4b-grpo-new-facts/iter_08/eval_episodes.jsonl", rl / "llf8-e4b-grpo-old-none/iter_08/eval_episodes.jsonl", llf8_lay),
        ("LLF8 E4B sft2rl vs facts", rl / "llf8-e4b-grpo-sft2rl-none/iter_08/eval_episodes.jsonl", rl / "llf8-e4b-grpo-new-facts/iter_08/eval_episodes.jsonl", llf8_lay),
        ("LLF8 E4B facts vs textremoved", rl / "llf8-e4b-grpo-new-facts/iter_08/eval_episodes.jsonl", pr / "llf8-e4b-facts_textremoved/eval_episodes.jsonl", llf8_lay),
        ("MT3 E4B facts(sh) vs hn", rl / "mt3-e4b-grpo-new-facts/iter_08/eval_episodes.jsonl", rl / "mt3-e4b-grpo-old-hn/iter_08/eval_episodes.jsonl", mt3_lay),
        ("MT3 E4B facts(sh) vs none", rl / "mt3-e4b-grpo-new-facts/iter_08/eval_episodes.jsonl", rl / "mt3-e4b-grpo-old-none/iter_08/eval_episodes.jsonl", mt3_lay),
        ("MT3 E4B facts(sh) vs hint", rl / "mt3-e4b-grpo-new-facts/iter_08/eval_episodes.jsonl", rl / "mt3-e4b-grpo-new-hint/iter_08/eval_episodes.jsonl", mt3_lay),
        ("MT3 E4B facts(sh) vs textremoved", rl / "mt3-e4b-grpo-new-facts/iter_08/eval_episodes.jsonl", pr / "mt3-e4b-facts_textremoved/eval_episodes.jsonl", mt3_lay),
        ("MT3 E4B facts(bin) vs textremoved", rl / "mt3-e4b-grpo-new-facts-binrew/iter_08/eval_episodes.jsonl", pr / "mt3-e4b-facts-binrew_textremoved/eval_episodes.jsonl", mt3_lay),
        ("MT3 Q9B facts vs hn", rl / "mt3-q9b-grpo-new-facts/iter_08/eval_episodes.jsonl", rl / "mt3-q9b-grpo-old-hn/iter_08/eval_episodes.jsonl", mt3_lay),
        ("MT3 Q9B facts vs none", rl / "mt3-q9b-grpo-new-facts/iter_08/eval_episodes.jsonl", rl / "mt3-q9b-grpo-old-none/iter_08/eval_episodes.jsonl", mt3_lay),
        ("MT3 Q9B facts vs textremoved", rl / "mt3-q9b-grpo-new-facts/iter_08/eval_episodes.jsonl", pr / "mt3-q9b-facts_textremoved/eval_episodes.jsonl", mt3_lay),
        ("MT3 Q14B facts vs hn", rl / "mt3-q14b-grpo-new-facts/iter_08/eval_episodes.jsonl", rl / "mt3-q14b-grpo-old-hn/iter_08/eval_episodes.jsonl", mt3_lay),
        ("MT3 Q14B facts vs none", rl / "mt3-q14b-grpo-new-facts/iter_08/eval_episodes.jsonl", rl / "mt3-q14b-grpo-old-none/iter_08/eval_episodes.jsonl", mt3_lay),
    ]:
        rows.append(compute_contrast_row("Use3_RL", label, rl_succ_map(a_p), rl_succ_map(b_p), "layout", lmap))
    return rows


# ---------------------------------------------------------------------------
# Audit 3.4: Waypoint/stage/triangulation (assembly) + unified gap-vs-dir
# ---------------------------------------------------------------------------
def load_prog(mod_name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def replay_gap_vs_dir(prog, run_root: pathlib.Path, tasks: list[str], tol: float = 0.01) -> dict[str, Any]:
    eps = load_team_run(run_root, "facts")
    total_states = 0
    neg_match = 0
    pos_match = 0
    clamped_states = 0
    unclamped_states = 0
    unclamped_neg = 0
    unclamped_pos = 0
    by_stage = collections.defaultdict(lambda: {"n": 0, "neg": 0, "pos": 0, "uncl_n": 0, "uncl_neg": 0, "uncl_pos": 0})
    by_task = collections.defaultdict(lambda: {"n": 0, "neg": 0, "pos": 0})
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
            fb_f = prog.make_feedback(spec, st, info, traj, level="facts")
            fb_d = prog.make_feedback(spec, st, info, traj, level="direction")
            stage = traj[-1].stage
            g = parse_facts_gap(fb_f)
            d = parse_dir_vec(fb_d)
            if g is None or d is None:
                continue
            # Check if direction target tgt was clipped to [-1, 1]
            _, tgt, _, _ = prog.decide(spec, st, traj)
            is_clamped = bool(np.any(np.abs(tgt) > 1.0))
            m_neg = max(abs(gi + di) for gi, di in zip(g, d)) <= tol
            m_pos = max(abs(gi - di) for gi, di in zip(g, d)) <= tol
            total_states += 1
            neg_match += int(m_neg)
            pos_match += int(m_pos)
            by_stage[stage]["n"] += 1
            by_stage[stage]["neg"] += int(m_neg)
            by_stage[stage]["pos"] += int(m_pos)
            by_task[t]["n"] += 1
            by_task[t]["neg"] += int(m_neg)
            by_task[t]["pos"] += int(m_pos)
            if is_clamped:
                clamped_states += 1
            else:
                unclamped_states += 1
                unclamped_neg += int(m_neg)
                unclamped_pos += int(m_pos)
                by_stage[stage]["uncl_n"] += 1
                by_stage[stage]["uncl_neg"] += int(m_neg)
                by_stage[stage]["uncl_pos"] += int(m_pos)

    stage_out = {}
    for st_k, v in sorted(by_stage.items()):
        stage_out[st_k] = {
            "n": v["n"],
            "neg_pct": round(100.0 * v["neg"] / max(v["n"], 1), 1),
            "pos_pct": round(100.0 * v["pos"] / max(v["n"], 1), 1),
            "uncl_n": v["uncl_n"],
            "uncl_neg_pct": round(100.0 * v["uncl_neg"] / max(v["uncl_n"], 1), 1),
            "uncl_pos_pct": round(100.0 * v["uncl_pos"] / max(v["uncl_n"], 1), 1),
        }
    return {
        "total_states": total_states,
        "neg_match": neg_match,
        "neg_pct": round(100.0 * neg_match / max(total_states, 1), 1),
        "pos_match": pos_match,
        "pos_pct": round(100.0 * pos_match / max(total_states, 1), 1),
        "clamped_states": clamped_states,
        "unclamped_states": unclamped_states,
        "unclamped_neg_pct": round(100.0 * unclamped_neg / max(unclamped_states, 1), 1),
        "unclamped_pos_pct": round(100.0 * unclamped_pos / max(unclamped_states, 1), 1),
        "by_stage": stage_out,
        "by_task_top": {
            t: {"n": v["n"], "neg_pct": round(100.0 * v["neg"] / max(v["n"], 1), 1), "pos_pct": round(100.0 * v["pos"] / max(v["n"], 1), 1)}
            for t, v in sorted(by_task.items())
            if t in ("reach", "reach-wall", "door-open", "window-close", "assembly", "button-press-topdown", "handle-press")
        },
    }


def audit_assembly_and_waypoints() -> dict[str, Any]:
    sys.path.insert(0, str(ROOT))
    import mw_env
    g1 = load_prog("feedback_mw_gen1", ROOT / "feedback_mw_gen1.py")
    g3 = load_prog("feedback_mw_gen3", ROOT / "feedback_mw_gen3.py")
    g4_q9b = load_prog("feedback_mw_gen4_q9b", ROOT / "feedback_mw_gen4_q9b.py")

    # 1) Run standalone controller on assembly across the 32 fresh layouts
    env_name = "llf-metaworld-assembly-v2"
    spec = g1.make_spec(env_name, 30)
    env = mw_env.make(env_name, visual=False, text=True)
    sa_solved = 0
    sa_steps = []
    sa_target_errs = []
    try:
        for sd in FRESH_32_SEEDS:
            obs, info = mw_env.reset(env, sd)
            st = g1.parse_state(obs["observation"], spec)
            traj = [g1.Record(state=st, info=info, stage=g1.infer_stage(spec, st, info))]
            T_hat = g1.target_point(spec, st, st, traj)
            # Note: assembly uses goal_pos + learned offset; compare to raw goal_pos and peg
            if st.goal is not None:
                sa_target_errs.append(float(np.linalg.norm(T_hat - st.goal)))
            ok = False
            for step in range(30):
                _, tgt, gact, _ = g1.decide(spec, st, traj)
                act_vec = [round(float(v), 4) for v in np.clip(tgt, -1, 1)] + [float(gact)]
                obs, _, term, trunc, info = env.step(json.dumps(act_vec))
                st = g1.parse_state(obs["observation"], spec)
                traj.append(g1.Record(state=st, info=info, stage=g1.infer_stage(spec, st, info)))
                if info.get("success"):
                    ok = True
                    sa_steps.append(step + 1)
                    break
                if term or trunc:
                    break
            sa_solved += int(ok)
    finally:
        env.close()

    # 2) Diagnose LLM failures on assembly across all 5 models (Gen-1 fresh32)
    llm_assembly = {}
    for label, root_dir in [
        ("E4B-it_G0", ROOT / "runs_fresh32" / "gemma-4-e4b-gen0"),
        ("E4B-it_G1", ROOT / "runs_fresh32" / "gemma-4-e4b-gen1"),
        ("Q9B_G0", ROOT / "runs_fresh32" / "qwen3.5-9b-gen0"),
        ("Q9B_G1", ROOT / "runs_fresh32" / "qwen3.5-9b-gen1"),
        ("Q14B_G1", ROOT / "runs_models32" / "qwen3-14b-gen1"),
        ("Q27B_G1", ROOT / "runs_models32" / "qwen3.8-27b-gen1"),
        ("Q4_G1", ROOT / "runs_models32" / "qwen4-35b-gen1"),
    ]:
        eps = load_team_run(root_dir, "facts")
        stage_counts = collections.Counter()
        end_stages = collections.Counter()
        cmd_errs = []
        solved = 0
        n_ep = 0
        for (t, sd), (s, rows) in sorted(eps.items()):
            if t != "assembly":
                continue
            n_ep += 1
            ok = bool(s["success"])
            solved += int(ok)
            traj = []
            last_st = None
            for idx, r in enumerate(rows):
                obs_raw = r.get("observation")
                if not obs_raw:
                    continue
                obs_obj = json.loads(obs_raw) if isinstance(obs_raw, str) else obs_raw
                info = r.get("info") or {}
                st = g1.parse_state(obs_obj, spec)
                traj.append(g1.Record(state=st, info=info, stage=g1.infer_stage(spec, st, info)))
                if idx < len(rows) - 1:
                    _, tgt, _, _ = g1.decide(spec, st, traj)
                    last_st = traj[-1].stage
                    stage_counts[last_st] += 1
                    act_s = r.get("action")
                    if isinstance(act_s, str):
                        try:
                            act = json.loads(act_s)
                        except Exception:
                            act = None
                    else:
                        act = act_s
                    if isinstance(act, list) and len(act) >= 3:
                        cmd_errs.append(float(np.linalg.norm(np.array(act[:3]) - np.clip(tgt, -1, 1))))
            if not ok and last_st is not None:
                end_stages[last_st] += 1
        llm_assembly[label] = {
            "solved": solved, "n": n_ep,
            "mean_cmd_err_to_program_tgt": round(float(np.mean(cmd_errs)), 4) if cmd_errs else None,
            "final_stage_on_failed_eps": dict(end_stages),
            "step_stage_counts": dict(stage_counts),
        }

    # 3) Check target_point / triangulation accuracy on the 50 tasks (all tasks where learned target is used)
    # Check how often info['obj_to_target'] matches ||sc * (obj - T_hat)|| at step 0 and step 2+ (after moving)
    tri_stats = []
    for kpath in sorted((ROOT / "knowledge_mw").glob("llf-metaworld-*-v2.json")):
        env_n = kpath.stem
        tname = env_n.removeprefix("llf-metaworld-").removesuffix("-v2")
        sp_t = g1.make_spec(env_n, 30)
        if sp_t.K["success"].get("distance_source") != "obj_to_target" or sp_t.family == "tool":
            continue
        sp_arr = [sp_t.K["target"]["axes"][ax].get("spread", 0.0) for ax in ("x", "y", "z")]
        if max(sp_arr) <= 0.01:
            continue
        # Run 5 fresh layouts with standalone controller and measure residual |dist(obj, T_hat) - obj_to_target|
        env_t = mw_env.make(env_n, visual=False, text=True)
        errs_t0, errs_end = [], []
        try:
            for sd in FRESH_32_SEEDS[:10]:
                obs, info = mw_env.reset(env_t, sd)
                st = g1.parse_state(obs["observation"], sp_t)
                traj = [g1.Record(state=st, info=info, stage=g1.infer_stage(sp_t, st, info))]
                sc = np.asarray(sp_t.K["target"].get("scale", [1.0, 1.0, 1.0]), dtype=float)
                T0 = g1.target_point(sp_t, st, st, traj)
                if "obj_to_target" in info and st.obj is not None:
                    errs_t0.append(abs(float(np.linalg.norm(sc * (st.obj - T0))) - float(info["obj_to_target"])))
                for _ in range(15):
                    _, tgt, gact, _ = g1.decide(sp_t, st, traj)
                    act_vec = [round(float(v), 4) for v in np.clip(tgt, -1, 1)] + [float(gact)]
                    obs, _, term, trunc, info = env_t.step(json.dumps(act_vec))
                    st = g1.parse_state(obs["observation"], sp_t)
                    traj.append(g1.Record(state=st, info=info, stage=g1.infer_stage(sp_t, st, info)))
                    if info.get("success") or term or trunc:
                        break
                Tf = g1.target_point(sp_t, st, traj[0].state, traj)
                if "obj_to_target" in info and st.obj is not None:
                    errs_end.append(abs(float(np.linalg.norm(sc * (st.obj - Tf))) - float(info["obj_to_target"])))
        finally:
            env_t.close()
        tri_stats.append({
            "task": tname,
            "spread_xyz": [round(x, 3) for x in sp_arr],
            "mean_residual_t0_m": round(float(np.mean(errs_t0)), 4) if errs_t0 else None,
            "mean_residual_end_m": round(float(np.mean(errs_end)), 4) if errs_end else None,
        })

    # 4) Unified gap-vs-direction reconciliation across Gen-1, Gen-3, Gen-4 on BOTH 9-task and 27-task suites
    gap_dir = {
        "rev9_q9b_gen1": replay_gap_vs_dir(g1, ROOT / "runs_fresh32" / "qwen3.5-9b-gen1", REV_9),
        "rev9_q27b_gen1": replay_gap_vs_dir(g1, ROOT / "runs_models32" / "qwen3.8-27b-gen1", REV_9),
        "stay27_q27b_gen1": replay_gap_vs_dir(g1, ROOT / "runs_newtasks" / "qwen3.8-27b-gen1", STAY_27),
        "stay27_q27b_gen3": replay_gap_vs_dir(g3, ROOT / "runs_newtasks" / "qwen3.8-27b-gen3", STAY_27),
        "stay27_q9b_gen4_fresh": replay_gap_vs_dir(g4_q9b, ROOT / "runs_followups" / "qwen3.5-9b-gen4-fresh", STAY_27),
    }

    return {
        "assembly_standalone_fresh32": {
            "solved": sa_solved, "n": len(FRESH_32_SEEDS),
            "mean_solved_steps": round(float(np.mean(sa_steps)), 2) if sa_steps else None,
            "mean_offset_from_raw_goal_m": round(float(np.mean(sa_target_errs)), 4) if sa_target_errs else None,
            "knowledge_target_axes": spec.K["target"]["axes"],
            "knowledge_success_radius": spec.K["success"]["radius"],
        },
        "assembly_llm_fresh32": llm_assembly,
        "hidden_goal_triangulation_check": tri_stats,
        "gap_vs_direction_unified": gap_dir,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sft_rows = load_sft_records()

    print("Running Audit 3.1 (SFT->RL overlap)...", flush=True)
    a31 = audit_sft2rl_overlap(sft_rows)
    print("  sft_layout_overlap_count:", a31["exact_layout_overlap_count"], "obs_lt_1e6:", a31["exact_obs_overlap_count_lt_1e6"], flush=True)
    print("  unseen tasks:", a31["llf8_sft_unseen_tasks"], flush=True)
    for t, pt in sorted(a31["per_task"].items()):
        print(f"    task={t}: in_sft={pt['in_sft_32tasks']} sft_ov={pt['eval_eps_in_sft_layout']} rl_ov={pt['eval_eps_in_sft2rl_rl_layout']} jdisj={pt['eval_eps_jointly_disjoint']} sft2rl={pt['sft2rl_it0']}->{pt['sft2rl_it8']} facts={pt['facts_it0']}->{pt['facts_it8']}", flush=True)
    for k, v in a31["subsets"].items():
        print(f"  [{k}] n={v['n']} sft2rl {v['sft2rl_it0']}->{v['sft2rl_it8']} (rep1 {v['sft2rl_rep1']}, p={v['sft2rl_it8_vs_it0_p']:.3g}) vs facts {v['facts_it0']}->{v['facts_it8']} (p={v['sft2rl_it8_vs_facts_it8_p']:.3g})", flush=True)

    print("Running Audit 3.2 (d_NN repro + 27B + within-task median split)...", flush=True)
    a32 = audit_dnn(sft_rows)
    print("  Table 9 repro mismatches:", a32["table9_repro_mismatches"], flush=True)
    for lbl, r in a32["pooled_raw_floats"].items():
        print(f"  [raw {lbl}] n={r['n']} E4B:{r['e4b_none_pct']}/{r['e4b_t27b_pct']}/{r['e4b_opus_pct']}/{r['e4b_m32_pct']} Q9B:{r['q9b_none_pct']}/{r['q9b_t27b_pct']}/{r['q9b_opus_pct']}/{r['q9b_m32_pct']} Q27B:{r['q27b_none_pct']}/{r['q27b_gen1_pct']}/{r['q27b_m32_pct']}", flush=True)
    print("  [within-task split, 3D pos keys]:", flush=True)
    for aname, v in a32["within_task_median_split_3d_pos_keys"]["arms"].items():
        print(f"    {aname}: close={v['closer_solved']}/240 ({v['closer_pct']}%) far={v['farther_solved']}/240 ({v['farther_pct']}%) diff={v['diff_farther_minus_closer']} p={v['task_sign_flip_p']}", flush=True)

    print("Running Audit 3.3 (paired 95% CIs + Cohen's h)...", flush=True)
    a33 = audit_paired_cis()
    csv_path = OUT_DIR / "p1_paired_cis_effects.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(a33[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(a33)
    print(f"  Wrote {len(a33)} contrast rows -> {csv_path}", flush=True)

    print("Running Audit 3.4 (assembly/waypoint + unified gap-vs-dir)...", flush=True)
    a34 = audit_assembly_and_waypoints()
    print("  assembly standalone:", a34["assembly_standalone_fresh32"], flush=True)
    for k, v in a34["assembly_llm_fresh32"].items():
        print(f"    {k}: {v['solved']}/{v['n']} err={v['mean_cmd_err_to_program_tgt']} end={v['final_stage_on_failed_eps']}", flush=True)
    print("  triangulation tasks checked:", len(a34["hidden_goal_triangulation_check"]), flush=True)
    for k, v in a34["gap_vs_direction_unified"].items():
        print(f"  [{k}] n={v['total_states']} neg={v['neg_pct']}% pos={v['pos_pct']}% uncl_neg={v['unclamped_neg_pct']}% uncl_pos={v['unclamped_pos_pct']}%", flush=True)

    out_json = OUT_DIR / "p1_offline_audits.json"
    out_json.write_text(json.dumps({"audit_3_1_sft2rl_overlap": a31, "audit_3_2_dnn": a32, "audit_3_4_waypoints_and_gap_dir": a34}, indent=2), encoding="utf-8")
    print("ALL_P1_AUDITS_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
