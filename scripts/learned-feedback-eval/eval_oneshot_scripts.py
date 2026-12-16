"""Evaluate blind one-shot Opus 5.5 Python scripts (Universal & Per-Task) on all 50 Meta-World tasks x 20 BED_SEEDS (1,000 eps), clean and noisy."""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import importlib.util
import json
import os
import pathlib
import sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent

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


def load_mod(path: pathlib.Path, mod_name: str):
    if not path.is_file():
        return None, f"missing {path}"
    try:
        spec = importlib.util.spec_from_file_location(mod_name, str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "act"):
            return None, "missing act()"
        return mod, ""
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def run_policy_episode(env, fn, seed: int, noise: float, rng: np.random.Generator, max_steps: int = 30) -> tuple[bool, int, int]:
    obs, info = env.reset(seed=seed)
    history = []
    errors = 0
    for step in range(max_steps):
        obs_dict = json.loads(obs["observation"]) if isinstance(obs["observation"], str) else dict(obs["observation"])
        try:
            raw_a = fn(obs_dict, step, list(history))
            arr = np.asarray(raw_a, dtype=float).reshape(-1)
            if arr.shape[0] != 4 or not np.all(np.isfinite(arr)):
                raise ValueError(f"bad action shape/nan: {raw_a!r}")
            a = np.clip(arr, -1.0, 1.0)
        except Exception:
            errors += 1
            a = np.zeros(4, dtype=float)
        if noise > 0:
            a = a.copy()
            a[:3] += rng.normal(0.0, noise, 3)
            if rng.random() < 0.1:
                a[3] = 1 - round(a[3])
            a = np.clip(a, -1.0, 1.0)
        a_list = [round(float(x), 3) for x in a]
        obs, r, term, trunc, info = env.step(str(a_list))
        history.append((obs_dict, a_list, float(r)))
        if info.get("success"):
            return True, step + 1, errors
        if term or trunc:
            break
    return False, max_steps, errors


def eval_task_worker(args: tuple[str, str, str]) -> dict:
    root_str, pol_str, task = args
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    import feedback_mw as prog
    import mw_env

    pol_dir = pathlib.Path(pol_str)
    env_name = f"llf-metaworld-{task}-v2"
    env = mw_env.make(env_name)
    sp = prog.make_spec(env_name, 30)

    uni_mod, uni_err = load_mod(pol_dir / "universal_policy.py", "universal_policy")
    pt_mod, pt_err = load_mod(pol_dir / "per_task" / f"{task}.py", f"pt_{task.replace('-', '_')}")

    res = {
        "task": task,
        "family": sp.family,
        "split": "STAY_27" if task in STAY_SET else "OTHER_23",
        "uni_load_err": uni_err,
        "pt_load_err": pt_err,
    }

    for key, mod, is_uni in (("universal", uni_mod, True), ("per_task", pt_mod, False)):
        for mode, noise in (("clean", 0.0), ("noisy", 0.02)):
            rng = np.random.default_rng(0)
            ok_cnt = steps_sum = err_cnt = 0
            for sd in BED_SEEDS:
                if mod is None:
                    err_cnt += 30
                    steps_sum += 30
                    continue
                m_ep, _ = load_mod(
                    pol_dir / "universal_policy.py" if is_uni else pol_dir / "per_task" / f"{task}.py",
                    f"ep_{key}_{mode}_{sd}",
                )
                fn = (lambda od, st, hi, _m=m_ep: _m.act(task, od, st, hi)) if is_uni else m_ep.act
                ok, stp, errs = run_policy_episode(env, fn, sd, noise, rng, 30)
                ok_cnt += int(ok)
                steps_sum += stp
                err_cnt += errs
            res[f"{key}_{mode}"] = ok_cnt
            res[f"{key}_{mode}_mean_steps"] = round(steps_sum / len(BED_SEEDS), 2)
            res[f"{key}_{mode}_errors"] = err_cnt
    res["universal_solved"] = res["universal_clean"]
    res["per_task_solved"] = res["per_task_clean"]
    res["universal_runtime_errors"] = res["universal_clean_errors"]
    res["per_task_runtime_errors"] = res["per_task_clean_errors"]
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=os.environ.get("LLF_ROOT", "."), help="Directory holding feedback_mw.py and knowledge_mw/")
    ap.add_argument("--policies-dir", default=str(HERE / "oneshot_policies_all50"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    root = pathlib.Path(args.root).resolve()
    pol_dir = pathlib.Path(args.policies_dir).resolve()
    out_dir = pathlib.Path(args.out_dir).resolve() if args.out_dir else (root / "gen3_check" / "prof_ablations")
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(root))
    import mw_tasks

    all50_tasks = sorted(mw_tasks.short(p.stem) for p in (root / "knowledge_mw").glob("*.json"))

    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(eval_task_worker, [(str(root), str(pol_dir), t) for t in all50_tasks]):
            rows.append(r)
            print(
                f"{r['task']:26s} ({r['family']:6s}, {r['split']:8s}) | "
                f"clean: Uni={r['universal_clean']:2d} PT={r['per_task_clean']:2d} | "
                f"noisy: Uni={r['universal_noisy']:2d} PT={r['per_task_noisy']:2d}",
                flush=True,
            )

    totals = {}
    for key in ("universal", "per_task"):
        for mode in ("clean", "noisy"):
            col = f"{key}_{mode}"
            totals[f"{col}_all50"] = sum(r[col] for r in rows)
            totals[f"{col}_stay27"] = sum(r[col] for r in rows if r["split"] == "STAY_27")
            totals[f"{col}_other23"] = sum(r[col] for r in rows if r["split"] == "OTHER_23")

    summary = {
        "episodes_all50": len(all50_tasks) * len(BED_SEEDS),
        "episodes_stay27": len(STAY_TASKS) * len(BED_SEEDS),
        "episodes_other23": (len(all50_tasks) - len(STAY_TASKS)) * len(BED_SEEDS),
        "totals": totals,
        "universal_clean_errors": sum(r["universal_clean_errors"] for r in rows),
        "per_task_clean_errors": sum(r["per_task_clean_errors"] for r in rows),
        "per_task": rows,
    }
    (out_dir / "oneshot_all50_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "oneshot_all50_eval_per_task.csv").open("w", newline="", encoding="utf-8") as f:
        cols = [
            "task", "family", "split",
            "universal_clean", "universal_noisy", "universal_clean_mean_steps", "universal_clean_errors",
            "per_task_clean", "per_task_noisy", "per_task_clean_mean_steps", "per_task_clean_errors",
            "uni_load_err", "pt_load_err",
        ]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("ONESHOT_ALL50_CLEAN_NOISY_TOTALS:", json.dumps(totals), flush=True)


if __name__ == "__main__":
    main()
