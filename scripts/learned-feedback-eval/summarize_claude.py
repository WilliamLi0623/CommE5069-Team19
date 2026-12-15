"""summarize_claude.py - checks, table and tests of results/learned-feedback-eval/gen2/CLAUDE-OPUS55.md.

Gen-1 against Gen-0 for one API model on the 27 STAY tasks. The loader, the three tests and the reading rule are
those of summarize_newtasks.py (imported, not copied). This file adds what is specific to an API run: the checks of
backend, request settings and registration commit, the usage and cost tables, and a family of one model.

    python summarize_claude.py --runs runs_api --expect-commit <40 hex> --precheck             # reads no success field
    python summarize_claude.py --runs runs_api --expect-commit <40 hex> --seeds 20 [--out DIR]
    python summarize_claude.py --runs runs_api --expect-commit <40 hex> --seeds 5 [--out DIR]  # counts only, no test

Run roots: <runs>/claude-opus-5-5-gen0 and <runs>/claude-opus-5-5-gen1; the usage ledger is <runs>/ledger/*.jsonl.
Any defect is listed under PROBLEMS and the script exits with status 1 without printing a success count or a test.
"""
import argparse
import collections
import csv
import json
import math
import pathlib
import re
import sys

from newtasks_bed import BED_GROUPS, BED_SEEDS, plan_of
from summarize_gen2 import SHA, mcnemar
from summarize_models import scan
from summarize_newtasks import STAY_TASKS, analyse, flip_p, layout_diffs, reading, task_diffs, total, without_pairs

LABEL, TAG = "Claude Opus 5.5", "claude-opus-5-5"
ARMS = [("Gen-0", "gen0"), ("Gen-1", "gen1")]
SEED_COUNTS = (20, 5)      # the registered run, and the registered fallback (descriptive only)
MAX_STEPS = 30
TOKEN_KEYS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")
SETTING_KEYS = ("model", "effort", "thinking", "max_tokens", "sampling_parameters", "fallbacks", "prompt_caching",
                "sdk", "registered_evaluator_sha12", "wrapper_sha12")


def read_json(path):
    try:
        obj = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def _is_int(val):
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_claude_settings(claude, expected_backend="anthropic"):
    errs = []
    if claude.get("model") != TAG:
        errs.append(f"claude.model {claude.get('model')!r} != {TAG!r}")
    if claude.get("effort") != "medium":
        errs.append(f"claude.effort {claude.get('effort')!r} != 'medium'")
    if not _is_int(claude.get("max_tokens")) or claude.get("max_tokens") != 8192:
        errs.append(f"claude.max_tokens {claude.get('max_tokens')!r} != 8192")
    if claude.get("registered_evaluator_sha12") != "098bf0e319d6":
        errs.append(f"claude.registered_evaluator_sha12 {claude.get('registered_evaluator_sha12')!r}")
    if claude.get("fallbacks") != "none":
        errs.append(f"claude.fallbacks {claude.get('fallbacks')!r} != 'none'")
    if not str(claude.get("thinking", "")).startswith("adaptive"):
        errs.append(f"claude.thinking {claude.get('thinking')!r}")
    if not str(claude.get("sampling_parameters", "")).startswith("none"):
        errs.append(f"claude.sampling_parameters {claude.get('sampling_parameters')!r}")
    if expected_backend == "kiro-cli":
        if claude.get("kiro_model") != "claude-opus-5.5":
            errs.append(f"claude.kiro_model {claude.get('kiro_model')!r} != 'claude-opus-5.5'")
        if claude.get("sdk") != "kiro-cli":
            errs.append(f"claude.sdk {claude.get('sdk')!r} != 'kiro-cli'")
    else:
        if not str(claude.get("prompt_caching", "")).startswith("ephemeral"):
            errs.append(f"claude.prompt_caching {claude.get('prompt_caching')!r}")
        sdk = str(claude.get("sdk", ""))
        if not sdk.startswith("anthropic ") or "None" in sdk:
            errs.append(f"claude.sdk {sdk!r}")
    if not str(claude.get("wrapper_sha12", "")).strip():
        errs.append("empty claude.wrapper_sha12")
    return errs


def precheck(runs, tasks, seeds, expect_commit, check_success=False, amendment_commit=None):
    """(problems, usage per arm, request settings Counter, backend map). Reads success only if check_success."""
    problems, usage, settings_by_backend, ep_backends = [], {}, collections.defaultdict(collections.Counter), {}
    runs_path = pathlib.Path(runs)
    expected_root_dirs = {f"{TAG}-{arm}" for _, arm in ARMS} | {"ledger"}
    if runs_path.is_dir():
        extra_roots = sorted(d.name for d in runs_path.iterdir() if d.is_dir() and d.name not in expected_root_dirs)
        if extra_roots:
            problems.append(f"{runs_path}: unexpected folders: {', '.join(extra_roots[:4])}")
    for name, arm in ARMS:
        root = runs_path / f"{TAG}-{arm}"
        u = dict(episodes=0, steps=0, invalid=0, calls=0, cost_usd=0.0, kiro_credits=0.0,
                 backends=collections.Counter(), stop_reasons=collections.Counter(),
                 **{k: 0 for k in TOKEN_KEYS})
        usage[name] = u
        ep_backends[arm] = {}
        if not (root / "facts").is_dir():
            problems.append(f"{root}: no runs yet")
            continue
        extra_levels = sorted(d.name for d in root.iterdir() if d.is_dir() and d.name != "facts")
        if extra_levels:
            problems.append(f"{root}: unexpected level folders: {', '.join(extra_levels[:4])}")
        extra = sorted(d.name for d in (root / "facts").iterdir() if d.is_dir()
                       and d.name not in {f"llf-metaworld-{t}-v2" for t in tasks})
        if extra:
            problems.append(f"{root}: task folders outside the STAY list: {', '.join(extra[:4])}")
        for task in tasks:
            d = root / "facts" / f"llf-metaworld-{task}-v2"
            bad = []
            names = sorted(p.name for p in d.glob("run_*")) if d.is_dir() else []
            want = [f"run_{k:02d}" for k in range(1, len(seeds) + 1)]
            if names != want:
                bad.append(f"run folders {names[:3]}...({len(names)}), expected run_01..run_{len(seeds):02d}")
            for k, seed in enumerate(seeds, 1):
                run = d / f"run_{k:02d}"
                s, m, c = read_json(run / "summary.json"), read_json(run / "meta.json"), read_json(run / "cost.json")
                if s is None or m is None or c is None:
                    bad.append(f"{run.name}: summary, meta or cost file unreadable")
                    continue
                steps_path = run / "steps.jsonl"
                if not steps_path.is_file() or steps_path.stat().st_size == 0:
                    bad.append(f"{run.name}: missing or empty steps.jsonl")
                    continue
                steps_val = s.get("steps")
                calls_val = c.get("calls")
                inv_val = s.get("invalid_replies")
                cost_val = c.get("cost_usd")
                cred_val = c.get("kiro_credits", 0.0)
                stops_val = c.get("stop_reasons")
                claude_cfg = m.get("claude")
                backend = m.get("backend")
                allowed_backends = ("anthropic", "kiro-cli") if amendment_commit else ("anthropic",)
                want_commit = amendment_commit if (amendment_commit and backend == "kiro-cli") else expect_commit
                checks = [
                    (s.get("finished_normally") is True, "not finished"),
                    (s.get("run") == k, f"run {s.get('run')}, expected {k}"),
                    (s.get("seed") == seed, f"seed {s.get('seed')}, expected {seed}"),
                    (m.get("env") == f"llf-metaworld-{task}-v2", f"env {m.get('env')}"),
                    (m.get("seed") == seed, f"meta seed {m.get('seed')}, expected {seed}"),
                    (_is_int(steps_val) and 1 <= steps_val <= MAX_STEPS, f"invalid steps {steps_val!r}"),
                    (_is_int(inv_val) and (_is_int(steps_val) and 0 <= inv_val <= steps_val),
                     f"invalid invalid_replies {inv_val!r}"),
                    (m.get("feedback_program_sha") == SHA[name], f"program hash {m.get('feedback_program_sha')}"),
                    (m.get("code_commit") == want_commit, f"code commit {m.get('code_commit')}"),
                    (backend in allowed_backends, f"backend {backend}"),
                    (m.get("model") == TAG, f"model {m.get('model')}"),
                    (m.get("feedback_level") == "facts" and m.get("eval_style") == "team"
                     and m.get("instruction_source") == "program" and m.get("max_steps") == MAX_STEPS
                     and str(m.get("history_len")) == "all", "level, style, instruction, step limit or history"),
                    (c.get("fake") is False, "fake client"),
                    (_is_int(calls_val) and calls_val == steps_val, f"{calls_val} calls for {steps_val} steps"),
                    (isinstance(stops_val, dict), "invalid stop_reasons"),
                    (isinstance(cost_val, (int, float)) and not isinstance(cost_val, bool)
                     and math.isfinite(cost_val) and cost_val >= 0.0, f"invalid cost_usd {cost_val!r}"),
                    (isinstance(cred_val, (int, float)) and not isinstance(cred_val, bool)
                     and math.isfinite(cred_val) and cred_val >= 0.0, f"invalid kiro_credits {cred_val!r}"),
                    (all(_is_int(c.get(tk)) and c.get(tk) >= 0 for tk in TOKEN_KEYS), "invalid token counts"),
                    (isinstance(claude_cfg, dict), "no request settings in meta.json"),
                ]
                if backend == "kiro-cli":
                    checks.append((c.get("backend") == "kiro-cli" and cost_val == 0.0, "cost.json backend/cost mismatch"))
                if check_success:
                    checks.append((isinstance(s.get("success"), bool), "missing or non-bool success"))
                if isinstance(claude_cfg, dict) and backend in allowed_backends:
                    for err in _validate_claude_settings(claude_cfg, expected_backend=backend):
                        checks.append((False, err))
                failed = [msg for ok, msg in checks if not ok]
                if failed:
                    bad.append(f"{run.name}: " + ", ".join(failed))
                    continue
                settings_by_backend[backend][
                    tuple((tk in claude_cfg, json.dumps(claude_cfg.get(tk), sort_keys=True)) for tk in SETTING_KEYS)
                ] += 1
                ep_backends[arm][(task, seed)] = backend
                u["episodes"] += 1
                u["steps"] += steps_val
                u["invalid"] += inv_val
                u["calls"] += calls_val
                u["cost_usd"] += float(cost_val)
                u["kiro_credits"] += float(cred_val)
                u["backends"][backend] += 1
                u["stop_reasons"].update(stops_val)
                for tk in TOKEN_KEYS:
                    u[tk] += c[tk]
            if bad:
                problems.append(f"{d}: " + "; ".join(bad[:4]) + (f"; ... {len(bad)} defects" if len(bad) > 4 else ""))
    for bk, scnt in settings_by_backend.items():
        if len(scnt) > 1:
            def _fmt(s):
                return {k: ("<missing>" if not p else json.loads(v)) for k, (p, v) in zip(SETTING_KEYS, s)}
            problems.append(f"{bk}: {len(scnt)} different request settings among the episodes: "
                            + " | ".join(f"{n} x {_fmt(s)}" for s, n in scnt.most_common(3)))
    ledger_dir = runs_path / "ledger"
    ledger_files = sorted(ledger_dir.glob("*.jsonl")) if ledger_dir.is_dir() else []
    if not ledger_files:
        problems.append(f"{ledger_dir}: missing ledger directory or jsonl files")
    else:
        rows, lcost, lcred, _, lerrors = ledger(runs)
        if lerrors:
            problems.extend(lerrors[:5])
        kept_calls = sum(u["calls"] for u in usage.values())
        kept_cost = sum(u["cost_usd"] for u in usage.values())
        kept_cred = sum(u["kiro_credits"] for u in usage.values())
        if not problems:
            if rows < kept_calls:
                problems.append(f"{ledger_dir}: only {rows} real ledger rows for {kept_calls} kept episode calls")
            if lcost + 1e-2 < kept_cost:
                problems.append(f"{ledger_dir}: ledger cost {lcost:.4f} < kept episode cost {kept_cost:.4f}")
            if lcred + 1e-2 < kept_cred:
                problems.append(f"{ledger_dir}: ledger kiro_credits {lcred:.4f} < kept {kept_cred:.4f}")
    return problems, usage, settings_by_backend, ep_backends


def ledger(runs):
    """(rows, total cost_usd, total kiro_credits, real rows by stop reason, errors) over <runs>/ledger."""
    rows, cost, credits, stops, errors = 0, 0.0, 0.0, collections.Counter(), []
    ledger_dir = pathlib.Path(runs) / "ledger"
    if not ledger_dir.is_dir():
        return rows, cost, credits, stops, [f"{ledger_dir}: missing directory"]
    for f in sorted(ledger_dir.glob("*.jsonl")):
        try:
            with open(f, encoding="utf-8") as fh:
                for lineno, line in enumerate(fh, 1):
                    if not line.strip():
                        continue
                    row = read_json_line(line)
                    if row is None:
                        errors.append(f"{f}:{lineno}: malformed ledger row")
                        continue
                    if row.get("fake"):
                        continue
                    val = row.get("cost_usd")
                    cval = row.get("kiro_credits", 0.0)
                    if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val) or val < 0:
                        errors.append(f"{f}:{lineno}: invalid cost_usd {val!r}")
                        continue
                    if not isinstance(cval, (int, float)) or isinstance(cval, bool) or not math.isfinite(cval) or cval < 0:
                        errors.append(f"{f}:{lineno}: invalid kiro_credits {cval!r}")
                        continue
                    rows += 1
                    cost += float(val)
                    credits += float(cval)
                    stops[str(row.get("stop_reason"))] += 1
        except (OSError, UnicodeDecodeError) as e:
            errors.append(f"{f}: unreadable ({e})")
    return rows, cost, credits, stops, errors


def read_json_line(line):
    try:
        row = json.loads(line)
    except ValueError:
        return None
    return row if isinstance(row, dict) else None


def report_usage(usage, settings_by_backend, runs, seeds):
    print(f"## Checks before reading ({len(STAY_TASKS)} tasks x {len(seeds)} seeds per arm)\n")
    has_kiro = any(u["backends"].get("kiro-cli", 0) > 0 for u in usage.values())
    for bk in sorted(settings_by_backend):
        scnt = settings_by_backend[bk]
        if scnt:
            (found, count), = scnt.most_common(1)
            prefix = f"backend `{bk}` ({count} episodes): " if has_kiro else ""
            print(f"- {prefix}every expected episode is present once, finished, with the expected seed, program hash, "
                  "registration commit, backend, model and settings; one set of request settings in all episodes:")
            for k, (present, v_json) in zip(SETTING_KEYS, found):
                val = "<missing>" if not present else json.loads(v_json)
                print(f"  - {k}: {val}")
    if has_kiro:
        print("\n| Arm | episodes | backends | steps | invalid replies | share | calls | input | cache write | cache read | output "
              "| cost (USD) | kiro credits | stop reasons |\n|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    else:
        print("\n| Arm | episodes | steps | invalid replies | share | calls | input | cache write | cache read | output "
              "| cost (USD) | stop reasons |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for name, _ in ARMS:
        u = usage[name]
        stops = ", ".join(f"{k} {v}" for k, v in sorted(u["stop_reasons"].items()))
        if has_kiro:
            bks = ", ".join(f"{k} {v}" for k, v in sorted(u["backends"].items()))
            print(f"| {name} | {u['episodes']} | {bks} | {u['steps']} | {u['invalid']} | {u['invalid'] / max(u['steps'], 1):.4f} "
                  f"| {u['calls']} | " + " | ".join(str(u[k]) for k in TOKEN_KEYS)
                  + f" | {u['cost_usd']:.2f} | {u['kiro_credits']:.2f} | {stops} |")
        else:
            print(f"| {name} | {u['episodes']} | {u['steps']} | {u['invalid']} | {u['invalid'] / max(u['steps'], 1):.4f} "
                  f"| {u['calls']} | " + " | ".join(str(u[k]) for k in TOKEN_KEYS) + f" | {u['cost_usd']:.2f} | {stops} |")
    rows, cost, credits, stops, _ = ledger(runs)
    kept = sum(u["cost_usd"] for u in usage.values())
    failed_cost = max(0.0, cost - kept)
    cred_note = f", {credits:.2f} kiro credits" if has_kiro else ""
    print(f"\n- ledger: {rows} real calls, {cost:.2f} USD in total ({failed_cost:.2f} USD of it in episodes that "
          f"failed and were run again){cred_note}; stop reasons: "
          + ", ".join(f"{k} {v}" for k, v in sorted(stops.items())))


def descriptive_summary(runs, tasks, seeds, problems):
    """Load both arms and compute descriptive counts only (for --seeds 5 without running any test)."""
    from summarize_gen2 import load
    new = load(pathlib.Path(runs) / f"{TAG}-gen1", tasks, seeds, SHA["Gen-1"], problems, False)
    old = load(pathlib.Path(runs) / f"{TAG}-gen0", tasks, seeds, SHA["Gen-0"], problems, False)
    if not (all(t in new for t in tasks) and all(t in old for t in tasks)):
        return None
    c_new = scan(pathlib.Path(runs) / f"{TAG}-gen1", tasks)
    c_old = scan(pathlib.Path(runs) / f"{TAG}-gen0", tasks)
    dt = task_diffs(new, old, tasks)
    pairs = sum(len(set(new[t]) & set(old[t])) for t in tasks)
    only_new = sum(1 for t in tasks for s in set(new[t]) & set(old[t]) if new[t][s] and not old[t][s])
    only_old = sum(1 for t in tasks for s in set(new[t]) & set(old[t]) if old[t][s] and not new[t][s])
    return dict(
        model=LABEL, tag=TAG, new=new, old=old, dt=dt, dl={}, sum_d=sum(dt.values()), p1=None, sum_l=None, p2=None,
        pairs=pairs, only_new=only_new, only_old=only_old, p3=None,
        x=total(new, tasks), y=total(old, tasks), nonzero=sum(1 for v in dt.values() if v),
        up=sum(1 for v in dt.values() if v > 0), down=sum(1 for v in dt.values() if v < 0),
        any_success=sum(1 for t in tasks if sum(new[t].values()) + sum(old[t].values())),
        any_new=sum(1 for t in tasks if sum(new[t].values())), any_old=sum(1 for t in tasks if sum(old[t].values())),
        c_new=c_new, c_old=c_old, inv_new=c_new["invalid"] / max(c_new["steps"], 1),
        inv_old=c_old["invalid"] / max(c_old["steps"], 1),
    )


def compute_sensitivity(r, ep_backends, tasks, seeds):
    """Pure direct-API sensitivity subsets (only when any kiro-cli episode is present)."""
    pure_tasks = [
        t for t in tasks
        if all(ep_backends["gen0"].get((t, s)) == "anthropic" and ep_backends["gen1"].get((t, s)) == "anthropic"
               for s in seeds)
    ]
    mixed_tasks = [t for t in tasks if t not in pure_tasks]
    # Pure tasks (e.g. 22 tasks x 20 seeds = 440 pairs)
    dt_p = task_diffs(r["new"], r["old"], pure_tasks) if pure_tasks else {}
    dl_p = layout_diffs(r["new"], r["old"], pure_tasks) if pure_tasks else {}
    sum_dp, p1p = flip_p(list(dt_p.values())) if pure_tasks else (0, 1.0)
    sum_lp, p2p = flip_p(list(dl_p.values())) if pure_tasks else (0, 1.0)
    pp, onp, oop, p3p = mcnemar(r["new"], r["old"], pure_tasks) if pure_tasks else (0, 0, 0, 1.0)
    pure_tasks_res = dict(
        subset=f"pure_api_tasks_{len(pure_tasks)}", tasks=len(pure_tasks), pairs=pp,
        gen0=sum(sum(r["old"][t].values()) for t in pure_tasks),
        gen1=sum(sum(r["new"][t].values()) for t in pure_tasks),
        sum_d=sum_dp, p1=p1p, sum_l=sum_lp, p2=p2p, only_new=onp, only_old=oop, p3=p3p,
        mixed_task_names=mixed_tasks,
    )
    # Matched pure-API (task, seed) pairs across all 27 tasks (e.g. 487 pairs)
    drop_pairs = {
        (t, s) for t in tasks for s in seeds
        if ep_backends["gen0"].get((t, s)) != "anthropic" or ep_backends["gen1"].get((t, s)) != "anthropic"
    }
    nd = without_pairs(r["new"], tasks, drop_pairs)
    od = without_pairs(r["old"], tasks, drop_pairs)
    mp, onm, oom, p3m = mcnemar(nd, od, tasks)
    matched_pairs_res = dict(
        subset=f"matched_pure_api_pairs_{mp}", tasks=len(tasks), pairs=mp,
        gen0=total(od, tasks), gen1=total(nd, tasks),
        sum_d=total(nd, tasks) - total(od, tasks), p1=None, sum_l=None, p2=None,
        only_new=onm, only_old=oom, p3=p3m,
    )
    # Mixed tasks subset (descriptive)
    pm, onmx, oomx, _ = mcnemar(r["new"], r["old"], mixed_tasks) if mixed_tasks else (0, 0, 0, 1.0)
    mixed_res = dict(
        subset=f"mixed_backend_tasks_{len(mixed_tasks)}", tasks=len(mixed_tasks), pairs=pm,
        gen0=sum(sum(r["old"][t].values()) for t in mixed_tasks),
        gen1=sum(sum(r["new"][t].values()) for t in mixed_tasks),
        sum_d=sum(sum(r["new"][t].values()) - sum(r["old"][t].values()) for t in mixed_tasks),
        p1=None, sum_l=None, p2=None, only_new=onmx, only_old=oomx, p3=None,
    )
    return [pure_tasks_res, matched_pairs_res, mixed_res]


def report_result(r, tasks, seeds, descriptive, sens=None, ep_backends=None):
    n = len(seeds)
    print(f"\n## {LABEL}: Gen-1 against Gen-0 (facts; {len(tasks)} tasks x {n} seeds = {len(tasks) * n} episodes "
          "per arm)\n")
    print("| Plan | Task | Gen-0 | Gen-1 | d_t | only Gen-1 | only Gen-0 |\n|---|---|---:|---:|---:|---:|---:|")
    for g, ts in BED_GROUPS.items():
        for t in [x for x in ts if x in tasks]:
            _, tn, to, _ = mcnemar(r["new"], r["old"], [t])
            print(f"| {g} | {t} | {sum(r['old'][t].values())}/{n} | {sum(r['new'][t].values())}/{n} | "
                  f"{r['dt'][t]:+d} | {tn} | {to} |")
    print(f"| **all** | {len(tasks)} tasks | {r['y']}/{r['pairs']} | {r['x']}/{r['pairs']} | {r['sum_d']:+d} | "
          f"{r['only_new']} | {r['only_old']} |\n")
    print("| Plan group | Tasks | Episodes | Gen-0 | Gen-1 | d | only Gen-1 | only Gen-0 |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    for g, ts in BED_GROUPS.items():
        gt = [x for x in ts if x in tasks]
        if not gt:
            continue
        gp, gn, go, _ = mcnemar(r["new"], r["old"], gt)
        g0 = sum(sum(r["old"][t].values()) for t in gt)
        g1 = sum(sum(r["new"][t].values()) for t in gt)
        print(f"| {g} | {len(gt)} | {gp} | {g0} | {g1} | {g1 - g0:+d} | {gn} | {go} |")
    print()
    print(f"- {r['any_success']} of {len(tasks)} tasks have any success under either program (Gen-0 {r['any_old']}, "
          f"Gen-1 {r['any_new']}); {r['nonzero']} tasks have d_t != 0 ({r['up']} up, {r['down']} down).")
    co, cn = r["c_old"], r["c_new"]
    print(f"- replies (Gen-0 / Gen-1): steps {co['steps']} / {cn['steps']}, "
          f"invalid {co['invalid']} ({r['inv_old']:.4f}) / {cn['invalid']} ({r['inv_new']:.4f}), "
          f"clipped {co['clipped']} / {cn['clipped']}, "
          f"arithmetic replies {co['arith_replies']} / {cn['arith_replies']} "
          f"(episodes with arithmetic at step 1: {len(co['arith_first'])} / {len(cn['arith_first'])}, "
          f"at any step: {len(co['arith_any'])} / {len(cn['arith_any'])})")
    if descriptive:
        print(f"- reading: **descriptive only: {n} of the {len(BED_SEEDS)} registered seeds were run (the registered "
              "fallback), so no test is computed or read**")
        return
    print(f"- T1 (task level, primary): sum of d_t {r['sum_d']:+d}, sign-flip p = {r['p1']:.4f}")
    print(f"- T2 (layout level): {len(r['dl'])} layouts, sum of differences {r['sum_l']:+d}, sign-flip p = "
          f"{r['p2']:.4f}")
    print(f"- T3 (McNemar): {r['pairs']} pairs, {r['only_new']} only Gen-1 solved, {r['only_old']} only Gen-0 "
          f"solved, p = {r['p3']:.4f}")
    print("- family: this one model (registered as its own family), so the Holm values equal the raw values")
    print(f"- reading: **{r['reading']}**")
    if sens:
        print("\n### Pure direct-API sensitivity checks\n")
        for sr in sens:
            p_str = (f"T1 p={sr['p1']:.4f}, T2 p={sr['p2']:.4f}, T3 p={sr['p3']:.4f}"
                     if sr["p1"] is not None else (f"T3 p={sr['p3']:.4f}" if sr["p3"] is not None else "descriptive"))
            print(f"- `{sr['subset']}` ({sr['tasks']} tasks, {sr['pairs']} pairs): Gen-0 {sr['gen0']}, "
                  f"Gen-1 {sr['gen1']} (only Gen-1 {sr['only_new']}, only Gen-0 {sr['only_old']}; {p_str})")
        if ep_backends:
            print("- mixed tasks (anthropic / kiro-cli counts per arm):")
            for t in sens[0]["mixed_task_names"]:
                g0_k = sum(1 for s in seeds if ep_backends["gen0"].get((t, s)) == "kiro-cli")
                g1_k = sum(1 for s in seeds if ep_backends["gen1"].get((t, s)) == "kiro-cli")
                print(f"  - `{t}`: Gen-0 {len(seeds) - g0_k}/{g0_k}, Gen-1 {len(seeds) - g1_k}/{g1_k}")


def write_out(out, r, usage, tasks, seeds, descriptive, sens=None):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def write(name, header, body):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows([[f"{v:.6f}" if isinstance(v, float) else v for v in row] for row in body])
    write("claude_opus55_per_task.csv",
          ["model", "plan", "task", "seeds", "gen0_successes", "gen1_successes", "d_t", "only_gen1", "only_gen0"],
          [[LABEL, plan_of(t), t, len(seeds), sum(r["old"][t].values()), sum(r["new"][t].values()), r["dt"][t]]
           + list(mcnemar(r["new"], r["old"], [t])[1:3]) for t in tasks])
    blank = (lambda v: "") if descriptive else (lambda v: v)
    write("claude_opus55_tests.csv",
          ["model", "tasks", "seeds", "pairs", "gen1", "gen0", "tasks_any_success", "tasks_nonzero", "sum_d", "p_t1",
           "sum_layout_differences", "p_t2", "only_gen1", "only_gen0", "p_t3_mcnemar", "family_size", "reading"],
          [[LABEL, len(tasks), len(seeds), r["pairs"], r["x"], r["y"], r["any_success"], r["nonzero"], r["sum_d"],
            blank(r["p1"]), blank(r["sum_l"]), blank(r["p2"]), r["only_new"], r["only_old"], blank(r["p3"]), 1,
            "descriptive only" if descriptive else r["reading"]]])
    write("claude_opus55_usage.csv",
          ["model", "program", "episodes", "steps", "invalid_replies", "calls", *TOKEN_KEYS, "cost_usd",
           "kiro_credits", "stop_reasons"],
          [[LABEL, name, u["episodes"], u["steps"], u["invalid"], u["calls"], *[u[k] for k in TOKEN_KEYS],
            f"{u['cost_usd']:.2f}", f"{u['kiro_credits']:.4f}",
            " ".join(f"{k}={v}" for k, v in sorted(u["stop_reasons"].items()))]
           for name, u in usage.items()])
    if sens:
        write("claude_opus55_sensitivity.csv",
              ["subset", "tasks", "pairs", "gen0", "gen1", "sum_d", "p_t1", "sum_l", "p_t2",
               "only_gen1", "only_gen0", "p_t3_mcnemar"],
              [[sr["subset"], sr["tasks"], sr["pairs"], sr["gen0"], sr["gen1"], sr["sum_d"],
                "" if sr["p1"] is None else sr["p1"], "" if sr["sum_l"] is None else sr["sum_l"],
                "" if sr["p2"] is None else sr["p2"], sr["only_new"], sr["only_old"],
                "" if sr["p3"] is None else sr["p3"]] for sr in sens])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_api")
    ap.add_argument("--expect-commit", required=True, help="the registration commit recorded in every episode")
    ap.add_argument("--amendment-commit", default=None, help="optional Amendment 1 commit for kiro-cli tail episodes")
    ap.add_argument("--seeds", type=int, default=20, choices=(1, *SEED_COUNTS),
                    help="20: the registered run; 5: the registered fallback, counts only; 1: pilot (--precheck only)")
    ap.add_argument("--precheck", action="store_true", help="checks and usage only; no success field is read")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.seeds == 1 and not a.precheck:
        sys.exit("--seeds 1 is only allowed with --precheck")
    if not re.fullmatch(r"[0-9a-f]{40}", a.expect_commit):
        sys.exit("--expect-commit must be the full 40-digit commit hash")
    if a.amendment_commit is not None and not re.fullmatch(r"[0-9a-f]{40}", a.amendment_commit):
        sys.exit("--amendment-commit must be the full 40-digit commit hash")
    tasks, seeds = list(STAY_TASKS), BED_SEEDS[:a.seeds]
    problems, usage, settings_by_backend, ep_backends = precheck(
        a.runs, tasks, seeds, a.expect_commit, check_success=(not a.precheck), amendment_commit=a.amendment_commit
    )
    if problems:
        print("## PROBLEMS\n")
        for line in problems:
            print("- " + line)
        sys.exit(1)
    if a.precheck:
        report_usage(usage, settings_by_backend, a.runs, seeds)
        return
    descriptive = a.seeds != len(BED_SEEDS)
    if descriptive:
        row = descriptive_summary(a.runs, tasks, seeds, problems)
        rows = [row] if row is not None else []
    else:
        rows = analyse(a.runs, [(LABEL, TAG)], tasks, seeds, problems)
    if problems or len(rows) != 1:
        print("## PROBLEMS\n")
        for line in problems:
            print("- " + line)
        sys.exit(1)
    has_kiro = any(u["backends"].get("kiro-cli", 0) > 0 for u in usage.values())
    sens = compute_sensitivity(rows[0], ep_backends, tasks, seeds) if (has_kiro and not descriptive) else None
    report_usage(usage, settings_by_backend, a.runs, seeds)
    report_result(rows[0], tasks, seeds, descriptive, sens=sens, ep_backends=ep_backends)
    if a.out:
        write_out(a.out, rows[0], usage, tasks, seeds, descriptive, sens=sens)


if __name__ == "__main__":
    main()
