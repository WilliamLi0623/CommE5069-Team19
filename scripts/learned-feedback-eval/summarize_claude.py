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
from summarize_newtasks import STAY_TASKS, analyse, layout_diffs, task_diffs, total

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


def _validate_claude_settings(claude):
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
    if not str(claude.get("prompt_caching", "")).startswith("ephemeral"):
        errs.append(f"claude.prompt_caching {claude.get('prompt_caching')!r}")
    sdk = str(claude.get("sdk", ""))
    if not sdk.startswith("anthropic ") or "None" in sdk:
        errs.append(f"claude.sdk {sdk!r}")
    if not str(claude.get("wrapper_sha12", "")).strip():
        errs.append("empty claude.wrapper_sha12")
    return errs


def precheck(runs, tasks, seeds, expect_commit, check_success=False):
    """(problems, usage per arm, the request settings found). Reads success only if check_success is True."""
    problems, usage, settings = [], {}, collections.Counter()
    runs_path = pathlib.Path(runs)
    expected_root_dirs = {f"{TAG}-{arm}" for _, arm in ARMS} | {"ledger"}
    if runs_path.is_dir():
        extra_roots = sorted(d.name for d in runs_path.iterdir() if d.is_dir() and d.name not in expected_root_dirs)
        if extra_roots:
            problems.append(f"{runs_path}: unexpected folders: {', '.join(extra_roots[:4])}")
    for name, arm in ARMS:
        root = runs_path / f"{TAG}-{arm}"
        u = dict(episodes=0, steps=0, invalid=0, calls=0, cost_usd=0.0, stop_reasons=collections.Counter(),
                 **{k: 0 for k in TOKEN_KEYS})
        usage[name] = u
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
                stops_val = c.get("stop_reasons")
                claude_cfg = m.get("claude")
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
                    (m.get("code_commit") == expect_commit, f"code commit {m.get('code_commit')}"),
                    (m.get("backend") == "anthropic", f"backend {m.get('backend')}"),
                    (m.get("model") == TAG, f"model {m.get('model')}"),
                    (m.get("feedback_level") == "facts" and m.get("eval_style") == "team"
                     and m.get("instruction_source") == "program" and m.get("max_steps") == MAX_STEPS
                     and str(m.get("history_len")) == "all", "level, style, instruction, step limit or history"),
                    (c.get("fake") is False, "fake client"),
                    (_is_int(calls_val) and calls_val == steps_val, f"{calls_val} calls for {steps_val} steps"),
                    (isinstance(stops_val, dict), "invalid stop_reasons"),
                    (isinstance(cost_val, (int, float)) and not isinstance(cost_val, bool)
                     and math.isfinite(cost_val) and cost_val >= 0.0, f"invalid cost_usd {cost_val!r}"),
                    (all(_is_int(c.get(tk)) and c.get(tk) >= 0 for tk in TOKEN_KEYS), "invalid token counts"),
                    (isinstance(claude_cfg, dict), "no request settings in meta.json"),
                ]
                if check_success:
                    checks.append((isinstance(s.get("success"), bool), "missing or non-bool success"))
                if isinstance(claude_cfg, dict):
                    for err in _validate_claude_settings(claude_cfg):
                        checks.append((False, err))
                failed = [msg for ok, msg in checks if not ok]
                if failed:
                    bad.append(f"{run.name}: " + ", ".join(failed))
                    continue
                settings[tuple((tk in claude_cfg, json.dumps(claude_cfg.get(tk), sort_keys=True))
                               for tk in SETTING_KEYS)] += 1
                u["episodes"] += 1
                u["steps"] += steps_val
                u["invalid"] += inv_val
                u["calls"] += calls_val
                u["cost_usd"] += float(cost_val)
                u["stop_reasons"].update(stops_val)
                for tk in TOKEN_KEYS:
                    u[tk] += c[tk]
            if bad:
                problems.append(f"{d}: " + "; ".join(bad[:4]) + (f"; ... {len(bad)} defects" if len(bad) > 4 else ""))
    if len(settings) > 1:
        def _fmt(s):
            return {k: ("<missing>" if not p else json.loads(v)) for k, (p, v) in zip(SETTING_KEYS, s)}
        problems.append(f"{len(settings)} different request settings among the episodes: "
                        + " | ".join(f"{n} x {_fmt(s)}" for s, n in settings.most_common(3)))
    ledger_dir = runs_path / "ledger"
    ledger_files = sorted(ledger_dir.glob("*.jsonl")) if ledger_dir.is_dir() else []
    if not ledger_files:
        problems.append(f"{ledger_dir}: missing ledger directory or jsonl files")
    else:
        rows, lcost, _, lerrors = ledger(runs)
        if lerrors:
            problems.extend(lerrors[:5])
        kept_calls = sum(u["calls"] for u in usage.values())
        kept_cost = sum(u["cost_usd"] for u in usage.values())
        if not problems:
            if rows < kept_calls:
                problems.append(f"{ledger_dir}: only {rows} real ledger rows for {kept_calls} kept episode calls")
            if lcost + 1e-2 < kept_cost:
                problems.append(f"{ledger_dir}: ledger cost {lcost:.4f} < kept episode cost {kept_cost:.4f}")
    return problems, usage, settings


def ledger(runs):
    """(rows, total cost, real rows by stop reason, errors) over <runs>/ledger."""
    rows, cost, stops, errors = 0, 0.0, collections.Counter(), []
    ledger_dir = pathlib.Path(runs) / "ledger"
    if not ledger_dir.is_dir():
        return rows, cost, stops, [f"{ledger_dir}: missing directory"]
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
                    if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val) or val < 0:
                        errors.append(f"{f}:{lineno}: invalid cost_usd {val!r}")
                        continue
                    rows += 1
                    cost += float(val)
                    stops[str(row.get("stop_reason"))] += 1
        except (OSError, UnicodeDecodeError) as e:
            errors.append(f"{f}: unreadable ({e})")
    return rows, cost, stops, errors


def read_json_line(line):
    try:
        row = json.loads(line)
    except ValueError:
        return None
    return row if isinstance(row, dict) else None


def report_usage(usage, settings, runs, seeds):
    print(f"## Checks before reading ({len(STAY_TASKS)} tasks x {len(seeds)} seeds per arm)\n")
    if settings:
        (found, _), = settings.most_common(1)
        print("- every expected episode is present once, finished, with the expected seed, program hash, registration "
              "commit, backend, model and settings; one set of request settings in all episodes:")
        for k, (present, v_json) in zip(SETTING_KEYS, found):
            val = "<missing>" if not present else json.loads(v_json)
            print(f"  - {k}: {val}")
    print("\n| Arm | episodes | steps | invalid replies | share | calls | input | cache write | cache read | output "
          "| cost (USD) | stop reasons |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for name, _ in ARMS:
        u = usage[name]
        stops = ", ".join(f"{k} {v}" for k, v in sorted(u["stop_reasons"].items()))
        print(f"| {name} | {u['episodes']} | {u['steps']} | {u['invalid']} | {u['invalid'] / max(u['steps'], 1):.4f} "
              f"| {u['calls']} | " + " | ".join(str(u[k]) for k in TOKEN_KEYS) + f" | {u['cost_usd']:.2f} | {stops} |")
    rows, cost, stops, _ = ledger(runs)
    kept = sum(u["cost_usd"] for u in usage.values())
    failed_cost = max(0.0, cost - kept)
    print(f"\n- ledger: {rows} real calls, {cost:.2f} USD in total ({failed_cost:.2f} USD of it in episodes that "
          f"failed and were run again); stop reasons: " + ", ".join(f"{k} {v}" for k, v in sorted(stops.items())))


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


def report_result(r, tasks, seeds, descriptive):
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


def write_out(out, r, usage, tasks, seeds, descriptive):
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
           "stop_reasons"],
          [[LABEL, name, u["episodes"], u["steps"], u["invalid"], u["calls"], *[u[k] for k in TOKEN_KEYS],
            f"{u['cost_usd']:.2f}", " ".join(f"{k}={v}" for k, v in sorted(u["stop_reasons"].items()))]
           for name, u in usage.items()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_api")
    ap.add_argument("--expect-commit", required=True, help="the registration commit recorded in every episode")
    ap.add_argument("--seeds", type=int, default=20, choices=(1, *SEED_COUNTS),
                    help="20: the registered run; 5: the registered fallback, counts only; 1: pilot (--precheck only)")
    ap.add_argument("--precheck", action="store_true", help="checks and usage only; no success field is read")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.seeds == 1 and not a.precheck:
        sys.exit("--seeds 1 is only allowed with --precheck")
    if not re.fullmatch(r"[0-9a-f]{40}", a.expect_commit):
        sys.exit("--expect-commit must be the full 40-digit commit hash")
    tasks, seeds = list(STAY_TASKS), BED_SEEDS[:a.seeds]
    problems, usage, settings = precheck(a.runs, tasks, seeds, a.expect_commit, check_success=(not a.precheck))
    if problems:
        print("## PROBLEMS\n")
        for line in problems:
            print("- " + line)
        sys.exit(1)
    if a.precheck:
        report_usage(usage, settings, a.runs, seeds)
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
    report_usage(usage, settings, a.runs, seeds)
    report_result(rows[0], tasks, seeds, descriptive)
    if a.out:
        write_out(a.out, rows[0], usage, tasks, seeds, descriptive)


if __name__ == "__main__":
    main()
