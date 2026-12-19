"""vLLM evaluation harness for `llf-gridworld-v0` (second LLF-Bench domain, P0-4).

Evaluates a served model across:
  none, default_fp, hn, gen0_facts, gen1_facts, direction, action
on held-out seeds (default 101..200) using strictly partial-observable `instruction_type='b'`.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import pathlib
import re
import sys
import time

import llfbench
import requests

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from feedback_gridworld import ACT_MAP, GridworldFeedback  # noqa: E402

ACT_WORD_RE = re.compile(r"action\s*:\s*(?:\[?\s*([0-3])\s*\]?|(north|east|west|south))", re.I)
FALLBACK_RE = re.compile(r"\b(north|east|west|south)\b", re.I)

SYSTEM = (
    "You are navigating a house of rooms to find the unique room containing the treasure. "
    "Action mapping: 0=North, 1=East, 2=West, 3=South. "
    "Reply briefly, ending with a single line: Action: <North|East|West|South>"
)


def parse_gw_action(text: str) -> tuple[int, bool]:
    ms = list(ACT_WORD_RE.finditer(text))
    if ms:
        m = ms[-1]
        if m.group(1) is not None:
            return int(m.group(1)), False
        return ACT_MAP[m.group(2).lower()], False
    fms = list(FALLBACK_RE.finditer(text))
    if fms:
        return ACT_MAP[fms[-1].group(1).lower()], False
    return 0, True


def call_vllm(base_url: str, model: str, messages: list[dict], max_tokens: int = 96) -> tuple[str, int, int]:
    r = requests.post(
        f"{base_url.rstrip('/')}/chat/completions",
        json={"model": model, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens},
        timeout=60,
    )
    r.raise_for_status()
    d = r.json()
    u = d.get("usage", {})
    return d["choices"][0]["message"]["content"] or "", int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))


def run_one(args_tup):
    mode, seed, base_url, model, horizon = args_tup
    fb_type = "fp" if mode == "default_fp" else ("hn" if mode == "hn" else "n")
    env = llfbench.make("llf-gridworld-v0", instruction_type="b", feedback_type=fb_type)
    prog = GridworldFeedback()
    t0 = time.time()
    try:
        obs, _ = env.reset(seed=seed)
        inst = obs["instruction"]
        history = [{"role": "system", "content": SYSTEM + "\n\n" + inst}]
        ok = False
        inv = ptok = ctok = steps = 0
        env_fb = ""
        for t in range(horizon):
            if mode in ("gen0_facts", "gen1_facts", "direction", "action"):
                fb_txt, _ = prog.make_feedback(obs["observation"], level=mode, steps_left=horizon - t)
            elif mode in ("default_fp", "hn"):
                fb_txt = env_fb
            else:
                fb_txt = ""
            u_msg = f"Observation: {obs['observation']}"
            if fb_txt:
                u_msg += f"\nFeedback: {fb_txt}"
            history.append({"role": "user", "content": u_msg})
            reply, pt, ct = call_vllm(base_url, model, history[-9:])  # keep system + last 4 turns
            ptok += pt
            ctok += ct
            act, is_inv = parse_gw_action(reply)
            inv += int(is_inv)
            history.append({"role": "assistant", "content": reply})
            obs, rew, term, trunc, info = env.step(act)
            env_fb = str(obs.get("feedback") or "")
            steps += 1
            if info.get("success") or rew > 0:
                ok = True
                break
            if term or trunc:
                break
        return {"mode": mode, "seed": seed, "success": ok, "steps": steps, "invalid": inv, "ptok": ptok, "ctok": ctok, "wall_s": round(time.time() - t0, 2)}
    finally:
        env.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="e4b")
    ap.add_argument("--modes", default="none,default_fp,hn,gen0_facts,gen1_facts,direction,action")
    ap.add_argument("--seed-start", type=int, default=101)
    ap.add_argument("--n-seeds", type=int, default=100)
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if args.dry_run:
        print(f"DRY_RUN_OK modes={modes} seeds={args.seed_start}..{args.seed_start+args.n_seeds-1} out={out_dir}")
        return 0

    summary = {"model": args.model, "modes": {}}
    for mode in modes:
        items = [(mode, s, args.base_url, args.model, args.horizon) for s in range(args.seed_start, args.seed_start + args.n_seeds)]
        rows = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(run_one, items):
                rows.append(r)
        ok = sum(int(r["success"]) for r in rows)
        summary["modes"][mode] = {
            "n": len(rows), "solved": ok, "rate": round(ok / len(rows), 4),
            "mean_steps": round(sum(r["steps"] for r in rows) / len(rows), 2),
            "invalid": sum(r["invalid"] for r in rows),
            "total_tokens": sum(r["ptok"] + r["ctok"] for r in rows),
        }
        (out_dir / f"{mode}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        print(f"[GW {args.model}] {mode:12s}: {ok:3d}/{len(rows)} ({100*ok/len(rows):5.1f}%) steps={summary['modes'][mode]['mean_steps']}", flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
