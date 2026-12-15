"""Meta-World feedback evaluation with Claude Opus 5.5 through a local Kiro-CLI stdio bridge.

Registered amendment to results/learned-feedback-eval/gen2/CLAUDE-OPUS55.md after direct Anthropic API
credits ran out at 1,007 of 1,080 episodes. Loads the registered evaluator (run_vllm_meta.py, sha256
first 12 = 098bf0e319d6) unchanged, duplicates stdin/stdout for JSON-line IPC with the host bridge,
redirects Python/C stdout & stderr to a log file, and records backend="kiro-cli" in meta.json,
cost.json, and the ledger.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import pathlib
import signal
import socket
import sys
import time

try:
    import resource
except ImportError:  # Windows
    resource = None

REGISTERED_SHA12 = "098bf0e319d6"
REQ_PREFIX = "KIRO_REQ "
RESP_PREFIX = "KIRO_RESP "

EXIT_FATAL_API = 4
EXIT_TOO_MANY_FAILURES = 5
MAX_CONSECUTIVE_FAILED_EPISODES = 5
MAX_TOTAL_FAILED_EPISODES = 12


class EpisodeFailed(RuntimeError):
    """A transient Kiro-CLI or bridge error; the episode stays unfinished and is retried on resume."""


class StdioKiroCaller:
    """Replacement for run_vllm_meta.call_vllm_messages communicating over line-delimited JSON stdio."""

    def __init__(self, kiro_model, effort, budget_root, fake, bridge_in, bridge_out):
        self.kiro_model = kiro_model
        self.effort = effort
        self.budget_root = pathlib.Path(budget_root)
        self.fake = bool(fake)
        self.bridge_in = bridge_in
        self.bridge_out = bridge_out
        self.episode_rows = []
        (self.budget_root / "ledger").mkdir(parents=True, exist_ok=True)
        job_id = os.environ.get("SLURM_JOB_ID", "local")
        self.ledger_path = self.budget_root / "ledger" / f"kiro-{socket.gethostname()}-j{job_id}-{os.getpid()}.jsonl"
        self.episode_tag = None
        self.consecutive_failures = 0
        self.total_failures = 0

    def __call__(self, base_url, model_tag, messages, max_tokens=256, max_retries=5):
        if len(messages) != 2 or messages[0]["role"] != "system" or messages[1]["role"] != "user":
            raise SystemExit("run_kiro_meta.py supports the 'team' prompt only (system + one user turn)")
        req = {
            "episode": self.episode_tag,
            "model": self.kiro_model,
            "effort": self.effort,
            "system": messages[0]["content"],
            "user": messages[1]["content"],
            "fake": self.fake,
        }
        try:
            self.bridge_out.write(REQ_PREFIX + json.dumps(req, ensure_ascii=False) + "\n")
            self.bridge_out.flush()
        except OSError as e:
            raise EpisodeFailed(f"bridge write failed: {e}")

        resp = None
        while True:
            line = self.bridge_in.readline()
            if not line:
                raise EpisodeFailed("bridge EOF waiting for KIRO_RESP")
            line = line.strip()
            if not line:
                continue
            if line.startswith(RESP_PREFIX):
                try:
                    resp = json.loads(line[len(RESP_PREFIX):])
                except ValueError as e:
                    raise EpisodeFailed(f"malformed KIRO_RESP json: {e}")
                break

        if not isinstance(resp, dict):
            raise EpisodeFailed("KIRO_RESP is not a JSON object")
        if not resp.get("ok"):
            err = str(resp.get("error") or "kiro bridge error")
            if resp.get("fatal"):
                print(f"FATAL kiro error: {err}", flush=True)
                raise SystemExit(EXIT_FATAL_API)
            raise EpisodeFailed(err)

        stop_reason = resp.get("stop_reason") or "end_turn"
        refused = stop_reason == "refusal"
        text = "" if refused else str(resp.get("text") or "").strip()
        credits = float(resp.get("kiro_credits") or 0.0)
        row = {
            "time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "backend": "kiro-fake" if self.fake else "kiro-cli",
            "episode": self.episode_tag,
            "model": model_tag,
            "kiro_model": self.kiro_model,
            "session_id": resp.get("session_id"),
            "stop_reason": stop_reason,
            "turn_ms": resp.get("turn_ms"),
            "visible_chars": len(text),
            "cost_usd": 0.0,
            "kiro_credits": 0.0 if self.fake else round(credits, 8),
            "fake": self.fake,
            "input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": 0,
        }
        with open(self.ledger_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.episode_rows.append(row)
        return text, 0, 0


def file_sha12(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:12]


def load_registered(path):
    path = pathlib.Path(path).resolve()
    sha = file_sha12(path)
    if sha != REGISTERED_SHA12:
        raise SystemExit(f"{path} has sha256 {sha}, not the registered {REGISTERED_SHA12}")
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("run_vllm_meta_registered", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def wrap_run_episode(base, caller, settings):
    inner = base.run_episode

    def run_episode(env, env_name, run_dir, seed, run_idx, args, prog, prog_path, prog_sha, level):
        caller.episode_rows = []
        caller.episode_tag = f"{pathlib.Path(args.runs_root).name}/{level}/{env_name}/seed{seed}"
        try:
            out = inner(env, env_name, run_dir, seed, run_idx, args, prog, prog_path, prog_sha, level)
            caller.consecutive_failures = 0
            return out
        except EpisodeFailed as e:
            caller.consecutive_failures += 1
            caller.total_failures += 1
            print(
                f"EPISODE_FAILED {caller.episode_tag}: {e} "
                f"({caller.consecutive_failures} in a row, {caller.total_failures} total)",
                flush=True,
            )
            if (caller.consecutive_failures >= MAX_CONSECUTIVE_FAILED_EPISODES
                    or caller.total_failures >= MAX_TOTAL_FAILED_EPISODES):
                print("too many failed episodes; stopping", flush=True)
                raise SystemExit(EXIT_TOO_MANY_FAILURES)
            time.sleep(0 if caller.fake else 10)
            return 0.0, False, 0, 0, 0, 0.0
        finally:
            rows = caller.episode_rows
            stops = {}
            for r in rows:
                stops[r["stop_reason"]] = stops.get(r["stop_reason"], 0) + 1
            if run_dir.is_dir():
                (run_dir / "cost.json").write_text(
                    json.dumps(
                        dict(
                            backend=("kiro-fake" if caller.fake else "kiro-cli"),
                            calls=len(rows),
                            cost_usd=0.0,
                            kiro_credits=round(sum(r["kiro_credits"] for r in rows), 6),
                            stop_reasons=stops,
                            fake=caller.fake,
                            input_tokens=0,
                            cache_creation_input_tokens=0,
                            cache_read_input_tokens=0,
                            output_tokens=0,
                        ),
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            meta_path = run_dir / "meta.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta["backend"] = "kiro-fake" if caller.fake else "kiro-cli"
                meta["temperature"] = None
                meta["claude"] = settings
                meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return run_episode


def setup_bridge_stdio(log_file):
    """Dup stdin/stdout for JSON-line IPC, then redirect fd 1 & 2 to log_file so nothing pollutes IPC."""
    in_fd = os.dup(0)
    out_fd = os.dup(1)
    log_path = pathlib.Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "a", encoding="utf-8", buffering=1)
    os.dup2(log_f.fileno(), 1)
    os.dup2(log_f.fileno(), 2)
    sys.stdout = open(1, "w", encoding="utf-8", buffering=1, closefd=False)
    sys.stderr = open(2, "w", encoding="utf-8", buffering=1, closefd=False)
    log_f.close()
    bridge_in = os.fdopen(in_fd, "r", encoding="utf-8", buffering=1)
    bridge_out = os.fdopen(out_fd, "w", encoding="utf-8", buffering=1)
    return bridge_in, bridge_out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--env_names", nargs="+", required=True)
    ap.add_argument("--levels", nargs="+", default=["facts"], choices=["none", "original", "action", "direction", "facts"])
    ap.add_argument("--seeds", required=True, help="comma-separated explicit seeds")
    ap.add_argument("--feedback_program", default="feedback_mw.py")
    ap.add_argument("--runs_root", required=True)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--kiro_model", default="claude-opus-5.5")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--claude_max_tokens", type=int, default=8192)
    ap.add_argument("--max_steps", type=int, default=30)
    ap.add_argument("--budget_root", required=True)
    ap.add_argument("--code_commit", required=True)
    ap.add_argument("--registered_evaluator", default="run_vllm_meta.py")
    ap.add_argument("--log_file", required=True)
    ap.add_argument("--fake_client", action="store_true")
    args = ap.parse_args(argv)

    if resource is not None:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

    runs_parts = pathlib.Path(args.runs_root).resolve().parts
    if args.fake_client and not any("dryrun" in part for part in runs_parts):
        raise SystemExit("--fake_client is only allowed for a runs_root path containing 'dryrun'")
    if not args.fake_client and any("dryrun" in part for part in runs_parts):
        raise SystemExit("a runs_root path containing 'dryrun' needs --fake_client")

    base = load_registered(args.registered_evaluator)
    bridge_in, bridge_out = setup_bridge_stdio(args.log_file)

    settings = dict(
        model=args.model,
        kiro_model=args.kiro_model,
        effort=args.effort,
        thinking="adaptive (alwaysOn via kiro-cli)",
        max_tokens=args.claude_max_tokens,
        sampling_parameters="none sent (managed by kiro-cli)",
        fallbacks="none",
        prompt_caching="managed by kiro-cli",
        prompt_blocks="registered team prompt via kiro-cli stdin; registered SYSTEM in agent prompt",
        sdk="kiro-cli",
        registered_evaluator_sha12=REGISTERED_SHA12,
        wrapper_sha12=file_sha12(__file__),
        agent_config="llf-eval-opus55 (no tools, registered SYSTEM prompt)",
    )
    caller = StdioKiroCaller(
        args.kiro_model, args.effort, args.budget_root, args.fake_client, bridge_in, bridge_out
    )

    base.call_vllm_messages = caller
    base.run_episode = wrap_run_episode(base, caller, settings)

    sys.argv = [
        "run_vllm_meta.py",
        "--env_names", *args.env_names,
        "--levels", *args.levels,
        "--eval_style", "team",
        "--seeds", args.seeds,
        "--max_steps", str(args.max_steps),
        "--history_len", "all",
        "--max_tokens", str(args.claude_max_tokens),
        "--feedback_program", args.feedback_program,
        "--instruction", "program",
        "--runs_root", args.runs_root,
        "--base_url", "kiro-cli://local",
        "--model", args.model,
        "--code_commit", args.code_commit,
    ]
    t0 = time.time()
    try:
        base.main()
    finally:
        print(f"kiro wrapper done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
