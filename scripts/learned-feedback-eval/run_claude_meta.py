"""Meta-World feedback evaluation with a Claude model through the Anthropic API.

The registered evaluator (run_vllm_meta.py, sha256 first 12 = REGISTERED_SHA12) is loaded
unchanged: prompts, action parser, feedback programs, episode loop and log files are its own.
This wrapper replaces one function, the model call, with the Anthropic Python SDK, and adds
a usage ledger, a spending limit and a few fields in meta.json that say what was really sent.

    python run_claude_meta.py --env_names reach-wall --levels facts \
        --feedback_program feedback_mw_gen1.py --seeds 401,403 \
        --runs_root runs_api/claude-opus-5-5-gen1 --model claude-opus-5-5 \
        --budget_root runs_api --budget_usd 200 --code_commit <sha>

What differs from the open-weight runs, by necessity (all recorded in meta.json under "claude"):
  * thinking cannot be switched off on this model; adaptive thinking is on and its depth is set
    with output_config.effort, sent explicitly in every request (default here: medium);
  * the API rejects temperature / top_p / top_k on this model, so none is sent and the replies
    are sampled, not greedy: a repeated episode can differ;
  * max_tokens covers thinking plus the visible reply, so it is far above the 256 of the
    open-weight runs (default 8192);
  * the prompt text is byte-identical to the registered prompt but is sent as several text
    blocks (instruction, one block per recorded step, the final "Action:" cue) so that the
    unchanged prefix is read from the prompt cache instead of being billed again.
No fallback model is configured: a refusal counts as an invalid reply of this model.

The API key is read by the SDK from the environment (ANTHROPIC_API_KEY). It is never written
to a log, a meta file or the ledger.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import re
import signal
import socket
import sys
import time

try:
    import resource
except ImportError:  # Windows
    resource = None

REGISTERED_SHA12 = "098bf0e319d6"
API_BASE_URL = "https://api.anthropic.com"
CUE = "\n\nAction:"
_STEP_START = re.compile(r"\n\n(?=\[Step \d+\]\n)")

# USD per million tokens. Cache write is the 5-minute price (1.25 x input).
PRICES = {
    "claude-opus-5-5": {"input": 4.00, "cache_write": 5.00, "cache_read": 0.20, "output": 20.00},
}

EXIT_BUDGET = 3
EXIT_FATAL_API = 4
EXIT_TOO_MANY_FAILURES = 5
MAX_CONSECUTIVE_FAILED_EPISODES = 5
MAX_TOTAL_FAILED_EPISODES = 12
MAX_CONSECUTIVE_UNCACHED_CALLS = 5
UNCACHED_WARN_PTOK = 2000


class EpisodeFailed(RuntimeError):
    """An API error that outlived the SDK's retries. The episode is left unfinished
    (summary.json says finished_normally false) and is run again on the next invocation."""


def split_prompt(text):
    """Split a registered 'team' prompt into blocks whose concatenation is the prompt.

    Block 0 is the instruction, then one block per recorded step (each starts with the
    blank line that separates it from the previous block), then the "Action:" cue.
    """
    if not text.endswith(CUE):
        raise ValueError("prompt does not end with the Action cue")
    body = text[: -len(CUE)]
    starts = [m.start() for m in _STEP_START.finditer(body)]
    if not starts:
        raise ValueError("prompt holds no recorded step")
    cuts = [0] + starts + [len(body)]
    blocks = [body[a:b] for a, b in zip(cuts[:-1], cuts[1:])] + [CUE]
    if "".join(blocks) != text or any(not b.strip() for b in blocks):
        raise ValueError("prompt could not be split without change")
    return blocks


def build_content(prompt_text):
    """Text blocks for the user turn, with cache breakpoints after the instruction and after
    the last recorded step. The cue stays outside the cached prefix."""
    blocks = split_prompt(prompt_text)
    content = [{"type": "text", "text": b} for b in blocks]
    content[0]["cache_control"] = {"type": "ephemeral"}
    content[-2]["cache_control"] = {"type": "ephemeral"}
    return content


def call_cost_usd(model, usage):
    p = PRICES[model]
    return (
        usage["input_tokens"] * p["input"]
        + usage["cache_creation_input_tokens"] * p["cache_write"]
        + usage["cache_read_input_tokens"] * p["cache_read"]
        + usage["output_tokens"] * p["output"]
    ) / 1e6


def ledger_total(budget_root):
    """Sum of cost_usd over every ledger file under <budget_root>/ledger. Fails closed on corruption."""
    total = 0.0
    d = pathlib.Path(budget_root) / "ledger"
    if not d.is_dir():
        return total
    try:
        os.stat(d)
    except OSError:
        pass
    for f in sorted(d.glob("*.jsonl")):
        try:
            with open(f, encoding="utf-8") as fh:
                for lineno, line in enumerate(fh, 1):
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("ledger row is not a JSON object")
                    cost = float(row.get("cost_usd", 0.0))
                    if not math.isfinite(cost) or cost < 0.0:
                        raise ValueError(f"invalid cost_usd {cost!r}")
                    total += cost
        except (OSError, UnicodeDecodeError, ValueError, TypeError) as e:
            print(f"FATAL corrupt ledger {f}: {e}", flush=True)
            raise SystemExit(EXIT_FATAL_API)
    return total


class FakeClient:
    """Stands in for the API in dry runs: no network, no key, no cost. It always answers with
    the same action, so an episode normally runs to its step limit."""

    class _Messages:
        def create(self, **kw):
            text = "".join(b["text"] for b in kw["messages"][0]["content"])
            n = len(text) // 4

            class _Block:
                type = "text"
                text = "[0.0, 0.6, 0.2, 0.0]"

            class _Usage:
                input_tokens = 8
                cache_creation_input_tokens = min(n, 300)
                cache_read_input_tokens = max(n - 300, 0)
                output_tokens = 12

            class _Resp:
                content = [_Block()]
                usage = _Usage()
                stop_reason = "end_turn"
                stop_details = None
                model = kw["model"]
                _request_id = "req_fake"

            return _Resp()

    messages = _Messages()


class ClaudeCaller:
    """Replacement for run_vllm_meta.call_vllm_messages with the same signature and return."""

    def __init__(self, client, model, effort, budget_root, budget_usd, fake, max_retries=3):
        self.client = client
        self.model = model
        self.effort = effort
        self.budget_root = pathlib.Path(budget_root)
        self.budget_usd = float(budget_usd)
        self.fake = fake
        self.max_retries = int(max_retries)
        self.episode_rows = []
        (self.budget_root / "ledger").mkdir(parents=True, exist_ok=True)
        job_id = os.environ.get("SLURM_JOB_ID", "local")
        self.ledger_path = self.budget_root / "ledger" / f"{socket.gethostname()}-j{job_id}-{os.getpid()}.jsonl"
        self.episode_tag = None
        self.consecutive_failures = 0
        self.total_failures = 0
        self.uncached_streak = 0

    def spent(self):
        return ledger_total(self.budget_root)

    def check_budget(self):
        spent = self.spent()
        if not math.isfinite(spent) or spent >= self.budget_usd:
            print(f"BUDGET_REACHED spent={spent:.2f} limit={self.budget_usd:.2f}; stopping", flush=True)
            raise SystemExit(EXIT_BUDGET)
        return spent

    def _retry_sleep(self, attempt, err):
        delay = min(2 ** attempt, 16.0)
        resp = getattr(err, "response", None)
        headers = getattr(resp, "headers", None)
        if headers:
            ra = headers.get("retry-after") or headers.get("Retry-After")
            if ra is not None:
                try:
                    val = float(ra)
                    if math.isfinite(val) and val > 0:
                        delay = min(val, 30.0)
                except (ValueError, TypeError):
                    pass
        time.sleep(delay)

    def _create(self, request):
        """One real API call with bounded retries on transient rate-limit/5xx/connect errors only."""
        import anthropic

        for attempt in range(self.max_retries + 1):
            try:
                return self.client.messages.create(**request)
            except anthropic.AuthenticationError as e:
                print(f"FATAL authentication error: {e.message}", flush=True)
                raise SystemExit(EXIT_FATAL_API)
            except anthropic.PermissionDeniedError as e:
                print(f"FATAL permission error: {e.message}", flush=True)
                raise SystemExit(EXIT_FATAL_API)
            except anthropic.NotFoundError as e:
                print(f"FATAL model or endpoint not found: {e.message}", flush=True)
                raise SystemExit(EXIT_FATAL_API)
            except anthropic.BadRequestError as e:
                if "prompt is too long" in (e.message or "").lower():
                    raise EpisodeFailed(f"request exceeded context window: {e.message}")
                print(f"FATAL bad request: {e.message}", flush=True)
                raise SystemExit(EXIT_FATAL_API)
            except anthropic.APITimeoutError as e:
                raise EpisodeFailed(f"API timeout (not retried to avoid unlogged billing): {e}")
            except anthropic.RateLimitError as e:
                if attempt < self.max_retries:
                    self._retry_sleep(attempt, e)
                    continue
                raise EpisodeFailed(f"rate limited after {attempt + 1} attempts: {e.message}")
            except anthropic.APIStatusError as e:
                if e.status_code == 402:
                    print(f"FATAL billing error: {e.message}", flush=True)
                    raise SystemExit(EXIT_FATAL_API)
                if (e.status_code >= 500 or e.status_code == 529) and attempt < self.max_retries:
                    self._retry_sleep(attempt, e)
                    continue
                raise EpisodeFailed(f"API error {e.status_code} after {attempt + 1} attempts: {e.message}")
            except anthropic.APIConnectionError as e:
                if attempt < self.max_retries:
                    self._retry_sleep(attempt, e)
                    continue
                raise EpisodeFailed(f"connection error after {attempt + 1} attempts: {e}")
            except anthropic.APIError as e:
                raise EpisodeFailed(f"API error: {e}")

    def __call__(self, base_url, model_tag, messages, max_tokens=256, max_retries=5):
        if len(messages) != 2 or messages[0]["role"] != "system" or messages[1]["role"] != "user":
            raise SystemExit("run_claude_meta.py supports the 'team' prompt only (system + one user turn)")
        request = dict(
            model=model_tag,
            max_tokens=max_tokens,
            system=messages[0]["content"],
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
            messages=[{"role": "user", "content": build_content(messages[1]["content"])}],
        )
        self.check_budget()
        if self.fake:
            resp = self.client.messages.create(**request)
        else:
            resp = self._create(request)

        u = resp.usage
        usage = dict(
            input_tokens=int(u.input_tokens or 0),
            cache_creation_input_tokens=int(u.cache_creation_input_tokens or 0),
            cache_read_input_tokens=int(u.cache_read_input_tokens or 0),
            output_tokens=int(u.output_tokens or 0),
        )
        stop_reason = getattr(resp, "stop_reason", None)
        refused = stop_reason == "refusal"
        details = getattr(resp, "stop_details", None)
        row = dict(
            time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            episode=self.episode_tag,
            model=model_tag,
            served_model=getattr(resp, "model", None),
            request_id=getattr(resp, "_request_id", None),
            stop_reason=stop_reason,
            refusal_category=getattr(details, "category", None) if refused else None,
            visible_chars=0,
            cost_usd=0.0 if self.fake else round(call_cost_usd(model_tag, usage), 8),
            fake=self.fake,
            **usage,
        )
        text = "" if refused else "".join(b.text for b in resp.content if b.type == "text").strip()
        row["visible_chars"] = len(text)
        with open(self.ledger_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.episode_rows.append(row)
        ptok = usage["input_tokens"] + usage["cache_creation_input_tokens"] + usage["cache_read_input_tokens"]
        if not self.fake:
            if usage["cache_read_input_tokens"] > 0:
                self.uncached_streak = 0
            elif ptok >= UNCACHED_WARN_PTOK:
                self.uncached_streak += 1
                if self.uncached_streak >= MAX_CONSECUTIVE_UNCACHED_CALLS:
                    print(
                        f"FATAL prompt cache not hitting ({self.uncached_streak} consecutive calls "
                        f"with ptok>={UNCACHED_WARN_PTOK} and 0 cache read) on {self.episode_tag}",
                        flush=True,
                    )
                    raise SystemExit(EXIT_FATAL_API)
        return text, ptok, usage["output_tokens"]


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
        caller.check_budget()
        caller.episode_rows = []
        caller.uncached_streak = 0
        caller.episode_tag = f"{pathlib.Path(args.runs_root).name}/{level}/{env_name}/seed{seed}"
        try:
            out = inner(env, env_name, run_dir, seed, run_idx, args, prog, prog_path, prog_sha, level)
            caller.consecutive_failures = 0
            return out
        except EpisodeFailed as e:
            caller.consecutive_failures += 1
            caller.total_failures += 1
            print(f"EPISODE_FAILED {caller.episode_tag}: {e} "
                  f"({caller.consecutive_failures} in a row, {caller.total_failures} total)", flush=True)
            if (caller.consecutive_failures >= MAX_CONSECUTIVE_FAILED_EPISODES
                    or caller.total_failures >= MAX_TOTAL_FAILED_EPISODES):
                print("too many failed episodes; stopping", flush=True)
                raise SystemExit(EXIT_TOO_MANY_FAILURES)
            time.sleep(0 if caller.fake else 60)
            return 0.0, False, 0, 0, 0, 0.0
        finally:
            rows = caller.episode_rows
            totals = {k: sum(r[k] for r in rows) for k in (
                "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")}
            stops = {}
            for r in rows:
                stops[r["stop_reason"]] = stops.get(r["stop_reason"], 0) + 1
            if run_dir.is_dir():
                (run_dir / "cost.json").write_text(json.dumps(dict(
                    calls=len(rows), cost_usd=round(sum(r["cost_usd"] for r in rows), 6),
                    stop_reasons=stops, fake=caller.fake, **totals), indent=2), encoding="utf-8")
            meta_path = run_dir / "meta.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta["backend"] = "anthropic-fake" if caller.fake else "anthropic"
                meta["temperature"] = None
                meta["claude"] = settings
                meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return run_episode


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--env_names", nargs="+", required=True)
    ap.add_argument("--levels", nargs="+", default=["facts"], choices=["none", "original", "action", "direction", "facts"])
    ap.add_argument("--seeds", required=True, help="comma-separated explicit seeds")
    ap.add_argument("--feedback_program", default="feedback_mw.py")
    ap.add_argument("--runs_root", required=True)
    ap.add_argument("--model", default="claude-opus-5-5", choices=sorted(PRICES))
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--claude_max_tokens", type=int, default=8192)
    ap.add_argument("--max_steps", type=int, default=30)
    ap.add_argument("--budget_root", required=True, help="folder whose ledger/ holds every call's cost")
    ap.add_argument("--budget_usd", type=float, required=True)
    ap.add_argument("--code_commit", default=None)
    ap.add_argument("--registered_evaluator", default="run_vllm_meta.py")
    ap.add_argument("--sdk_max_retries", type=int, default=3)
    ap.add_argument("--fake_client", action="store_true", help="dry run: no network, no key, no cost")
    args = ap.parse_args()

    if resource is not None:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

    if not math.isfinite(args.budget_usd) or args.budget_usd <= 0:
        raise SystemExit("--budget_usd must be a positive finite number")
    if not args.fake_client and args.budget_usd > 195.0:
        raise SystemExit("--budget_usd cannot exceed 195.0 for a real run (200 USD ceiling)")
    if args.max_steps <= 0 or args.claude_max_tokens <= 0 or args.sdk_max_retries < 0:
        raise SystemExit("--max_steps, --claude_max_tokens must be > 0 and --sdk_max_retries >= 0")

    runs_parts = pathlib.Path(args.runs_root).resolve().parts
    if args.fake_client and not any("dryrun" in part for part in runs_parts):
        raise SystemExit("--fake_client is only allowed for a runs_root path containing 'dryrun'")
    if not args.fake_client and any("dryrun" in part for part in runs_parts):
        raise SystemExit("a runs_root path containing 'dryrun' needs --fake_client")

    base = load_registered(args.registered_evaluator)

    if args.fake_client:
        client, sdk_version = FakeClient(), None
    else:
        import anthropic

        try:
            import httpx2 as _httpx
        except ImportError:  # fallback for older SDKs
            import httpx as _httpx

        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("ANTHROPIC_API_KEY is not set in the environment")
        client = anthropic.Anthropic(
            base_url=API_BASE_URL,
            max_retries=0,
            http_client=anthropic.DefaultHttpxClient(
                trust_env=False,
                timeout=_httpx.Timeout(600.0, connect=5.0),
            ),
        )
        sdk_version = anthropic.__version__

    settings = dict(
        model=args.model, effort=args.effort, thinking="adaptive (cannot be disabled on this model)",
        max_tokens=args.claude_max_tokens, sampling_parameters="none sent (rejected by the API on this model)",
        fallbacks="none", prompt_caching="ephemeral 5m; breakpoints after the instruction and the last recorded step",
        prompt_blocks="registered prompt text split at recorded steps; concatenation is byte-identical",
        sdk="anthropic " + str(sdk_version), sdk_max_retries=args.sdk_max_retries,
        registered_evaluator_sha12=REGISTERED_SHA12, wrapper_sha12=file_sha12(__file__),
        prices_usd_per_mtok=PRICES[args.model], budget_usd=args.budget_usd,
    )
    caller = ClaudeCaller(
        client, args.model, args.effort, args.budget_root, args.budget_usd, args.fake_client,
        max_retries=args.sdk_max_retries,
    )
    print(f"spent so far under {args.budget_root}: {caller.check_budget():.2f} USD of {args.budget_usd:.2f}", flush=True)

    base.call_vllm_messages = caller
    base.run_episode = wrap_run_episode(base, caller, settings)

    argv = ["run_vllm_meta.py", "--env_names", *args.env_names, "--levels", *args.levels,
            "--eval_style", "team", "--seeds", args.seeds, "--max_steps", str(args.max_steps),
            "--history_len", "all", "--max_tokens", str(args.claude_max_tokens),
            "--feedback_program", args.feedback_program, "--instruction", "program",
            "--runs_root", args.runs_root, "--base_url", API_BASE_URL, "--model", args.model]
    if args.code_commit:
        argv += ["--code_commit", args.code_commit]
    sys.argv = argv
    t0 = time.time()
    try:
        base.main()
    finally:
        print(f"wrapper done in {time.time() - t0:.0f}s; spent under {args.budget_root}: {caller.spent():.2f} USD", flush=True)


if __name__ == "__main__":
    main()
