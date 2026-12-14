"""Tests of run_claude_meta.py that need no network, no API key, no SDK and no simulator."""
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
EVAL_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL_DIR))

import run_claude_meta as rc  # noqa: E402


def record(t, action=True):
    lines = [f"[Step {t}]"]
    if t > 0 and action:
        lines += [f"Your action: [0.{t}, 0.6, 0.2, 0.0]", "Reward: 0.123"]
    lines += [f"Feedback: Stage 1/2 - position: step {t}.\nThe hand is -0.04 in x.\nSteps left: {30 - t}.",
              'Observation: {"hand_pos": "[0.006 0.6   0.194]"}']
    return "\n".join(lines)


def prompt(n_records):
    text = "Task instruction: Press the handle down.\n\nIt has two lines."
    text += "\n\n" + "\n\n".join(record(t) for t in range(n_records))
    return text + "\n\nAction:"


class Resp:
    def __init__(self, text="[0.1, 0.6, 0.2, 0.0]", stop_reason="end_turn", usage=(10, 200, 3000, 50)):
        class Block:
            type = "text"

        class Think:
            type = "thinking"
            thinking = ""

        b = Block()
        b.text = text
        self.content = [Think(), b]

        class Usage:
            input_tokens, cache_creation_input_tokens, cache_read_input_tokens, output_tokens = usage

        self.usage = Usage()
        self.stop_reason = stop_reason
        self.stop_details = type("D", (), {"category": "cyber", "explanation": "x"})() if stop_reason == "refusal" else None
        self.model = "claude-opus-5-5"
        self._request_id = "req_test"


class Client:
    def __init__(self, resp):
        self.resp = resp
        self.requests = []
        outer = self

        class Messages:
            def create(self, **kw):
                outer.requests.append(kw)
                return outer.resp

        self.messages = Messages()


def caller(tmp, resp=None, budget=10.0, fake=True):
    return rc.ClaudeCaller(Client(resp or Resp()), "claude-opus-5-5", "medium", tmp, budget, fake)


MESSAGES = [{"role": "system", "content": "SYS"}, {"role": "user", "content": prompt(3)}]


class SplitTest(unittest.TestCase):
    def test_blocks_concatenate_to_the_prompt(self):
        for n in (1, 2, 7, 31):
            p = prompt(n)
            blocks = rc.split_prompt(p)
            self.assertEqual("".join(blocks), p)
            self.assertEqual(len(blocks), n + 2)
            self.assertEqual(blocks[-1], "\n\nAction:")
            self.assertTrue(blocks[0].startswith("Task instruction: "))
            for t, b in enumerate(blocks[1:-1]):
                self.assertTrue(b.startswith(f"\n\n[Step {t}]\n"))

    def test_earlier_blocks_are_a_prefix_of_later_prompts(self):
        a, b = rc.split_prompt(prompt(4)), rc.split_prompt(prompt(5))
        self.assertEqual(a[:-1], b[:len(a) - 1])

    def test_blank_line_inside_the_instruction_does_not_split(self):
        self.assertEqual(len(rc.split_prompt(prompt(1))), 3)

    def test_refuses_what_it_cannot_split(self):
        with self.assertRaises(ValueError):
            rc.split_prompt("Task instruction: x\n\n[Step 0]\nObservation: y")
        with self.assertRaises(ValueError):
            rc.split_prompt("Task instruction: x\n\nAction:")

    def test_cache_breakpoints(self):
        content = rc.build_content(prompt(5))
        marked = [i for i, c in enumerate(content) if "cache_control" in c]
        self.assertEqual(marked, [0, len(content) - 2])
        self.assertNotIn("cache_control", content[-1])
        self.assertEqual("".join(c["text"] for c in content), prompt(5))
        first = rc.build_content(prompt(1))
        self.assertEqual([i for i, c in enumerate(first) if "cache_control" in c], [0, 1])


class CostTest(unittest.TestCase):
    def test_price_arithmetic(self):
        usage = dict(input_tokens=1_000_000, cache_creation_input_tokens=1_000_000,
                     cache_read_input_tokens=1_000_000, output_tokens=1_000_000)
        self.assertAlmostEqual(rc.call_cost_usd("claude-opus-5-5", usage), 4.0 + 5.0 + 0.2 + 20.0)

    def test_ledger_total_reads_every_file_and_fails_closed_on_bad_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = pathlib.Path(tmp) / "ledger"
            d.mkdir()
            (d / "a.jsonl").write_text('{"cost_usd": 1.5}\n\n{"cost_usd": 0.25}\n', encoding="utf-8")
            (d / "b.jsonl").write_text('{"cost_usd": 2}\n{"other": 1}\n', encoding="utf-8")
            self.assertAlmostEqual(rc.ledger_total(tmp), 3.75)
            self.assertEqual(rc.ledger_total(pathlib.Path(tmp) / "missing"), 0.0)
            (d / "bad.jsonl").write_text("not json\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as e:
                rc.ledger_total(tmp)
            self.assertEqual(e.exception.code, rc.EXIT_FATAL_API)
            (d / "bad.jsonl").write_text('{"cost_usd": NaN}\n', encoding="utf-8")
            with self.assertRaises(SystemExit) as e2:
                rc.ledger_total(tmp)
            self.assertEqual(e2.exception.code, rc.EXIT_FATAL_API)


class CallerTest(unittest.TestCase):
    def test_request_and_return(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = caller(tmp)
            text, ptok, ctok = c("ignored", "claude-opus-5-5", MESSAGES, max_tokens=8192)
            self.assertEqual((text, ptok, ctok), ("[0.1, 0.6, 0.2, 0.0]", 3210, 50))
            req = c.client.requests[0]
            self.assertEqual(req["model"], "claude-opus-5-5")
            self.assertEqual(req["system"], "SYS")
            self.assertEqual(req["thinking"], {"type": "adaptive"})
            self.assertEqual(req["output_config"], {"effort": "medium"})
            self.assertEqual(req["max_tokens"], 8192)
            for banned in ("temperature", "top_p", "top_k", "fallbacks", "betas"):
                self.assertNotIn(banned, req)
            self.assertEqual("".join(b["text"] for b in req["messages"][0]["content"]), prompt(3))
            rows = [json.loads(x) for x in c.ledger_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["cost_usd"], 0.0)  # fake calls cost nothing
            self.assertNotIn("api_key", json.dumps(rows[0]).lower())

    def test_real_call_is_costed(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = caller(tmp, fake=False)
            with mock.patch.object(c, "_create", side_effect=lambda request: c.client.messages.create(**request)):
                c("ignored", "claude-opus-5-5", MESSAGES, max_tokens=64)
            row = json.loads(c.ledger_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertAlmostEqual(row["cost_usd"], (10 * 4 + 200 * 5 + 3000 * 0.2 + 50 * 20) / 1e6)
            self.assertAlmostEqual(c.spent(), row["cost_usd"])

    def test_refusal_is_an_empty_reply(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = caller(tmp, resp=Resp(text="I cannot", stop_reason="refusal"))
            text, _, _ = c("ignored", "claude-opus-5-5", MESSAGES)
            self.assertEqual(text, "")
            row = json.loads(c.ledger_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual((row["stop_reason"], row["refusal_category"]), ("refusal", "cyber"))

    def test_only_the_team_prompt_is_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = caller(tmp)
            with self.assertRaises(SystemExit):
                c("ignored", "claude-opus-5-5", MESSAGES + [{"role": "assistant", "content": "x"}])

    def test_budget_stops_before_episode_and_before_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = caller(tmp, budget=1.0)
            self.assertEqual(c.check_budget(), 0.0)
            (pathlib.Path(tmp) / "ledger" / "other.jsonl").write_text('{"cost_usd": 1.0}\n', encoding="utf-8")
            with self.assertRaises(SystemExit) as e:
                c.check_budget()
            self.assertEqual(e.exception.code, rc.EXIT_BUDGET)
            with self.assertRaises(SystemExit) as e2:
                c("ignored", "claude-opus-5-5", MESSAGES)
            self.assertEqual(e2.exception.code, rc.EXIT_BUDGET)

    def test_broken_cache_guard_aborts_after_five_uncached_long_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = caller(tmp, resp=Resp(usage=(10, 2500, 0, 50)), fake=False, )
            with mock.patch.object(c, "_create", side_effect=lambda req: c.client.messages.create(**req)):
                for _ in range(4):
                    c("ignored", "claude-opus-5-5", MESSAGES)
                with self.assertRaises(SystemExit) as e:
                    c("ignored", "claude-opus-5-5", MESSAGES)
                self.assertEqual(e.exception.code, rc.EXIT_FATAL_API)

    def test_create_error_mapping(self):
        class FakeAnthropic:
            class APIError(Exception):
                def __init__(self, msg="err", status_code=500):
                    super().__init__(msg)
                    self.message = msg
                    self.status_code = status_code

            class APIStatusError(APIError):
                pass

            class AuthenticationError(APIStatusError):
                pass

            class PermissionDeniedError(APIStatusError):
                pass

            class NotFoundError(APIStatusError):
                pass

            class BadRequestError(APIStatusError):
                pass

            class RateLimitError(APIStatusError):
                pass

            class APIConnectionError(APIError):
                pass

            class APITimeoutError(APIConnectionError):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            c = caller(tmp, fake=False)
            c.max_retries = 0
            with mock.patch.dict(sys.modules, {"anthropic": FakeAnthropic}):
                for exc in (
                    FakeAnthropic.AuthenticationError("bad key", 401),
                    FakeAnthropic.PermissionDeniedError("denied", 403),
                    FakeAnthropic.NotFoundError("missing", 404),
                    FakeAnthropic.BadRequestError("invalid param", 400),
                    FakeAnthropic.APIStatusError("billing", 402),
                ):
                    with mock.patch.object(c.client.messages, "create", side_effect=exc):
                        with self.assertRaises(SystemExit) as e:
                            c._create({"model": "x"})
                        self.assertEqual(e.exception.code, rc.EXIT_FATAL_API)
                for exc in (
                    FakeAnthropic.BadRequestError("prompt is too long", 400),
                    FakeAnthropic.RateLimitError("429", 429),
                    FakeAnthropic.APIStatusError("503", 503),
                    FakeAnthropic.APITimeoutError("timeout"),
                    FakeAnthropic.APIConnectionError("conn"),
                ):
                    with mock.patch.object(c.client.messages, "create", side_effect=exc):
                        with self.assertRaises(rc.EpisodeFailed):
                            c._create({"model": "x"})


class WrapAndMainTest(unittest.TestCase):
    def test_wrap_run_episode_handles_success_failures_and_missing_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = caller(tmp, fake=True)
            base = mock.Mock()
            settings = {"model": "claude-opus-5-5"}

            def ok_inner(env, env_name, run_dir, seed, run_idx, args, prog, prog_path, prog_sha, level):
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "meta.json").write_text(json.dumps({"seed": seed}), encoding="utf-8")
                c("ignored", "claude-opus-5-5", MESSAGES)
                return 1.0, True, 1, 10, 5, 0.1

            base.run_episode = ok_inner
            wrapped = rc.wrap_run_episode(base, c, settings)
            run_dir = pathlib.Path(tmp) / "ep1"
            args = mock.Mock(runs_root=tmp)
            wrapped(None, "reach-wall", run_dir, 401, 1, args, None, None, "sha", "facts")
            self.assertTrue((run_dir / "cost.json").is_file())
            meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["backend"], "anthropic-fake")
            self.assertIsNone(meta["temperature"])

            def fail_before_mkdir(*a):
                raise RuntimeError("boom")

            base.run_episode = fail_before_mkdir
            wrapped = rc.wrap_run_episode(base, c, settings)
            with self.assertRaises(RuntimeError):
                wrapped(None, "reach-wall", pathlib.Path(tmp) / "never_created", 401, 1, args, None, None, "sha", "facts")

            def fail_api(*a):
                raise rc.EpisodeFailed("503")

            base.run_episode = fail_api
            wrapped = rc.wrap_run_episode(base, c, settings)
            for _ in range(rc.MAX_CONSECUTIVE_FAILED_EPISODES - 1):
                wrapped(None, "reach-wall", run_dir, 401, 1, args, None, None, "sha", "facts")
            with self.assertRaises(SystemExit) as e:
                wrapped(None, "reach-wall", run_dir, 401, 1, args, None, None, "sha", "facts")
            self.assertEqual(e.exception.code, rc.EXIT_TOO_MANY_FAILURES)

    def test_fake_client_and_load_registered_and_main_argv(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = pathlib.Path(tmp) / "reg.py"
            reg.write_text("x = 1\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                rc.load_registered(reg)
            with mock.patch.object(rc, "REGISTERED_SHA12", rc.file_sha12(reg)):
                mod = rc.load_registered(reg)
                self.assertEqual(mod.x, 1)

            seen = {}
            fake_base = mock.Mock()
            fake_base.run_episode = mock.Mock()

            def fake_main():
                seen["argv"] = list(sys.argv)

            fake_base.main = fake_main
            argv = ["run_claude_meta.py", "--env_names", "reach-wall", "--seeds", "401",
                    "--runs_root", str(pathlib.Path(tmp) / "dryrun" / "gen1"),
                    "--budget_root", tmp, "--budget_usd", "5", "--code_commit", "a" * 40, "--fake_client"]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(rc, "load_registered", return_value=fake_base):
                rc.main()
            self.assertIn("--eval_style", seen["argv"])
            self.assertEqual(seen["argv"][seen["argv"].index("--max_tokens") + 1], "8192")
            self.assertEqual(seen["argv"][seen["argv"].index("--code_commit") + 1], "a" * 40)


class MainGuardTest(unittest.TestCase):
    def run_main(self, runs_root, fake, budget="1"):
        argv = ["run_claude_meta.py", "--env_names", "reach-wall", "--seeds", "401", "--runs_root", runs_root,
                "--budget_root", "x", "--budget_usd", budget] + (["--fake_client"] if fake else [])
        with mock.patch.object(sys, "argv", argv), mock.patch.object(rc, "load_registered",
                                                                     side_effect=AssertionError("reached the loader")):
            rc.main()

    def test_fake_needs_a_dryrun_root_and_the_reverse(self):
        with self.assertRaises(SystemExit):
            self.run_main("runs_api/claude-opus-5-5-gen1", fake=True)
        with self.assertRaises(SystemExit):
            self.run_main("runs_api/dryrun-gen1", fake=False)
        with self.assertRaises(SystemExit):
            self.run_main("runs_api/dryrun/gen1", fake=False)
        with self.assertRaises(SystemExit):
            self.run_main("runs_api/dryrun/gen1", fake=True, budget="nan")
        with self.assertRaises(SystemExit):
            self.run_main("runs_api/claude-opus-5-5-gen1", fake=False, budget="250")
        with self.assertRaises(AssertionError):
            self.run_main("runs_api/dryrun-gen1", fake=True)
        with self.assertRaises(AssertionError):
            self.run_main("runs_api/dryrun/gen1", fake=True)


if __name__ == "__main__":
    unittest.main()
