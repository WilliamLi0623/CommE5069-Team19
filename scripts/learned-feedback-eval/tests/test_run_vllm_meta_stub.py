"""Offline test of the evaluator loop of run_vllm_meta.py (main and run_episode) with a fake environment and a
scripted model. Run with pytest, or: python tests/test_run_vllm_meta_stub.py (no pytest needed).

requests, llfbench and mw_env need a simulator or a server; a stub module is put into sys.modules only for the
ones that cannot be imported here. Nothing is written outside temporary folders and no network is used.
"""
import argparse
import contextlib
import hashlib
import importlib
import io
import json
import os
import pathlib
import sys
import tempfile
import types
from unittest import mock

sys.dont_write_bytecode = True
EVAL_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL_DIR))

for _name in ("requests", "llfbench", "mw_env"):
    try:
        importlib.import_module(_name)
    except ImportError:
        sys.modules[_name] = types.ModuleType(_name)
_mw = sys.modules["mw_env"]
for _fn in ("reset", "make"):
    if not hasattr(_mw, _fn):
        setattr(_mw, _fn, lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stub mw_env")))

import action_parser  # noqa: E402
import run_vllm_meta as rvm  # noqa: E402

MAX_TOKENS = 256
HAND = "0.1 0.2 0.3"

# Key sets written by the registered evaluator, read from
# git show e094316:scripts/learned-feedback-eval/run_vllm_meta.py (run_episode: the dict of meta.json, the dict of
# log_step at t=0, the dict of log_step in the loop, the dict of summary.json).
META_KEYS = {
    "env", "run", "seed", "model", "max_steps", "history_len", "image_len", "backend", "base_url", "eval_style",
    "temperature", "max_tokens", "feedback_mode", "feedback_level", "feedback_program", "feedback_program_sha",
    "invalid_fallback", "system_prompt", "first_instruction", "instruction_source", "env_instruction", "code_commit",
    "start_time",
}
STEP0_KEYS = {
    "t", "prompt", "raw_reply", "action", "invalid", "reward", "terminated", "truncated", "info", "feedback",
    "feedback_original", "observation",
}
STEP_KEYS = STEP0_KEYS | {"prompt_tokens", "completion_tokens", "latency_s"}
SUMMARY_KEYS = {
    "run", "seed", "total_reward", "steps", "success", "invalid_replies", "prompt_tokens", "completion_tokens",
    "llm_latency_s", "wall_s", "finished_normally", "end_time",
}

# (name, reply, completion_tokens, registered action, corrected action or None, parse_changed)
CASES = [
    ("A", "**Step 3** [0.1, 0.2, 0.3, 1.0]", 40, "[1.0, 0.1, 0.2, 0.3]", "[0.1, 0.2, 0.3, 1.0]", True),
    ("B", "Action: [0.1, 0.2, 0.3, 1.0]", 30, "[0.1, 0.2, 0.3, 1.0]", "[0.1, 0.2, 0.3, 1.0]", False),
    ("C", "In step 2 I move to [0.5, 0.5, 0.5, 0.0] since the hand is far", 50,
     "[1.0, 0.5, 0.5, 0.5]", "[0.5, 0.5, 0.5, 0.0]", True),
    ("D", "In step 2 I move to [0.5, 0.5, 0.5, 0.0] since the hand is far", MAX_TOKENS,
     "[1.0, 0.5, 0.5, 0.5]", None, True),
    ("E", "Action: [0.2, 0.4*0.5, 1/4, 0.5+0.5]", 30, "[0.2, 0.4, 0.5, 1.0]", "[0.2, 0.2, 0.25, 1.0]", True),
    ("F", "Let me think about the position of the hand and then", MAX_TOKENS, None, None, False),
    ("G", "Step 7 move:\n[0.3, -0.3, 0.3, 0.0]\nthanks", 20, "[1.0, 0.3, -0.3, 0.3]", "[0.3, -0.3, 0.3, 0.0]", True),
    # the two parsers agree below the limit; at the limit the corrected parse is invalid, so parse_changed is true
    # only if it is computed with the same cut as the executed parse
    ("H", "[0.6, 0.6, 0.6, 1.0] then I", MAX_TOKENS, "[0.6, 0.6, 0.6, 1.0]", None, True),
]
# Executed actions: an invalid reply holds the hand at HAND with the gripper of the previous executed action.
EXEC_OFF = ["[1.0, 0.1, 0.2, 0.3]", "[0.1, 0.2, 0.3, 1.0]", "[1.0, 0.5, 0.5, 0.5]", "[1.0, 0.5, 0.5, 0.5]",
            "[0.2, 0.4, 0.5, 1.0]", "[0.1, 0.2, 0.3, 1.0]", "[1.0, 0.3, -0.3, 0.3]", "[0.6, 0.6, 0.6, 1.0]"]
EXEC_ON = ["[0.1, 0.2, 0.3, 1.0]", "[0.1, 0.2, 0.3, 1.0]", "[0.5, 0.5, 0.5, 0.0]", "[0.1, 0.2, 0.3, 0.0]",
           "[0.2, 0.2, 0.25, 1.0]", "[0.1, 0.2, 0.3, 1.0]", "[0.3, -0.3, 0.3, 0.0]", "[0.1, 0.2, 0.3, 0.0]"]
INVALID_OFF = [False, False, False, False, False, True, False, False]
INVALID_ON = [False, False, False, True, False, True, False, True]


class FakeEnv:
    def __init__(self):
        self.actions = []

    def step(self, action):
        self.actions.append(action)
        n = len(self.actions)
        obs = {"observation": {"hand_pos": HAND}, "feedback": f"feedback {n}", "instruction": "Move the hand."}
        return obs, 0.5, False, False, {"success": False}

    def close(self):
        pass


class Stop(Exception):
    pass


def _sha12(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:12]


def run_main(root, parse_flag, env_value=None, extra=None):
    """main() on the fake environment and the scripted replies; returns (env, run dir, captured stdout)."""
    env = FakeEnv()
    replies = iter([(c[1], 100, c[2]) for c in CASES])
    sent = []

    def fake_call(base_url, model_tag, messages, max_tokens=256, max_retries=5):
        sent.append(messages)
        return next(replies)

    def fake_reset(e, seed):
        return {"observation": {"hand_pos": HAND}, "feedback": "feedback 0", "instruction": "Move the hand."}, {}

    argv = ["run_vllm_meta.py", "--env_names", "fake-task", "--levels", "original", "--n_runs", "1",
            "--max_steps", str(len(CASES)), "--runs_root", str(root), "--base_url", "http://none/v1",
            "--model", "fake-model", "--max_tokens", str(MAX_TOKENS)] + (extra or [])
    if parse_flag:
        argv.append("--parse_corrected")
    environ = {} if env_value is None else {"PARSE_CORRECTED": env_value}
    out = io.StringIO()
    with contextlib.ExitStack() as st:
        st.enter_context(mock.patch.object(sys, "argv", argv))
        st.enter_context(mock.patch.dict(os.environ, environ))
        if env_value is None:
            os.environ.pop("PARSE_CORRECTED", None)
        st.enter_context(mock.patch.object(rvm, "call_vllm_messages", fake_call))
        st.enter_context(mock.patch.object(rvm.mw_env, "reset", fake_reset))
        st.enter_context(mock.patch.object(rvm.mw_env, "make", lambda *a, **k: env))
        st.enter_context(contextlib.redirect_stdout(out))
        rvm.main()
    run_dir = pathlib.Path(root) / "original" / "llf-metaworld-fake-task-v2" / "run_01"
    return env, run_dir, out.getvalue(), sent


def load_run(run_dir):
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    steps = [json.loads(l) for l in (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    return meta, steps, summary


def test_flag_off_writes_registered_output():
    with tempfile.TemporaryDirectory() as d:
        env, run_dir, out, _ = run_main(d, False)
        meta, steps, summary = load_run(run_dir)
        assert "parse_corrected=1" not in out
    assert set(meta) == META_KEYS
    assert set(summary) == SUMMARY_KEYS
    assert set(steps[0]) == STEP0_KEYS
    for rec in steps[1:]:
        assert set(rec) == STEP_KEYS
        assert "parse_changed" not in rec
    assert env.actions == EXEC_OFF
    assert [r["action"] for r in steps[1:]] == EXEC_OFF
    assert [r["invalid"] for r in steps[1:]] == INVALID_OFF
    assert summary["invalid_replies"] == sum(INVALID_OFF)
    assert CASES[0][3] == "[1.0, 0.1, 0.2, 0.3]"
    for c, a in zip(CASES, EXEC_OFF):
        if c[3] is not None:
            assert a == c[3]


def test_flag_on_executes_corrected_parse():
    with tempfile.TemporaryDirectory() as d:
        env, run_dir, out, _ = run_main(d, True)
        meta, steps, summary = load_run(run_dir)
    assert meta["parse_corrected"] is True
    assert meta["evaluator_sha"] == _sha12(rvm.__file__)
    assert meta["parser_sha"] == _sha12(action_parser.__file__)
    assert set(meta) == META_KEYS | {"parse_corrected", "evaluator_sha", "parser_sha"}
    assert set(summary) == SUMMARY_KEYS
    assert set(steps[0]) == STEP0_KEYS
    assert "parse_changed" not in steps[0]
    for rec in steps[1:]:
        assert set(rec) == STEP_KEYS | {"parse_changed"}
        assert isinstance(rec["parse_changed"], bool)
    assert env.actions == EXEC_ON
    assert [r["action"] for r in steps[1:]] == EXEC_ON
    assert [r["invalid"] for r in steps[1:]] == INVALID_ON
    assert summary["invalid_replies"] == 3
    assert [r["parse_changed"] for r in steps[1:]] == [c[5] for c in CASES]
    # the same replies, same completion_tokens: the two parsers differ exactly where parse_changed is true
    for c, rec in zip(CASES, steps[1:]):
        reg = action_parser.parse_action(c[1])
        cor = action_parser.parse_action(c[1], corrected=True, cut=c[2] >= MAX_TOKENS)
        assert reg == c[3] and cor == c[4]
        assert rec["parse_changed"] == (reg != cor)
        assert rec["completion_tokens"] == c[2]
    # quoted list inside a sentence: read below the limit (C), invalid at the limit (D)
    assert steps[3]["action"] == "[0.5, 0.5, 0.5, 0.0]" and not steps[3]["invalid"]
    assert steps[4]["invalid"] and steps[4]["action"] == "[0.1, 0.2, 0.3, 0.0]"
    # cut off without any list
    assert steps[6]["invalid"] and steps[6]["action"] == "[0.1, 0.2, 0.3, 1.0]"
    # a list followed by text at the limit: registered and corrected-without-cut agree, the executed parse is invalid
    assert action_parser.parse_action(CASES[7][1], corrected=True) == CASES[7][3]
    assert steps[8]["invalid"] and steps[8]["parse_changed"] is True


def test_next_prompt_carries_executed_action():
    for flag, executed, invalid in ((False, EXEC_OFF, INVALID_OFF), (True, EXEC_ON, INVALID_ON)):
        with tempfile.TemporaryDirectory() as d:
            env, run_dir, _, sent = run_main(d, flag)
            _, steps, _ = load_run(run_dir)
        assert env.actions == executed
        for k in range(1, len(CASES)):
            prompt = steps[k + 1]["prompt"]
            assert f"[Step {k}]\nYour action: {executed[k - 1]}" in prompt
            assert ("(invalid reply, hand held in place)" in prompt.split(f"[Step {k}]")[1].split("\n")[1]) \
                == invalid[k - 1]
            # the message sent to the model is the recorded prompt
            assert sent[k][-1]["content"] == steps[k + 1]["prompt"]
        # the raw reply of a step is never what the next prompt shows as the action
        assert "**Step 3** [0.1, 0.2, 0.3, 1.0]" not in steps[2]["prompt"]


class _Captured(Exception):
    pass


def parsed_default(env_value, extra=()):
    """The value of args.parse_corrected after the argument parser of main(), without running main() further."""
    real = argparse.ArgumentParser.parse_args

    def capture(self, *a, **k):
        raise _Captured(real(self, *a, **k))

    argv = ["run_vllm_meta.py", "--env_names", "t", "--runs_root", "r", "--base_url", "u", "--model", "m"]
    argv += list(extra)
    environ = {} if env_value is None else {"PARSE_CORRECTED": env_value}
    with mock.patch.object(sys, "argv", argv), mock.patch.dict(os.environ, environ), \
            mock.patch.object(argparse.ArgumentParser, "parse_args", capture):
        if env_value is None:
            os.environ.pop("PARSE_CORRECTED", None)
        try:
            rvm.main()
        except _Captured as e:
            return e.args[0].parse_corrected
    raise AssertionError("main() did not reach parse_args")


def test_default_follows_environment_variable():
    before = os.environ.get("PARSE_CORRECTED")
    parse_args_before = argparse.ArgumentParser.parse_args
    assert parsed_default(None) is False
    assert parsed_default("1") is True
    for v in ("0", "true", " 1", "", "11"):
        assert parsed_default(v) is False, v
    assert parsed_default(None, ["--parse_corrected"]) is True
    assert parsed_default("0", ["--parse_corrected"]) is True
    assert parsed_default("1", ["--parse_corrected"]) is True
    # nothing leaked from the patches
    assert os.environ.get("PARSE_CORRECTED") == before
    assert argparse.ArgumentParser.parse_args is parse_args_before


def test_main_prints_sha_line_when_flag_on():
    with tempfile.TemporaryDirectory() as d:
        _, _, out, _ = run_main(d, True)
    lines = [l for l in out.splitlines() if l.startswith("parse_corrected=1 evaluator_sha=")]
    assert len(lines) == 1
    assert lines[0] == (f"parse_corrected=1 evaluator_sha={_sha12(rvm.__file__)} "
                        f"parser_sha={_sha12(action_parser.__file__)}")
    with tempfile.TemporaryDirectory() as d:
        env, run_dir, out, _ = run_main(d, False, env_value="1")  # the environment variable alone also turns it on
        assert any(l.startswith("parse_corrected=1 evaluator_sha=") for l in out.splitlines())
        _, steps, _ = load_run(run_dir)
        assert env.actions == EXEC_ON                         # the path the jobs use: no command-line flag
        assert [r["parse_changed"] for r in steps[1:]] == [c[5] for c in CASES]
        assert json.loads((pathlib.Path(d) / "original" / "llf-metaworld-fake-task-v2" / "run_01" /
                           "meta.json").read_text(encoding="utf-8"))["parse_corrected"] is True
    with tempfile.TemporaryDirectory() as d:
        _, _, out, _ = run_main(d, False)
        assert "parse_corrected" not in out


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} of {len(tests)} passed")
    sys.exit(1 if failed else 0)
