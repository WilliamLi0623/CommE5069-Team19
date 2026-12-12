"""The evaluator with and without --parse_arithmetic, on a fake environment and a fake model.

llfbench, mw_env and the vLLM server are replaced by small stand-ins, so this needs no
MetaWorld and no GPU. Run from scripts/learned-feedback-eval:
    python -m pytest tests/test_run_vllm_meta_flag.py
"""
import importlib
import json
import pathlib
import sys
import types

import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

REPLIES = [
    "[0.006, 0.58, 0.14 - 0.05, 0.0]",   # the misread form
    "[0.1, 0.2, 0.3, 1]",                # plain
    "I do not know.",                    # invalid, hand held in place
    "Action: [0.1, 0.2, 0.3 m, 1]",      # outside the grammar
]


class FakeEnv:
    def __init__(self):
        self.actions = []

    def _obs(self):
        return {"instruction": "Reach the goal.", "feedback": "fb",
                "observation": json.dumps({"hand_pos": "[0.0 0.6 0.2]"})}

    def step(self, action):
        self.actions.append(action)
        return self._obs(), 0.5, False, False, {"success": False}

    def close(self):
        pass


@pytest.fixture
def runner(monkeypatch):
    env = FakeEnv()
    fake_llf = types.ModuleType("llfbench")
    fake_mw = types.ModuleType("mw_env")
    fake_mw.make = lambda name, visual=False, text=True: env
    fake_mw.reset = lambda e, seed: (e._obs(), {"success": False})
    monkeypatch.setitem(sys.modules, "llfbench", fake_llf)
    monkeypatch.setitem(sys.modules, "mw_env", fake_mw)
    sys.modules.pop("run_vllm_meta", None)
    mod = importlib.import_module("run_vllm_meta")
    replies = iter(REPLIES)
    monkeypatch.setattr(mod, "call_vllm_messages", lambda *a, **k: (next(replies), 10, 5))
    yield mod, env
    sys.modules.pop("run_vllm_meta", None)


def run(mod, monkeypatch, tmp_path, extra):
    argv = ["run_vllm_meta.py", "--env_names", "reach", "--levels", "none", "--seeds", "201",
            "--max_steps", str(len(REPLIES)), "--runs_root", str(tmp_path), "--base_url", "http://x/v1",
            "--model", "fake"] + extra
    monkeypatch.setattr(sys, "argv", argv)
    mod.main()
    run_dir = tmp_path / "none" / "llf-metaworld-reach-v2" / "run_01"
    meta = json.loads((run_dir / "meta.json").read_text())
    steps = [json.loads(l) for l in (run_dir / "steps.jsonl").read_text().splitlines()]
    return meta, steps


def test_flag_off_keeps_the_registered_parse_and_adds_no_key(runner, monkeypatch, tmp_path):
    mod, env = runner
    meta, steps = run(mod, monkeypatch, tmp_path, [])
    assert "parse_arithmetic" not in meta
    assert all("parse_changed" not in s for s in steps)
    assert env.actions[0] == "[0.006, 0.58, 0.14, 0.05]"
    assert [s["invalid"] for s in steps[1:]] == [False, False, True, False]


def test_flag_on_evaluates_the_expression_and_records_it(runner, monkeypatch, tmp_path):
    mod, env = runner
    meta, steps = run(mod, monkeypatch, tmp_path, ["--parse_arithmetic"])
    assert meta["parse_arithmetic"] is True
    assert env.actions[0] == "[0.006, 0.58, 0.09, 0.0]"
    assert "parse_changed" not in steps[0]                     # the reset record holds no reply
    assert [s["parse_changed"] for s in steps[1:]] == [True, False, False, False]
    assert [s["invalid"] for s in steps[1:]] == [False, False, True, False]
    assert env.actions[1] == "[0.1, 0.2, 0.3, 1.0]"
    assert env.actions[3] == "[0.1, 0.2, 0.3, 1.0]"            # 'm' is outside the grammar
