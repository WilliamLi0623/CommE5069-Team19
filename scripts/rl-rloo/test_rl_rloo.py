"""Unit & synthetic smoke tests for MT3 / MT10 GRPO & RLOO training pipeline."""
from __future__ import annotations

import json
import pathlib
import tempfile
from types import SimpleNamespace
import unittest

import torch
import torch.nn as nn

import rl_rollout
import rl_update_lora
import summarize_rl_curves


class DummyTokenizer:
    """Deterministic toy tokenizer whose apply_chat_template mimics chat markup."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        parts = []
        for m in messages:
            parts.append(f"<{m['role']}>{m['content']}</{m['role']}>")
        if add_generation_prompt:
            parts.append("<assistant>")
        text = "".join(parts)
        return [ord(c) % 64 for c in text] if tokenize else text

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [max(1, ord(c) % 64) for c in text]}

    def decode(self, ids):
        return "".join(chr(64 + (i % 26)) for i in ids)


class TinyCausalLM(nn.Module):
    """Minimal autoregressive LM supporting optional logits_to_keep and target LoRA linear layers."""

    def __init__(self, vocab_size: int = 64, hidden: int = 32):
        super().__init__()
        self.config = SimpleNamespace(use_cache=True)
        self.embed = nn.Embedding(vocab_size, hidden)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, hidden, bias=False)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)

    def forward(self, input_ids, attention_mask=None, logits_to_keep=None):
        h = self.embed(input_ids)
        h = torch.tanh(self.q_proj(h) + self.v_proj(h))
        h = h + self.down_proj(h)
        if logits_to_keep is not None:
            h = h[:, -logits_to_keep:, :]
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits)


class TestRLPipeline(unittest.TestCase):
    def test_suites_and_layout_disjointness(self):
        self.assertEqual(rl_rollout.SUITES["mt3"], ["reach", "push", "pick-place"])
        self.assertEqual(len(rl_rollout.SUITES["mt10"]), 10)
        self.assertEqual(len(set(rl_rollout.SUITES["mt10"])), 10)

        eval_layouts = {rl_rollout.layout_index(s) for s in rl_rollout.DEFAULT_EVAL_SEEDS}
        self.assertEqual(len(rl_rollout.DEFAULT_EVAL_SEEDS), 20)
        self.assertEqual(len(eval_layouts), 20)

        train_pool = rl_rollout.distinct_layout_seeds(start=1001, k=40)
        self.assertEqual(len(train_pool), 40)
        self.assertEqual(len({rl_rollout.layout_index(s) for s in train_pool}), 40)

        s_a = rl_rollout.select_iter_train_seeds(train_pool, per_task=6, iter_idx=3, base_seed=42)
        s_b = rl_rollout.select_iter_train_seeds(train_pool, per_task=6, iter_idx=3, base_seed=42)
        self.assertEqual(s_a, s_b)
        self.assertEqual(len(s_a), 6)

    def test_episode_return_hierarchy_and_leak_guard(self):
        r_fast = rl_rollout.compute_episode_return(True, steps=4, max_steps=30, total_reward=14.0, invalid_replies=0)
        r_slow = rl_rollout.compute_episode_return(True, steps=24, max_steps=30, total_reward=14.0, invalid_replies=0)
        r_near = rl_rollout.compute_episode_return(False, steps=30, max_steps=30, total_reward=45.0, invalid_replies=0)
        r_far = rl_rollout.compute_episode_return(False, steps=30, max_steps=30, total_reward=6.0, invalid_replies=0)
        r_inv = rl_rollout.compute_episode_return(False, steps=30, max_steps=30, total_reward=6.0, invalid_replies=15)
        self.assertGreater(r_fast, r_slow)
        self.assertGreater(r_slow, r_near)
        self.assertGreater(r_near, r_far)
        self.assertGreater(r_far, r_inv)

        # Binary reward mode returns exact 1.0 / 0.0 regardless of steps, dense reward, or invalid count
        self.assertEqual(
            rl_rollout.compute_episode_return(True, steps=29, max_steps=30, total_reward=1.0, invalid_replies=3, reward_mode="binary"),
            1.0,
        )
        self.assertEqual(
            rl_rollout.compute_episode_return(False, steps=30, max_steps=30, total_reward=250.0, invalid_replies=0, reward_mode="binary"),
            0.0,
        )

        # No-leak check passes on genuine facts, hint (None), & hn text, raises on coordinate/imperative leaks
        rl_rollout.assert_no_action_leak(None, "hint")
        with self.assertRaises(RuntimeError):
            rl_rollout.assert_no_action_leak("Stage 1/2: any step text", "hint")
        rl_rollout.assert_no_action_leak("Stage: grasp. Hand-to-puck distance: 0.041 m.", "facts")
        rl_rollout.assert_no_action_leak("The arm's move direction is off.", "hn")
        with self.assertRaises(RuntimeError):
            rl_rollout.assert_no_action_leak("You should go to [0.12, 0.55, 0.18].", "hn")
        with self.assertRaises(RuntimeError):
            rl_rollout.assert_no_action_leak("Stage: grasp.\nNext: close gripper.", "facts")

    def test_group_advantages_grpo_and_rloo(self):
        episodes = [
            {"task": "push", "seed": 1001, "episode_return": 1.20},
            {"task": "push", "seed": 1001, "episode_return": 0.04},
            {"task": "push", "seed": 1001, "episode_return": 0.01},
            {"task": "push", "seed": 1001, "episode_return": 0.01},
            # Flat group -> must be strictly zeroed
            {"task": "reach", "seed": 1002, "episode_return": 1.25},
            {"task": "reach", "seed": 1002, "episode_return": 1.25},
        ]
        for algo in ("grpo", "rloo"):
            advs = rl_update_lora.compute_group_advantages(episodes, algo=algo)
            self.assertAlmostEqual(sum(advs[:4]), 0.0, places=7)
            self.assertGreater(advs[0], 0.0)
            self.assertLess(advs[2], 0.0)
            self.assertEqual(advs[4], 0.0)
            self.assertEqual(advs[5], 0.0)

    def test_length_unbiased_transitions_and_pos_invalid_skip(self):
        tok = DummyTokenizer()

        def make_turn(t: int, reply: str, invalid: bool = False):
            msgs = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": f"obs_{t}"},
                {"role": "assistant", "content": reply},
            ]
            return {"t": t, "messages": msgs, "raw_reply": reply, "invalid": invalid}

        # 1 short 3-step winner (including 1 invalid turn that must NOT be positively reinforced!)
        # + 3 long 25-step losers -> net weighted advantage must STILL equal exact 0.0!
        win_turns = [make_turn(1, "bad", invalid=True), make_turn(2, "[0.1, 0.5, 0.2, 1.0]"), make_turn(3, "[0.1, 0.6, 0.2, 1.0]")]
        lose_turns = [make_turn(t, "[0.0, 0.0, 0.0, 0.0]") for t in range(1, 26)]
        episodes = [
            {"task": "pick-place", "seed": 1005, "episode_return": 1.18, "turns": win_turns},
            {"task": "pick-place", "seed": 1005, "episode_return": 0.02, "turns": lose_turns},
            {"task": "pick-place", "seed": 1005, "episode_return": 0.01, "turns": lose_turns},
            {"task": "pick-place", "seed": 1005, "episode_return": 0.01, "turns": lose_turns},
        ]
        advs = rl_update_lora.compute_group_advantages(episodes, algo="grpo")
        trs, stats = rl_update_lora.build_transitions(
            episodes, advs, tok, tkw={}, max_len=4096, steps_per_episode=6
        )
        self.assertEqual(stats["turns_skipped_pos_invalid"], 1)
        net_w_adv = sum(tr["weight"] * tr["advantage"] for tr in trs)
        self.assertAlmostEqual(net_w_adv, 0.0, places=7)

    def test_lora_toggle_logprobs_and_grpo_step(self):
        torch.manual_seed(0)
        device = torch.device("cpu")
        model = TinyCausalLM(vocab_size=64, hidden=32).to(device)
        for p in model.parameters():
            p.requires_grad_(False)
        n_lora = rl_update_lora.inject_lora(model, r=4, alpha=8)
        self.assertEqual(n_lora, 3)

        ids = [2, 5, 9, 12, 15, 21, 30, 18, 7]
        p_len, t_len = 5, 4

        # Verify logits_to_keep=True and logits_to_keep=False match identically
        lp_a = rl_update_lora.action_token_logprobs(model, ids, p_len, t_len, device, use_logits_to_keep=True)
        lp_b = rl_update_lora.action_token_logprobs(model, ids, p_len, t_len, device, use_logits_to_keep=False)
        self.assertEqual(lp_a.shape, (t_len,))
        self.assertTrue(torch.allclose(lp_a, lp_b, atol=1e-6))

        # Positive advantage update must increase log-prob of target action while keeping reference intact via toggle
        lp_ref = lp_a.detach().clone()
        lp_old = lp_a.detach().clone()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-2)
        for _ in range(3):
            opt.zero_grad()
            lp_new = rl_update_lora.action_token_logprobs(model, ids, p_len, t_len, device, use_logits_to_keep=True)
            loss, metrics = rl_update_lora.grpo_token_loss(
                logp_new=lp_new,
                logp_old=lp_old,
                logp_ref=lp_ref,
                advantage=1.5,
                weight=1.0,
                clip_eps=0.2,
                kl_beta=0.01,
            )
            self.assertGreaterEqual(metrics["kl"], -1e-6)
            loss.backward()
            opt.step()

        with torch.no_grad():
            lp_after = rl_update_lora.action_token_logprobs(model, ids, p_len, t_len, device, use_logits_to_keep=True)
            self.assertGreater(float(lp_after.sum()), float(lp_old.sum()))
            # Turning LoRA off recovers exact base reference log-probs!
            rl_update_lora.set_lora_enabled(model, False)
            lp_base_check = rl_update_lora.action_token_logprobs(model, ids, p_len, t_len, device, use_logits_to_keep=True)
            self.assertTrue(torch.allclose(lp_base_check, lp_ref, atol=1e-6))
            rl_update_lora.set_lora_enabled(model, True)

    def test_summarizer_and_exact_mcnemar(self):
        self.assertAlmostEqual(summarize_rl_curves.exact_mcnemar_p(0, 0), 1.0)
        self.assertAlmostEqual(summarize_rl_curves.exact_mcnemar_p(10, 0), 2.0 * (0.5 ** 10), places=9)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for name, mode, c0, c1 in [("mt3-old", "none", 12, 16), ("mt3-new", "facts", 24, 42)]:
                for it, cnt in [(0, c0), (1, c1)]:
                    d = root / name / f"iter_{it:02d}"
                    d.mkdir(parents=True)
                    pairs = {f"push:{s}": {"success": (i < cnt), "steps": 10, "episode_return": 1.0 if i < cnt else 0.0}
                             for i, s in enumerate(range(60))}
                    ev = {
                        "finished_normally": True,
                        "iter": it,
                        "suite": "mt3",
                        "tasks": ["push"],
                        "env_mode": mode,
                        "n_episodes": 60,
                        "success_count": cnt,
                        "success_rate": cnt / 60.0,
                        "mean_steps": 15.0,
                        "mean_episode_return": cnt / 60.0,
                        "per_task": {"push": {"n_episodes": 60, "success_count": cnt}},
                        "pair_outcomes": pairs,
                    }
                    (d / "eval_summary.json").write_text(json.dumps(ev), encoding="utf-8")
            res = summarize_rl_curves.summarize_runs(root)
            self.assertEqual(len(res["runs"]), 2)
            self.assertEqual(len(res["paired"]), 2)
            self.assertTrue(pathlib.Path(res["md"]).exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
