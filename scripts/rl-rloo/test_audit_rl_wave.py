"""Unit tests for dual-source raw-JSONL RL wave audit (`audit_rl_wave.py`)."""
from __future__ import annotations

import csv
import json
import pathlib
import tempfile
import unittest

import audit_rl_wave as mod


def _write_synthetic_arm(
    run_dir: pathlib.Path,
    suite: str,
    env_mode: str,
    tasks: list[str],
    eval_solve_matrix: list[list[bool]],
    rollout_group_pattern: list[list[int]],
    reward_mode: str = "shaped",
    corrupt_summary_iter: int | None = None,
) -> None:
    """Create a synthetic multi-iteration RL run matching `rl_rollout.py` schemas."""
    n_iters = len(eval_solve_matrix)
    eval_seeds = [401 + i for i in range(len(eval_solve_matrix[0]))]
    for it in range(n_iters):
        idir = run_dir / f"iter_{it:02d}"
        idir.mkdir(parents=True, exist_ok=True)
        eval_eps = []
        idx = 0
        for t in tasks:
            for s in eval_seeds:
                ok = eval_solve_matrix[it][idx % len(eval_solve_matrix[it])]
                steps = 4 if ok else 30
                ret = 1.2 if ok else 0.05
                eval_eps.append(
                    {
                        "iter": it,
                        "env": f"llf-metaworld-{t}-v2",
                        "task": t,
                        "seed": s,
                        "layout_idx": (s - 1) % 50,
                        "group_member": 0,
                        "env_mode": env_mode,
                        "reward_mode": reward_mode,
                        "feedback_program_sha": "abc123",
                        "temperature": 0.0,
                        "success": ok,
                        "steps": steps,
                        "total_reward": 10.0 if ok else 2.0,
                        "episode_return": ret,
                        "invalid_replies": 0,
                        "prompt_tokens": 1000,
                        "completion_tokens": 30,
                        "wall_s": 0.5,
                    }
                )
                idx += 1
        (idir / "eval_episodes.jsonl").write_text(
            "\n".join(json.dumps(e) for e in eval_eps) + "\n", encoding="utf-8"
        )
        ev_raw = mod._recompute_from_episodes(eval_eps, mode="eval")
        ev_sum = {
            "finished_normally": True,
            "mode": "eval",
            "iter": it,
            "suite": suite,
            "tasks": tasks,
            "env_mode": env_mode,
            "reward_mode": reward_mode,
            "layouts_pool": 0,
            **{k: v for k, v in ev_raw.items() if k not in ("zero_solved_groups", "zero_solved_active_groups", "all_solved_groups", "seeds")},
        }
        if corrupt_summary_iter == it:
            ev_sum["success_count"] = int(ev_sum["success_count"]) + 1
        (idir / "eval_summary.json").write_text(json.dumps(ev_sum, indent=2), encoding="utf-8")

        if it < n_iters - 1:
            ro_eps = []
            g_idx = 0
            for t in tasks:
                for gs in (1001, 1002):
                    succ_in_grp = rollout_group_pattern[it][g_idx % len(rollout_group_pattern[it])]
                    g_idx += 1
                    for m in range(6):
                        ok = m < succ_in_grp
                        # Give 0/6 groups distinct shaped returns so active vs flat is exercised
                        ret = (1.1 + 0.01 * m) if ok else (0.02 + 0.01 * (m if succ_in_grp == 0 else 0))
                        ro_eps.append(
                            {
                                "iter": it,
                                "env": f"llf-metaworld-{t}-v2",
                                "task": t,
                                "seed": gs,
                                "layout_idx": (gs - 1) % 50,
                                "group_member": m,
                                "env_mode": env_mode,
                                "reward_mode": reward_mode,
                                "success": ok,
                                "steps": 5 if ok else 30,
                                "total_reward": 12.0 if ok else 1.5,
                                "episode_return": ret,
                                "invalid_replies": 1 if (not ok and m == 5) else 0,
                                "prompt_tokens": 1100,
                                "completion_tokens": 40,
                                "wall_s": 0.4,
                            }
                        )
            (idir / "rollouts.jsonl").write_text(
                "\n".join(json.dumps(e) for e in ro_eps) + "\n", encoding="utf-8"
            )
            ro_raw = mod._recompute_from_episodes(ro_eps, mode="rollout")
            ro_sum = {
                "finished_normally": True,
                "mode": "rollout",
                "iter": it,
                "suite": suite,
                "tasks": tasks,
                "env_mode": env_mode,
                "reward_mode": reward_mode,
                "layouts_pool": 1000,
                **{k: v for k, v in ro_raw.items() if k not in ("zero_solved_groups", "zero_solved_active_groups", "all_solved_groups", "seeds")},
            }
            (idir / "rollout_summary.json").write_text(json.dumps(ro_sum, indent=2), encoding="utf-8")
            (idir / "train_update.json").write_text(
                json.dumps({"finished_normally": True, "iter": it, "transitions_trained": 32, "mean_kl": 0.02, "mean_clip_frac": 0.05}),
                encoding="utf-8",
            )


class TestAuditRLWave(unittest.TestCase):
    def test_exact_statistics_helpers(self):
        # McNemar discordant 6 vs 0 -> 2 * (0.5)^6 = 0.03125
        self.assertAlmostEqual(mod.exact_mcnemar_p(6, 0), 0.03125, places=8)
        self.assertAlmostEqual(mod.exact_mcnemar_p(0, 0), 1.0, places=8)
        # 8-task sign flip where all 8 tasks are +1 -> 2 / 256 = 0.0078125
        self.assertAlmostEqual(mod.exact_sign_flip_p([1, 2, 1, 3, 1, 2, 1, 4]), 2.0 / 256.0, places=8)
        # Holm step-down monotonic adjustment
        adj = mod.holm_adjust([0.04, 0.01, 0.03])
        self.assertAlmostEqual(adj[1], 0.03, places=8)
        self.assertAlmostEqual(adj[2], 0.06, places=8)
        self.assertAlmostEqual(adj[0], 0.06, places=8)

    def test_clean_audit_exports_and_group_counts(self):
        tasks = ["reach", "push", "pick-place", "button-press-wall"]
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "runs_rl"
            out = pathlib.Path(tmp) / "out"
            # 3 iterations (it0, it1, it2), 4 eval seeds/task = 16 eval pairs
            _write_synthetic_arm(
                root / "arm-facts",
                suite="llf8",
                env_mode="facts",
                tasks=tasks,
                eval_solve_matrix=[
                    [True, False, False, False],
                    [True, True, False, False],
                    [True, True, True, True],
                ],
                rollout_group_pattern=[[2, 3], [6, 4]],
            )
            _write_synthetic_arm(
                root / "arm-none",
                suite="llf8",
                env_mode="none",
                tasks=tasks,
                eval_solve_matrix=[
                    [True, False, False, False],
                    [True, False, False, False],
                    [True, False, False, False],
                ],
                rollout_group_pattern=[[0, 0], [0, 1]],
            )
            rc = mod.main(
                [
                    "--wave",
                    "custom",
                    "--runs",
                    "arm-none,arm-facts",
                    "--reference",
                    "arm-facts",
                    "--runs-root",
                    str(root),
                    "--out-dir",
                    str(out),
                    "--expected-iters",
                    "3",
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads((out / "rl_custom_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["audit_mismatch_count"], 0)
            self.assertEqual(summary["arms"]["arm-facts"]["trajectory_solved"], [4, 8, 16])
            self.assertEqual(summary["arms"]["arm-none"]["trajectory_solved"], [4, 4, 4])
            # Token check: 3 eval iters * 16 eps * 1030 tok + 2 train iters * 48 eps * 1140 tok
            self.assertEqual(summary["arms"]["arm-facts"]["total_eval_prompt_tokens"], 3 * 16 * 1000)
            self.assertEqual(summary["arms"]["arm-facts"]["total_train_prompt_tokens"], 2 * 48 * 1100)
            # Check rollout group counts on arm-none: it0 has 8 zero-solved active groups; it1 has 4 zero-solved + 4 mixed
            self.assertEqual(summary["arms"]["arm-none"]["total_zero_solved_active_groups"], 12)
            self.assertEqual(summary["arms"]["arm-none"]["total_mixed_solve_groups"], 4)

            tex_txt = (out / "rl_custom_latex_snippets.tex").read_text(encoding="utf-8")
            self.assertIn(r"\begin{table}", tex_txt)
            self.assertIn(r"\begin{tikzpicture}", tex_txt)
            with (out / "rl_custom_tests.csv").open(encoding="utf-8") as tf:
                rows = list(csv.DictReader(tf))
            final_row = next(r for r in rows if r["comparison"] == "final_arm-facts_vs_arm-none")
            self.assertEqual(int(final_row["only_x"]), 12)
            self.assertEqual(int(final_row["only_y"]), 0)
            self.assertAlmostEqual(float(final_row["exact_mcnemar_p"]), 2.0 * (0.5**12), places=9)

    def test_corrupted_summary_fails_audit_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "runs_rl"
            out = pathlib.Path(tmp) / "out"
            _write_synthetic_arm(
                root / "arm-bad",
                suite="mt3",
                env_mode="facts",
                tasks=["reach", "push", "pick-place"],
                eval_solve_matrix=[[True, False], [True, True]],
                rollout_group_pattern=[[3]],
                corrupt_summary_iter=1,
            )
            rc = mod.main(
                [
                    "--wave",
                    "custom",
                    "--runs",
                    "arm-bad",
                    "--runs-root",
                    str(root),
                    "--out-dir",
                    str(out),
                    "--expected-iters",
                    "2",
                ]
            )
            self.assertEqual(rc, 1)

    def test_completeness_gate_refuses_partial_unless_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "runs_rl"
            out = pathlib.Path(tmp) / "out"
            _write_synthetic_arm(
                root / "arm-short",
                suite="mt3",
                env_mode="facts",
                tasks=["reach", "push", "pick-place"],
                eval_solve_matrix=[[True, False], [True, True]],
                rollout_group_pattern=[[3]],
            )
            rc_strict = mod.main(
                [
                    "--wave",
                    "custom",
                    "--runs",
                    "arm-short",
                    "--runs-root",
                    str(root),
                    "--out-dir",
                    str(out),
                    "--expected-iters",
                    "9",
                ]
            )
            self.assertEqual(rc_strict, 1)
            rc_partial = mod.main(
                [
                    "--wave",
                    "custom",
                    "--runs",
                    "arm-short",
                    "--runs-root",
                    str(root),
                    "--out-dir",
                    str(out),
                    "--expected-iters",
                    "9",
                    "--allow-partial",
                ]
            )
            self.assertEqual(rc_partial, 0)


if __name__ == "__main__":
    unittest.main()
