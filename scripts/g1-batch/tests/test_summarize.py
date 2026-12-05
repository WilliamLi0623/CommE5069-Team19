"""Tests for summarize.py: hand-derived statistics and an end-to-end run on synthetic records."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import summarize as S  # noqa: E402


class TestStats(unittest.TestCase):
    def test_mcnemar(self):
        self.assertAlmostEqual(S.mcnemar_exact_p(30, 0), 2 * 0.5**30, delta=1e-15)
        self.assertEqual(S.fmt_p(S.mcnemar_exact_p(30, 0)), "1.863e-09")
        self.assertAlmostEqual(S.mcnemar_exact_p(7, 3), 0.34375, places=12)
        self.assertEqual(S.mcnemar_exact_p(1, 0), 1.0)
        self.assertEqual(S.mcnemar_exact_p(0, 0), 1.0)
        self.assertEqual(S.mcnemar_exact_p(5, 5), 1.0)
        self.assertAlmostEqual(S.mcnemar_exact_p(27, 2), 1.624e-06, delta=5e-10)

    def test_clopper_pearson(self):
        lo, hi = S.clopper_pearson(20, 50)
        self.assertAlmostEqual(lo, 0.264, places=3)
        self.assertAlmostEqual(hi, 0.548, places=3)
        lo, hi = S.clopper_pearson(50, 50)
        self.assertAlmostEqual(lo, 0.929, places=3)
        self.assertEqual(hi, 1.0)
        lo, hi = S.clopper_pearson(0, 50)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.071, places=3)

    def test_parse_obs(self):
        o = S.parse_obs('{"hand_pos": "[0.006 0.6   0.194]", "puck_pos": "[0.072 0.689 0.02 ]", "goal_pos": "[-0.036  0.807  0.02 ]"}')
        self.assertEqual(o["goal_pos"], [-0.036, 0.807, 0.02])
        self.assertIsNone(S.parse_obs("not json"))


def obs(puck, goal=(0.0, 0.8, 0.02), hand=(0.0, 0.6, 0.2)):
    f = lambda v: "[" + " ".join("%.3f" % x for x in v) + "]"
    return json.dumps({"hand_pos": f(hand), "puck_pos": f(puck), "goal_pos": f(goal)})


def episode(task, seed, success, actions, valid=None, pucks=None, usage=None):
    n = len(actions)
    valid = valid or [True] * n
    pucks = pucks or [(0.1, 0.7, 0.02)] * n
    usage = usage or [1] * n
    steps = [
        {
            "t": i + 1,
            "action": actions[i],
            "action_valid": valid[i],
            "llm_usage": [{"prompt_tokens": 100 * (i + 1) + k} for k in range(usage[i])],
            "observation": obs(pucks[i]),
        }
        for i in range(n)
    ]
    return {
        "env": "x", "condition": "none", "seed": seed, "success": success,
        "first_success_step": n if success else None, "num_steps": n,
        "invalid_actions": valid.count(False), "invalid_before_success": 0,
        "first_observation": obs((0.1, 0.7, 0.02)), "steps": steps,
    }  # fmt: skip


def write_cell(root, job, model, task, label, rows):
    d = root / job / "cells" / model / task / label
    d.mkdir(parents=True)
    (d / "g1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")


class TestEndToEnd(unittest.TestCase):
    def build(self, root):
        pp = lambda g: [0.0, 0.0, 0.0, g]
        # stage 2 27B pick-place, 4 instances: A fails 0,1 and wins 2,3; B wins 1,2,3; R, C win all
        write_cell(root, "s2-27b-pp-1", "27b", "pick-place", "A", [
            episode("pp", 1, False, [pp(1), pp(1)], valid=[True, False]),
            episode("pp", 2, False, [pp(0), pp(0)], valid=[False, False]),
            episode("pp", 3, True, [pp(0)]),
            episode("pp", 4, True, [pp(-1)], usage=[2]),
        ])  # fmt: skip
        write_cell(root, "s2-27b-pp-1", "27b", "pick-place", "B", [
            episode("pp", 1, False, [pp(0)]), episode("pp", 2, True, [pp(0)]),
            episode("pp", 3, True, [pp(0)]), episode("pp", 4, True, [pp(0)]),
        ])  # fmt: skip
        for lab in ("R", "C"):
            write_cell(root, "s2-27b-pp-1", "27b", "pick-place", lab, [episode("pp", s, True, [pp(0)]) for s in (1, 2, 3, 4)])
        # stage 2 27B push: seed 1 never moves (fail), seed 2 pushed away (fail), seed 3 success
        far = (0.1, 0.1, 0.02)
        write_cell(root, "s2-27b-push-2", "27b", "push", "A", [
            episode("push", 1, False, [[0, 0, 0, 0]] * 2),
            episode("push", 2, False, [[0, 0, 0, 0]] * 2, pucks=[(0.1, 0.65, 0.02), far]),
            episode("push", 3, True, [[0, 0, 0, 0]]),
        ])  # fmt: skip
        for lab in ("B", "C"):
            write_cell(root, "s2-27b-push-2", "27b", "push", lab, [episode("push", s, s == 3, [[0, 0, 0, 0]]) for s in (1, 2, 3)])
        # stage 1 uses label A2
        write_cell(root, "s1-27b-pp-3", "27b", "pick-place", "A2", [episode("pp", 9, False, [pp(0)])])
        write_cell(root, "s1-27b-pp-3", "27b", "pick-place", "C", [episode("pp", 9, True, [pp(0)])])

    def test_run_and_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "runs", Path(tmp) / "out"
            root.mkdir()
            self.build(root)
            # a smoke folder and a non-job folder must be ignored
            (root / "s2-27b-pp-1" / "smoke-llm").mkdir()
            (root / "notes").mkdir()
            self.assertEqual(S.main(["--runs-root", str(root), "--out", str(out)]), 0)
            self.assertEqual(S.main(["--runs-root", str(root), "--out", str(out), "--check"]), 0)

            cells = (out / "tables/cells.csv").read_text().splitlines()
            head = cells[0].split(",")
            rec = {(r[0], r[3], r[4]): dict(zip(head, r)) for r in (c.split(",") for c in cells[1:])}
            a = rec[("s2", "pick-place", "A")]
            self.assertEqual((a["n"], a["successes"]), ("4", "2"))
            self.assertEqual(a["episodes_with_invalid"], "2")
            self.assertEqual(a["invalid_steps"], "3")
            self.assertEqual(a["episodes_all_invalid"], "1")
            self.assertEqual(a["retry_steps"], "1")
            self.assertEqual(a["max_prompt_tokens"], "200")
            self.assertEqual(rec[("s1", "pick-place", "A")]["raw_label"], "A2")

            paired = [dict(zip(S.PAIRED_COLS, l.split(","))) for l in (out / "tables/paired_tests.csv").read_text().splitlines()[1:]]
            def get(stage, task, first, second):
                return next(p for p in paired if (p["stage"], p["task"], p["first"], p["second"]) == (stage, task, first, second))
            ca = get("s2", "pick-place", "C", "A")
            self.assertEqual((ca["n"], ca["both"], ca["only_first"], ca["only_second"], ca["neither"]), ("4", "2", "2", "0", "0"))
            self.assertEqual(ca["p_exact_two_sided"], "0.5")
            self.assertEqual(ca["role"], "primary-1")
            self.assertEqual(get("s2", "pick-place", "B", "A")["role"], "secondary-1")
            self.assertEqual(get("s1", "pick-place", "C", "A")["role"], "pilot")

            inst = (out / "tables/instances.csv").read_text().splitlines()
            self.assertIn("s2,27b,pick-place,1,A,0,0,2,,1,1.0000", inst)  # first valid action closes

            beh = {(r[0], r[2], r[3]): dict(zip(S.BEHAVIOUR_COLS, r)) for r in (l.split(",") for l in (out / "tables/behaviour.csv").read_text().splitlines()[1:])}
            self.assertEqual(beh[("s2", "pick-place", "A")]["first_valid_action_closes_gripper"], "1")
            pa = beh[("s2", "push", "A")]
            self.assertEqual((pa["failed_episodes"], pa["failed_puck_never_moved"], pa["failed_pushed_away"]), ("2", "1", "1"))

            notes = {(r[0], r[2], r[3], r[4]): (r[5], r[6]) for r in (l.split(",") for l in (out / "tables/episode_notes.csv").read_text().splitlines()[1:])}
            self.assertEqual(notes[("s2", "pick-place", "A", "logged_steps")], ("6", "4"))
            self.assertEqual(notes[("s2", "pick-place", "A", "episodes_with_valid_g_below_0")], ("1", "4"))

            sha = (out / "tables/raw_files.sha256").read_text().splitlines()
            self.assertEqual(len(sha), 9)
            self.assertTrue(all("smoke" not in l for l in sha))
            for rel in ("success_by_condition", "paired_discordance", "pilot_vs_confirmatory"):
                self.assertTrue((out / f"figures/{rel}.svg").read_text().startswith("<svg"))
            self.assertNotIn(b"\r", (out / "tables/cells.csv").read_bytes())

            # --check must fail when a file is altered
            (out / "tables/cells.csv").write_text("changed\n")
            self.assertEqual(S.main(["--runs-root", str(root), "--out", str(out), "--check"]), 1)


class TestNotes(unittest.TestCase):
    def test_pair_counts(self):
        def step(g, fb, valid=True):
            return {"action": [0, 0, 0, g], "action_valid": valid, "shown_feedback": fb}

        steps = [
            step(1.0, "The fingers are closed with nothing between them."),
            step(0.0, ""),  # opens after the sentence
            step(1.0, ""),
            step(1.0, "x", valid=False),  # invalid step breaks the pairs around it
            step(-1.0, ""),
        ]
        k = ("s2", "job", "q17", "pick-place", "C")
        groups = {k: [{"st": {"steps": steps}}]}
        rows = {r["metric"]: (r["numerator"], r["denominator"]) for r in S.build_notes(groups, lambda key: key)}
        self.assertEqual(rows["adjacent_valid_actions_identical"], (0, 2))
        self.assertEqual(rows["nonfinal_steps_with_shown_feedback"], (2, 4))
        self.assertEqual(rows["next_action_opens_after_close_with_closed_sentence"], (1, 1))
        self.assertEqual(rows["next_action_opens_after_close_without_closed_sentence"], (0, 0))
        self.assertEqual(rows["episodes_with_valid_g_below_0"], (1, 1))
        self.assertEqual(rows["logged_steps"], (5, 1))


if __name__ == "__main__":
    unittest.main()
