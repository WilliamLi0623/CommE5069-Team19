"""Tests for summarize.py: known statistics, the BEYOND condition and an end-to-end run on synthetic records."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import summarize as S  # noqa: E402


class TestStats(unittest.TestCase):
    def test_mcnemar(self):
        self.assertEqual(S.mcnemar_exact_p(9, 10), 1.0)
        self.assertEqual(S.fmt_p(S.mcnemar_exact_p(6, 8)), "0.7905")
        self.assertEqual(S.fmt_p(S.mcnemar_exact_p(10, 4)), "0.1796")
        self.assertEqual(S.fmt_p(S.mcnemar_exact_p(4, 11)), "0.1185")
        self.assertEqual(S.fmt_p(S.mcnemar_exact_p(30, 0)), "1.863e-09")
        self.assertEqual(S.mcnemar_exact_p(0, 0), 1.0)
        self.assertEqual(S.mcnemar_exact_p(1, 0), 1.0)

    def test_clopper_pearson(self):
        lo, hi = S.clopper_pearson(54, 100)
        self.assertAlmostEqual(lo, 0.437, places=3)
        self.assertAlmostEqual(hi, 0.640, places=3)
        lo, hi = S.clopper_pearson(0, 50)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.071, places=3)
        lo, hi = S.clopper_pearson(50, 50)
        self.assertAlmostEqual(lo, 0.929, places=3)
        self.assertEqual(hi, 1.0)

    def test_newcombe10_registered_values(self):
        # C2 vs B in the registered analysis: both 44, only C2 9, only B 10, neither 37
        d, lo, hi = S.newcombe10(44, 9, 10, 37)
        self.assertAlmostEqual(d, -0.01, places=9)
        self.assertAlmostEqual(lo, -0.0958707, places=6)
        self.assertAlmostEqual(hi, 0.0761960, places=6)
        # C2 vs C1: 43, 10, 4, 43
        d, lo, hi = S.newcombe10(43, 10, 4, 43)
        self.assertAlmostEqual(lo, -0.0144482, places=6)
        self.assertAlmostEqual(hi, 0.1327466, places=6)
        self.assertEqual(S.newcombe10(0, 0, 0, 0), (None, None, None))

    def test_newcombe10_properties(self):
        # antisymmetric under swapping the two conditions; interval contains the difference
        d1, l1, u1 = S.newcombe10(20, 5, 2, 13)
        d2, l2, u2 = S.newcombe10(20, 2, 5, 13)
        self.assertAlmostEqual(d1, -d2, places=12)
        self.assertLessEqual(l1, d1)
        self.assertGreaterEqual(u1, d1)


class TestGeometry(unittest.TestCase):
    @staticmethod
    def obs(hand, puck, goal):
        return json.dumps({"hand_pos": hand, "puck_pos": puck, "goal_pos": goal})

    def test_thousandths(self):
        self.assertEqual(S.thousandths("0.072"), 72)
        self.assertEqual(S.thousandths("-3.263e-04"), 0)
        self.assertEqual(S.thousandths("5.395e-01"), 540)
        self.assertEqual(S.thousandths("-0.0005"), -1)  # half away from zero

    def test_condition_fires(self):
        # G2-SPEC example T1, step 1: the hand is 0.052 beyond the object
        o = self.obs("[0.004 0.694 0.106]", "[-0.071  0.655  0.019]", "[-0.042  0.808  0.02 ]")
        self.assertTrue(S.beyond_condition_holds(o))

    def test_condition_silent(self):
        # G2-SPEC example T2, step 1: hand 0.034 along the line only
        o = self.obs("[0.002 0.65  0.105]", "[-0.03   0.616  0.019]", "[-0.082  0.863  0.02 ]")
        self.assertFalse(S.beyond_condition_holds(o))
        # hand behind the object
        o = self.obs("[0.0 0.5 0.05]", "[0.0 0.6 0.02]", "[0.0 0.9 0.02]")
        self.assertFalse(S.beyond_condition_holds(o))

    def test_condition_boundary_and_goal_distance(self):
        # exactly 0.040 along a straight line fires; 0.039 does not
        self.assertTrue(S.beyond_condition_holds(self.obs("[0 0.54 0]", "[0 0.5 0]", "[0 0.9 0]")))
        self.assertFalse(S.beyond_condition_holds(self.obs("[0 0.539 0]", "[0 0.5 0]", "[0 0.9 0]")))
        # object closer than 0.010 to the goal is silent
        self.assertFalse(S.beyond_condition_holds(self.obs("[0 0.6 0]", "[0 0.5 0]", "[0 0.509 0]")))
        # object exactly 0.010 from the goal is not silenced
        self.assertTrue(S.beyond_condition_holds(self.obs("[0 0.6 0]", "[0 0.5 0]", "[0 0.51 0]")))

    def test_unreadable(self):
        self.assertIsNone(S.beyond_condition_holds("not json"))
        self.assertIsNone(S.beyond_condition_holds(json.dumps({"hand_pos": "[0 0]", "puck_pos": "[0 0 0]", "goal_pos": "[0 0 0]"})))


# ---- synthetic raw records -------------------------------------------------------------------

FIRES = ("[0.004 0.694 0.106]", "[-0.071  0.655  0.019]", "[-0.042  0.808  0.02 ]")
SILENT = ("[0.0 0.5 0.05]", "[0.0 0.6 0.02]", "[0.0 0.9 0.02]")
SENTENCE = S.BEYOND_PREFIX + " in (x, y), the hand is 0.052 beyond the object, on the goal's side."


def obs(kind):
    h, p, g = FIRES if kind == "fires" else SILENT
    return json.dumps({"hand_pos": h, "puck_pos": p, "goal_pos": g})


def episode(seed, success, kinds, feedback=None, valid=None, first_success=None):
    """An episode whose step t has the observation kind kinds[t-1]; feedback[t-1] is the text shown."""
    n = len(kinds)
    feedback = feedback or [""] * n
    valid = valid or [True] * n
    steps = [
        {"t": i + 1, "action": [0, 0, 0, 0], "action_valid": valid[i], "observation": obs(kinds[i]),
         "shown_feedback": feedback[i], "llm_usage": [{"prompt_tokens": 100 * (i + 1)}]}
        for i in range(n)
    ]  # fmt: skip
    return {"seed": seed, "success": success, "first_success_step": first_success if success else None,
            "num_steps": n, "invalid_actions": valid.count(False), "steps": steps}  # fmt: skip


def write_job(root, name, make_seed, cells):
    job = root / name
    job.mkdir(parents=True)
    (job / "config.json").write_text(json.dumps({"job": name, "make_seed": make_seed}), encoding="utf-8", newline="\n")
    for label, rows in cells.items():
        d = job / "cells" / "27b" / "push" / label
        d.mkdir(parents=True)
        (d / "g1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
        (d / "g1.jsonl.summary.json").write_text("{}", encoding="utf-8", newline="\n")
    (job / "smoke-llm").mkdir()


def formal_cells(base):
    """4 instances. B wins 0,1,2; R wins 0,1; C1 wins 0; C2 wins 0,1,2,3 (so C2 vs B: only C2 = 1, only B = 0)."""
    s = [base + i for i in range(4)]
    f_beyond = ["", SENTENCE, SENTENCE]

    def ep(i, ok, c2=False):
        kinds = ["silent", "fires", "fires"] if c2 or True else None
        fb = f_beyond if c2 else ["", "", ""]
        return episode(s[i], ok, kinds, fb, first_success=3 if ok else None)

    out = {
        "B": [ep(i, i in (0, 1, 2)) for i in range(4)],
        "R": [ep(i, i in (0, 1)) for i in range(4)],
        "C1": [ep(i, i == 0) for i in range(4)],
        "C2": [ep(i, True, c2=True) for i in range(4)],
    }
    out["C1"][1]["steps"][2]["action_valid"] = False  # one random action step in C1
    return out


class TestEndToEnd(unittest.TestCase):
    def build(self, root):
        pilot = {"B": [episode(900 + i, i == 0, ["silent"] * 2) for i in range(3)],
                 "C2": [episode(900 + i, i < 2, ["silent"] * 2) for i in range(3)]}  # fmt: skip
        write_job(root, "p-27b-push-1", 900, pilot)
        write_job(root, "f1-27b-push-2", 100, formal_cells(100))
        write_job(root, "f2-27b-push-3", 200, formal_cells(200))
        (root / "notes").mkdir()

    @staticmethod
    def table(out, name):
        with open(out / "tables" / name, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    def test_pipeline_and_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "runs", Path(tmp) / "out"
            root.mkdir()
            self.build(root)
            self.assertEqual(S.main(["--runs-root", str(root), "--out", str(out)]), 0)
            self.assertEqual(S.main(["--runs-root", str(root), "--out", str(out), "--check"]), 0)

            cells = {(r["scope"], r["label"]): r for r in self.table(out, "cells.csv")}
            b = cells[("formal-pooled", "B")]
            self.assertEqual((b["n"], b["successes"], b["make_seed"]), ("8", "6", "100+200"))
            self.assertEqual(cells[("formal-pooled", "C1")]["random_steps"], "2")
            self.assertEqual(cells[("p-27b-push-1", "C2")]["successes"], "2")

            paired = self.table(out, "paired_tests.csv")
            def get(scope, first, second):
                return next(p for p in paired if (p["scope"], p["first"], p["second"]) == (scope, first, second))
            p1 = get("formal-pooled", "C2", "B")
            self.assertEqual((p1["n"], p1["both"], p1["only_first"], p1["only_second"], p1["neither"]), ("8", "6", "2", "0", "0"))
            self.assertEqual(p1["p_exact_two_sided"], "0.5")
            self.assertEqual(p1["role"], "primary-1")
            # step 1 did not pass (p = 0.5), so step 2 is not tested and has no p
            p2 = get("formal-pooled", "C2", "R")
            self.assertEqual((p2["role"], p2["p_exact_two_sided"]), ("primary-2", ""))
            self.assertTrue(p2["test_status"].startswith("not tested"))
            self.assertNotEqual(p2["difference"], "")
            # per make seed rows are never tested
            ps = get("f1-27b-push-2", "C2", "B")
            self.assertEqual((ps["role"], ps["p_exact_two_sided"]), ("descriptive", ""))
            # the pilot pair is counts only
            pp = get("p-27b-push-1", "C2", "B")
            self.assertEqual((pp["role"], pp["only_first"], pp["only_second"], pp["difference"], pp["p_exact_two_sided"]), ("pilot", "1", "0", "", ""))
            self.assertEqual(len(paired), 1 + 2 * 6 + 6)

            beh = {(r["scope"], r["label"], r["metric"]): (int(r["numerator"]), int(r["denominator"])) for r in self.table(out, "behaviour.csv")}
            fm = "formal-pooled"
            self.assertEqual(beh[(fm, "C2", "read_steps")], (2 * 8, 8))
            self.assertEqual(beh[(fm, "C2", "read_steps_with_beyond_sentence")], (8, 16))  # steps 1 and 2 of 3 are read; step 3 is not
            self.assertEqual(beh[(fm, "C2", "read_steps_beyond_condition_holds")], (8, 16))
            self.assertEqual(beh[(fm, "C2", "read_steps_beyond_shown_differs_from_condition")], (0, 16))
            self.assertEqual(beh[(fm, "C2", "episodes_with_beyond_sentence")], (8, 8))
            self.assertEqual(beh[(fm, "C2", "first_beyond_step_sum")], (16, 8))
            self.assertEqual(beh[(fm, "B", "read_steps_with_beyond_sentence")], (0, 16))
            self.assertEqual(beh[(fm, "B", "read_steps_beyond_condition_holds")], (8, 16))
            self.assertEqual(beh[(fm, "B", "successes_within_5_steps")], (6, 6))
            self.assertEqual(beh[(fm, "B", "failed_episodes_with_30_steps")], (0, 2))  # synthetic episodes have 3 steps

            inst = self.table(out, "instances.csv")
            self.assertEqual(len(inst), 3 * 2 + 4 * 4 * 2)
            self.assertEqual(inst[0]["job"], "p-27b-push-1")

            sha = (out / "tables/raw_files.sha256").read_text().splitlines()
            self.assertEqual(len(sha), 3 + 2 + 4 + 4)  # three configs and ten cell files
            self.assertTrue(all("smoke" not in l and "summary" not in l for l in sha))
            self.assertTrue(all("  " in l and "\\" not in l for l in sha))
            for name in ("success_by_condition", "paired_difference", "beyond_condition"):
                self.assertTrue((out / f"figures/{name}.svg").read_text().startswith("<svg"))
            self.assertNotIn(b"\r", (out / "tables/cells.csv").read_bytes())

            # a second run gives byte-identical files
            before = {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*") if p.is_file()}
            out2 = Path(tmp) / "out2"
            self.assertEqual(S.main(["--runs-root", str(root), "--out", str(out2)]), 0)
            after = {p.relative_to(out2).as_posix(): p.read_bytes() for p in out2.rglob("*") if p.is_file()}
            self.assertEqual(before, after)

            # --check fails when a file is altered
            (out / "tables/cells.csv").write_text("changed\n")
            self.assertEqual(S.main(["--runs-root", str(root), "--out", str(out), "--check"]), 1)


if __name__ == "__main__":
    unittest.main()
