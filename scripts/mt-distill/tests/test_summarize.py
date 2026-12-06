"""Tests for summarize.py: hand-derived statistics and an end-to-end run on synthetic records.

They need neither the raw records nor the cluster."""

import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import summarize as S  # noqa: E402


class TestStats(unittest.TestCase):
    def test_mcnemar(self):
        self.assertAlmostEqual(S.mcnemar_exact_p(22, 44), 0.0092, places=4)
        self.assertEqual(S.mcnemar_exact_p(0, 0), 1.0)
        self.assertEqual(S.mcnemar_exact_p(3, 4), 1.0)
        self.assertEqual(S.mcnemar_exact_p(5, 5), 1.0)
        self.assertAlmostEqual(S.mcnemar_exact_p(30, 0), 2 * 0.5**30, delta=1e-15)
        self.assertAlmostEqual(S.mcnemar_exact_p(0, 8), 0.0078125, places=9)

    def test_sign_test(self):
        self.assertEqual(S.sign_test(3, 4), ("not significant", 1.0))
        self.assertEqual(S.sign_test(2, 3), ("not enough non-tied tasks", None))
        verdict, p = S.sign_test(8, 0)
        self.assertEqual(verdict, "significant")
        self.assertAlmostEqual(p, 0.0078125, places=9)

    def test_clopper_pearson(self):
        lo, hi = S.clopper_pearson(20, 50)
        self.assertAlmostEqual(lo, 0.264, places=3)
        self.assertAlmostEqual(hi, 0.548, places=3)
        lo, hi = S.clopper_pearson(0, 50)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.071, places=3)
        self.assertEqual(S.clopper_pearson(50, 50)[1], 1.0)

    def test_wilson_and_newcombe(self):
        lo, hi = S.wilson(61, 300)
        self.assertEqual(("%.4f" % lo, "%.4f" % hi), ("0.1617", "0.2525"))
        dd, lo, hi = S.newcombe_paired(39, 22, 44, 195)
        self.assertEqual(("%.3f" % dd, "%.3f" % lo, "%.3f" % hi), ("-0.073", "-0.126", "-0.020"))
        self.assertEqual(S.newcombe_paired(0, 0, 0, 0), (0.0, 0.0, 0.0))

    def test_seeds_and_plan(self):
        seeds = S.distinct_task_seeds(30, 66200)
        self.assertEqual(seeds[:3], [66200, 66201, 66203])  # seed 66202 repeats an earlier MT1 task
        cells = S.planned_cells()
        self.assertEqual(len(cells), 20)
        self.assertEqual(sum(c["n"] for c in cells), 480)

    def test_plan_matches_split_file(self):
        split = HERE.parents[2] / "configs" / "mt-distill" / "mt_distill_split.json"
        if not split.is_file():
            self.skipTest("split file not found")
        sp = json.loads(split.read_text(encoding="utf-8"))
        self.assertEqual(sp["train"], S.TRAIN_TASKS)
        self.assertEqual(sp["heldout_near"], S.HELDOUT_NEAR)
        self.assertEqual(sp["heldout_far"], S.HELDOUT_FAR)
        self.assertEqual(sp["stage2"], S.STAGE2_TASKS)
        self.assertEqual(sp["make_seed_heldout_base"], S.MAKE_SEED["heldout"])
        self.assertEqual(sp["make_seed_intask_base"], S.MAKE_SEED["intask"])
        self.assertEqual(sp["make_seed_stage2"], S.MAKE_SEED["stage2"])
        self.assertEqual((sp["n_heldout"], sp["n_intask"], sp["n_stage2"]), tuple(S.N_PER_CELL[r] for r in S.ROLE_ORDER))
        drop = {(r, t): tuple(s) for r, d in sp["report_drop"].items() for t, s in d.items()}
        self.assertEqual(drop, S.DROP)

    def test_invalid_classes_and_g(self):
        self.assertEqual(S.classify_invalid({"replies": ["x\nAction: [1 2 3] 1"]}), "action_at_line_start")
        self.assertEqual(S.classify_invalid({"replies": ["so Action: [1, 2, 3, 1]"]}), "action_not_at_line_start")
        self.assertEqual(S.classify_invalid({"replies": ["nothing"]}), "no_action_text")
        self.assertEqual([S.g_class(g) for g in (-1, 0, 0.5, 1)], ["below_0", "0", "between_0_and_1", "1_or_more"])


def make_row(task, seed, success, g=0.0, valid=True, nsteps=None):
    nsteps = nsteps or (1 if success else 3)
    obs = json.dumps({"hand_pos": "[0.0 0.6 0.2]", "puck_pos": "[0.1 0.7 0.02]", "goal_pos": "[0.3 0.8 0.02]"})
    steps = [{"t": i + 1, "action": [0.3, 0.8, 0.02, g], "action_valid": valid,
              "replies": ["Action: [0.3, 0.8, 0.02, %s]" % g if valid else "no action"]} for i in range(nsteps)]
    return {"seed": seed, "success": success, "success_inner_any": success, "first_success_step": nsteps if success else None,
            "num_steps": nsteps, "invalid_actions": 0 if valid else nsteps, "first_observation": obs,
            "transcript": [{"role": "system", "content": "sys"}], "steps": steps}


def build_root(root: Path, student_wins=("window-close",), complete=True, bad_seed_cell=None):
    for arm, folder in S.ARMS:
        d = root / folder
        d.mkdir(parents=True)
        for cell in S.planned_cells():
            seeds = S.distinct_task_seeds(cell["n"], cell["make_seed"])
            if bad_seed_cell == (folder, cell["task"]):
                seeds = seeds[:-1]
            rows = []
            for k, s in enumerate(seeds):
                if arm == "student":
                    ok = cell["task"] in student_wins and k % 2 == 0
                    rows.append(make_row(cell["task"], s, ok, g=-1.0 if k % 3 == 0 else 1.0))
                else:
                    ok = cell["task"] == "faucet-close" and k < 5
                    rows.append(make_row(cell["task"], s, ok, valid=(cell["task"] != "box-close")))
            p = d / f"{cell['role']}__{cell['task']}.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
            summ = {"complete": complete, "stopped": None}
            (d / (p.name + ".summary.json")).write_text(json.dumps(summ), encoding="utf-8", newline="\n")


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


class TestEndToEnd(unittest.TestCase):
    def test_run_check_and_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "runs", Path(tmp) / "out"
            build_root(root)
            args = ["--runs-root", str(root), "--out", str(out), "--skip-report-comparison"]
            self.assertEqual(S.main(args), 0)
            self.assertEqual(S.main(args + ["--check"]), 0)
            first = {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*") if p.is_file()}
            self.assertEqual(S.main(args), 0)  # byte-identical rerun
            second = {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*") if p.is_file()}
            self.assertEqual(first, second)
            self.assertEqual(len(first), 8)  # 4 tables + sha list + 3 figures (no comparison)
            for b in first.values():
                self.assertNotIn(b"\r", b)

            cells = {(r["role"], r["task"], r["arm"]): r for r in read_csv(out / "tables/cells.csv") if r["row_type"] == "cell"}
            wc = cells[("heldout", "window-close", "student")]
            self.assertEqual((wc["n"], wc["successes"]), ("30", "15"))
            ps = cells[("intask", "plate-slide", "student")]
            self.assertEqual((ps["n"], ps["rows_in_file"], ps["dropped_rows"]), ("8", "10", "2"))
            bc = cells[("heldout", "box-close", "untrained")]
            self.assertEqual((bc["invalid_steps"], bc["episodes_all_invalid"]), ("90", "0"))
            pooled = {(r["task"], r["arm"]): r for r in read_csv(out / "tables/cells.csv") if r["row_type"] == "pooled" and r["role"] == "heldout"}
            self.assertEqual(pooled[("ALL", "student")]["successes"], "15")
            self.assertEqual(pooled[("ALL", "untrained")]["successes"], "5")

            paired = read_csv(out / "tables/paired_tests.csv")
            prim = next(r for r in paired if r["status"] == "registered-primary" and r["scope"] == "pooled")
            self.assertEqual((prim["n"], prim["only_student"], prim["only_untrained"], prim["both"], prim["neither"]), ("300", "15", "5", "0", "280"))
            self.assertEqual(prim["p_exact_two_sided"], S.fmt_p(S.mcnemar_exact_p(15, 5)))
            sign = next(r for r in paired if r["status"] == "registered-primary" and r["scope"] == "task-level")
            self.assertEqual((sign["task_wins"], sign["task_ties"], sign["task_losses"]), ("1", "8", "1"))
            self.assertIn("not enough non-tied tasks", sign["note"])
            ins = read_csv(out / "tables/instances.csv")
            self.assertEqual(len(ins), 960)
            self.assertEqual(sum(1 for r in ins if r["in_analysis"] == "0"), 4)

            beh = {(r["role"], r["task"], r["arm"], r["metric"]): (int(r["numerator"]), int(r["denominator"])) for r in read_csv(out / "tables/behaviour.csv")}
            self.assertEqual(beh[("heldout", "push", "student", "first_valid_xyz_equals_goal_pos")], (30, 30))
            self.assertEqual(beh[("heldout", "box-close", "untrained", "invalid_steps_action_not_at_line_start")], (0, 90))
            self.assertEqual(beh[("heldout", "box-close", "untrained", "invalid_steps_no_action_text")], (90, 90))
            self.assertEqual(beh[("heldout", "push", "student", "episodes_30_steps_one_distinct_valid_action")][1], 0)

            sha = (out / "tables/raw_files.sha256").read_text().splitlines()
            self.assertEqual(len(sha), 80)
            self.assertTrue(all(l[64:66] == "  " and "\\" not in l and "*" not in l for l in sha))
            self.assertTrue(sha[0].endswith("base-q17/heldout__box-close.jsonl"))
            for name in ("heldout_by_task", "paired_discordance", "success_by_role"):
                self.assertTrue((out / f"figures/{name}.svg").read_text().startswith("<svg"))

            (out / "tables/cells.csv").write_text("changed\n")
            self.assertEqual(S.main(args + ["--check"]), 1)

    def test_incomplete_cell_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs"
            build_root(root, complete=False)
            with self.assertRaises(SystemExit) as cm:
                S.main(["--runs-root", str(root), "--out", str(Path(tmp) / "o"), "--skip-report-comparison"])
            self.assertIn("complete", str(cm.exception))

    def test_wrong_seed_list_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs"
            build_root(root, bad_seed_cell=("expert-mt-q17", "push"))
            with self.assertRaises(SystemExit) as cm:
                S.main(["--runs-root", str(root), "--out", str(Path(tmp) / "o"), "--skip-report-comparison"])
            self.assertIn("seeds differ", str(cm.exception))

    def test_infrastructure_error_row_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs"
            build_root(root)
            p = root / "base-q17" / "stage2__push.jsonl"
            rows = [json.loads(l) for l in p.read_text().splitlines()]
            rows[0].update({"errored": True, "error_class": "llm_infra"})
            p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
            with self.assertRaises(SystemExit) as cm:
                S.main(["--runs-root", str(root), "--out", str(Path(tmp) / "o"), "--skip-report-comparison"])
            self.assertIn("infrastructure", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
