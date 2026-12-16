"""Offline unit tests for the 50-task open/closed-loop and blind one-shot code synthesis ablations."""
from __future__ import annotations

import csv
import importlib.util
import json
import pathlib
import unittest
import numpy as np

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent.parent
REPO_ROOT = SCRIPTS_DIR.parent.parent
POL_DIR = SCRIPTS_DIR / "oneshot_policies_all50"
RES_DIR = REPO_ROOT / "results" / "learned-feedback-eval" / "gen2"


def _load(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestProfAblations(unittest.TestCase):
    def test_all_51_oneshot_modules_execute_valid_actions(self) -> None:
        specs = json.loads((POL_DIR / "all50_seed1_specs.json").read_text(encoding="utf-8"))
        self.assertEqual(len(specs), 50)

        uni = _load(POL_DIR / "universal_policy.py", "universal_policy")
        self.assertTrue(hasattr(uni, "act"))

        for task, info in sorted(specs.items()):
            obs0 = info["obs0"]
            pt_path = POL_DIR / "per_task" / f"{task}.py"
            self.assertTrue(pt_path.is_file(), f"Missing per_task module for {task}")
            pt = _load(pt_path, f"pt_{task.replace('-', '_')}")
            self.assertTrue(hasattr(pt, "act"), f"Missing act() in {task}")

            # Step 0 and Step 1 with history
            a_u0 = np.asarray(uni.act(task, obs0, 0, []), dtype=float).reshape(-1)
            a_p0 = np.asarray(pt.act(obs0, 0, []), dtype=float).reshape(-1)
            for label, arr in (("uni_s0", a_u0), ("pt_s0", a_p0)):
                self.assertEqual(arr.shape, (4,), f"{task} {label} wrong shape")
                self.assertTrue(np.all(np.isfinite(arr)), f"{task} {label} non-finite")
                self.assertTrue(np.all((arr >= -1.0) & (arr <= 1.0)), f"{task} {label} out of [-1, 1]")

            hist = [(obs0, [float(x) for x in a_p0], 0.0)]
            a_u1 = np.asarray(uni.act(task, obs0, 1, hist), dtype=float).reshape(-1)
            a_p1 = np.asarray(pt.act(obs0, 1, hist), dtype=float).reshape(-1)
            self.assertEqual(a_u1.shape, (4,))
            self.assertEqual(a_p1.shape, (4,))

    def test_committed_result_tables_cross_check(self) -> None:
        ovc = json.loads((RES_DIR / "prof_ablations_open_vs_closed.json").read_text(encoding="utf-8"))
        one = json.loads((RES_DIR / "prof_ablations_oneshot_eval.json").read_text(encoding="utf-8"))
        with (RES_DIR / "prof_ablations_per_task.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        self.assertEqual(len(rows), 50)
        self.assertEqual(sum(1 for r in rows if r["split"] == "STAY_27"), 27)
        self.assertEqual(sum(1 for r in rows if r["split"] == "OTHER_23"), 23)
        self.assertEqual(one["universal_clean_errors"], 0)
        self.assertEqual(one["per_task_clean_errors"], 0)

        expected_all50 = {
            "OL_Direct_clean": 687,
            "OL_InternalSim_clean": 790,
            "CL_NoRecovery_clean": 864,
            "CL_Full_clean": 925,
            "OneShot_Uni_clean": 744,
            "OneShot_PT_clean": 631,
            "OL_Direct_noisy": 449,
            "OL_InternalSim_noisy": 514,
            "CL_NoRecovery_noisy": 757,
            "CL_Full_noisy": 775,
            "OneShot_Uni_noisy": 492,
            "OneShot_PT_noisy": 579,
        }
        for col, exp in expected_all50.items():
            self.assertEqual(sum(int(r[col]) for r in rows), exp, f"Mismatch on {col}")

        for arm_col in ("OL_Direct_clean", "OL_InternalSim_clean", "CL_NoRecovery_clean", "CL_Full_clean",
                        "OL_Direct_noisy", "OL_InternalSim_noisy", "CL_NoRecovery_noisy", "CL_Full_noisy"):
            self.assertEqual(ovc["totals_all50"][arm_col], expected_all50[arm_col])
            self.assertEqual(
                ovc["totals_stay27"][arm_col] + ovc["totals_other23"][arm_col],
                ovc["totals_all50"][arm_col],
            )


if __name__ == "__main__":
    unittest.main()
