"""Regression tests for a shared, physically verified reopening prefix."""
import json
import math
import unittest

from pilot import make_prefix, physical_record
from provenance import CONFIG_DIR


class PostReopenTests(unittest.TestCase):
    def test_prefix_preserves_existing_closed_state_and_reopens_without_lifting(self):
        design = json.loads((CONFIG_DIR / "post-reopen-workspace-design.json").read_text())
        for seed in design["seeds"]:
            with self.subTest(seed=seed):
                original, original_ok = make_prefix(seed, "empty_close")
                tape, eligible = make_prefix(seed, "empty_close", post_reopen=True)
                self.assertTrue(original_ok and eligible)
                self.assertEqual(len(tape), 5)
                self.assertEqual([physical_record(row) for row in tape[:3]],
                                 [physical_record(row) for row in original])
                expected = [round(value, 3) for value in tape[2]["after"]["hand"]] + [-1.0]
                self.assertEqual([row["action"] for row in tape[3:]], [expected, expected])
                self.assertGreaterEqual(tape[-1]["after"]["aperture"], 0.75)
                self.assertLessEqual(math.dist(tape[0]["before"]["wrench"], tape[-1]["after"]["wrench"]), 0.004)
                self.assertFalse(any(row["success"] for row in tape))


if __name__ == "__main__":
    unittest.main()
