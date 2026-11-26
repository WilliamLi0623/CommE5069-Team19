import itertools
import unittest

from feedback import (
    DOMAINS, GRASP_MECHANISM, HANDCRAFTED, MAX_BYTES, FeedbackInput, explain_grasping, interpret,
)
from provenance import CONFIG_DIR


DESIGN = __import__("json").loads(
    (CONFIG_DIR / "post-reopen-grasp-cue-design.json").read_text())


class GraspMechanismTests(unittest.TestCase):
    def test_mechanism_changes_only_proximity_message(self):
        changed = 0
        for values in itertools.product(*DOMAINS.values()):
            baseline = interpret(HANDCRAFTED, FeedbackInput(*values))
            stronger = explain_grasping(baseline)
            if "proximity_only" in baseline.message_ids:
                self.assertEqual(stronger.text, baseline.text + " " + DESIGN["grasp_mechanism"])
                self.assertIn("grasping_mechanism", stronger.message_ids)
                changed += 1
            else:
                self.assertEqual(stronger, baseline)
            self.assertLessEqual(len(stronger.text.encode("ascii")), MAX_BYTES)
        self.assertGreater(changed, 0)

    def test_design_mechanism_matches_renderer(self):
        self.assertEqual(DESIGN["grasp_mechanism"], GRASP_MECHANISM)
        self.assertEqual(DESIGN["message_trigger"], ["proximity_only"])


if __name__ == "__main__":
    unittest.main()
