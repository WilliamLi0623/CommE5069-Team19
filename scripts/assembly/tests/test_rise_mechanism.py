import itertools
import json
import unittest

from feedback import (
    DOMAINS, HANDCRAFTED, MAX_BYTES, RISE_MECHANISM, FeedbackInput, explain_grasping,
    explain_rising, interpret,
)
from provenance import CONFIG_DIR


DESIGN = json.loads((CONFIG_DIR / "post-reopen-grasp-rise-design.json").read_text())
ORDER = {name: index for index, name in enumerate(DOMAINS)}


class RiseMechanismTests(unittest.TestCase):
    def test_rising_changes_only_the_mid_close_near_state(self):
        changed = 0
        for values in itertools.product(*DOMAINS.values()):
            data = FeedbackInput(*values)
            baseline = interpret(HANDCRAFTED, data)
            grasped = explain_grasping(baseline)
            stronger = explain_rising(grasped, data)
            state = (values[ORDER["aperture"]] == "unknown"
                     and values[ORDER["proximity"]] == "near")
            self.assertEqual(stronger.text.endswith(RISE_MECHANISM), state, values)
            self.assertEqual("rising_mechanism" in stronger.message_ids, state, values)
            if state:
                self.assertEqual(grasped, baseline, values)
                expected = " ".join(part for part in
                                    (baseline.progress, baseline.explanation, RISE_MECHANISM) if part)
                self.assertEqual(stronger.text, expected, values)
                changed += 1
            self.assertLessEqual(len(stronger.text.encode("ascii")), MAX_BYTES, values)
        self.assertGreater(changed, 0)

    def test_design_matches_renderer_constants(self):
        self.assertEqual(DESIGN["rising_mechanism"], RISE_MECHANISM)
        self.assertEqual(DESIGN["arms"], ["B3-workspace", "L3-workspace", "L3R-workspace"])


if __name__ == "__main__":
    unittest.main()
