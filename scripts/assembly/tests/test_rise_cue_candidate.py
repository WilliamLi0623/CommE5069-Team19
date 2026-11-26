"""The teacher can select a sentence only for the prespecified visible state."""
import itertools
import json
import unittest

from feedback import DOMAINS, HANDCRAFTED, MAX_BYTES, FeedbackInput, explain_grasping, interpret
from lift_cue import CUE_CHOICES, lift_candidate_feedback, load_lift_candidate

WHEN = {"aperture": "unknown", "proximity": "near"}


def candidate(when, emit):
    return json.dumps({"version": 1, "rules": [{"when": when, "emit": emit}], "default": []})


class LiftCueCandidateTests(unittest.TestCase):
    def test_one_whitelist_sentence_with_exact_gate_and_bounded_rendering(self):
        for name, sentence in CUE_CHOICES.items():
            program = load_lift_candidate(candidate(WHEN, [name]))
            for values in itertools.product(*DOMAINS.values()):
                features = FeedbackInput(*values)
                base = explain_grasping(interpret(HANDCRAFTED, features))
                result = lift_candidate_feedback(base, features, program)
                if features.aperture == "unknown" and features.proximity == "near":
                    self.assertTrue(result.text.endswith(sentence))
                    self.assertEqual(result.message_ids[-1], name)
                    self.assertLessEqual(len(result.text.encode("ascii")), MAX_BYTES)
                    self.assertFalse(result.truncated)
                else:
                    self.assertEqual(result, base)

    def test_rejects_broadened_narrowed_and_arbitrary_rules(self):
        name = next(iter(CUE_CHOICES))
        for invalid in (
            candidate({"proximity": "near"}, [name]),
            candidate({**WHEN, "motion": "stationary"}, [name]),
            candidate(WHEN, ["arbitrary text 0.25"]),
            candidate(WHEN, ["uncertain"]),
            candidate(WHEN, []),
            candidate(WHEN, [name, name]),
            candidate(WHEN, list(CUE_CHOICES)[:2]),
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    load_lift_candidate(invalid)


if __name__ == "__main__":
    unittest.main()
