import dataclasses
import json
import unittest

from feedback import HANDCRAFTED, FeedbackInput, extract, interpret, load_program


def obs(hand=(0.0, 0.6, 0.2), wrench=(0.02, 0.6, 0.02), grip=0.85):
    # These are the four text fields emitted by LLF Assembly.
    def vec(values):
        return "[" + " ".join(f"{x:.3f}" for x in values) + "]"

    return json.dumps({"hand_pos": vec(hand), "wrench_pos": vec(wrench),
                       "peg_pos": vec((0.03, 0.8, 0.1)), "gripper": f"{grip:.3f}"})


def program(when, *messages):
    return json.dumps({"version": 1, "rules": [{"when": when, "emit": messages}],
                       "default": []})


class FeaturesTests(unittest.TestCase):
    def test_no_expert_or_environment_in_interface(self):
        data = extract(obs(), (0.0, 0.6, 0.2, 1.0), obs(grip=0.30))
        self.assertIsInstance(data, FeedbackInput)
        self.assertEqual(data.grasp, "empty_likely")
        self.assertEqual(data.aperture, "closed")
        self.assertIn("empty", interpret(HANDCRAFTED, data).text)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            data.grasp = "carried_likely"
        self.assertEqual(set(dataclasses.asdict(data)), {"aperture", "grasp", "proximity", "motion", "target"})

    def test_open_proximity_is_not_grasp(self):
        before = obs()
        after = obs(hand=(0.0, 0.6, 0.05))
        data = extract(before, (0.0, 0.6, 0.05, 0.0), after)
        self.assertEqual(data.grasp, "unknown")
        self.assertEqual(data.proximity, "near")
        self.assertIn("does not confirm", interpret(HANDCRAFTED, data).text)

    def test_lift_with_comotion_and_release(self):
        before = obs(hand=(0, 0.6, 0.05), grip=0.31)
        lifted = obs(hand=(0, 0.6, 0.15), wrench=(0.02, 0.6, 0.12), grip=0.31)
        released = obs(hand=(0, 0.6, 0.15), grip=0.82)
        grip = extract(before, (0.0, 0.6, 0.15, 0.6), lifted)
        self.assertEqual(grip.grasp, "carried_likely")
        drop = extract(lifted, (0.0, 0.6, 0.15, -1.0), released)
        self.assertEqual(drop.motion, "falling")
        self.assertIn("moved downward", interpret(HANDCRAFTED, drop).text)

    def test_inconsistent_evidence_and_timeout(self):
        before = obs(hand=(0, 0.6, 0.05), grip=0.31)
        after = obs(hand=(0, 0.6, 0.15), wrench=(0.02, 0.6, 0.12), grip=0.85)
        self.assertEqual(extract(before, (0.0, 0.6, 0.15, 0.0), after).grasp, "unknown")
        missed = extract(obs(), (0.4, 0.9, 0.4, 0.0), obs())
        self.assertEqual(missed.target, "underreached")
        self.assertIn("target", interpret(HANDCRAFTED, missed).text)
        self.assertNotIn("completed", interpret(HANDCRAFTED, missed).text)

    def test_no_progress_and_bad_schema(self):
        data = extract(obs(), (0.0, 0.6, 0.2, 0.0), obs())
        self.assertEqual(data.motion, "stationary")
        self.assertEqual(data.target, "reached")
        with self.assertRaises(ValueError):
            extract(obs(), (0.0, 0.6, 0.2, 0.0), '{"expert_action": "unexpected"}')


class ProgramTests(unittest.TestCase):
    def test_deterministic_and_bounded(self):
        data = FeedbackInput("closed", "empty_likely", "far", "stationary", "underreached")
        candidate = load_program(program({"grasp": "empty_likely", "target": "underreached"},
                                         "empty_gripper", "underreach"))
        one = interpret(candidate, data)
        self.assertEqual(one, interpret(candidate, data))
        self.assertLessEqual(len(one.text.encode("ascii")), 128)
        self.assertEqual(one.message_ids[0], "empty_gripper")

    def test_default_abstains_safely(self):
        compiled = load_program('{"version": 1, "rules": [], "default": []}')
        data = FeedbackInput("unknown", "unknown", "unknown", "unknown", "unknown")
        self.assertEqual(interpret(compiled, data).message_ids, ())

    def test_rejects_non_schema_and_unfounded_outputs(self):
        invalid = (
            program({"expert_action": "known"}, "uncertain"),
            program({"grasp": "invalid"}, "uncertain"),
            program({"grasp": "unknown"}, "[0.0, 0.6, 0.03, 1.0]"),
            program({"grasp": "unknown"}, "empty_gripper"),
            program({"grasp": "unknown"}, "__import__('os').environ"),
            program({"grasp": "unknown"}, "uncertain", "uncertain"),
            '{"version": 1, "version": 1, "rules": [], "default": []}',
            '{"version": true, "rules": [], "default": []}',
            '{"version": 1, "rules": [], "default": ["underreach"]}',
            '{"version": 1, "rules": [], "default": [], "tool": "requests"}',
        )
        for candidate in invalid:
            with self.subTest(candidate=candidate):
                with self.assertRaises(ValueError):
                    load_program(candidate)


if __name__ == "__main__":
    unittest.main()
