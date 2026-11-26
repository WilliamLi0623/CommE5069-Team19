import unittest

from feedback import FeedbackInput
from probe_reopen_trap import reopen_feedback, trap_gate


class ReopenTrapTests(unittest.TestCase):
    def test_closed_near_and_closed_in_distance_gap_can_trigger(self):
        for proximity in ("near", "unknown", "far"):
            with self.subTest(proximity=proximity):
                data = FeedbackInput("closed", "unknown", proximity, "stationary", "reached")
                self.assertTrue(trap_gate(data, 0.020, 0.019))

    def test_movement_or_visible_lift_blocks_the_cue(self):
        closed = FeedbackInput("closed", "unknown", "near", "stationary", "reached")
        opened = FeedbackInput("open", "unknown", "near", "stationary", "reached")
        moving = FeedbackInput("closed", "unknown", "near", "co_motion", "reached")
        self.assertFalse(trap_gate(closed, 0.026, 0.019))
        self.assertFalse(trap_gate(moving, 0.020, 0.019))
        self.assertFalse(trap_gate(opened, 0.020, 0.019))

    def test_recovery_arm_adds_only_the_prespecified_sentence(self):
        base = "This observation does not verify a grasp."
        cue = "Restore finger clearance by opening before trying to grasp again."
        self.assertEqual(reopen_feedback(base, "L3", True, cue, 128), base)
        self.assertEqual(reopen_feedback(base, "L3_reopen", False, cue, 128), base)
        self.assertEqual(reopen_feedback(base, "L3_reopen", True, cue, 128), base + " " + cue)
        with self.assertRaises(ValueError):
            reopen_feedback(base, "L3_reopen", True, cue, 25)
