import unittest

from pilot import grasp_intervention


class GraspInterventionTests(unittest.TestCase):
    def test_fires_only_on_the_mid_close_near_state(self):
        mid_close_near = {"aperture": "unknown", "proximity": "near"}
        other_states = (
            None,
            {"aperture": "open", "proximity": "near"},
            {"aperture": "unknown", "proximity": "far"},
            {"aperture": "closed", "proximity": "near"},
            {},
        )
        for entering in other_states:
            action, flag = grasp_intervention([0.1, 0.2, 0.3, -1.0], entering, 0.2)
            self.assertIsNone(flag)
            self.assertEqual(list(action), [0.1, 0.2, 0.3, -1.0])

    def test_sustains_close_and_rises_from_measured_hand(self):
        action, flag = grasp_intervention([0.1, 0.2, 0.019, -1.0],
                                          {"aperture": "unknown", "proximity": "near"}, 0.07)
        self.assertEqual(flag, {"grip": True, "rise": True})
        self.assertEqual(round(float(action[0]), 9), 0.1)
        self.assertEqual(round(float(action[1]), 9), 0.2)
        self.assertEqual(round(float(action[2]), 9), 0.12)
        self.assertEqual(round(float(action[3]), 9), 0.6)

    def test_rise_is_capped(self):
        action, _ = grasp_intervention([0.0, 0.0, 0.5, 1.0],
                                       {"aperture": "unknown", "proximity": "near"}, 0.33)
        self.assertEqual(round(float(action[2]), 9), 0.35)
        self.assertEqual(round(float(action[3]), 9), 0.6)


if __name__ == "__main__":
    unittest.main()
