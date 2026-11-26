import itertools
import json
import unittest
from unittest.mock import patch

from feedback import DOMAINS, HANDCRAFTED, MAX_BYTES, FeedbackInput, interpret, explain_opening
from measure import measure_episode
from pilot import LocalLM, VECTOR_GRAMMAR
from provenance import CONFIG_DIR


DESIGN = json.loads((CONFIG_DIR / "reopen-mechanism-design.json").read_text())


def transition(index, aperture, *, injected=False, wrench_z=0.02):
    return dict(kind="transition", index=index, injected=injected, before={"wrench": [0, 0, 0.02]},
                after={"aperture": aperture, "hand": [0, 0, wrench_z], "wrench": [0, 0, wrench_z]})


class MechanismTests(unittest.TestCase):
    def test_mechanism_changes_only_the_empty_gripper_diagnosis(self):
        changed = 0
        for values in itertools.product(*DOMAINS.values()):
            baseline = interpret(HANDCRAFTED, FeedbackInput(*values))
            stronger = explain_opening(baseline)
            if "empty_gripper" in baseline.message_ids:
                self.assertEqual(stronger.text, baseline.text + " " + DESIGN["l2_message"])
                self.assertIn("opening_mechanism", stronger.message_ids)
                self.assertLessEqual(len(stronger.text.encode("ascii")), MAX_BYTES)
                changed += 1
            else:
                self.assertEqual(stronger, baseline)
        self.assertGreater(changed, 0)

    def test_deadline_uses_decision_indices_and_ignores_prefix(self):
        episode = dict(fault="empty_close", success=False, recovered=False)
        prefix = [transition(1, 0.9, injected=True), transition(2, 0.35, injected=True),
                  transition(3, 0.3, injected=True)]
        traces = (
            ([transition(4, 0.74), transition(5, 0.75)], 2, True),
            ([dict(kind="invalid_action", index=4), transition(5, 0.60), transition(6, 0.95)], 3, False),
            ([transition(4, 0.73), transition(5, 0.74)], None, False),
        )
        for tape, first, reached in traces:
            measured = measure_episode(episode, prefix + tape)
            self.assertEqual(measured["first_reopen_post_fault_decision"], first)
            self.assertEqual(measured["reopened_within_two_decisions"], reached)

    def test_harmony_constrains_the_final_content_not_the_assistant_header(self):
        cfg = dict(port=18951, model="gpt-oss-20b-mxfp4", max_tokens=88,
                   action_grammar=VECTOR_GRAMMAR, system_prompt="system instruction", harmony_prefill=True)
        agent = LocalLM(cfg, 3012)
        with patch("pilot.post", side_effect=[
            {"prompt": "rendered inputs<|start|>assistant"},
            {"content": "[0,0.6,0.2,-1]", "tokens_evaluated": 12, "tokens_predicted": 16,
             "stop_type": "eos"},
        ]) as request:
            content, _ = agent.generate("student prompt")
        self.assertEqual(content, "[0,0.6,0.2,-1]")
        self.assertEqual(agent.last["usage"], {"prompt_tokens": 12, "completion_tokens": 16})
        template, completion = request.call_args_list
        self.assertEqual(template.args[1], "apply-template")
        self.assertEqual(template.args[2]["messages"][-1]["content"], "student prompt")
        self.assertEqual(completion.args[1], "completion")
        body = completion.args[2]
        self.assertTrue(body["prompt"].endswith("<|start|>assistant<|channel|>final<|message|>"))
        self.assertEqual((body["n_predict"], body["seed"], body["grammar"]), (88, 3012, VECTOR_GRAMMAR))


if __name__ == "__main__":
    unittest.main()
