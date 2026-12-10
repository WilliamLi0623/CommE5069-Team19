"""The generic Meta-World feedback program, split by concern (feedback_mw.py is the entry point).

  knowledge  Learned knowledge (knowledge_mw/<env>.json) -> Spec: the family, its plan constants and required facts.
  state      Observation parsing: State (hand, gripper, object keys) and the per-step Record; small vector helpers.
  target     The target point: learned per task, located online when it varies between episodes; what moves to it.
  hold       Gripper reading and the hold check (grasp families): is the object held, did it rise with the hand.
  contact    Contact families (push / press / linear / rotate, tool): contact point, start pose, approach, pushing.
  route      Routing around obstacles learned from play: walls, blocked rises, sideways stops while travelling.
  plan       Stage + waypoint each step: the family plans (reach, grasp/insert, contact, tool) and their recoveries.
  text       Feedback text: instruction, learned-fact sentences, stage goals, diagnostics and make_feedback (levels).

Import order is the list order: a module only imports from modules above it."""
