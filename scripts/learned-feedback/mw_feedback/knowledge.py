"""Learned knowledge (knowledge_mw/<env>.json) -> Spec: the family, its plan constants and required facts.

Moved unchanged from feedback_mw.py (refactor 2026-12-10); feedback_mw.py re-exports every name."""

import json
import os
import pathlib
from dataclasses import dataclass

from mw_tasks import TASKS


AXES = "xyz"



STAGES = {
    "reach": ["reach"],
    "grasp": ["approach", "grasp", "carry", "place"],
    "insert": ["approach", "grasp", "carry", "place"],
    "push": ["position", "push"],
    "press": ["position", "press"],
    "linear": ["position", "slide"],
    "rotate": ["position", "turn"],
    "tool": ["approach", "grasp", "position", "push"],
}



CONTACT = ("push", "press", "linear", "rotate")



CLEAR = 0.08          # plan constant: height above the contact point for moving over the object



def knowledge_path(env_name):
    d = os.environ.get("FEEDBACK_KNOWLEDGE_DIR")
    base = pathlib.Path(d) if d else pathlib.Path(__file__).resolve().parent.parent / "knowledge_mw"
    return base / f"{env_name}.json"



def _get(d, *path, default=None):
    for p in path:
        if not isinstance(d, dict) or d.get(p) is None:
            return default
        d = d[p]
    return d



REQ_ALL = [("controller", "max_move_per_step"), ("target", "axes"), ("target", "point"), ("success", "radius"),
           ("gripper", "open_value"), ("gripper", "close_value"), ("gripper", "open_level"),
           ("gripper", "closed_level"), ("gripper", "closed_below")]



REQ_GRASP = [("grasp", "hover_dz"), ("grasp", "best_target_dz"), ("grasp", "align_xy"), ("grasp", "close_max_start_dz"), ("carry", "max_step_kept"),
             ("held_model", "table"), ("carry", "rate_closing"), ("carry", "rate_not_closing")]



REQ_CONTACT = [("contact", "along"), ("contact", "vperp"), ("contact", "closed_rate"), ("contact", "gain_ratio"),
               ("contact", "rel_median"), ("contact", "obj_step"), ("contact", "by_offset")]



@dataclass
class Spec:
    env: str
    max_steps: int
    K: dict
    cfg: dict
    family: str = ""



def plan_choice(K):
    """Contact families: 'contact' (push it) or 'hold' (grasp it and carry it), as learned from guided play
    (K['plan']); FEEDBACK_PLAN overrides it so the build can play each plan before choosing."""
    return os.environ.get("FEEDBACK_PLAN") or (K.get("plan") or {}).get("choice") or "contact"



def supports(env_name):
    return env_name in TASKS



def make_spec(env_name, max_steps):
    if env_name not in TASKS:
        raise RuntimeError(f"{env_name} is not in mw_tasks.py")
    p = knowledge_path(env_name)
    if not p.exists():
        raise RuntimeError(f"No knowledge at {p}. Run mw_play.py then analyze_mw.py first.")
    K = json.load(open(p))
    cfg = TASKS[env_name]
    fam = cfg["family"]
    if fam in CONTACT and plan_choice(K) == "hold":
        # learned plan choice (analyze_mw.learn_plan): in program-guided play this push task got to its target more
        # often by holding the object (grasp plan, carried low) than by pushing it; push-back 0.98 vs 0.83
        fam = "grasp"
    req = REQ_ALL + (REQ_GRASP if fam in ("grasp", "insert", "tool") else []) + \
        (REQ_CONTACT if fam in CONTACT + ("tool",) else []) + \
        ([("coast", "rate")] if fam in MOVING else []) + ([("strength", "best_cmd")] if fam in CONTACT + ("tool",) else []) + ([("hinge", "circle")] if fam == "rotate" else [])
    missing = [".".join(q) for q in req if _get(K, *q) is None]
    if missing:
        raise RuntimeError(f"Knowledge file lacks {missing}; collect more play and re-run analyze_mw.py.")
    return Spec(env=env_name, max_steps=max_steps, K=K, cfg=cfg, family=fam)



# push and rotate families: the object keeps moving after a push (learned 'coast'); a turning object moves on a
# learned circle ('hinge'). Both are stated as facts. The rotate plan (decide_moving) also aims at where the object
# will be while positioning, moves to the contact point without lifting unless the path would hit the object or the
# door slab, and pushes less near the target so the coast does not overshoot. Push keeps the common contact plan
# (on tuning seeds the rotate-style plan did worse for a small free puck). Other families never use any of this.
MOVING = ("push", "rotate")
