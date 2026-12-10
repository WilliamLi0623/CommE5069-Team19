"""The target point: learned per task, located online when it varies between episodes; what moves to it.

Moved unchanged from feedback_mw.py (refactor 2026-12-10); feedback_mw.py re-exports every name."""

from typing import Optional

import numpy as np

from .knowledge import AXES
from .state import State


def target_point(spec, s, first: Optional[State], traj=None):
    f = first or s
    v = []
    for k, ax in enumerate(AXES):
        a = spec.K["target"]["axes"][ax]
        base = {"const": 0.0, "goal": s.goal[k], "obj_start": f.obj[k], "hand_start": f.hand[k],
                "tool_start": f.tool[k] if f.tool is not None else np.nan}[a["anchor"]]
        v.append(base + a["offset"])
    T0 = np.array(v)
    return locate_target(spec, T0, traj) if traj else T0



LOCATE_MIN_SPREAD = 0.01   # an axis whose learned target varies more than this between episodes is located online



MISMATCH = 0.005     # first distance reading off the learned target by more than this: fit the target to the readings



def locate_target(spec, T0, traj):
    """The target varies between episodes along some axis and is not observed (learned spread > LOCATE_MIN_SPREAD),
    but the env reports the object's distance to it every step (info 'obj_to_target', the learned success distance):
    the point that fits this episode's readings, held near the learned one by its spread on each axis. One reading
    puts it on a sphere around the object (the point on it nearest the learned one); as the object moves the readings
    pin it down. plate-slide-back: x varies by 0.054 between episodes, success needs < 0.07."""
    K = spec.K
    sp = np.array([K["target"]["axes"][ax].get("spread", 0.0) for ax in AXES])
    if K["success"].get("distance_source") != "obj_to_target" or spec.family == "tool":
        return T0
    rd = [(r.state.obj, float(r.info["obj_to_target"])) for r in traj
          if r.info and r.info.get("obj_to_target") is not None and r.state.obj is not None]
    if not rd:
        return T0
    sc = np.asarray(K["target"].get("scale", [1.0, 1.0, 1.0]), dtype=float)
    if not (sp > LOCATE_MIN_SPREAD).any():
        if mover(spec) != "obj":       # the reading is about the moved object; reach moves the hand (offset tcp)
            return T0
        # the target never varied in play; fit it only if this episode's first reading contradicts it (handle-press
        # seed 49: the handle started 0.02 lower than in play, so 'start - 0.096' was 0.018 below the real target)
        if abs(float(np.linalg.norm(sc * (rd[0][0] - T0))) - rd[0][1]) <= MISMATCH:
            return T0
        sp = np.full(3, LOCATE_MIN_SPREAD * 1.01)
    free = sp > LOCATE_MIN_SPREAD
    O = np.array([o for o, _ in rd])
    D = np.array([d for _, d in rd])
    from scipy.optimize import least_squares

    def res(x):
        T = T0.copy()
        T[free] = x
        dist = np.linalg.norm(sc * (O - T), axis=1)
        return np.concatenate([(dist - D) / 0.002, (x - T0[free]) / sp[free]])
    sol = least_squares(res, T0[free])
    T = T0.copy()
    T[free] = sol.x
    return T



def obj_key(spec):
    return spec.cfg["obj"]



def mover(spec):
    """The point whose distance to the target counts: the object, the hand (reach) or the tool."""
    return spec.K["target"]["point"]



def mover_pos(spec, s):
    return {"obj": s.obj, "hand": s.hand, "tool": s.tool}[mover(spec)]



def mover_key(spec):
    return {"obj": spec.cfg["obj"], "hand": "hand_pos", "tool": spec.cfg["tool"]}[mover(spec)]
