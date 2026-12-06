"""G2: the feedback program of the G2 batch (definition: G2-SPEC.md, revision 1).

G2 is G1 (llf_eval/g1.py, imported and not copied) plus one rule, BEYOND: when the hand is at
least 0.040 further toward the goal than the object, measured along the object-to-goal line in
the horizontal plane, one extra sentence with that number is inserted after the gripper sentence
(or PUSH) and before the object sentences; then the limits of G1 section 7 apply. All decisions use
integer thousandths; there is no floating-point arithmetic in any decision. Standard library only.

Public interface: G2Error, G2_VERSION, MAX_SENTENCES, MAX_TOKENS, token_measure, TEMPLATES,
G2 (reset, step, last_types).
"""

import math
from typing import Any, List

from . import g1 as _g1
from .g1 import MAX_SENTENCES, MAX_TOKENS, fmt, parse, parse_action, token_measure

G2_VERSION = "g2-1"

BEYOND = "BEYOND"

# The 15 templates of G1 and the new one (G2-SPEC G2-5). The apostrophe in "goal's" is ASCII.
TEMPLATES = dict(_g1.TEMPLATES)
TEMPLATES[BEYOND] = ("Measured along the straight line from the object to the goal in (x, y), "
                     "the hand is {d} beyond the object, on the goal's side.")

BEYOND_MIN = 40               # hand at least this far (thousandths) beyond the object
BEYOND_SILENT_L2 = 100        # object closer to the goal than 0.010 (L2 < 100): silent


class G2Error(Exception):
    """Bad observation text, bad action, or any unexpected failure inside G2 (not a G1Error)."""


def beyond_number(hand, obj, goal):
    """The BEYOND distance in thousandths (an int) when the rule fires, else None (G2-SPEC G2-3)."""
    ux = goal[0] - obj[0]
    uy = goal[1] - obj[1]
    vx = hand[0] - obj[0]
    vy = hand[1] - obj[1]
    l2 = ux * ux + uy * uy
    if l2 < BEYOND_SILENT_L2:
        return None
    p = ux * vx + uy * vy
    if p < 0 or p * p < BEYOND_MIN * BEYOND_MIN * l2:
        return None
    return (math.isqrt((4 * p * p) // l2) + 1) // 2


class G2(_g1.G1):
    """Per-episode feedback state. reset(obs0) once, then step(obs, action) after every action."""

    # -- public -------------------------------------------------------------

    def reset(self, obs0: str) -> None:
        try:
            super().reset(obs0)
        except G2Error:
            raise
        except Exception as exc:  # includes G1Error of the shared code
            self._ready = False
            self.last_types = []
            raise G2Error(repr(exc))

    def step(self, obs: str, action: Any) -> str:
        try:
            return self._step(obs, action)
        except G2Error:
            raise
        except Exception as exc:  # includes G1Error of the shared code
            raise G2Error(repr(exc))

    # -- one step ------------------------------------------------------------

    def _step(self, obs: str, action: Any) -> str:
        self.last_types = []
        if not self._ready:
            raise G2Error("step() before reset()")
        t = self.t + 1
        p = parse(obs)
        act = parse_action(action)
        g = act[3] if act is not None else None
        req = act[:3] if act is not None else None

        out: List[_g1.Sentence] = []
        out += self._rule1_or_push(t, p, act, g)
        out += self._beyond(p)
        still_hobj = self._rule2(t, p, out)
        out += self._rule3(t, p, act, req)
        if still_hobj is not None:
            out.append(still_hobj)
        out = out[:MAX_SENTENCES]
        while out and token_measure(" ".join(s[1] for s in out)) > MAX_TOKENS:
            out.pop()

        # commit: state changes of kept sentences, then the per-step bookkeeping
        for _, _, updates in out:
            for name, value in updates.items():
                setattr(self, name, value)
        self.t = t
        self.prev = p
        self.g_prev = g if act is not None else 0
        self.last_types = [s[0] for s in out]
        return " ".join(s[1] for s in out)

    def _beyond(self, p: _g1.Fields) -> List[_g1.Sentence]:
        """The BEYOND rule: active only when the gripper reading is missing (as PUSH is)."""
        if p.x is not None or p.hand is None or p.obj is None or p.goal is None:
            return []
        n = beyond_number(p.hand, p.obj, p.goal)
        if n is None:
            return []
        return [(BEYOND, TEMPLATES[BEYOND].format(d=fmt(n)), {})]
