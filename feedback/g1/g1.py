"""G1: the feedback program of the G1 batch (definition: G1-SPEC.md, revision 4).

After every action G1 returns zero to three English sentences about the gripper
reading, the object, the hand and the position the agent asked for. It reads only
the observation text, the agent's own executed action and its own step counter.
All decisions use integer thousandths; there is no floating-point arithmetic in
any decision. Standard library only.

Public interface: G1Error, MAX_SENTENCES, MAX_TOKENS, token_measure, G1
(reset, step, last_types).
"""

import decimal
import json
import math
import numbers
import re
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

MAX_SENTENCES = 3
MAX_TOKENS = 110

# Sentence type names (G1.last_types uses these).
EMPTY = "EMPTY"
HOLDING = "HOLDING"
CMD_OPEN = "CMD_OPEN"
OPEN = "OPEN"
CHANGE = "CHANGE"
PUSH = "PUSH"
MOVE = "MOVE"
MOVE_NOGOAL = "MOVE_NOGOAL"
STILL = "STILL"
SHORT = "SHORT"
SHORT_H = "SHORT_H"
STUCK = "STUCK"
HOBJ_ABOVE = "HOBJ_ABOVE"
HOBJ_BELOW = "HOBJ_BELOW"
HOBJ_LEVEL = "HOBJ_LEVEL"

# Sentence templates (G1-SPEC section 6). The apostrophe in STUCK is ASCII.
TEMPLATES = {
    EMPTY: "The fingers are closed with nothing between them (gripper reading {x}).",
    HOLDING: "The fingers are closed on something (gripper reading {x}).",
    CMD_OPEN: "You sent a closing value, but the fingers are still open (gripper reading {x}).",
    OPEN: "The fingers are open (gripper reading {x}).",
    CHANGE: "The gripper reading changed from {x0} to {x}.",
    PUSH: "Your last action sent a closing gripper value.",
    MOVE: "The object moved {D} {span}; its distance to the goal went from {a} to {b}.",
    MOVE_NOGOAL: "The object moved {D} {span}.",
    STILL: "The object is still within 0.005 of where it was {ago}.",
    SHORT: "The hand is {d} away from the position you sent.",
    SHORT_H: "The hand is {d} away from the position you sent, horizontally.",
    STUCK: "The hand's height has stopped at {h}, above the z = {z} you sent.",
    HOBJ_ABOVE: "The hand is {dz} above the object and {r} from it horizontally.",
    HOBJ_BELOW: "The hand is {dz} below the object and {r} from it horizontally.",
    HOBJ_LEVEL: "The hand is level with the object and {r} from it horizontally.",
}

# Thresholds in thousandths (G1-SPEC section 5).
CLOSED_EMPTY_BELOW = 320      # reading below this after a closing value: nothing between the fingers
HOLD_LOW = 320                # steady reading range of a held object
HOLD_HIGH = 600
OPEN_AT = 950                 # reading at or above this: fingers open
STEADY_BELOW = 10             # |dx| below this: reading steady
EMPTY_REPEAT = 3              # an EMPTY judgement is repeated after this many steps
G_HOLD_LOW = 500              # closing values that count as a firm grip
G_HOLD_HIGH = 1000
MOVE_D2 = 25                  # object moved: squared distance >= 0.005**2
STALL_DZ = 1                  # hand height change of a stalled hand, at most
STALL_GAP = 5                 # hand at least this much above the requested height
SHORT_D2 = 100                # squared distance threshold, strict
STUCK_NEW = 10                # a new STUCK height must differ by more than this
STILL_EVERY = 3

_NUMBER_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_DIGIT_RE = re.compile(r"[0-9]")
_OTHER_RE = re.compile(r"[^\sA-Za-z0-9]")
_WORD_RE = re.compile(r"[A-Za-z]+")
_NUMBER_START_RE = re.compile(r"(?<![0-9.])[0-9]+")

# The decimal context of G1-SPEC section 3: every finite float converts exactly, whatever the
# global context says. Decimal exceptions (invalid operation, overflow) become G1Error.
_CTX = decimal.Context(prec=1000, rounding=decimal.ROUND_HALF_UP, Emax=999999, Emin=-999999)
_ONE = Decimal(1)
_THOUSAND = Decimal(1000)


class G1Error(Exception):
    """Bad observation text, bad action, or any unexpected failure inside G1."""


# ----------------------------------------------------------------------------
# numbers
# ----------------------------------------------------------------------------

def q(s: str) -> int:
    """Text of a number to integer thousandths, half away from zero."""
    try:
        with decimal.localcontext(_CTX):
            return int((Decimal(s) * _THOUSAND).quantize(_ONE, rounding=decimal.ROUND_HALF_UP))
    except decimal.DecimalException as exc:
        raise G1Error("number %r cannot be converted: %r" % (s, exc))


def qa(a: Any) -> int:
    """An action number to integer thousandths."""
    return q(repr(float(a)))


def fmt(v: int) -> str:
    """Integer thousandths to text, e.g. 291 -> 0.291, -5 -> -0.005."""
    return "%s%d.%03d" % ("-" if v < 0 else "", abs(v) // 1000, abs(v) % 1000)


def rsqrt(n: int) -> int:
    """Square root of a non-negative integer, rounded to the nearest integer."""
    r = math.isqrt(n)
    return r + 1 if n > r * r + r else r


def dist2(a: Tuple[int, ...], b: Tuple[int, ...], n: int = 3) -> int:
    return sum((a[i] - b[i]) ** 2 for i in range(n))


def dist(n: int) -> str:
    """Printed distance for a squared distance in thousandths."""
    return fmt(rsqrt(n))


def token_measure(text: str) -> int:
    """Upper bound of the real token count (G1-SPEC section 7)."""
    digits = len(_DIGIT_RE.findall(text))
    other = len(_OTHER_RE.findall(text))
    words = sum(-(-len(m) // 4) for m in _WORD_RE.findall(text))
    numbers = len(_NUMBER_START_RE.findall(text))
    return digits + other + words + numbers


# ----------------------------------------------------------------------------
# observation parsing
# ----------------------------------------------------------------------------

class Fields:
    """The parsed observation: each field is a tuple of integers, or None when missing."""

    def __init__(self, hand, x, obj, goal):
        self.hand = hand      # (hx, hy, hz)
        self.x = x            # gripper reading (int) or None
        self.obj = obj        # (ox, oy, oz)
        self.goal = goal      # (gx, gy, gz)


def _numbers(value: Any, count: int) -> Optional[Tuple[int, ...]]:
    text = value if isinstance(value, str) else str(value)
    found = _NUMBER_RE.findall(text)
    if len(found) != count:
        return None
    return tuple(q(s) for s in found)


def parse(obs_text: str) -> Fields:
    if not isinstance(obs_text, str):
        # the observation is text (spec section 3); json.loads would also accept bytes
        raise G1Error("observation is not text: %s" % type(obs_text).__name__)
    try:
        data = json.loads(obs_text)
    except (TypeError, ValueError) as exc:
        raise G1Error("observation is not valid JSON: %r" % (exc,))
    if not isinstance(data, dict):
        raise G1Error("observation is not a JSON object")
    hand = _numbers(data["hand_pos"], 3) if "hand_pos" in data else None
    if "gripper_distance_apart" in data:
        reading = _numbers(data["gripper_distance_apart"], 1)
    elif "gripper" in data:
        reading = _numbers(data["gripper"], 1)
    else:
        reading = None
    obj = _numbers(data["puck_pos"], 3) if "puck_pos" in data else None
    goal = _numbers(data["goal_pos"], 3) if "goal_pos" in data else None
    return Fields(hand, reading[0] if reading else None, obj, goal)


def _is_ndarray(action: Any) -> bool:
    """A numpy array, found by class name so that numpy need not be imported."""
    return any(c.__name__ == "ndarray" and c.__module__ == "numpy" for c in type(action).__mro__)


def parse_action(action: Any) -> Optional[Tuple[int, int, int, int]]:
    """None stays None; otherwise 4 finite non-bool real numbers become 4 integers in thousandths."""
    if action is None:
        return None
    if _is_ndarray(action):
        if getattr(action, "ndim", None) != 1:
            raise G1Error("action array is not one-dimensional")
    elif not isinstance(action, (list, tuple)):
        raise G1Error("action is not a list, tuple or one-dimensional array")
    items = list(action)
    if len(items) != 4:
        raise G1Error("action has %d elements, not 4" % len(items))
    values = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, numbers.Real):
            raise G1Error("action element is not a real number: %r" % (item,))
        try:
            number = float(item)
        except (OverflowError, ValueError, TypeError):
            raise G1Error("action element cannot be a finite float: %r" % (item,))
        if not math.isfinite(number):
            raise G1Error("action element is not finite")
        values.append(number)
    return tuple(qa(v) for v in values)


# ----------------------------------------------------------------------------
# sentences: each is (type, text, state updates to apply when the sentence is kept)
# ----------------------------------------------------------------------------

Sentence = Tuple[str, str, Dict[str, Any]]


def sentence(kind: str, updates: Optional[Dict[str, Any]] = None, **values: str) -> Sentence:
    return (kind, TEMPLATES[kind].format(**values), updates or {})


def judge(g: int, g_prev: int, dx: int, x: int) -> Optional[str]:
    """Rule 1 judgement J for an own action, or None."""
    if g > 0 and x < CLOSED_EMPTY_BELOW:
        return EMPTY
    if (G_HOLD_LOW <= g <= G_HOLD_HIGH and G_HOLD_LOW <= g_prev <= G_HOLD_HIGH
            and abs(dx) < STEADY_BELOW and HOLD_LOW <= x <= HOLD_HIGH):
        return HOLDING
    if g > 0 and x >= OPEN_AT:
        return CMD_OPEN
    if g <= 0 and x >= OPEN_AT:
        return OPEN
    return None


def span_text(ref_step: int, k: int) -> str:
    if ref_step == 0:
        return "since the start"
    if k == 1:
        return "with the last action"
    return "over the last %d actions" % k


def ago_text(ref_step: int, k: int) -> str:
    return "at the start" if ref_step == 0 else "%d actions ago" % k


class G1:
    """Per-episode feedback state. reset(obs0) once, then step(obs, action) after every action."""

    def __init__(self):
        self.last_types: List[str] = []
        self._ready = False

    # -- public -------------------------------------------------------------

    def reset(self, obs0: str) -> None:
        # a failed reset must leave no state of an earlier episode
        self._ready = False
        self.last_types = []
        try:
            p0 = parse(obs0)
            self.t = 0
            self.last_said = OPEN
            self.last_empty_step = None
            self.push_closed = False
            self.ref_step = 0
            self.ref_obj = p0.obj
            self.ref_goal_dist2 = (dist2(p0.obj, p0.goal)
                                   if p0.obj is not None and p0.goal is not None else None)
            self.last_stuck_h = None
            self.prev = p0
            self.g_prev = 0
            self.last_types = []
            self._ready = True
        except G1Error:
            raise
        except Exception as exc:
            raise G1Error(repr(exc))

    def step(self, obs: str, action: Any) -> str:
        try:
            return self._step(obs, action)
        except G1Error:
            raise
        except Exception as exc:
            raise G1Error(repr(exc))

    # -- one step ------------------------------------------------------------

    def _step(self, obs: str, action: Any) -> str:
        self.last_types = []
        if not self._ready:
            raise G1Error("step() before reset()")
        t = self.t + 1
        p = parse(obs)
        act = parse_action(action)
        g = act[3] if act is not None else None
        req = act[:3] if act is not None else None

        out: List[Sentence] = []
        out += self._rule1_or_push(t, p, act, g)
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

    def _rule1_or_push(self, t: int, p: Fields, act, g) -> List[Sentence]:
        """Rule 1 (gripper) when the reading is present now and before; PUSH when it is missing now."""
        prev = self.prev
        if p.x is None:
            if act is not None and g > 0 and not self.push_closed:
                # PUSH is the first sentence and never removed by the limits
                return [sentence(PUSH, {"push_closed": True})]
            return []
        if prev.x is None:
            return []
        dx = p.x - prev.x
        change = lambda: sentence(CHANGE, x0=fmt(prev.x), x=fmt(p.x))
        if act is None:
            return [change()] if abs(dx) >= STEADY_BELOW else []
        j = judge(g, self.g_prev, dx, p.x)
        if j is not None and j != self.last_said:
            updates = {"last_said": j}
            if j == EMPTY:
                updates["last_empty_step"] = t
            return [sentence(j, updates, x=fmt(p.x))]
        if (j == EMPTY and self.last_empty_step is not None
                and t - self.last_empty_step >= EMPTY_REPEAT):
            return [sentence(EMPTY, {"last_empty_step": t}, x=fmt(p.x))]
        if j is None and abs(dx) >= STEADY_BELOW:
            return [change()]
        return []

    def _rule2(self, t: int, p: Fields, out: List[Sentence]) -> Optional[Sentence]:
        """Rule 2 (object): appends MOVE / MOVE_NOGOAL / STILL to out; returns the rule 4 sentence, if any."""
        if p.obj is None or self.ref_obj is None:
            return None
        d2 = dist2(p.obj, self.ref_obj)
        k = t - self.ref_step
        if d2 >= MOVE_D2:
            goal_d2 = dist2(p.obj, p.goal) if p.goal is not None else None
            updates = {"ref_step": t, "ref_obj": p.obj, "ref_goal_dist2": goal_d2}
            span = span_text(self.ref_step, k)
            if self.ref_goal_dist2 is None or goal_d2 is None:
                out.append(sentence(MOVE_NOGOAL, updates, D=dist(d2), span=span))
            else:
                out.append(sentence(MOVE, updates, D=dist(d2), span=span,
                                    a=dist(self.ref_goal_dist2), b=dist(goal_d2)))
            return None
        if k >= STILL_EVERY and k % STILL_EVERY == 0:
            out.append(sentence(STILL, ago=ago_text(self.ref_step, k)))
            return self._rule4(p)
        return None

    def _rule3(self, t: int, p: Fields, act, req) -> List[Sentence]:
        """Rule 3: hand against the requested position (own actions only)."""
        prev = self.prev
        if act is None or p.hand is None or prev.hand is None:
            return []
        hz = p.hand[2]
        out: List[Sentence] = []
        stalled = abs(hz - prev.hand[2]) <= STALL_DZ and (hz - req[2]) >= STALL_GAP
        if stalled:
            d2 = dist2(p.hand, req, 2)
            if d2 > SHORT_D2:
                out.append(sentence(SHORT_H, d=dist(d2)))
            if self.last_stuck_h is None or abs(hz - self.last_stuck_h) > STUCK_NEW:
                out.append(sentence(STUCK, {"last_stuck_h": hz}, h=fmt(hz), z=fmt(req[2])))
        else:
            d2 = dist2(p.hand, req, 3)
            if d2 > SHORT_D2:
                out.append(sentence(SHORT, d=dist(d2)))
        return out

    def _rule4(self, p: Fields) -> Optional[Sentence]:
        """Rule 4: hand and object, only together with STILL."""
        if p.hand is None:
            return None
        dz = p.hand[2] - p.obj[2]
        r = dist(dist2(p.hand, p.obj, 2))
        if dz > 0:
            return sentence(HOBJ_ABOVE, dz=fmt(abs(dz)), r=r)
        if dz < 0:
            return sentence(HOBJ_BELOW, dz=fmt(abs(dz)), r=r)
        return sentence(HOBJ_LEVEL, r=r)
