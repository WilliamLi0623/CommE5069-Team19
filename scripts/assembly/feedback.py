"""Observation-only features and a finite, validated Assembly feedback language."""

import json
import math
import re
from dataclasses import dataclass, replace

DOMAINS = {
    "aperture": ("open", "closed", "unknown"),
    "grasp": ("empty_likely", "carried_likely", "unknown"),
    "proximity": ("near", "far", "unknown"),
    "motion": ("falling", "co_motion", "stationary", "other", "unknown"),
    "target": ("reached", "underreached", "unknown"),
}
MAX_BYTES = 128
OPENING_MECHANISM = "Neutral effort can leave the fingers closed. Active opening creates grasp clearance."
GRASP_MECHANISM = "Close onto the wrench, keep closed, and rise."
RISE_MECHANISM = "Keep the fingers closed and rise."
# Thresholds established on Phase 0 (training); units in metres except aperture.
OPEN = 0.75
CLOSED = 0.36
NEAR = 0.065
FAR = 0.08
MOVEMENT = 0.020
COMOTION_ERROR = 0.025
TARGET_NEAR = 0.020
TARGET_FAR = 0.040

MESSAGES = {
    "downward": ("explanation", "The wrench moved downward independently of the hand.", {"motion": "falling"}),
    "empty_gripper": ("explanation", "The narrow gripper appears empty.", {"grasp": "empty_likely"}),
    "proximity_only": ("explanation", "The open gripper is near the wrench. Proximity does not confirm a grasp.",
                       {"aperture": "open", "proximity": "near"}),
    "comotion": ("progress", "The wrench moved with the hand, suggesting a grasp.", {"grasp": "carried_likely"}),
    "underreach": ("explanation", "The hand remains away from the commanded target.", {"target": "underreached"}),
    "stationary": ("progress", "The wrench position showed little change.", {"motion": "stationary"}),
    "uncertain": ("explanation", "This observation does not verify a grasp.", {"grasp": "unknown"}),
}
NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


@dataclass(frozen=True, slots=True)
class FeedbackInput:
    aperture: str
    grasp: str
    proximity: str
    motion: str
    target: str


@dataclass(frozen=True, slots=True)
class Feedback:
    progress: str
    explanation: str
    message_ids: tuple[str, ...]
    truncated: bool

    @property
    def text(self):
        return " ".join(part for part in (self.progress, self.explanation) if part)


def explain_opening(baseline):
    """Add the fixed L2 explanation to the existing empty-gripper diagnosis."""
    if "empty_gripper" not in baseline.message_ids:
        return baseline
    return replace(baseline, explanation=f"{baseline.explanation} {OPENING_MECHANISM}",
                   message_ids=(*baseline.message_ids, "opening_mechanism"))


def explain_grasping(baseline):
    """Add the fixed L3 explanation to the open-near-wrench diagnosis.

    The one-step probe showed that also cueing the uncertain message makes the
    student close in mid-air far from the wrench, so only proximity_only triggers.
    """
    if "proximity_only" not in baseline.message_ids:
        return baseline
    return replace(baseline, explanation=f"{baseline.explanation} {GRASP_MECHANISM}",
                   message_ids=(*baseline.message_ids, "grasping_mechanism"))


def explain_rising(baseline, data):
    """Add the fixed rise explanation in the visible mid-close-near state.

    Feature-state trigger (aperture in the unknown band near the wrench), not a
    message trigger, so the instruction is present while the fingers are partially
    closed at the handle. At most one cue applies per step because the L3 grasp
    cue requires aperture==open.
    """
    if data.aperture != "unknown" or data.proximity != "near":
        return baseline
    explanation = f"{baseline.explanation} {RISE_MECHANISM}".strip()
    return replace(baseline, explanation=explanation,
                   message_ids=(*baseline.message_ids, "rising_mechanism"))


def _vector(text):
    if not isinstance(text, str) or not text.startswith("[") or not text.endswith("]"):
        raise ValueError("Expected a bracketed LLF observation vector")
    coords = text[1:-1].split()
    if len(coords) != 3 or not all(NUMBER.fullmatch(item) for item in coords):
        raise ValueError("Expected three finite LLF observation coordinates")
    result = tuple(float(item) for item in coords)
    if not all(math.isfinite(item) for item in result):
        raise ValueError("Non-finite LLF observation")
    return result


def _visible(text):
    values = json.loads(text)
    if not isinstance(values, dict) or set(values) != {"hand_pos", "wrench_pos", "gripper", "peg_pos"}:
        raise ValueError("Unexpected Assembly observation schema")
    hand, wrench = (_vector(values[name]) for name in ("hand_pos", "wrench_pos"))
    _vector(values["peg_pos"])  # Visible and valid, but deliberately unused by the DSL.
    grip = float(values["gripper"])
    if not 0 <= grip <= 1:
        raise ValueError("Invalid normalized gripper aperture")
    return hand, wrench, grip


def extract(previous, action, current):
    """Derive categories from public LLF text and the action already executed."""
    hand0, wrench0, _ = _visible(previous)
    hand, wrench, grip = _visible(current)
    if len(action) != 4 or not all(math.isfinite(value) for value in action):
        raise ValueError("Expected the actual finite four-vector")
    separation = math.dist(hand, wrench)
    hand_delta = tuple(a - b for a, b in zip(hand, hand0))
    wrench_delta = tuple(a - b for a, b in zip(wrench, wrench0))
    wrench_motion = math.hypot(*wrench_delta)
    delta_error = math.dist(wrench_delta, hand_delta)
    target_error = max(abs(target - actual) for target, actual in zip(action[:3], hand))

    aperture = "open" if grip >= OPEN else "closed" if grip <= CLOSED else "unknown"
    proximity = "near" if separation < NEAR else "far" if separation > FAR else "unknown"
    target = "reached" if target_error <= TARGET_NEAR else "underreached" if target_error > TARGET_FAR else "unknown"
    motion = "other"
    if wrench_delta[2] < -0.025 and delta_error > COMOTION_ERROR:
        motion = "falling"
    elif wrench_motion > MOVEMENT and delta_error < COMOTION_ERROR:
        motion = "co_motion"
    elif wrench_motion < 0.004:
        motion = "stationary"

    grasp = "unknown"
    if aperture == "closed" and proximity == "far" and motion == "stationary":
        grasp = "empty_likely"
    elif grip < 0.65 and proximity == "near" and motion == "co_motion" and wrench[2] > 0.05:
        grasp = "carried_likely"
    return FeedbackInput(aperture, grasp, proximity, motion, target)


@dataclass(frozen=True, slots=True)
class Program:
    rules: tuple[tuple[tuple[tuple[str, str], ...], tuple[str, ...]], ...]
    default: tuple[str, ...]


def _unique_dict(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Duplicate JSON keys")
    return obj


def _validate_messages(ids, conditions, messages):
    if type(ids) is not list or len(ids) > 2:
        raise ValueError("Expected a list of at most two message IDs")
    for name in ids:
        if type(name) is not str or name not in messages:
            raise ValueError("Invalid message ID")
        if any(conditions.get(key) != value for key, value in messages[name][2].items()):
            raise ValueError(f"The rule must entail the diagnostic for {name}")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate message")
    return tuple(ids)


def load_program(source, *, messages=MESSAGES):
    if not isinstance(source, str) or len(source) > 4096:
        raise ValueError("DSL source exceeds the fixed size cap")
    try:
        data = json.loads(source, object_pairs_hook=_unique_dict)
    except (json.JSONDecodeError, RecursionError) as error:
        raise ValueError("Invalid DSL JSON") from error
    if type(data) is not dict or set(data) != {"version", "rules", "default"}:
        raise ValueError("Invalid program fields")
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("Expected DSL version 1")
    if type(data["rules"]) is not list or len(data["rules"]) > 12:
        raise ValueError("Expected a list of at most twelve rules")
    if data["default"] != []:  # With no conditions, silence is the only entailed output.
        raise ValueError("DSL default must be empty")
    rules = []
    for rule in data["rules"]:
        if type(rule) is not dict or set(rule) != {"when", "emit"}:
            raise ValueError("Invalid rule fields")
        conditions = rule["when"]
        if type(conditions) is not dict or not conditions or len(conditions) > len(DOMAINS):
            raise ValueError("Expected a nonempty feature conjunction")
        if any(key not in DOMAINS or value not in DOMAINS[key] for key, value in conditions.items()):
            raise ValueError("Unsupported feature or enum value")
        ids = _validate_messages(rule["emit"], conditions, messages)
        rules.append((tuple(sorted(conditions.items())), ids))
    return Program(tuple(rules), ())


def interpret(program, data):
    if type(data) is not FeedbackInput or type(program) is not Program:
        raise TypeError("Expected typed feedback input and a validated program")
    selected = program.default
    for condition, ids in program.rules:
        if all(getattr(data, key) == value for key, value in condition):
            selected = ids
            break
    fields = {"progress": [], "explanation": []}
    kept = []
    size = 0
    for name in selected:
        field, text, _ = MESSAGES[name]
        size += len(text.encode("ascii")) + bool(kept)
        if size > MAX_BYTES:
            break
        kept.append(name)
        fields[field].append(text)
    return Feedback(" ".join(fields["progress"]), " ".join(fields["explanation"]),
                    tuple(kept), len(kept) < len(selected))


HANDCRAFTED_SOURCE = json.dumps({
    "version": 1,
    "rules": [
        {"when": {"motion": "falling"}, "emit": ["downward"]},
        {"when": {"grasp": "empty_likely"}, "emit": ["empty_gripper"]},
        {"when": {"aperture": "open", "proximity": "near"}, "emit": ["proximity_only"]},
        {"when": {"grasp": "carried_likely"}, "emit": ["comotion"]},
        {"when": {"target": "underreached"}, "emit": ["underreach"]},
        {"when": {"grasp": "unknown"}, "emit": ["uncertain"]},
    ],
    "default": [],
}, indent=2)
HANDCRAFTED = load_program(HANDCRAFTED_SOURCE)
