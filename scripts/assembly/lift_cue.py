"""Sentence selection contract for the matched half-closed/near lifting probe."""
import json
from dataclasses import replace

from feedback import DOMAINS, MAX_BYTES, load_program

LIFT_WHEN = {"aperture": "unknown", "proximity": "near"}
CUE_CHOICES = {
    "raise_vertically": "Raise the hand straight up while keeping the fingers closed.",
    "maintain_closure": "Maintain finger closure as the hand rises.",
    "lift_before_sideways": "Keep the fingers closed while lifting, before moving sideways.",
}
_CUE_MESSAGES = {key: ("explanation", text, LIFT_WHEN) for key, text in CUE_CHOICES.items()}
OUTCOMES = frozenset({
    "wrench_rises_near_hand",
    "aperture_opens_and_wrench_descends",
    "no_lift_evidence",
})


def load_lift_candidate(source):
    program = load_program(source, messages=_CUE_MESSAGES)
    if len(program.rules) != 1:
        raise ValueError("Expected one lifting rule")
    condition, emitted = program.rules[0]
    if dict(condition) != LIFT_WHEN or len(emitted) != 1:
        raise ValueError("Expected exactly the shared visible gate and one whitelisted cue")
    return program


def lift_candidate_feedback(base, features, program):
    if features.aperture != "unknown" or features.proximity != "near":
        return base
    _, (name,) = program.rules[0]
    feedback = replace(base, explanation=f"{base.explanation} {CUE_CHOICES[name]}".strip(),
                       message_ids=(*base.message_ids, name))
    if len(feedback.text.encode("ascii")) > MAX_BYTES:
        raise ValueError("Lift feedback exceeds the byte cap")
    return feedback


def lift_prompt(audit_path):
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if type(audit) is not dict or set(audit) != {"version", "cases"} or audit["version"] != 1:
        raise ValueError("Expected the categorical training summary")
    cases = audit["cases"]
    if type(cases) is not list or not cases or len(cases) > 32:
        raise ValueError("Invalid categorical evidence list")
    for case in cases:
        if type(case) is not dict or set(case) != {"features", "observation", "count"}:
            raise ValueError("Training summaries must contain only categories and counts")
        features = case["features"]
        if (type(features) is not dict or set(features) != set(DOMAINS)
                or any(value not in DOMAINS[key] for key, value in features.items())
                or any(features[key] != value for key, value in LIFT_WHEN.items())):
            raise ValueError("Invalid entering-state categories")
        if (case["observation"] not in OUTCOMES or type(case["count"]) is not int
                or not 1 <= case["count"] <= 100):
            raise ValueError("Invalid observed training outcome")
    return (
        "Select one general language cue for an Assembly student in a visible partly closed, "
        "near-wrench state. The state does not establish that the wrench is held. Compare the "
        "following candidate sentences using the categorical observations from manually "
        "executed training transitions. Choose the cue most likely to encourage vertical motion "
        "while preserving closure and avoiding lateral transport for now. "
        'Return JSON only with keys version, rules, default. version must be 1. rules must '
        'contain exactly one object with when exactly {"aperture":"unknown","proximity":"near"} '
        'and emit a list containing one of the listed cue IDs. default is []. '
        "Use no free-form sentence, coordinates, actuator values, or other rules.\n"
        + json.dumps({"cue_choices": CUE_CHOICES, "training_summary": cases}, indent=2)
    )
