"""Unit tests for action_parser.parse_action (Extension E-P, parser sensitivity).

Run from scripts/learned-feedback-eval:
    python -m pytest tests/test_parse_action.py
"""
import pathlib
import random
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from action_parser import parse_action as P  # noqa: E402


def both(text):
    return P(text, arithmetic=False), P(text, arithmetic=True)


@pytest.mark.parametrize("text,old,new", [
    ("[0.006, 0.58, 0.14 - 0.05, 0.0]", "[0.006, 0.58, 0.14, 0.05]", "[0.006, 0.58, 0.09, 0.0]"),
    ("[0.036, 0.836, 0.159 + 0.04, -1]", "[0.036, 0.836, 0.159, 0.04]", "[0.036, 0.836, 0.199, -1.0]"),
    ("Action: [0.1, 0.2, 0.3 - 0.1, 1]", "[0.1, 0.2, 0.3, 0.1]", "[0.1, 0.2, 0.2, 1.0]"),
    ("[0.1, 0.2, 0.1 + 0.2 * 2, 0]", "[0.1, 0.2, 0.1, 0.2]", "[0.1, 0.2, 0.5, 0.0]"),
    ("[0.1, 0.2, (0.14 - 0.05), 0]", "[0.1, 0.2, 0.14, 0.05]", "[0.1, 0.2, 0.09, 0.0]"),
    ("[0.1, 0.2, 0.14-0.05, 0]", "[0.1, 0.2, 0.14, -0.05]", "[0.1, 0.2, 0.09, 0.0]"),
    ("[0.5, 0.5, 0.7 + 0.8, 0]", "[0.5, 0.5, 0.7, 0.8]", "[0.5, 0.5, 1.0, 0.0]"),
    ("[0.1, 0.2, 1e-1 + 0.2, 0]", None, "[0.1, 0.2, 0.3, 0.0]"),
])
def test_arithmetic_is_evaluated_only_with_flag(text, old, new):
    o, n = both(text)
    assert n == new
    if old is not None:
        assert o == old


@pytest.mark.parametrize("text", [
    "[0.03  0.628 0.15 -1.0]",
    "[ -0.041  0.612  0.25  -1]",
    "[0.1, 0.2, 0.3, 1]",
    "Action: [0.1, -0.2, 0.3, 1]",
    "I move up.\nAction: 0.1, 0.2, 0.3, 1",
    "**Action:** [0.1, 0.2, 0.3, 0.4]",
    "0.1 0.2 0.3 -1",
    "[0.1, 0.2, 0.3]",
    "[0.1, 0.2, 0.3 - 0.1]",
    "[0.1, 0.2, 0.3/0, 1]",
    "[0.1, 0.2, 0.3 m, 1]",
    "[0.1, 0.2, 0.3^2, 1]",
    "[0.1, 0.2, 0.3 - , 1]",
    "[0.1, 0.2, (0.3, 1]",
    "[0.1, 0.2, 1e999 - 1, 0]",
    "[x, y, z - 0.05, 0]",
    "z = 0.14 - 0.05 = 0.09\n[0.1, 0.2, 0.09, 0]",
    "[0.1, 0.2, 0.3, 0.4, 0.5]",
    "",
    None,
    "no numbers here",
])
def test_everything_else_is_unchanged(text):
    o, n = both(text)
    assert o == n


def test_invalid_stays_invalid():
    assert both("[0.1, 0.2, 0.3]") == (None, None)


def test_flag_off_is_the_registered_parser():
    # The registered behaviour on the 12 misread replies.
    assert P("[0.006, 0.58, 0.14 - 0.05, 0.0]") == "[0.006, 0.58, 0.14, 0.05]"


def test_random_plain_replies_do_not_change():
    rng = random.Random(0)
    fmts = ["[{}, {}, {}, {}]", "Action: [{}, {}, {}, {}]", "[{} {} {} {}]",
            "**Action:** {}, {}, {}, {}", "Reason.\nAction: [{},{},{},{}]"]
    for _ in range(2000):
        vals = [rng.choice([f"{rng.uniform(-1.5, 1.5):.{rng.randint(0, 4)}f}",
                            f"{rng.uniform(-1, 1):.2e}",
                            str(rng.randint(-1, 1))]) for _ in range(4)]
        text = rng.choice(fmts).format(*vals)
        o, n = both(text)
        assert o == n, text


# --- the 12 stored Gemma-4-E4B-it Gen-1 replies of the registration table -------------

@pytest.mark.parametrize("text,old,new", [
    ("[0.006, 0.58, 0.14 - 0.05, 0.0]", "[0.006, 0.58, 0.14, 0.05]", "[0.006, 0.58, 0.09, 0.0]"),    # 205
    ("[0.01, 0.58, 0.14 - 0.05, 0]", "[0.01, 0.58, 0.14, 0.05]", "[0.01, 0.58, 0.09, 0.0]"),         # 206
    ("[0.006, 0.6, 0.14 - 0.05, 0.0]", "[0.006, 0.6, 0.14, 0.05]", "[0.006, 0.6, 0.09, 0.0]"),       # 218, 233, 248, 355
    ("[0.006, 0.58, 0.14 - 0.05, -1]", "[0.006, 0.58, 0.14, 0.05]", "[0.006, 0.58, 0.09, -1.0]"),    # 257
    ("[0.029, 0.58, 0.14 - 0.05, 0.0]", "[0.029, 0.58, 0.14, 0.05]", "[0.029, 0.58, 0.09, 0.0]"),    # 258
    ("[0.022, 0.58, 0.14 - 0.05, 0.0]", "[0.022, 0.58, 0.14, 0.05]", "[0.022, 0.58, 0.09, 0.0]"),    # 267
    ("[0.03, 0.58, 0.14 - 0.05, 0]", "[0.03, 0.58, 0.14, 0.05]", "[0.03, 0.58, 0.09, 0.0]"),         # 283
    ("[0.056, 0.58, 0.14 - 0.05, -1]", "[0.056, 0.58, 0.14, 0.05]", "[0.056, 0.58, 0.09, -1.0]"),    # 326
    ("[0.036, 0.836, 0.159 + 0.04, -1]", "[0.036, 0.836, 0.159, 0.04]", "[0.036, 0.836, 0.199, -1.0]"),  # reach 201
])
def test_the_stored_arithmetic_replies(text, old, new):
    assert both(text) == (old, new)


@pytest.mark.parametrize("text", [
    "[0.03  0.628 0.15 -1.0]", "[ -0.041  0.612  0.25  -1]", "[ -0.079  0.583  0.25  -1]",
])
def test_the_stored_space_separated_lists_do_not_change(text):
    o, n = both(text)
    assert o == n and o is not None


# --- the frozen grammar, case by case -------------------------------------------------

@pytest.mark.parametrize("text,new", [
    ("[0.1, 0.2, -(0.1 + 0.2), 0]", "[0.1, 0.2, -0.3, 0.0]"),            # unary minus on a group
    ("[0.1, 0.2, 0.3 / 2, 0]", "[0.1, 0.2, 0.15, 0.0]"),                  # division
    ("[0.1, 0.2, 0.6 - 0.2 - 0.1, 0]", "[0.1, 0.2, 0.3, 0.0]"),           # left to right
    ("[0.1, 0.2, 0.8 / 2 / 2, 0]", "[0.1, 0.2, 0.2, 0.0]"),               # left to right
    ("[0.1, 0.2, .5 - .25, 0]", "[0.1, 0.2, 0.25, 0.0]"),                 # number without a leading digit
    ("[0.1, 0.2, 1 / 3, 0]", "[0.1, 0.2, 0.333333, 0.0]"),                # rounded to 6 decimals
    ("[0.1, 0.2, -0.7 - 0.8, 0]", "[0.1, 0.2, -1.0, 0.0]"),               # clipped at -1
    ("[0.1 + 0.1, 0.2 * 2, 0.3 - 0.1, 1 - 2]", "[0.2, 0.4, 0.2, -1.0]"),  # every element an expression
])
def test_grammar_forms_are_evaluated(text, new):
    assert P(text, arithmetic=True) == new


@pytest.mark.parametrize("text", [
    "[0.1, 0.2, 0.3 x 2, 1]",
    "[0.1, 0.2, 0.3 × 2, 1]",
    "[0.1, 0.2, 0.3 % 2, 1]",
    "[0.1, 0.2, z = 0.3 - 0.1, 1]",
    "[0.1, 0.2, 0.3 ** 2, 1]",
    "[0.1, 0.2, 0.3 - 0.1 cm, 1]",
    "[0.1, 0.2, , 1]",
    "[0.1, 0.2, 0.3 - 0.1) , 1]",
    "[0.1, 0.2, 0.3 / (0.1 - 0.1), 1]",
])
def test_forms_outside_the_grammar_are_left_to_the_registered_code(text):
    o, n = both(text)
    assert o == n


def test_action_line_is_tried_before_the_last_bracket():
    text = "Action: [0.1, 0.2, 0.3 - 0.1, 1]\nNote: [0.5, 0.5, 0.5 + 0.1, 0]"
    assert P(text, arithmetic=True) == "[0.1, 0.2, 0.2, 1.0]"


def test_last_bracket_is_used_when_no_action_line_yields_four_numbers():
    text = "First [0.5, 0.5, 0.5 + 0.1, 0], then\n[0.1, 0.2, 0.3 - 0.1, 1]"
    assert P(text, arithmetic=True) == "[0.1, 0.2, 0.2, 1.0]"


def test_innermost_group_is_the_one_read():
    # The rule reads a group with no bracket inside it; an outer bracket does not stop it.
    assert P("[[0.1, 0.2, 0.3 - 0.1, 1]]", arithmetic=True) == "[0.1, 0.2, 0.2, 1.0]"


def test_prose_arithmetic_is_never_evaluated():
    text = "z = 0.14 - 0.05 = 0.09 so I go down. 0.1 0.2 0.3 1"
    o, n = both(text)
    assert o == n


# --- flag off equals the registered function (frozen copy of run_vllm_meta.py at 6909491) ---

import re  # noqa: E402

_REG_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_REG_LABEL = re.compile(r"^\s*[*_`#>\-\s]*action[*_`\s]*:(.*)$", re.I)


def registered_parse_action(text):
    if not text:
        return None
    lines = text.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        m = _REG_LABEL.match(lines[i])
        if m:
            rest = m.group(1).strip().strip("*_` ")
            if not rest:
                rest = next((l.strip() for l in lines[i + 1:] if l.strip()), "")
            bracket = re.search(r"\[([^\[\]]*)\]", rest)
            nums = re.findall(_REG_NUM, bracket.group(1) if bracket else rest)
            if len(nums) == 4:
                vals = [max(-1.0, min(1.0, float(x))) for x in nums]
                return str(vals)
    nums = re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", text)
    if len(nums) < 4:
        return None
    vals = [max(-1.0, min(1.0, float(x))) for x in nums[:4]]
    return str(vals)


def test_flag_off_equals_the_registered_function_on_random_replies():
    rng = random.Random(1)
    pieces = ["0.1", "-0.25", "1", "0", ".5", "1e-1", "2.5", "-1", " - ", " + ", "-", "+", "*", "/", "(", ")",
              ", ", ",", " ", "  ", "[", "]", "Action:", "**Action:**", "\n", "x", "z = ", "m", "="]
    for _ in range(5000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 14)))
        assert P(text) == registered_parse_action(text), text
        assert P(text, arithmetic=False) == registered_parse_action(text), text


def test_flag_on_differs_only_on_a_four_element_comma_list_with_an_expression():
    rng = random.Random(2)
    atoms = ["0.1", "-0.25", "1", "0", ".5", "2.5", "-1"]
    glue = [" - ", " + ", "-", "+", " * ", "/", " ", "", " x ", "("]
    seps = [", ", ",", " ", ", ", ", "]
    changed = 0
    for _ in range(20000):
        elems = []
        for _ in range(rng.choice([3, 4, 4, 4, 5])):
            e = rng.choice(atoms)
            if rng.random() < 0.3:
                e += rng.choice(glue) + rng.choice(atoms)
            elems.append(e)
        sep = rng.choice(seps)
        text = rng.choice(["", "Action: ", "I go.\n"]) + "[" + sep.join(elems) + "]"
        o, n = both(text)
        if o != n:
            changed += 1
            inner = text[text.index("[") + 1:-1]
            assert len(inner.split(",")) == 4 and re.search(r"\d\s*[-+*/]\s*[-+\d.(]", inner), text
    assert changed > 100  # the generator does reach the rule


# --- parse_reply: what the evaluator records -----------------------------------------

from action_parser import parse_reply  # noqa: E402


def test_parse_reply_adds_no_key_with_the_flag_off():
    assert parse_reply("[0.006, 0.58, 0.14 - 0.05, 0.0]") == ("[0.006, 0.58, 0.14, 0.05]", {})
    assert parse_reply("nothing", arithmetic=False) == (None, {})


def test_parse_reply_marks_a_changed_parse_with_the_flag_on():
    assert parse_reply("[0.006, 0.58, 0.14 - 0.05, 0.0]", arithmetic=True) == (
        "[0.006, 0.58, 0.09, 0.0]", {"parse_changed": True})


def test_parse_reply_marks_an_unchanged_parse_with_the_flag_on():
    assert parse_reply("[0.1, 0.2, 0.3, 1]", arithmetic=True) == ("[0.1, 0.2, 0.3, 1.0]", {"parse_changed": False})
    assert parse_reply("nothing", arithmetic=True) == (None, {"parse_changed": False})


# --- robustness: the rule must never raise inside a running evaluation ----------------

@pytest.mark.parametrize("element", [
    "(" * 5000 + "1" + ")" * 5000,
    "-" * 5000 + "1",
    "(" * 5000,
    "1" + " + 1" * 5000,
    "9e307 * 9e307 - 9e307 * 9e307",
    "1 / 1e-320 / 1e-320",
], ids=["deep-parentheses", "many-signs", "unclosed-parentheses", "long-sum", "inf-minus-inf", "overflow"])
def test_extreme_elements_fall_back_to_the_registered_parse(element):
    text = f"[0.1, 0.2, {element}, 1]"
    assert P(text, arithmetic=True) in (P(text, arithmetic=False), "[0.1, 0.2, 1.0, 1.0]")


def test_random_text_never_raises():
    rng = random.Random(3)
    alphabet = "0123456789.+-*/()[], eE\nAction:x="
    for _ in range(20000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        P(text, arithmetic=True)


def test_expression_values_agree_with_python_arithmetic():
    # Python's own evaluator is used here as an independent check of the small parser, on expressions
    # generated from the grammar. It is never used in the evaluator itself.
    rng = random.Random(4)

    def expr(depth=0):
        kind = rng.random()
        if depth > 3 or kind < 0.35:
            return rng.choice(["0.1", "0.25", "2", ".5", "1e-1", "0.05", "3."])
        if kind < 0.5:
            return rng.choice("+-") + expr(depth + 1)
        if kind < 0.65:
            return "(" + expr(depth + 1) + ")"
        return expr(depth + 1) + rng.choice([" + ", " - ", " * ", " / ", "+", "-", "*", "/"]) + expr(depth + 1)

    checked = 0
    for _ in range(3000):
        e = expr()
        try:
            want = eval(e)  # noqa: S307 - test only, input generated above
        except ZeroDivisionError:
            want = None
        got = P(f"[0, 0, {e}, 0]", arithmetic=True)
        plain = re.fullmatch(r"\s*[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?\s*", e)
        if want is None or plain:
            assert got == P(f"[0, 0, {e}, 0]", arithmetic=False), e
        else:
            assert got == str([0.0, 0.0, max(-1.0, min(1.0, round(float(want), 6))), 0.0]), e
            checked += 1
    assert checked > 1500


def test_nesting_is_evaluated_up_to_a_fixed_depth():
    # A fixed limit, so that the parse does not depend on the interpreter's recursion limit.
    def nested(n):
        return f"[0.1, 0.2, {'(' * n}0.3 - 0.1{')' * n}, 1]"
    assert P(nested(50), arithmetic=True) == "[0.1, 0.2, 0.2, 1.0]"
    assert P(nested(51), arithmetic=True) == P(nested(51), arithmetic=False)
    signs = f"[0.1, 0.2, {'-' * 50}0.3, 1]"
    assert P(signs, arithmetic=True) == "[0.1, 0.2, 0.3, 1.0]"
    assert P(signs.replace("-" * 50, "-" * 51), arithmetic=True) == P(signs.replace("-" * 50, "-" * 51))
