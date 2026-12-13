"""Tests of action_parser.py. Run with pytest, or: python tests/test_action_parser.py (no pytest needed)."""
import pathlib
import random
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from action_parser import list_candidates, parse_action, parse_changes, parse_corrected_step  # noqa: E402

MINUS = "\u2212"


def off(text):
    return parse_action(text)


def on(text, cut=False):
    return parse_action(text, corrected=True, cut=cut)


# ---------------------------------------------------------------- registered behaviour (flag off)

def test_off_bare_list():
    assert off("[0.1, 0.2, 0.3, 0.4]") == "[0.1, 0.2, 0.3, 0.4]"


def test_off_empty_and_few_numbers():
    assert off("") is None and off(None) is None
    assert off("[0.1, 0.2, 0.3]") is None
    assert off("no numbers here") is None


def test_off_label_line_last_label_wins():
    assert off("Action: [0.1, 0.2, 0.3, 0.4]\nAction: [0.5, 0.6, 0.7, 0.8]") == "[0.5, 0.6, 0.7, 0.8]"
    assert off("**Action:** [0.1, 0.2, 0.3, 0.4]") == "[0.1, 0.2, 0.3, 0.4]"
    assert off("Action:\n[0.1, 0.2, 0.3, 0.4]") == "[0.1, 0.2, 0.3, 0.4]"


def test_off_known_misread_arithmetic():
    # z = 0.14 and gripper = 0.05: the first four numbers
    assert off("[0.006, 0.58, 0.14 - 0.05, 0.0]") == "[0.006, 0.58, 0.14, 0.05]"
    assert off("Action: [0.1, 0.2, 0.14 - 0.05, 0.0]") == "[0.1, 0.2, 0.14, 0.05]"


def test_off_known_misread_step_number():
    assert off("**Step 9** the hand is at 0.2 **[0.127, 0.599, 0.05, 1.0]**") == "[1.0, 0.2, 0.127, 0.599]"
    assert off("**Step 9** [0.127, 0.599, 0.05, 1.0]") == "[1.0, 0.127, 0.599, 0.05]"


def test_off_typographic_minus_is_dropped():
    assert off("[0.1, " + MINUS + "0.2, 0.3, 0.4]") == "[0.1, 0.2, 0.3, 0.4]"


def test_off_clipping():
    assert off("[2, -3, 0.5, 1.5]") == "[1.0, -1.0, 0.5, 1.0]"


# ---------------------------------------------------------------- step 0

def test_step0_minus():
    assert on("[0.1, " + MINUS + "0.2, 0.3, 0.4]") == "[0.1, -0.2, 0.3, 0.4]"
    assert on("Action: [" + MINUS + "0.1, 0.2, 0.3, " + MINUS + "0.4]") == "[-0.1, 0.2, 0.3, -0.4]"
    assert on("Action: [0.5" + MINUS + "0.2, 0.2, 0.3, 0.4]") == "[0.3, 0.2, 0.3, 0.4]"


# ---------------------------------------------------------------- step 1

def test_step1_label_plain():
    assert on("some text 3 4 5\nAction: [0.1, 0.2, 0.3, 0.4]") == "[0.1, 0.2, 0.3, 0.4]"
    assert on("Action: 0.1 0.2 0.3 0.4") == "[0.1, 0.2, 0.3, 0.4]"


def test_step1_label_beats_later_list():
    assert on("Action: [0.1, 0.2, 0.3, 0.4]\nlater [0.5, 0.6, 0.7, 0.8]") == "[0.1, 0.2, 0.3, 0.4]"


def test_step1_last_label_wins():
    assert on("Action: [0.1, 0.2, 0.3, 0.4]\nAction: [0.5, 0.6, 0.7, 0.8]") == "[0.5, 0.6, 0.7, 0.8]"


def test_step1_label_line_without_four_numbers_falls_through():
    # the label line gives no action; the last list is read
    assert on("Action: move above the wrench\n[0.1, 0.2, 0.3, 0.4]") == "[0.1, 0.2, 0.3, 0.4]"
    assert on("**Action:**\n```json\n[0.1, 0.2, 0.3, 0.4]\n```") == "[0.1, 0.2, 0.3, 0.4]"


def test_step1_label_arithmetic():
    assert on("Action: [0.1, 0.2, 0.14 - 0.05, 0.0]") == "[0.1, 0.2, 0.09, 0.0]"
    assert parse_changes("Action: [0.1, 0.2, 0.14 - 0.05, 0.0]") == ("[0.1, 0.2, 0.14, 0.05]", "[0.1, 0.2, 0.09, 0.0]",
                                                                      "arithmetic")
    assert on("Action: [0.1, 0.2, 0.14 " + MINUS + " 0.05, 0.0]") == "[0.1, 0.2, 0.09, 0.0]"


def test_step1_earlier_label_line_when_the_last_gives_nothing():
    t = "Action: [0.1, 0.2, 0.3, 0.4]\nAction: move to the target [0.5, 0.6, 0.7]"
    assert on(t) == off(t) == "[0.1, 0.2, 0.3, 0.4]"
    assert on("Action: [1/2, 0, 0, 1]\nAction: oops") == "[0.5, 0.0, 0.0, 1.0]"
    assert on("Action:\n\n  [0.1, 0.2, 0.3, 0.4]\nlater text 5 6 7 8 9") == "[0.1, 0.2, 0.3, 0.4]"


# ---------------------------------------------------------------- step 2

def test_step2_text_then_list():
    assert on("**Step 9**\nThe hand is 0.21 from the target.\n**[0.127, 0.599, 0.05, 1.0]**") == "[0.127, 0.599, 0.05, 1.0]"


def test_step2_list_then_text():
    assert on("[0.1, 0.2, 0.3, 0.4]\nThis moves 0.5 toward 0.6 and 0.7.") == "[0.1, 0.2, 0.3, 0.4]"


def test_step2_two_lists_last_wins():
    t = "First idea [0.1, 0.2, 0.3, 0.4]. Better: [0.5, 0.6, 0.7, 0.8]"
    assert on(t) == "[0.5, 0.6, 0.7, 0.8]"
    assert off(t) == "[0.1, 0.2, 0.3, 0.4]"
    assert len(set(list_candidates(t))) == 2


def test_step2_answer_then_quoted_list():
    # the answer ends its line; a later list inside a sentence quotes an earlier action or proposes a later one
    t = "**[0.0, 0.6, 0.2, -1.0]**\n\n**Reasoning:** in step 4 I sent `[0.0, 0.6, 0.2, 1.0]` which closed the gripper."
    assert on(t) == "[0.0, 0.6, 0.2, -1.0]"
    t = ("**Step 16 action:**\n```python\n[-0.073, 0.83, 0.21, 1.0]\n```\n"
         "- In step 13 I used `[1.0, 1.0, 1.0, 0.21]` which sent the hand away.")
    assert on(t) == "[-0.073, 0.83, 0.21, 1.0]"
    t = ("**Step 5 action:** `[-0.044, 0.6, 0.05, -1.0]`\n\n"
         "**Next step should be:** `[-0.044, 0.6, 0.02, 1.0]` - close the gripper.")
    assert on(t) == "[-0.044, 0.6, 0.05, -1.0]"
    assert list_candidates(t) == ["[-0.044, 0.6, 0.05, -1.0]", "[-0.044, 0.6, 0.02, 1.0]"]
    assert list_candidates(t, ends_line=True) == ["[-0.044, 0.6, 0.05, -1.0]"]


def test_step2_last_list_that_ends_its_line():
    t = ("**[0.013, 0.627, 0.05, 1.0]**\n\nWait, that is wrong.\n\nTarget: [-0.081, 0.858, 0.05, 1.0]\n\n"
         "But the hand can only move 0.23")
    assert on(t) == "[-0.081, 0.858, 0.05, 1.0]"


def test_step2_no_list_ends_its_line():
    # every list stands inside a sentence: the last one is read, unless the reply reached the token limit
    t = "I wrote `[1.0, -0.008, 0.671, 0.091]` and `[1.0, -0.081, 0.633, 0.09]`, which sent the hand to x=1.0"
    assert on(t) == "[1.0, -0.081, 0.633, 0.09]"
    assert on(t, cut=True) is None
    assert list_candidates(t, ends_line=True) == []
    t = "Hmm, the last action was wrong - I sent [1.0, 0.205, 0.306, 0.05] which is the wrong format. Let me get"
    assert on(t) == "[1.0, 0.205, 0.306, 0.05]"
    assert on(t, cut=True) is None
    assert off(t) == "[1.0, 0.205, 0.306, 0.05]"                  # the registered parser reads the quoted list
    assert parse_changes(t) == ("[1.0, 0.205, 0.306, 0.05]", "[1.0, 0.205, 0.306, 0.05]", None)
    assert parse_changes(t, cut=True) == ("[1.0, 0.205, 0.306, 0.05]", None, "no action")
    assert parse_corrected_step(t, cut=True) == (None, "cut")


def test_step2_cut_does_not_matter_when_a_list_ends_its_line():
    t = "**[0.1, 0.2, 0.3, 0.4]**\n\n**Reasoning:** the previous action [0.9, 0.9, 0.9, 0.9] sent the hand"
    assert on(t) == on(t, cut=True) == "[0.1, 0.2, 0.3, 0.4]"
    assert on("[0.1, 0.2, 0.3, 0.4]", cut=True) == "[0.1, 0.2, 0.3, 0.4]"
    assert on("Action: [0.1, 0.2, 0.3, 0.4] and then", cut=True) == "[0.1, 0.2, 0.3, 0.4]"   # label step
    assert on("0.1, 0.2, 0.3, 0.4", cut=True) == "[0.1, 0.2, 0.3, 0.4]"                       # step 3
    # flag off: cut is ignored
    t = "Step 4 [0.1, 0.2, 0.3, 0.4] was"
    assert parse_action(t, cut=True) == parse_action(t) == "[1.0, 0.1, 0.2, 0.3]"


def test_step2_marks_that_end_a_line():
    quote = "\nearlier `[0.9, 0.9, 0.9, 0.9]` failed"
    for tail in ("", " ", "**", "`", "`**", ".", "`.", "** .", "\r", "  \t", "\u00a0", "__", "..", ")", "]", "}]",
                 '"', "'", ">", ",", ";", "}]**", '"]**', "`,"):
        assert on("Go: [0.1, 0.2, 0.3, 0.4]" + tail + quote) == "[0.1, 0.2, 0.3, 0.4]", repr(tail)
    # anything else after the list: no candidate ends its line, so the last candidate is read (None with cut)
    for tail in (" now", " - done", ":", " #", " (same as last step)", "` was wrong", "!", "?", "-", "=", "[", "{", "("):
        assert on("Go: [0.1, 0.2, 0.3, 0.4]" + tail + quote) == "[0.9, 0.9, 0.9, 0.9]", repr(tail)
        assert on("Go: [0.1, 0.2, 0.3, 0.4]" + tail + quote, cut=True) is None, repr(tail)


def test_step2_wrapped_lists_end_their_line():
    quote = "\nIn step 3 I sent `[0.9, 0.9, 0.9, 0.9]` which was wrong and"
    for t in ('[{"action": [0.1, 0.2, 0.3, 0.4]}]', "[[0.1, 0.2, 0.3, 0.4]]", '"[0.1, 0.2, 0.3, 0.4]"',
              "<function=[0.1, 0.2, 0.3, 0.4]>", '**["[0.1, 0.2, 0.3, 0.4]"]**', "([0.1, 0.2, 0.3, 0.4])."):
        assert on(t + quote) == on(t + quote, cut=True) == "[0.1, 0.2, 0.3, 0.4]", t


def test_step2_two_final_lists_then_a_quoted_one():
    t = "[0.1, 0.2, 0.3, 0.4]\nBetter:\n[0.5, 0.6, 0.7, 0.8]\nThe first, [0.1, 0.2, 0.3, 0.4], was too low."
    assert on(t) == on(t, cut=True) == "[0.5, 0.6, 0.7, 0.8]"


def test_step2_only_a_line_feed_ends_a_line():
    # a lone carriage return or a form feed is white space, not a line end
    t = "Step [0.1, 0.2, 0.3, 0.4]\r  later [0.5, 0.5, 0.5, 0.5] x"
    assert on(t) == "[0.5, 0.5, 0.5, 0.5]"
    assert on(t.replace("\r", "\n")) == "[0.1, 0.2, 0.3, 0.4]"
    assert on(t.replace("\r", "\r\n")) == "[0.1, 0.2, 0.3, 0.4]"


def test_step2_multi_line_list_ends_its_line():
    t = ("**Step 18 action:**\n```json\n[\n  0.101,\n  0.629,\n  0.19,\n  1.0\n]\n```\n"
         "Earlier `[0.5, 0.5, 0.5, 0.5]` failed.")
    assert on(t) == "[0.101, 0.629, 0.19, 1.0]"


def test_step2_single_list_is_read_wherever_it_stands():
    for t in ("I will use [0.1, 0.2, 0.3, 0.4] for step 12 of 30.", "[0.1, 0.2, 0.3, 0.4] is the action for step 5",
              "step 7\n[0.1, 0.2, 0.3, 0.4]", "a) step 3 b) ([0.1, 0.2, 0.3, 0.4])"):
        assert on(t) == "[0.1, 0.2, 0.3, 0.4]", t


def test_step2_arithmetic_list_that_ends_its_line():
    t = "Step 2\n[0.006, 0.58, 0.14 - 0.05, 0.0]\nThe last action `[0.1, 0.2, 0.3, 0.4]` was too high."
    assert on(t) == "[0.006, 0.58, 0.09, 0.0]"


def test_step2_fenced_list():
    assert on("Step 3 reasoning\n```\n[0.135, 0.617, 0.026, 1.0]\n```\nbecause 0.7") == "[0.135, 0.617, 0.026, 1.0]"


def test_step2_ignores_other_bracketed_groups():
    # a three-number position and a nested group are not candidates
    t = "Hand [0.128, 0.6, 0.048], gripper 0.488. Go to [0.127, 0.599, 0.05, 1.0] then [0.1, [0.2], 0.3, 0.4, 0.5]"
    assert on(t) == "[0.127, 0.599, 0.05, 1.0]"
    assert on("[[0.1, 0.2, 0.3, 0.4]]") == "[0.1, 0.2, 0.3, 0.4]"      # the inner group has no nested bracket
    assert on("[0.1, [0.2], 0.3, 0.4, 0.5]") is None                   # the outer group has one
    assert on("Hand [0.128, 0.6, 0.048] and 0.2 0.3 0.4") is None


def test_step2_space_list_is_a_candidate():
    assert on("noise 1 2 3\n[0.1 0.2 0.3 0.4]\ntext 9") == "[0.1, 0.2, 0.3, 0.4]"


def test_step2_arithmetic_candidate():
    assert on("Plan: [0.006, 0.58, 0.14 - 0.05, 0.0] now") == "[0.006, 0.58, 0.09, 0.0]"


def test_step2_five_numbers_is_not_a_candidate():
    assert on("[0.1, 0.2, 0.3, 0.4, 0.5]") is None


# ---------------------------------------------------------------- step 3

def test_step3_cut_off_analysis_is_invalid():
    t = "**Step 4** Hand at 0.128 0.6 0.048, gripper 0.488, wrench at 0.127 0.599, distance 0.21 and"
    assert off(t) is not None
    assert on(t) is None


def test_step3_exactly_four_numbers_as_registered():
    for t in ("(0.1, 0.2, 0.3, 0.4)", '{"x": 0.1, "y": 0.2, "z": 0.3, "g": 0.4}', "`0.1 0.2 0.3 0.4`",
              "0.1, 0.2, 0.3, 0.4"):
        assert on(t) == off(t) == "[0.1, 0.2, 0.3, 0.4]", t


def test_step3_fewer_than_four_is_invalid():
    assert on("[0.1, 0.2, 0.3]") is None and on("**Step 9**") is None and on("") is None and on(None) is None


# ---------------------------------------------------------------- arithmetic grammar

def test_arithmetic_forms():
    assert on("[0.1, 0.2, 0.159 + 0.04, 1.0]") == "[0.1, 0.2, 0.199, 1.0]"
    assert on("[0.1, 0.2, 2 * (0.3 + 0.2) / 4, 0]") == "[0.1, 0.2, 0.25, 0.0]"
    assert on("[0.1, 0.2, -(0.5), 0.1]") == "[0.1, 0.2, -0.5, 0.1]"
    assert on("[0.1, 0.2, - 0.5, 0.1]") == "[0.1, 0.2, -0.5, 0.1]"
    assert on("[0.1, 0.2, 5e-1 * 1, 0.1]") == "[0.1, 0.2, 0.5, 0.1]"
    assert on("[0.1, 0.2, 0.1 + 0.2, 0.0]") == "[0.1, 0.2, 0.3, 0.0]"       # rounded to 6 decimals
    assert on("[0.1, 0.2, 0.3 * 10, -4 + 1]") == "[0.1, 0.2, 1.0, -1.0]"    # clipped
    assert on("[0.1 + 0.1, 0.2, 0.3, 0.4]") == "[0.2, 0.2, 0.3, 0.4]"


def test_arithmetic_rejected_forms_fall_through():
    # not accepted: the reply goes to step 3 (more than four numbers -> invalid; exactly four -> registered)
    assert on("[0.1, 0.2, 0.3 / 0, 0.4]") is None
    assert on("[0.1, 0.2, 0.3 +, 0.4]") == "[0.1, 0.2, 0.3, 0.4]"           # exactly four numbers: as registered
    assert on("[0.1, 0.2, (0.3, 0.4]") == "[0.1, 0.2, 0.3, 0.4]"
    assert on("[0.1, 0.2, (0.3, 0.4, 0.5]") is None
    assert on("[0.1, 0.2, 0.3 ** 2, 0.4]") is None
    assert on("[0.1, 0.2, 0.3 ^ 2, 0.4]") is None
    assert on("[0.1, 0.2, z + 0.05, 0.4]") == "[0.1, 0.2, 0.05, 0.4]"       # letters: exactly four numbers remain
    assert on("[0.1, 0.2, 1e999 * 1e999 - 1e999 * 1e999, 0.4]") is None     # not finite
    # deep nesting is not accepted and does not crash; exactly four numbers remain, as registered
    assert on("[0.1, 0.2, " + "(" * 2000 + "1" + ")" * 2000 + ", 0.4]") == "[0.1, 0.2, 1.0, 0.4]"


def test_arithmetic_nesting_limit():
    ok = "(" * 32 + "0.5" + ")" * 32
    too_deep = "(" * 33 + "0.5" + ")" * 33
    assert on(f"[{ok}, 1/2, 0, 1] and 7 8 9") == "[0.5, 0.5, 0.0, 1.0]"
    assert on(f"[{too_deep}, 1/2, 0, 1] and 7 8 9") is None       # not a candidate; more than four numbers
    assert on("[" + "-" * 32 + "0.5, 1/2, 0, 1] and 7 8 9") == "[0.5, 0.5, 0.0, 1.0]"
    assert on("[" + "-" * 33 + "0.5, 1/2, 0, 1] and 7 8 9") is None
    many = "+".join(["(1)"] * 40)                                  # 40 groups side by side: nesting 1
    assert on(f"[({many}) / 40, 0, 0, 0]") == "[1.0, 0.0, 0.0, 0.0]"


def test_arithmetic_rounding_and_final_value():
    # all four values of a list with an arithmetic element are rounded; a plain list is not rounded
    assert on("[0.1234567, 1/2, 0, 0]") == "[0.123457, 0.5, 0.0, 0.0]"
    assert on("[0.1234567, 0.5, 0, 0]") == "[0.1234567, 0.5, 0.0, 0.0]"
    # only the final value has to be finite; a plain overflowing number is clipped as registered
    assert on("[0, 0.5, 1/1e999, 1]") == "[0.0, 0.5, 0.0, 1.0]"
    assert on("[1e999, 0, 0, 1]") == off("[1e999, 0, 0, 1]") == "[1.0, 0.0, 0.0, 1.0]"
    assert on("[1e999*1, 0, 0, 1] 5 6 7 8 9") is None
    assert on("[.5, 1/2, 0, 1]") == "[0.5, 0.5, 0.0, 1.0]"         # a number may start with the decimal point
    assert on("[0.1, 0.2, 0.3, - 1]") == "[0.1, 0.2, 0.3, -1.0]"   # "- 1" is not a plain number: arithmetic
    assert on("[0.1, 0.2, 0.3, --1]") == "[0.1, 0.2, 0.3, 1.0]"


def test_arithmetic_needs_four_elements():
    assert on("[0.1, 0.2 + 0.1, 0.4]") == "[0.1, 0.2, 0.1, 0.4]"           # three elements: exactly four numbers, as registered
    assert on("[0.1, 0.2 + 0.1 * 3, 0.4]") is None                          # five numbers, no candidate
    assert on("[0.1, 0.2, 0.3, 0.4 + 0.1, 0.5]") is None


# ---------------------------------------------------------------- replies that must not change

def test_unchanged_replies():
    for t in ("[0.1, 0.2, 0.3, 0.4]", "[0.1 0.2 0.3 0.4]", "Action: [0.1, 0.2, 0.3, 0.4]", "[-0.5, 0.25, 1, 0]",
              "  [ 0.1 ,0.2,  0.3 ,0.4 ]  ", "[1e-1, 2e-1, 0.3, 0.4]", "[2, -3, 0.5, 1.5]"):
        assert on(t) == off(t), t
        assert parse_changes(t)[2] is None, t
    assert on("[0.1, 0.2, 0.3]") is None and off("[0.1, 0.2, 0.3]") is None


def test_clipping_with_flag_on():
    assert on("[2, -3, 0.5, 1.5]") == "[1.0, -1.0, 0.5, 1.0]"
    assert on("text 5\n[2, -3, 0.5, 1.5]") == "[1.0, -1.0, 0.5, 1.0]"


# ---------------------------------------------------------------- parse_changes

def test_parse_changes_rules():
    reg, cor, rule = parse_changes("[0.1, " + MINUS + "0.2, 0.3, 0.4]")
    assert (reg, cor, rule) == ("[0.1, 0.2, 0.3, 0.4]", "[0.1, -0.2, 0.3, 0.4]", "minus")
    reg, cor, rule = parse_changes("[0.006, 0.58, 0.14 - 0.05, 0.0]")
    assert (reg, cor, rule) == ("[0.006, 0.58, 0.14, 0.05]", "[0.006, 0.58, 0.09, 0.0]", "arithmetic")
    reg, cor, rule = parse_changes("**Step 9** [0.127, 0.599, 0.05, 1.0]")
    assert (reg, cor, rule) == ("[1.0, 0.127, 0.599, 0.05]", "[0.127, 0.599, 0.05, 1.0]", "list")
    reg, cor, rule = parse_changes("Hand at 0.1 0.2 0.3 gripper 0.4 and 0.5")
    assert reg is not None and cor is None and rule == "no action"
    assert parse_changes("[0.1, 0.2, 0.3, 0.4]") == ("[0.1, 0.2, 0.3, 0.4]", "[0.1, 0.2, 0.3, 0.4]", None)
    assert parse_changes("") == (None, None, None)
    # a minus sign that only works through a list: "list" or "minus", never None
    assert parse_changes("Step 3 [" + MINUS + "0.1, 0.2, 0.3, 0.4]")[2] in ("minus", "list")
    # the answer equals the first four numbers and a later quoted list differs: no change
    t = "**[0.0, 0.6, 0.2, -1.0]**\n\nIn step 4 I sent `[0.0, 0.6, 0.2, 1.0]` which closed the gripper."
    assert parse_changes(t) == ("[0.0, 0.6, 0.2, -1.0]", "[0.0, 0.6, 0.2, -1.0]", None)


# ---------------------------------------------------------------- random

def test_random_bare_lists_identical():
    rng = random.Random(20261212)
    for _ in range(3000):
        vals = [rng.choice([rng.uniform(-1.5, 1.5), rng.randint(-2, 2), round(rng.uniform(-1, 1), rng.randint(1, 4))])
                for _ in range(4)]
        sep = rng.choice([", ", ",", " ", ",  "])
        body = sep.join((f"{v:.{rng.randint(1, 6)}f}" if isinstance(v, float) else str(v)) for v in vals)
        text = rng.choice(["[%s]", "[ %s ]", "Action: [%s]", "**[%s]**", "[%s]\n"]) % body
        assert on(text) == off(text), text
        assert parse_changes(text)[2] is None, text


def test_random_text_free_lists_with_label_prefix_unchanged():
    rng = random.Random(7)
    for _ in range(500):
        body = ", ".join(f"{rng.uniform(-1, 1):.3f}" for _ in range(4))
        text = f"Action: [{body}]"
        assert on(text) == off(text)


def test_long_digit_runs_do_not_stall():
    t0 = time.time()
    for n in (35, 60, 200):
        text = "[" + ",".join(["1" * n] * 4) + ",x]"
        assert on(text) == off(text)
        text = "[" + ",".join(["1" * n] * 4) + "] and [" + ",".join(["2" * n] * 3) + ", 3 x]"
        assert on(text) == "[1.0, 1.0, 1.0, 1.0]"
    assert time.time() - t0 < 1.0


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} of {len(tests)} passed")
    sys.exit(1 if failed else 0)
