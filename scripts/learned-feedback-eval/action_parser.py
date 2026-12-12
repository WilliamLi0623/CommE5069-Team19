r"""Reply parser of the vLLM evaluator.

parse_action(text) is the registered parser, moved unchanged from run_vllm_meta.py.

parse_action(text, arithmetic=True) adds one step for the parser sensitivity
analysis (Extension E-P): a bracketed list of exactly four comma-separated
elements in which at least one element is an arithmetic expression is evaluated
with the small parser below (no eval). Everything else is read by the registered
code. The grammar is frozen:

    expr   := term (('+' | '-') term)*
    term   := factor (('*' | '/') factor)*
    factor := ('+' | '-') factor | NUMBER | '(' expr ')'
    NUMBER := \d+\.?\d*([eE][-+]?\d+)? | \.\d+([eE][-+]?\d+)?   (unsigned)

Signs and parentheses nested more than 50 deep are not evaluated (a fixed limit, so that the
result does not depend on the interpreter's recursion limit).
"""
from __future__ import annotations

import math
import re

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_LABEL = re.compile(r"^\s*[*_`#>\-\s]*action[*_`\s]*:(.*)$", re.I)

_PLAIN = re.compile(r"^\s*[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?\s*$")
_MAX_DEPTH = 50
_TOKEN = re.compile(r"\s*(?:((?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)|([-+*/()]))")


class _Invalid(Exception):
    pass


def _tokens(text):
    out, pos = [], 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise _Invalid
        out.append(float(m.group(1)) if m.group(1) is not None else m.group(2))
        pos = m.end()
    return out


def _eval_expr(text):
    """Value of one expression of the grammar; raises _Invalid for anything else."""
    toks = _tokens(text)
    pos = 0
    depth = 0

    def peek():
        return toks[pos] if pos < len(toks) else None

    def factor():
        nonlocal pos, depth
        tok = peek()
        if isinstance(tok, float):
            pos += 1
            return tok
        if tok not in ("+", "-", "("):
            raise _Invalid
        depth += 1
        if depth > _MAX_DEPTH:
            raise _Invalid
        pos += 1
        if tok == "(":
            val = expr()
            if peek() != ")":
                raise _Invalid
            pos += 1
        else:
            val = factor()
            if tok == "-":
                val = -val
        depth -= 1
        return val

    def term():
        nonlocal pos
        val = factor()
        while peek() in ("*", "/"):
            op = toks[pos]
            pos += 1
            rhs = factor()
            if op == "/":
                if rhs == 0:
                    raise _Invalid
                val /= rhs
            else:
                val *= rhs
        return val

    def expr():
        nonlocal pos
        val = term()
        while peek() in ("+", "-"):
            op = toks[pos]
            pos += 1
            rhs = term()
            val = val + rhs if op == "+" else val - rhs
        return val

    val = expr()
    if pos != len(toks) or not math.isfinite(val):
        raise _Invalid
    return val


def _arith_bracket(inner):
    """Four values of a bracket group that holds arithmetic, or None if the rule does not apply."""
    parts = inner.split(",")
    if len(parts) != 4 or all(_PLAIN.match(p) for p in parts):
        return None
    try:
        return [_eval_expr(p) for p in parts]
    except _Invalid:
        return None


def _fmt(vals):
    return str([max(-1.0, min(1.0, round(v, 6))) for v in vals])


def parse_action(text, arithmetic=False):
    if not text:
        return None
    lines = text.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        m = _LABEL.match(lines[i])
        if m:
            rest = m.group(1).strip().strip("*_` ")
            if not rest:
                rest = next((l.strip() for l in lines[i + 1:] if l.strip()), "")
            bracket = re.search(r"\[([^\[\]]*)\]", rest)
            if arithmetic and bracket:
                v = _arith_bracket(bracket.group(1))
                if v is not None:
                    return _fmt(v)
            nums = re.findall(_NUM, bracket.group(1) if bracket else rest)
            if len(nums) == 4:
                vals = [max(-1.0, min(1.0, float(x))) for x in nums]
                return str(vals)
    if arithmetic:
        groups = re.findall(r"\[([^\[\]]*)\]", text)
        if groups:
            v = _arith_bracket(groups[-1])
            if v is not None:
                return _fmt(v)
    nums = re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", text)
    if len(nums) < 4:
        return None
    vals = [max(-1.0, min(1.0, float(x))) for x in nums[:4]]
    return str(vals)


def parse_reply(text, arithmetic=False):
    """(action, extra keys for the step record). With the flag off no key is added."""
    action = parse_action(text, arithmetic)
    if not arithmetic:
        return action, {}
    return action, {"parse_changed": action != parse_action(text, False)}
