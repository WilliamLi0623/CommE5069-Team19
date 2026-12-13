r"""action_parser.py - the action parser of run_vllm_meta.py, with an optional corrected rule.

parse_action(text) is the registered parser, moved here from run_vllm_meta.py without a change of behaviour.
parse_action(text, corrected=True, cut=...) applies the rule of results/learned-feedback-eval/gen2/EXTENSION-PARSER.md.
cut says that the reply reached the token limit (completion tokens >= max_tokens).

  0. U+2212 (typographic minus) is replaced by the ASCII minus.
  1. Label step, as registered: the lines that start with an "Action:" label are tried from the last to the first.
     A label line gives the first bracketed group on that line, or else the rest of the line (the next non-empty
     line when the rest is empty). If the bracketed group has four comma-separated elements, every element is a
     valid arithmetic expression and at least one is not a plain number, the four values of the expressions are the
     action; otherwise, if the group (or the rest) holds exactly four numbers, they are the action; otherwise the
     next earlier label line is tried.
  2. If no label line gives an action: the candidates are the bracketed groups without a nested bracket whose
     content is exactly four numbers separated by commas and/or white space, or four comma-separated arithmetic
     elements with at least one that is not a plain number. A candidate ends its line when nothing but white space
     (str.isspace) and the marks * _ ` ] } ) " ' > . , ; stands between its closing bracket and the next line feed
     ("\n") or the end of the reply. The last candidate that ends its line is the action. If no candidate ends its
     line: with cut the reply is invalid (None); without cut the last candidate is the action.
  3. If there is no candidate: exactly four numbers in the reply (the registered fallback pattern) are the action;
     otherwise the reply is invalid (None).

A plain number is an element that, without surrounding white space, is a full match of the registered pattern _NUM.
Arithmetic grammar (no eval):
  expr := term (('+' | '-') term)* ; term := factor (('*' | '/') factor)* ;
  factor := ('+' | '-') factor | NUMBER | '(' expr ')' ;
  NUMBER := (digits ['.' [digits]] | '.' digits) [('e' | 'E') ['+' | '-'] digits], unsigned; digits are the
  characters matched by \d.
White space is allowed between tokens. Not accepted: division by zero, a final value that is not finite, letters or
other symbols, and more than 32 nested parentheses and signs. In a list with an arithmetic element all four values
are rounded with round(x, 6) and then clipped to [-1, 1]; values of plain lists are clipped only, as registered.

parse_changes(text, cut=False) -> (registered, corrected, rule); rule is None when the two agree, else "minus",
"arithmetic", "list" or "no action". Standard library only.
"""
import re

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
# Same language as _NUM but without the ambiguous \d+\.?\d*, so that fullmatch cannot backtrack polynomially.
_NUM_FULL = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_LABEL = re.compile(r"^\s*[*_`#>\-\s]*action[*_`\s]*:(.*)$", re.I)
_BRACKET = re.compile(r"\[([^\[\]]*)\]")
_PLAIN4 = re.compile(r"\s*" + _NUM_FULL + r"(?:[\s,]+" + _NUM_FULL + r"){3}\s*")
_PLAIN1 = re.compile(r"\s*" + _NUM_FULL + r"\s*")
_ARITH_TOKEN = re.compile(
    r"\s*(?:(\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?)|([-+*/()]))")
_MINUS = "\u2212"
_END_MARKS = "*_`]})\"'>.,;"
_MAX_NEST = 32


def _eval_element(s):
    """Value of one list element under the grammar of the module docstring, else None."""
    toks, pos = [], 0
    s = s.strip()
    while pos < len(s):
        m = _ARITH_TOKEN.match(s, pos)
        if not m:
            return None
        toks.append(("n", float(m.group(1))) if m.group(1) is not None else ("o", m.group(2)))
        pos = m.end()
    if not toks:
        return None
    i = 0
    depth = 0

    def peek():
        return toks[i] if i < len(toks) else None

    def expr():
        nonlocal i
        v = term()
        while peek() in (("o", "+"), ("o", "-")):
            op = toks[i][1]
            i += 1
            w = term()
            v = v + w if op == "+" else v - w
        return v

    def term():
        nonlocal i
        v = factor()
        while peek() in (("o", "*"), ("o", "/")):
            op = toks[i][1]
            i += 1
            w = factor()
            if op == "/":
                if w == 0:
                    raise ZeroDivisionError
                v = v / w
            else:
                v = v * w
        return v

    def factor():
        nonlocal i, depth
        t = peek()
        if t is None:
            raise ValueError
        if t in (("o", "+"), ("o", "-"), ("o", "(")):
            depth += 1
            if depth > _MAX_NEST:
                raise ValueError
            i += 1
            if t[1] == "(":
                v = expr()
                if peek() != ("o", ")"):
                    raise ValueError
                i += 1
            else:
                v = factor()
                if t[1] == "-":
                    v = -v
            depth -= 1
            return v
        if t[0] == "n":
            i += 1
            return t[1]
        raise ValueError

    try:
        v = expr()
        if i != len(toks):
            return None
    except (ValueError, ZeroDivisionError, RecursionError):
        return None
    return v


def _arith_group(group):
    """Four comma-separated valid expressions, at least one not a plain number -> the four values, else None."""
    parts = group.split(",")
    if len(parts) != 4 or all(_PLAIN1.fullmatch(p) for p in parts):
        return None
    vals = []
    for p in parts:
        v = _eval_element(p)
        if v is None or v != v or abs(v) == float("inf"):
            return None
        vals.append(v)
    return vals


def _fmt_arith(vals):
    return str([max(-1.0, min(1.0, round(v, 6))) for v in vals])


def _fmt_plain(nums):
    return str([max(-1.0, min(1.0, float(x))) for x in nums])


def parse_action(text, corrected=False, cut=False):
    if corrected:
        return _parse_corrected(text, cut)[0]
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
            nums = re.findall(_NUM, bracket.group(1) if bracket else rest)
            if len(nums) == 4:
                vals = [max(-1.0, min(1.0, float(x))) for x in nums]
                return str(vals)
    nums = re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", text)
    if len(nums) < 4:
        return None
    vals = [max(-1.0, min(1.0, float(x))) for x in nums[:4]]
    return str(vals)


def _ends_line(text, end):
    """True when only white space and the marks of _END_MARKS stand between end and the next line feed."""
    for k in range(end, len(text)):
        ch = text[k]
        if ch == "\n":
            break
        if not (ch.isspace() or ch in _END_MARKS):
            return False
    return True


def _candidates(text):
    """Step 2 candidates of a text (step 0 already applied) in reply order: [(action string, how, ends its line)]."""
    out = []
    for g in _BRACKET.finditer(text):
        group = g.group(1)
        if _PLAIN4.fullmatch(group):
            out.append((_fmt_plain(re.findall(_NUM, group)), "list", _ends_line(text, g.end())))
        else:
            v = _arith_group(group)
            if v is not None:
                out.append((_fmt_arith(v), "list-arith", _ends_line(text, g.end())))
    return out


def list_candidates(text, ends_line=False):
    """Action strings of the step 2 candidates of a reply (step 0 applied), in reply order; with ends_line=True only
    those that end their line. For counting only."""
    if not text:
        return []
    return [a for a, _, final in _candidates(text.replace(_MINUS, "-")) if final or not ends_line]


def parse_corrected_step(text, cut=False):
    """(corrected action string or None, the step that gave it: label, label-arith, list, list-arith, fallback,
    cut (no candidate ends its line and the reply reached the token limit), None)."""
    return _parse_corrected(text, cut)


def _parse_corrected(text, cut=False):
    """(action string or None, how) with how in label, label-arith, list, list-arith, fallback, cut, None."""
    if not text:
        return None, None
    text = text.replace(_MINUS, "-")
    lines = text.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        m = _LABEL.match(lines[i])
        if m:
            rest = m.group(1).strip().strip("*_` ")
            if not rest:
                rest = next((l.strip() for l in lines[i + 1:] if l.strip()), "")
            bracket = _BRACKET.search(rest)
            if bracket:
                v = _arith_group(bracket.group(1))
                if v is not None:
                    return _fmt_arith(v), "label-arith"
            nums = re.findall(_NUM, bracket.group(1) if bracket else rest)
            if len(nums) == 4:
                return _fmt_plain(nums), "label"
    found = _candidates(text)
    if found:
        final = [c for c in found if c[2]]
        if final:
            return final[-1][:2]
        if cut:
            return None, "cut"
        return found[-1][:2]
    nums = re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", text)
    if len(nums) == 4:
        return _fmt_plain(nums), "fallback"
    return None, None


def parse_changes(text, cut=False):
    """(registered, corrected, rule). rule names the step that makes the corrected parse differ, else None:
    "no action" (the corrected parse is invalid), "minus" (step 0 alone gives the corrected parse), "arithmetic"
    (an arithmetic list is read), "list" (a step 2 candidate is read instead of the first four numbers)."""
    reg = parse_action(text)
    cor, how = _parse_corrected(text, cut)
    if cor == reg:
        return reg, cor, None
    if cor is None:
        rule = "no action"
    elif text and cor == parse_action(text.replace(_MINUS, "-")):
        rule = "minus"
    elif how in ("label-arith", "list-arith"):
        rule = "arithmetic"
    else:
        rule = "list"
    return reg, cor, rule
