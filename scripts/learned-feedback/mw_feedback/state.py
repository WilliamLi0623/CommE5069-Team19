"""Observation parsing: State (hand, gripper, object keys) and the per-step Record; small vector helpers.

Moved unchanged from feedback_mw.py (refactor 2026-12-10); feedback_mw.py re-exports every name."""

import ast
import json
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .knowledge import AXES


@dataclass
class State:
    hand: np.ndarray
    gripper: Optional[float]
    obj: np.ndarray
    goal: np.ndarray
    tool: Optional[np.ndarray]



@dataclass
class Record:
    state: State
    info: dict
    action: Optional[np.ndarray] = None
    invalid: bool = False
    reward: Optional[float] = None
    stage: str = ""



_NUM = re.compile(r"-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?")



def _vec(x):
    return np.array([float(v) for v in _NUM.findall(str(x))], dtype=float)



def _find(x, depth=0):
    if depth > 5:
        return None
    if isinstance(x, dict):
        if "hand_pos" in x:
            return x
        for v in x.values():
            r = _find(v, depth + 1)
            if r is not None:
                return r
    elif isinstance(x, str) and "hand_pos" in x:
        for loader in (json.loads, ast.literal_eval):
            try:
                return _find(loader(x), depth + 1)
            except Exception:
                pass
        for m in re.finditer(r"\{[^{}]*\}", x):
            try:
                d = json.loads(m.group(0))
                if "hand_pos" in d:
                    return d
            except Exception:
                pass
    return None



def parse_state(obs, spec) -> State:
    d = _find(obs)
    cfg = spec.cfg
    if d is None:
        raise ValueError(f"No hand_pos in {str(obs)[:300]!r}")
    goal = np.full(3, np.nan)
    for k, axes in cfg["goal"]:
        for a, v in zip(axes, _vec(d[k])):
            goal[AXES.index(a)] = v
    for k in ["hand_pos", cfg["obj"]] + ([cfg["tool"]] if cfg["tool"] else []):
        if len(_vec(d[k])) != 3:
            raise ValueError(f"{k} did not parse as 3 numbers: {d[k]!r}")
    return State(_vec(d["hand_pos"]), float(_vec(d[cfg["gripper"]])[0]) if cfg["gripper"] else None,
                 _vec(d[cfg["obj"]]), goal, _vec(d[cfg["tool"]]) if cfg["tool"] else None)



def _n(v):
    return float(np.linalg.norm(v))



def _xy(v):
    return float(np.linalg.norm(np.asarray(v)[:2]))



def _fmt(v):
    return "[" + ", ".join(f"{x:.2f}" for x in v) + "]"



def _g(v):
    return f"{v:g}"
