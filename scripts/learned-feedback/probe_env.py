"""
probe_env.py - measure facts about an LLF-Bench Meta-World env instead of assuming them.

    python3 probe_env.py --env_name hand-insert [--visual] [--seed 1] [--out DIR]

Needs no LLM / API key. Writes <out>/<env_name>.json (default: ./calibration next to this file, or
$FEEDBACK_CALIBRATION_DIR) and prints a report. Feedback programs read that file.
What it measures:
  observation shape, info keys, whether actions are ABSOLUTE hand targets, how far the hand moves per
  step, the hand range reachable by commanding far targets, the gripper observation when commanded
  open / closed, and the env's own episode horizon.
Heuristics (thresholds below) are crude; read the printed report and sanity-check it.
"""
import argparse
import json
import os
import pathlib
import re

import numpy as np
import llfbench as gym

KEYS = ("hand_pos", "gripper", "obj_pos", "goal_pos")
_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?")


def full_name(n):
    return n if n.startswith("llf-") else f"llf-metaworld-{n}-v2"


def flat_text(o):
    if isinstance(o, str):
        return o
    if isinstance(o, np.ndarray):
        return str(o.tolist()) if o.ndim < 2 else ""
    if isinstance(o, dict):
        return "{" + ", ".join(f'"{k}": {flat_text(v)}' for k, v in o.items()) + "}"
    if isinstance(o, (list, tuple)):
        return str(list(o))
    return str(o)


def read(obs):
    o = obs["observation"] if isinstance(obs, dict) and "observation" in obs else obs
    t = flat_text(o)
    found = {}
    for k in KEYS:
        m = re.search(r"""["']%s["']\s*:\s*(?:"([^"]*)"|'([^']*)'|(\[[^\]]*\]|[-\d.eE+]+))""" % k, t)
        if m:
            found[k] = np.array([float(x) for x in _NUM.findall(next(g for g in m.groups() if g is not None))])
    return found, t


def do_step(env, a):
    obs, _r, term, trunc, info = env.step(str([round(float(x), 4) for x in a]))
    return obs, bool(term), bool(trunc), info


def hand_of(obs):
    return read(obs)[0]["hand_pos"]


def probe(env, seed):
    rep = {"seed": seed}
    obs, info = env.reset(seed=seed)
    found, text = read(obs)
    rep["observation_type"] = type(obs["observation"]).__name__ if isinstance(obs, dict) and "observation" in obs \
        else type(obs).__name__
    rep["observation_sample"] = text[:600]
    rep["keys_found"] = sorted(found)
    rep["info_keys_reset"] = sorted(info) if isinstance(info, dict) else None
    if "hand_pos" not in found:
        rep["error"] = "no hand_pos in the observation; cannot probe further"
        return rep

    # 1. does holding the current hand position keep the hand still?
    obs, _ = env.reset(seed=seed)
    h0 = hand_of(obs)
    drift = 0.0
    info = {}
    for _ in range(5):
        obs, _t, _tr, info = do_step(env, [*h0, 0.0])
        drift = max(drift, float(np.linalg.norm(hand_of(obs) - h0)))
    rep["hold_drift"] = drift
    rep["info_keys_step"] = sorted(info)

    # 2. absolute target or delta? send the SAME action repeatedly
    obs, _ = env.reset(seed=seed)
    h0 = hand_of(obs)
    d = np.array([0.08, 0.0, 0.0])
    target = h0 + d
    hands = [h0]
    for _ in range(8):
        obs, _t, _tr, _i = do_step(env, [*target, 0.0])
        hands.append(hand_of(obs))
    steps = [float(np.linalg.norm(hands[i + 1] - hands[i])) for i in range(8)]
    final_err = float(np.linalg.norm(hands[-1] - target))
    total = float(np.linalg.norm(hands[-1] - h0))
    if final_err < 0.02 and steps[-1] < 0.003:
        mode = "absolute"
    elif total > 3 * np.linalg.norm(d) and steps[-1] > 0.01:
        mode = "delta_like"
    else:
        mode = "unknown"
    rep.update(action_mode=mode, response_steps=steps, final_error_to_target=final_err,
               first_step_gain=steps[0] / float(np.linalg.norm(d)))

    # 3. gripper observation under open / closed commands, hand held still
    if "gripper" in found:
        obs, _ = env.reset(seed=seed)
        h0 = hand_of(obs)
        seq = {}
        for g in (1.0, 0.0):
            vals = []
            for _ in range(6):
                obs, _t, _tr, _i = do_step(env, [*h0, g])
                vals.append(float(read(obs)[0]["gripper"][0]))
            seq[str(g)] = vals
        rep["gripper_obs"] = seq
        closed, opened = seq["1.0"][-1], seq["0.0"][-1]
        rep["closed_below"] = float((closed + opened) / 2) if opened - closed > 0.2 else None
    else:
        rep["closed_below"] = None

    # 4. reachable hand range: command far absolute targets along each axis
    lo, hi = list(map(float, h0)), list(map(float, h0))
    max_move = max(steps)
    for ax in range(3):
        for sign in (-1.0, 1.0):
            obs, _ = env.reset(seed=seed)
            h = hand_of(obs)
            tgt = h.copy()
            tgt[ax] += sign * 0.8
            still = 0
            for _ in range(25):
                obs, _t, _tr, _i = do_step(env, [*tgt, 0.0])
                h_new = hand_of(obs)
                mv = float(np.linalg.norm(h_new - h))
                max_move = max(max_move, mv)
                still = still + 1 if mv < 0.001 else 0
                h = h_new
                if still >= 2:
                    break
            for i in range(3):
                lo[i], hi[i] = min(lo[i], float(h[i])), max(hi[i], float(h[i]))
    rep["ws_lo"], rep["ws_hi"] = lo, hi          # observed reachable range (may include contact limits)
    rep["max_step_move"] = max_move

    # 5. the env's own horizon, holding still
    obs, _ = env.reset(seed=seed)
    h0 = hand_of(obs)
    n, term, trunc, cap = 0, False, False, 1000
    while n < cap and not (term or trunc):
        obs, term, trunc, _i = do_step(env, [*h0, 0.0])
        n += 1
    rep["horizon"] = {"steps": n, "terminated": term, "truncated": trunc}
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env_name", required=True)
    ap.add_argument("--visual", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    name = full_name(a.env_name)

    env = gym.envs.env_wrappers.TextWrapper(gym.make(name, visual=a.visual))
    try:
        rep = probe(env, a.seed)
    finally:
        env.close()
    rep["env"] = name
    rep["visual"] = a.visual

    out_dir = pathlib.Path(a.out or os.environ.get("FEEDBACK_CALIBRATION_DIR")
                           or pathlib.Path(__file__).resolve().parent / "calibration")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    json.dump(rep, open(path, "w"), indent=2)

    print(json.dumps(rep, indent=2))
    print(f"\nWrote {path}")
    if "error" in rep:
        print("PROBE FAILED:", rep["error"], "\nObservation seen:", rep["observation_sample"])
    elif rep.get("action_mode") != "absolute":
        print(f"WARNING: action_mode={rep['action_mode']!r}; the feedback programs assume absolute poses.")


if __name__ == "__main__":
    main()
