import math
import re
import numpy as np

# Tunable constants (meters)
APPROACH_Z = 0.12      # hover height above the block before descending
GRASP_Z_OFF = 0.015    # hand target above block center when grasping
CARRY_Z = 0.33         # hand height while carrying over the shelf front
PLACE_Z = 0.31         # hand height when placing on the shelf
GOAL_Y = 0.85          # middle of the shelf goal y-range (0.8 .. 0.9)
XY_TOL = 0.012
Z_TOL = 0.015
CLOSE_STEPS = 2        # steps to hold still while the gripper closes


def _vec(v):
    """Parse a stringified float array/scalar into a numpy array."""
    if isinstance(v, (list, tuple, np.ndarray)):
        return np.asarray(v, dtype=float).ravel()
    if isinstance(v, (int, float)):
        return np.array([float(v)])
    nums = re.findall(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", str(v))
    return np.array([float(n) for n in nums], dtype=float)


def _parse(obs):
    hand = _vec(obs.get("hand_pos", [0.0, 0.6, 0.2]))[:3]
    block = _vec(obs.get("block_pos", [0.0, 0.6, 0.02]))[:3]
    sx = _vec(obs.get("shelf_x", 0.0))
    shelf_x = float(sx[0]) if sx.size else 0.0
    return hand, block, shelf_x


def _closed_streak(history):
    """Count consecutive most-recent steps with gripper closed while near the block."""
    n = 0
    for past_obs, past_act, _ in reversed(history):
        try:
            h, b, _ = _parse(past_obs)
            g = float(past_act[3])
        except Exception:
            break
        if g > 0.0 and np.linalg.norm(h - b) < 0.06:
            n += 1
        else:
            break
    return n


def _out(target, grip):
    t = [float(np.clip(c, -1.0, 1.0)) for c in target]
    return t + [float(np.clip(grip, -1.0, 1.0))]


def act(obs: dict, step: int, history: list) -> list[float]:
    hand, block, shelf_x = _parse(obs)
    grasp_pt = block + np.array([0.0, 0.0, GRASP_Z_OFF])
    xy_err = np.linalg.norm(hand[:2] - grasp_pt[:2])
    near_block = np.linalg.norm(hand - grasp_pt) < 0.04
    streak = _closed_streak(history)

    # Carry phase: block held (gripper closed for a while and block stays with hand).
    if streak >= CLOSE_STEPS and near_block:
        # Compensate for block offset in the hand so the block itself lands at shelf_x.
        off = block - hand
        tx = shelf_x - off[0]
        x_ok = abs(block[0] - shelf_x) < 0.02
        high = hand[2] > CARRY_Z - 0.02

        if hand[1] < 0.78:
            if not (x_ok and high):
                # Lift and align x before moving toward the shelf.
                return _out([tx, hand[1], CARRY_Z], 1.0)
            # Move forward over the shelf at carry height.
            return _out([tx, GOAL_Y - off[1], CARRY_Z], 1.0)
        # Over the shelf: settle block onto the goal region.
        return _out([tx, GOAL_Y - off[1], PLACE_Z], 1.0)

    # Grasping: aligned and at block height -> close and hold position.
    if xy_err < XY_TOL and abs(hand[2] - grasp_pt[2]) < Z_TOL:
        return _out(grasp_pt, 1.0)

    # Already closing on the block (block may lift slightly): keep closing.
    if streak > 0 and near_block:
        return _out(grasp_pt, 1.0)

    # Aligned in xy but above: descend with gripper open.
    if xy_err < XY_TOL:
        return _out(grasp_pt, -1.0)

    # Not aligned: move above the block with gripper open.
    hover_z = max(APPROACH_Z, grasp_pt[2] + 0.05)
    if hand[2] < grasp_pt[2] + 0.03 and xy_err > 0.03:
        # Too low and off-target: rise first to avoid knocking the block.
        return _out([hand[0], hand[1], hover_z], -1.0)
    if xy_err < 0.03:
        # Close enough to descend while finishing alignment.
        return _out([grasp_pt[0], grasp_pt[1], grasp_pt[2]], -1.0)
    return _out([grasp_pt[0], grasp_pt[1], hover_z], -1.0)
