"""
mw_env.py - make an LLF-Bench Meta-World env whose layouts are fixed.

Why: llfbench's make_env builds metaworld.MT1(env_name) with seed=None, which draws the task's 50 layouts (object and
goal positions) from numpy's GLOBAL random state at gym.make time; reset(seed) then only picks one of those 50
(random.choice seeded by the seed). So the same seed gave a different layout in every process, and in a process the
layouts depended on whatever ran before gym.make. Found 2026-12-07: peg-insert-side 'failures that pass alone' were
different layouts, and the LLM conditions of one task did not see the same layouts for the same seeds.

    make(env_name)                 evaluation / bench / checks / LLM runs: layout pool 0 (the same everywhere)
    make(env_name, layouts=s)      play: its own pool (mw_play uses the play seed_start, >= 1000), so play never
                                   contains the evaluation layouts
"""
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import llfbench as gym  # noqa: E402


def _patch_handle_pull_expert():
    """Fix a one-line bug in Meta-World's scripted expert for handle-pull (installed metaworld package, not llfbench):
    SawyerHandlePullV2Policy._desired_pos returns `pos_handle[2]` (a scalar) instead of `pos_handle` when the hand is
    within 0.02 in x, y of the point in front of the handle but not at its height. llfbench computes that expert every
    step to write its feedback, so the step crashed and returned no observation. Same logic, vector returned.
    (2026-12-09; the task was excluded before this.) Feedback programs never read this expert."""
    from metaworld.policies.sawyer_handle_pull_v2_policy import SawyerHandlePullV2Policy

    def _desired_pos(o_d):
        pos_curr = o_d["hand_pos"]
        pos_handle = o_d["handle_pos"] + np.array([0, -0.04, 0])
        if np.linalg.norm(pos_curr[:2] - pos_handle[:2]) > 0.02:
            return pos_handle
        if abs(pos_curr[2] - pos_handle[2]) > 0.02:
            return pos_handle
        return pos_handle + np.array([0.0, 0.0, 0.1])

    SawyerHandlePullV2Policy._desired_pos = staticmethod(_desired_pos)


_patch_handle_pull_expert()

EVAL_LAYOUTS = 0


def make(env_name, layouts=EVAL_LAYOUTS, visual=False, text=True):
    st = np.random.get_state()
    np.random.seed(layouts)
    try:
        env = gym.make(env_name, visual=visual)
    finally:
        np.random.set_state(st)
    return gym.envs.env_wrappers.TextWrapper(env) if text else env


def reset(env, seed):
    """env.reset(seed=seed), then clear the physics state Metaworld's reset leaves from the previous episode in the same
    env: MuJoCo joint velocities (qvel) and the solver warm start (qacc_warmstart). Without this an episode depends on
    which seed ran before it in the process (peg-unplug-side seed 43: success alone, failure after seed 42), so a
    resumed batch would not replay the same episodes. Positions are untouched: the layout is the seed's."""
    import mujoco
    out = env.reset(seed=seed)
    u = env.unwrapped
    while not hasattr(u, "model") and hasattr(u, "env"):
        u = u.env
    if hasattr(u, "data"):
        u.data.qacc_warmstart[:] = 0
        u.data.qvel[:] = 0
        mujoco.mj_forward(u.model, u.data)
    return out
