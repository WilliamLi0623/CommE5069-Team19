"""
Feedback program for ANY LLF-Bench Meta-World task (one program, one plan per task family). Env dynamics and
targets are LEARNED FROM PLAY (mw_play.py -> analyze_mw.py -> knowledge_mw/<env>.json); no expert policy.

Inputs at run time
  * observation['observation']   the task's keys (mw_tasks.py says what each means)
  * info (full)                   success, obj_to_target, ...
  * trajectory                    this episode's states, actions, rewards, info
  * knowledge_mw/<env>.json       written by analyze_mw.py from scripted play only (exploration + noisy rounds of
                                  this program). Every learned fact the family needs is required: a missing one
                                  raises an error (no defaults).
Never read: the scripted expert, observation['feedback'], observation['instruction'], env source constants.

Built-in prior (mw_tasks.py): what the observation keys mean, the family, the task in words.

Family plans (each written from one representative task; the other tasks of the family use the same plan with
their own learned values). Each step the stage and the waypoint are re-decided from the current state:
  reach    reach                               hand -> target point
  grasp    approach, grasp, carry, place       pick-place's plan (feedback_pick_place_v1.py), target learned
  insert   approach, grasp, carry, place       the same plan; the target is a learned offset from a fixture
  push / press / linear / rotate
           position, push|press|slide|turn     put the hand at the learned contact point beside the object (along
                                               the object->target direction), then move it so the object goes
                                               to the target; re-aimed every step (so arcs are followed)
  tool     approach, grasp, position, push     grasp the tool, then do the contact plan with the tool

LEVELS (identical rule in feedback_assembly_v2.py, feedback_hand_insert_v4.py, feedback_pick_place_v1.py)
  facts     : stage + its goal (in words), the current state (distances, hold status, gripper reading), what happened
              (progress, drops, blocked moves) and what past play showed about the env. No commands and no number
              that gives a target, a height to go to or a move.
  direction : facts + "Next: move the hand by dx, dy, dz from hand_pos; open/close the gripper".
  action    : direction + "Suggested next action: [x, y, z, g]".
The task instruction (same at every level) states the learned target, so `facts` is solvable.

Code layout (refactor 2026-12-10, no change in behaviour or text): the package mw_feedback/, one module per
concern; this file re-exports every name, so callers load feedback_mw.py as before.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from mw_feedback.knowledge import (AXES, STAGES, CONTACT, CLEAR, knowledge_path, _get, REQ_ALL, REQ_GRASP,
    REQ_CONTACT, Spec, plan_choice, supports, make_spec, MOVING)  # noqa: F401
from mw_feedback.state import (State, Record, _NUM, _vec, _find, parse_state, _n, _xy, _fmt, _g)  # noqa: F401
from mw_feedback.target import (target_point, LOCATE_MIN_SPREAD, MISMATCH, locate_target, obj_key, mover,
    mover_pos, mover_key)  # noqa: F401
from mw_feedback.hold import (grip_reading, _bin, held_obj, p_held_prior, held_evidence, rose_with_hand,
    hold_status, SHIFT_STEP, SHIFT_MAX, grasp_shift)  # noqa: F401
from mw_feedback.contact import (movable, contact_point, floor_clamp, frame_offset, in_window, start_tol,
    contact_g, pushing, place_stalled, stalled, hinge_dir, _seg_dist_xy, DEAD_PUSHES, dead_point, decide_moving,
    APPROACH_DIRS, SIDE_OUT, approach_stalled, side_approach, short_press_failed, push_cmd)  # noqa: F401
from mw_feedback.route import (WALL_CLEAR, walls, route, carry_floor, position_floor, last_rise_block, UNDER_CLEAR,
    rise_blocked)  # noqa: F401
from mw_feedback.plan import (decide, SETTLE, DRAG_BACK, drag_count, decide_plan, infer_stage)  # noqa: F401
from mw_feedback.text import (target_name, carry_height_fact, success_held_fact, place_fact, approach_fact,
    release_fact, target_def, target_ref, goal_text, contact_words, tolerance_fact, strength_fact, contact_def,
    make_instruction, wall_fact, tdist, scale_words, success_line, _grip_after, diagnostics, make_feedback)  # noqa: F401
