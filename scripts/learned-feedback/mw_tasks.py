"""
mw_tasks.py - task knowledge for every LLF-Bench Meta-World task: the ONLY hand-written prior of the generic
pipeline (collect -> analyze -> feedback_mw.py).

Per task it says what the observation keys mean (which key is the object to move, which is the goal or a part
of it, which is a tool, which is the gripper reading) and which family plan applies, plus the task in words
(from the task's name). Nothing here comes from the expert, the env's feedback/instruction text or its source:
the keys were read from one reset observation (probe), the family from the task name. Where the target is,
how far to push, how to grasp, what counts as success: all learned from play by analyze_mw.py.

Families (one plan each in feedback_mw.py, written from the representative task in brackets):
  reach    [reach]               move the hand to the target
  grasp    [pick-place]          grasp the object, carry it to the target, keep it there
  push     [push]                push the object over the table to the target without grasping it
  press    [button-press-topdown] press the object (button, handle) until it reaches the target
  linear   [drawer-open]         slide the object along its rail (drawer, window, handle) to the target
  rotate   [door-open]           turn the object (door, lock, faucet, dial, lever) until it reaches the target
  insert   [peg-insert-side]     grasp the object and fit it into / out of a fixture (learned offset target)
  tool     [stick-push]          grasp the tool, then use it to move the object to the target
"""

# goal: list of (key, axes) - the goal or part of it; axes say which of x, y, z the key gives
T = {}


def task(name, family, obj, words, gripper=None, goal=(), tool=None, objname=None, rep=False):
    T[f"llf-metaworld-{name}-v2"] = dict(family=family, obj=obj, gripper=gripper, goal=list(goal), tool=tool,
                                         words=words, objname=objname or obj.replace("_pos", ""),
                                         representative=rep)


G3 = lambda k: [(k, "xyz")]
# reach
task("reach", "reach", "puck_pos", "move the hand to the goal (goal_pos); the puck is not used", goal=G3("goal_pos"), rep=True)
task("reach-wall", "reach", "puck_pos", "move the hand to the goal (goal_pos), past a wall; the puck is not used", goal=G3("goal_pos"))
# grasp (pick and place)
task("pick-place", "grasp", "puck_pos", "get the puck (puck_pos) to the goal (goal_pos)", gripper="gripper_distance_apart", goal=G3("goal_pos"), objname="puck", rep=True)
task("pick-place-wall", "grasp", "puck_pos", "get the puck (puck_pos) to the goal (goal_pos), past a wall", goal=G3("goal_pos"), objname="puck")
task("bin-picking", "grasp", "cube_pos", "move the cube (cube_pos) to the target bin", gripper="gripper", objname="cube")
task("basketball", "grasp", "ball_pos", "put the ball (ball_pos) into the hoop (hoop_x, hoop_yz)", gripper="gripper", goal=[("hoop_x", "x"), ("hoop_yz", "yz")], objname="ball")
task("shelf-place", "grasp", "block_pos", "put the block (block_pos) on the shelf (shelf_x)", goal=[("shelf_x", "x")], objname="block")
task("pick-out-of-hole", "grasp", "puck_pos", "pick the puck (puck_pos) out of the hole and bring it to the goal (goal_pos)", gripper="gripper", goal=G3("goal_pos"), objname="puck")
task("hand-insert", "grasp", "obj_pos", "get the puck (obj_pos) into the hole at the goal (goal_pos)", gripper="gripper", goal=G3("goal_pos"), objname="puck")
task("box-close", "grasp", "lid_pos", "put the lid (lid_pos) on the box (box_pos)", gripper="gripper", goal=G3("box_pos"), objname="lid")
# push (no grasp)
task("push", "push", "puck_pos", "push the puck (puck_pos) to the goal (goal_pos)", goal=G3("goal_pos"), objname="puck", rep=True)
task("push-back", "push", "puck_pos", "push the puck (puck_pos) back to the goal (goal_pos)", goal=G3("goal_pos"), objname="puck")
task("push-wall", "push", "obj_pos", "push the object (obj_pos) to the goal (goal_pos), past a wall", goal=G3("goal_pos"), objname="object")
task("soccer", "push", "ball_pos", "push the ball (ball_pos) into the goal (goal_pos)", goal=G3("goal_pos"), objname="ball")
task("sweep", "push", "cube_pos", "sweep the cube (cube_pos) to the goal (goal_pos)", goal=G3("goal_pos"), objname="cube")
task("sweep-into", "push", "cube_pos", "sweep the cube (cube_pos) into the goal (goal_pos)", goal=G3("goal_pos"), objname="cube")
task("plate-slide", "push", "puck_pos", "slide the plate (puck_pos) to the goal (shelf_x)", goal=[("shelf_x", "x")], objname="plate")
task("plate-slide-back", "push", "puck_pos", "slide the plate (puck_pos) back", objname="plate")
task("plate-slide-side", "push", "puck_pos", "slide the plate (puck_pos) sideways", objname="plate")
task("plate-slide-back-side", "push", "puck_pos", "slide the plate (puck_pos) back, sideways", objname="plate")
task("coffee-push", "push", "mug_pos", "push the mug (mug_pos) under the coffee machine (goal_xy)", gripper="gripper", goal=[("goal_xy", "xy")], objname="mug")
task("coffee-pull", "push", "mug_pos", "pull the mug (mug_pos) from the coffee machine to the target (target_pos)", gripper="gripper", goal=G3("target_pos"), objname="mug")
# press
task("button-press-topdown", "press", "button_pos", "press the button (button_pos) from the top", gripper="hand_closed", objname="button", rep=True)
task("button-press-topdown-wall", "press", "button_pos", "press the button (button_pos) from the top, past a wall", gripper="hand_closed", objname="button")
task("button-press", "press", "button_pos", "press the button (button_pos)", gripper="hand_closed", objname="button")
task("button-press-wall", "press", "button_pos", "press the button (button_pos), past a wall", gripper="hand_closed", objname="button")
task("coffee-button", "press", "button_pos", "press the coffee machine's button (button_pos)", gripper="gripper", objname="button")
task("handle-press", "press", "handle_pos", "press the handle (handle_pos)", gripper="gripper", objname="handle")
task("handle-press-side", "press", "handle_pos", "press the handle (handle_pos) from the side", gripper="gripper", objname="handle")
# linear (rail)
task("drawer-open", "linear", "drwr_pos", "open the drawer (drwr_pos)", gripper="gripper", objname="drawer", rep=True)
task("drawer-close", "linear", "drwr_pos", "close the drawer (drwr_pos)", objname="drawer")
task("window-open", "linear", "wndw_pos", "slide the window (wndw_pos) open", objname="window")
task("window-close", "linear", "wndw_pos", "slide the window (wndw_pos) closed", objname="window")
task("handle-pull", "linear", "handle_pos", "pull the handle (handle_pos)", objname="handle")
task("handle-pull-side", "linear", "handle_pos", "pull the handle (handle_pos) from the side", objname="handle")
# rotate
task("door-open", "rotate", "door_pos", "open the door (door_pos)", gripper="gripper", objname="door", rep=True)
task("door-close", "rotate", "door_pos", "close the door (door_pos) to the goal (goal_pos)", goal=G3("goal_pos"), objname="door")
task("door-lock", "rotate", "lock_pos", "lock the door (lock_pos)", gripper="gripper", objname="lock")
task("door-unlock", "rotate", "lock_pos", "unlock the door (lock_pos)", gripper="gripper", objname="lock")
task("faucet-open", "rotate", "faucet_pos", "open the faucet (faucet_pos)", objname="faucet")
task("faucet-close", "rotate", "faucet_pos", "close the faucet (faucet_pos)", objname="faucet")
task("dial-turn", "rotate", "dial_pos", "turn the dial (dial_pos)", objname="dial")
task("lever-pull", "rotate", "lever_pos", "pull the lever (lever_pos)", gripper="gripper", objname="lever")
# insert
task("peg-insert-side", "insert", "peg_pos", "insert the peg (peg_pos) sideways into the hole (goal_pos)", gripper="gripper_distance_apart", goal=G3("goal_pos"), objname="peg", rep=True)
task("peg-unplug-side", "insert", "peg_pos", "unplug the peg (peg_pos) sideways", objname="peg")
task("assembly", "insert", "wrench_pos", "put the wrench (wrench_pos) onto the peg (peg_pos)", gripper="gripper", goal=G3("peg_pos"), objname="wrench")
task("disassemble", "insert", "wrench_pos", "take the wrench (wrench_pos) off the peg (peg_pos)", gripper="gripper", goal=G3("peg_pos"), objname="wrench")
# tool
task("stick-push", "tool", "obj_pos", "use the stick (stick_pos) to push the object (obj_pos) to the goal (goal_pos)", goal=G3("goal_pos"), tool="stick_pos", objname="object", rep=True)
task("stick-pull", "tool", "obj_pos", "use the stick (stick_pos) to pull the object (obj_pos) to the goal (goal_pos)", goal=G3("goal_pos"), tool="stick_pos", objname="object")
task("hammer", "insert", "hammer_pos", "use the hammer (hammer_pos) to hit the nail (not observed)", gripper="gripper", objname="hammer")   # no tool key: the hammer is the held object; its target point is learned

# Tasks left out of the study (decision by the user, 12-08), with the reason. Their entries stay above for reference.
EXCLUDED = {}   # handle-pull was here until 2026-12-09 (Meta-World expert bug, now patched in mw_env.py)
TASKS = {k: v for k, v in T.items() if k not in EXCLUDED}
FAMILIES = ["reach", "grasp", "push", "press", "linear", "rotate", "insert", "tool"]


def short(env_name):
    return env_name.replace("llf-metaworld-", "").replace("-v2", "")


def full(name):
    return name if name.startswith("llf-") else f"llf-metaworld-{name}-v2"
