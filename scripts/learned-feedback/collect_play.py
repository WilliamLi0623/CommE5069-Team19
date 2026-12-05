"""
collect_play.py - collect trajectories of play for learning env dynamics. NO expert policy, NO env feedback.

The exploration policy only uses task knowledge (observation key meanings, action = [x, y, z, g] with g in
[-1, 1], goal = get the puck to goal_pos). Each episode is a randomized "macro" attempt - go near the puck,
set the gripper, move toward the goal, go down - where every height, offset, gripper value and ordering is
drawn at random, mixed with purely random targets. What works is NOT decided here; analyze_play.py finds it.

Writes one JSON line per step to <out>/<env>/play_<tag>.jsonl:
    {source, episode, seed, t, state:{hand,gripper,obj,goal}, action, reward, info, done}
t=0 lines hold the reset state (action None). Optional --frames saves 128x128 PNGs per step.

    python collect_play.py --episodes 400 --seed_start 1000
    # on-policy round: follow a feedback program's suggested action with exploration noise
    python collect_play.py --program feedback_hand_insert_v3.py --noise 0.02 --tag v3_round1 --seed_start 3000
    python collect_play.py --env_name llf-metaworld-pick-place-v2 --episodes 600 --seed_start 1000
"""
import argparse
import json
import pathlib
import re
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import llfbench as gym  # noqa: E402

_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?")
KEYS_BY_ENV = {   # task knowledge: what the observation keys mean (object to move, where it must go)
    "llf-metaworld-hand-insert-v2": {"hand": "hand_pos", "gripper": "gripper", "obj": "obj_pos", "goal": "goal_pos"},
    "llf-metaworld-assembly-v2": {"hand": "hand_pos", "gripper": "gripper", "obj": "wrench_pos", "goal": "peg_pos"},
    "llf-metaworld-pick-place-v2": {"hand": "hand_pos", "gripper": "gripper_distance_apart", "obj": "puck_pos",
                                    "goal": "goal_pos"},
}
KEYS = KEYS_BY_ENV["llf-metaworld-hand-insert-v2"]
# Exploration ranges per task. place_r: random xy offset added to the placement target (0 = aim obj at goal).
EXPLORE_BY_ENV = {
    "llf-metaworld-hand-insert-v2": dict(place_r=0.0),
    "llf-metaworld-assembly-v2": dict(place_r=0.2),
    "llf-metaworld-pick-place-v2": dict(place_r=0.0, air_goal=True),   # goal_pos is a point in the air
}


def parse_obs_text(o):
    """observation['observation'] (str or {'text':..., 'image':...}) -> state dict of lists."""
    if isinstance(o, dict):
        o = o.get("text", o)
    d = json.loads(o) if isinstance(o, str) else o
    st = {k: [float(x) for x in _NUM.findall(str(d[v]))] for k, v in KEYS.items()}
    st["gripper"] = st["gripper"][0]
    return st


def clean_info(info):
    out = {}
    for k, v in info.items():
        if k == "video":
            continue
        try:
            out[k] = float(v)
        except Exception:
            pass
    return out


class Explorer:
    """Randomized macro exploration. Parameters are re-drawn every episode."""

    G_VALUES = [-1.0, -0.5, 0.0, 0.5, 1.0]

    def __init__(self, rng, place_r=0.0, air_goal=False):
        self.rng = rng
        self.place_r = place_r
        self.air_goal = air_goal   # last phase moves the object toward goal_pos in 3-D (random z error)

    def reset(self, st):
        r = self.rng
        self.p = dict(
            hover=r.uniform(0.0, 0.2),            # height above puck for the approach
            grasp_dz=r.uniform(-0.05, 0.08),      # target z relative to puck z when grasping
            g_open=r.choice(self.G_VALUES),       # value used to "open" during approach
            g_close=r.choice(self.G_VALUES),      # value used to "close"
            close_early=r.random() < 0.25,        # close already during approach
            carry_z=r.uniform(0.0, 0.3),          # hand height while moving toward the goal
            insert_z=r.uniform(-0.1, 0.15),       # final target z
            xy_noise=r.uniform(0.0, 0.04),
            p_random=r.uniform(0.0, 0.3),         # prob. of a purely random target each step
            p_flip=r.uniform(0.0, 0.2),           # prob. of a random gripper value each step
            place_off=r.uniform(-self.place_r, self.place_r, 2),   # where obj should end relative to goal
            close_delay=int(r.integers(0, 3)) if self.place_r else 0,   # steps going down before closing
            final_dz=r.uniform(-0.1, 0.1),        # air goal: z error of the object relative to goal z
        )
        self.phase, self.k = 0, 0

    def act(self, st):
        r, p = self.rng, self.p
        hand, obj, goal = (np.array(st[k]) for k in ("hand", "obj", "goal"))
        n = r.normal(0, p["xy_noise"], 2)
        if r.random() < p["p_random"]:
            tgt = np.array([r.uniform(-0.3, 0.3), r.uniform(0.45, 0.95), r.uniform(-0.1, 0.3)])
            return [*tgt, r.choice(self.G_VALUES)]
        self.k += 1
        if self.phase == 0:   # approach above puck
            tgt = [obj[0] + n[0], obj[1] + n[1], obj[2] + p["hover"]]
            g = p["g_close"] if p["close_early"] else p["g_open"]
            if self.k >= r.integers(1, 4):
                self.phase, self.k = 1, 0
        elif self.phase == 1:  # go down (optionally still open for close_delay steps) and close
            tgt = [obj[0] + n[0] / 2, obj[1] + n[1] / 2, obj[2] + p["grasp_dz"]]
            g = p["g_open"] if self.k <= p["close_delay"] else p["g_close"]
            if self.k <= p["close_delay"]:
                return [*tgt, g]
            if self.k >= r.integers(1, 4):
                self.phase, self.k = 2, 0
        elif self.phase == 2:  # move toward the goal at carry height
            off = goal[:2] + p["place_off"] - obj[:2]
            tgt = [hand[0] + off[0] + n[0], hand[1] + off[1] + n[1], p["carry_z"]]
            g = p["g_close"]
            if self.k >= r.integers(1, 5):
                self.phase, self.k = 3, 0
        elif self.air_goal:    # move the object toward goal_pos in 3-D (keeping the hand-object offset)
            off = goal - obj + [0.0, 0.0, p["final_dz"]]
            tgt = [hand[0] + off[0] + n[0], hand[1] + off[1] + n[1], hand[2] + off[2]]
            g = p["g_close"]
            if self.k >= r.integers(2, 5):
                self.reset(st)
        else:                  # go down at the goal (keeping the obj-goal placement offset)
            off = goal[:2] + p["place_off"] - obj[:2]
            tgt = [hand[0] + off[0] + n[0], hand[1] + off[1] + n[1], p["insert_z"]] if self.place_r else \
                [goal[0] + n[0], goal[1] + n[1], p["insert_z"]]
            g = p["g_close"]
            if self.k >= r.integers(2, 5):   # retry the whole macro with new parameters
                self.reset(st)
        if r.random() < p["p_flip"]:
            g = r.choice(self.G_VALUES)
        return [*tgt, g]


class ProgramPolicy:
    """Follows a feedback program's 'Suggested next action' with Gaussian noise and random gripper values.
    The program sees only what it sees during LLM play (observation, info, this episode's trajectory)."""

    def __init__(self, path, env_name, max_steps, noise, rng):
        import importlib.util
        sp = importlib.util.spec_from_file_location("fbprog", path)
        self.m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(self.m)
        self.spec_env, self.spec_steps = env_name, max_steps
        self.spec = self.m.make_spec(env_name, max_steps)
        self.noise, self.rng = noise, rng
        self.param_noise = {}

    def start(self, obs_text, info):
        # per-episode exploration of uncertain learned parameters: spec field -> Gaussian sigma
        self.spec = self.m.make_spec(self.spec_env, self.spec_steps)
        for name, sig in self.param_noise.items():
            v = getattr(self.spec, name)
            setattr(self.spec, name, v + self.rng.normal(0, sig, np.shape(v)) if np.ndim(v) else
                    float(v + self.rng.normal(0, sig)))
        st = self.m.parse_state(obs_text, self.spec)
        self.traj = [self.m.Record(state=st, info=info, stage=self.m.infer_stage(self.spec, st, info))]
        self.fb = self.m.make_feedback(self.spec, st, info, self.traj)

    def act(self):
        m = re.search(r"Suggested next action:\s*\[([^\]]*)\]", self.fb)
        a = np.array([float(x) for x in m.group(1).split(",")])
        a[:3] += self.rng.normal(0, self.noise, 3)
        if self.rng.random() < 0.1:
            a[3] = self.rng.choice(Explorer.G_VALUES)
        return a

    def observe(self, obs_text, info, action, reward):
        st = self.m.parse_state(obs_text, self.spec)
        self.traj.append(self.m.Record(state=st, info=info, action=np.array(action), reward=reward,
                                       stage=self.m.infer_stage(self.spec, st, info)))
        self.fb = self.m.make_feedback(self.spec, st, info, self.traj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env_name", default="llf-metaworld-hand-insert-v2")
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--seed_start", type=int, default=1000, help="keep away from the seeds you evaluate on")
    ap.add_argument("--max_steps", type=int, default=30)
    ap.add_argument("--out", default="play_data")
    ap.add_argument("--tag", default="explore")
    ap.add_argument("--frames", action="store_true", help="also save 128x128 frames (slower)")
    ap.add_argument("--program", default=None, help="follow this feedback program (+noise) instead of exploring")
    ap.add_argument("--noise", type=float, default=0.02)
    ap.add_argument("--param_noise", default="", help="per-episode noise on program spec fields, e.g. "
                    "'place_off=0.03,carry_z=0.03' (explores uncertain learned parameters)")
    a = ap.parse_args()

    out_dir = pathlib.Path(a.out) / a.env_name
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"play_{a.tag}.jsonl"
    env = gym.envs.env_wrappers.TextWrapper(gym.make(a.env_name, visual=a.frames))
    rng = np.random.default_rng(a.seed_start)
    global KEYS
    KEYS = KEYS_BY_ENV[a.env_name]
    pol = Explorer(rng, **EXPLORE_BY_ENV.get(a.env_name, {}))
    prog = ProgramPolicy(a.program, a.env_name, a.max_steps, a.noise, rng) if a.program else None
    if prog and a.param_noise:
        prog.param_noise = {k: float(v) for k, v in (kv.split("=") for kv in a.param_noise.split(","))}
    n_succ = 0
    with open(path, "w") as f:
        for ep in range(a.episodes):
            seed = a.seed_start + ep
            obs, info = env.reset(seed=seed)
            st = parse_obs_text(obs["observation"])
            pol.reset(st)
            if prog:
                prog.start(obs["observation"], info)

            def log(t, action, reward, info, done, frame):
                rec = dict(source=a.tag, episode=f"{a.tag}-{seed}", seed=seed, t=t, state=st, action=action,
                           reward=reward, info=clean_info(info), done=done)
                if frame is not None:
                    import cv2
                    fp = out_dir / "frames" / f"{a.tag}-{seed}" / f"{t:03d}.png"
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    small = cv2.resize(np.ascontiguousarray(frame), (128, 128))
                    cv2.imwrite(str(fp), cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
                    rec["frame"] = str(fp)
                f.write(json.dumps(rec) + "\n")

            frame = obs["observation"].get("image") if isinstance(obs["observation"], dict) else None
            log(0, None, None, info, False, frame)
            for t in range(1, a.max_steps + 1):
                act = [round(float(np.clip(x, -1, 1)), 4) for x in (prog.act() if prog else pol.act(st))]
                obs, r, term, trunc, info = env.step(str(act))
                if prog:
                    prog.observe(obs["observation"], info, act, float(r))
                st = parse_obs_text(obs["observation"])
                done = bool(term or trunc or info.get("success"))
                frame = obs["observation"].get("image") if isinstance(obs["observation"], dict) else None
                log(t, act, float(r), info, done, frame)
                if info.get("success"):
                    n_succ += 1
                if done:
                    break
            if (ep + 1) % 50 == 0:
                print(f"{ep + 1}/{a.episodes} episodes, {n_succ} successes so far")
    env.close()
    print(f"Wrote {path}  ({a.episodes} episodes, {n_succ} successes)")


if __name__ == "__main__":
    main()
