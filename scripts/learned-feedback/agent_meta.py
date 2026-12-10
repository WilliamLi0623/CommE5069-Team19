import llfbench as gym
import cv2
import numpy as np
import os, re, time, shutil
from google import genai
from google.genai import types
import json, datetime, pathlib
import argparse

# ---------------- Arguments ----------------
parser = argparse.ArgumentParser(description="Run an LLM agent on LLF-Bench Meta-World tasks.")
parser.add_argument("--env_names", nargs="+", default=["llf-metaworld-assembly-v2"],
                    help="One or more tasks. Full names (llf-metaworld-reach-v2) or short names (reach).")
parser.add_argument("--n_runs", type=int, default=10, help="Runs per task; run k uses seed seed_start + k - 1.")
parser.add_argument("--seed_start", type=int, default=1)
parser.add_argument("--max_steps", type=int, default=30)
parser.add_argument("--history_len", default="all",
                    help="'all' or an integer N: how many recent steps of text the agent sees.")
parser.add_argument("--image_len", type=int, default=1, help="How many most recent frames are sent.")
parser.add_argument("--model", default="gemini-3.5-flash-lite")
parser.add_argument("--min_interval", type=float, default=4.5,
                    help="Seconds between API calls (4.5 for the 15 requests/min free tier).")
parser.add_argument("--runs_root", default="runs")
parser.add_argument("--no_display", action="store_true", help="Don't open the cv2 window.")
args = parser.parse_args()

def normalize_env_name(name):
    return name if name.startswith("llf-") else f"llf-metaworld-{name}-v2"

ENV_NAMES = [normalize_env_name(n) for n in args.env_names]
N_RUNS = args.n_runs
SEED_START = args.seed_start
MAX_STEPS = args.max_steps
HISTORY_LEN = None if str(args.history_len).lower() == "all" else int(args.history_len)
IMAGE_LEN = args.image_len
MODEL = args.model
MIN_INTERVAL = args.min_interval
RUNS_ROOT = pathlib.Path(args.runs_root)
SHOW = not args.no_display

# ---------------- Helpers ----------------
class NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):  return int(o)
        if isinstance(o, np.floating): return float(o)
        if isinstance(o, np.bool_):    return bool(o)
        if isinstance(o, np.ndarray):  return o.tolist()
        return str(o)

def save_frame(frame, path):
    if frame is not None:
        cv2.imwrite(str(path), cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2BGR))
        return str(path.name)
    return None

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

SYSTEM = (
    "You control a robot arm in a Meta-World task. "
    "Each turn you get the task instruction (shown once, at the start), the recorded history of steps "
    "(each with the action that led to it, its reward, the feedback, and the numeric observation), "
    "and the image(s) for the most recent step(s). The last recorded step is the current one. "
    "Reply with ONLY an action as a list of 4 floats in [-1, 1]: "
    "[dx, dy, dz, gripper]. Example: [0.1, 0.5, 0.1, 0.0]. No explanation."
)

def parse_action(text):
    nums = re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", text)
    if len(nums) < 4:
        return None
    vals = [max(-1.0, min(1.0, float(x))) for x in nums[:4]]
    return str(vals)

def encode_frame(frame):
    small = cv2.resize(np.ascontiguousarray(frame), (256, 256))
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    return types.Part.from_bytes(data=jpg.tobytes(), mime_type="image/jpeg")

def format_record(r):
    lines = [f"[Step {r['t']}]"]
    if r["action"] is not None:
        lines.append(f"Your action: {r['action']}" + (" (invalid reply, zero action executed)" if r["invalid"] else ""))
        lines.append(f"Reward: {r['reward']:.3f}")
    if r["feedback"] is not None:
        lines.append(f"Feedback: {r['feedback']}")
    lines.append(f"Observation: {r['obs']}")
    return "\n".join(lines)

def build_contents(first_instruction, records):
    window = records if HISTORY_LEN is None else records[-HISTORY_LEN:]
    text = "Task instruction: " + first_instruction + "\n\n"
    text += "\n\n".join(format_record(r) for r in window)
    text += "\n\nAction:"
    parts = [text]
    for r in records[-IMAGE_LEN:]:
        if r["frame"] is not None:
            parts.append(f"Image for step {r['t']}:")
            parts.append(encode_frame(r["frame"]))
    return parts

# ---------------- Throttled Gemini call ----------------
_last_call = 0.0

def call_gemini(contents, max_retries=8):
    global _last_call
    for _ in range(max_retries):
        wait = MIN_INTERVAL - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.time()
        try:
            resp = client.models.generate_content(
                model=MODEL,
                contents=contents,
                config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0),
            )
            return (resp.text or "").strip()
        except Exception as e:
            msg = str(e)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                m = re.search(r"retry in ([\d.]+)s", msg)
                time.sleep(float(m.group(1)) + 1 if m else 15)
                continue
            print("Gemini error:", e)
            return ""
    raise RuntimeError("Still rate limited after retries; stopping instead of wasting env steps.")

def get_frame(env, observation):
    frame = observation.get('image') if isinstance(observation, dict) else None
    if frame is None:
        frame = env.unwrapped.render()
    if isinstance(frame, np.ndarray):
        return frame[::-1, :, :]
    return None

def run_is_complete(run_dir):
    p = run_dir / "summary.json"
    if not p.exists():
        return False
    try:
        return bool(json.load(open(p)).get("finished_normally", False))
    except Exception:
        return False

# ---------------- One episode ----------------
def run_episode(env, env_name, run_dir, seed, run_idx):
    (run_dir / "frames").mkdir(parents=True, exist_ok=True)
    log_f = open(run_dir / "steps.jsonl", "a")

    def log_step(entry):
        log_f.write(json.dumps(entry, cls=NpEncoder) + "\n")
        log_f.flush()

    observation, info = __import__("mw_env").reset(env, seed)   # clears physics left by the previous run (order-independent)
    first_instruction = str(observation['instruction'])

    with open(run_dir / "meta.json", "w") as f:
        json.dump(dict(
            env=env_name, run=run_idx, seed=seed, model=MODEL, max_steps=MAX_STEPS,
            history_len=HISTORY_LEN, image_len=IMAGE_LEN, image_size=[256, 256],
            min_interval=MIN_INTERVAL, temperature=0,
            system_prompt=SYSTEM, first_instruction=first_instruction,
            start_time=datetime.datetime.now().isoformat(),
        ), f, indent=2, cls=NpEncoder)

    frame0 = get_frame(env, observation)
    records = [dict(
        t=0, action=None, invalid=False, reward=None,
        feedback=observation['feedback'], obs=observation['observation'], frame=frame0,
    )]
    log_step(dict(
        t=0, prompt=None, raw_reply=None, action=None, invalid=False, reward=None,
        terminated=False, truncated=False, info=info,
        feedback=observation['feedback'], observation=observation['observation'],
        frame=save_frame(frame0, run_dir / "frames" / "step_000.png"),
    ))

    done = False
    cumulative_reward = 0.0
    t = 0
    n_invalid = 0
    success = False

    try:
        while not done and t < MAX_STEPS:
            frame = records[-1]["frame"]
            if SHOW and frame is not None:
                cv2.imshow("Meta-World", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                cv2.waitKey(1)

            contents = build_contents(first_instruction, records)
            t0 = time.time()
            raw_reply = call_gemini(contents)
            latency = time.time() - t0

            action = parse_action(raw_reply)
            invalid = action is None
            if invalid:
                action = "[0.0, 0.0, 0.0, 0.0]"
                n_invalid += 1

            observation, reward, terminated, truncated, info = env.step(action)
            t += 1
            cumulative_reward += reward
            new_frame = get_frame(env, observation)

            records.append(dict(
                t=t, action=action, invalid=invalid, reward=reward,
                feedback=observation['feedback'], obs=observation['observation'], frame=new_frame,
            ))
            log_step(dict(
                t=t, prompt=contents[0],
                raw_reply=raw_reply, action=action, invalid=invalid,
                reward=reward, terminated=terminated, truncated=truncated, info=info,
                feedback=observation['feedback'], observation=observation['observation'],
                frame=save_frame(new_frame, run_dir / "frames" / f"step_{t:03d}.png"),
                latency_s=round(latency, 2),
            ))

            print(f"[{env_name} run {run_idx} seed {seed}] step={t} reward={reward:.3f} "
                  f"action={action} success={info.get('success')}")
            success = bool(info.get("success", False))
            done = terminated or truncated or success
    finally:
        log_f.close()
        with open(run_dir / "summary.json", "w") as f:
            json.dump(dict(
                run=run_idx, seed=seed, total_reward=cumulative_reward, steps=t, success=success,
                invalid_replies=n_invalid, finished_normally=bool(done or t >= MAX_STEPS),
                end_time=datetime.datetime.now().isoformat(),
            ), f, indent=2, cls=NpEncoder)

    return cumulative_reward, success

# ---------------- Aggregate per task ----------------
def write_aggregate(task_dir):
    rows = []
    for run_dir in sorted(task_dir.glob("run_*")):
        p = run_dir / "summary.json"
        if p.exists():
            s = json.load(open(p))
            if s.get("finished_normally"):
                rows.append(s)
    if not rows:
        return
    agg = dict(
        n_runs=len(rows),
        mean_reward=float(np.mean([r["total_reward"] for r in rows])),
        std_reward=float(np.std([r["total_reward"] for r in rows])),
        success_rate=float(np.mean([r["success"] for r in rows])),
        runs=rows,
    )
    with open(task_dir / "aggregate.json", "w") as f:
        json.dump(agg, f, indent=2, cls=NpEncoder)

# ---------------- Main: every task, every seed ----------------
for env_name in ENV_NAMES:
    task_dir = RUNS_ROOT / env_name
    task_dir.mkdir(parents=True, exist_ok=True)

    env = __import__("mw_env").make(env_name, visual=True, text=False)   # fixed layout pool 0 (mw_env.py), same as the bench
    env = gym.envs.env_wrappers.TextWrapper(env)

    try:
        for k in range(1, N_RUNS + 1):
            seed = SEED_START + k - 1
            run_dir = task_dir / f"run_{k:02d}"

            if run_is_complete(run_dir):
                print(f"Skipping {env_name} run {k} (already complete)")
                continue
            if run_dir.exists():
                shutil.rmtree(run_dir)       # leftover from a crashed run: redo cleanly

            reward, success = run_episode(env, env_name, run_dir, seed, k)
            print(f"== {env_name} run {k} seed {seed}: reward={reward:.2f} success={success}")
    finally:
        env.close()
        write_aggregate(task_dir)

cv2.destroyAllWindows()
print(f"Done. Results in {RUNS_ROOT}/")