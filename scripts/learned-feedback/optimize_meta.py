import llfbench as gym
import cv2
import numpy as np
import os, re, sys, time, shutil, hashlib, importlib.util
import base64
import json, datetime, pathlib
import argparse

# ---------------- Feedback program loader ----------------
# ONE program file serves every task. It must define:
#   make_spec(env_name, max_steps), parse_state(obs, spec), infer_stage(spec, state, info),
#   Record, make_feedback(spec, state, info, trajectory, level)
# and may define supports(env_name) -> bool, so unsupported tasks fail at startup instead of mid-run.
REQUIRED_API = ("make_spec", "parse_state", "infer_stage", "Record", "make_feedback")

def load_feedback_program(path):
    path = pathlib.Path(path).resolve()
    if not path.exists():
        raise SystemExit(f"Feedback program not found: {path}")
    sys.path.insert(0, str(path.parent))          # lets the program import sibling helper files
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    before = set(sys.modules)
    spec.loader.exec_module(mod)
    global PROG_FILES
    PROG_FILES = program_files(path, set(sys.modules) - before)
    missing = [n for n in REQUIRED_API if not hasattr(mod, n)]
    if missing:
        raise SystemExit(f"{path.name} is missing required names: {missing}")
    # the hash covers every local file the program loaded (a program split into a package, e.g. feedback_mw.py ->
    # mw_feedback/, changes when any of them does); a single-file program keeps its old file-only hash
    files = PROG_FILES
    if files == [path]:
        sha = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    else:
        h = hashlib.sha256()
        for f in files:
            h.update(str(f.relative_to(path.parent)).encode() + b"\0" + f.read_bytes() + b"\0")
        sha = h.hexdigest()[:12]
    return mod, str(path), sha


PROG_FILES = []


def program_files(path, loaded):
    """The program file plus the modules it loaded (names in `loaded`) from its folder or below it."""
    out = {path}
    for name in loaded:
        f = getattr(sys.modules.get(name), "__file__", None)
        if not f:
            continue
        f = pathlib.Path(f).resolve()
        if f.suffix == ".py" and path.parent in f.parents and f != pathlib.Path(__file__).resolve():
            out.add(f)
    return sorted(out)

# ---------------- Arguments ----------------
parser = argparse.ArgumentParser(description="Run an LLM agent on LLF-Bench Meta-World tasks.")
parser.add_argument("--env_names", nargs="+", default=["llf-metaworld-hand-insert-v2"],
                    help="Full names (llf-metaworld-reach-v2) or short names (reach).")
parser.add_argument("--n_runs", type=int, default=10)
parser.add_argument("--seed_start", type=int, default=1)
parser.add_argument("--max_steps", type=int, default=30)
parser.add_argument("--history_len", default="all", help="'all' or an integer N.")
parser.add_argument("--image_len", type=int, default=None,
                    help="Images of the last N steps sent to the model (default: 1 for gemini, 0 for ollama).")
parser.add_argument("--model", default="gemini-3.5-flash-lite")
parser.add_argument("--min_interval", type=float, default=None,
                    help="Seconds between LLM calls (default: 4.5 for gemini, 0 for ollama).")
parser.add_argument("--backend", choices=["gemini", "ollama"], default="gemini",
                    help="gemini (Google API, needs GEMINI_API_KEY) or ollama (local server, open models).")
parser.add_argument("--ollama_url", default="http://localhost:11434", help="Ollama server address.")
parser.add_argument("--num_ctx", type=int, default=16384,
                    help="Ollama context window in tokens. Too small silently drops the start of the prompt.")
parser.add_argument("--think", choices=["on", "off"], default=None,
                    help="Ollama: switch a thinking model's reasoning on/off (omit for models without it).")
parser.add_argument("--runs_root", default="runs")
parser.add_argument("--no_display", action="store_true")
parser.add_argument("--feedback_program", default=None, metavar="PATH",
                    help="Path to a .py feedback program. If given, it replaces the env feedback for every "
                         "task; if omitted, the original env feedback is used.")
parser.add_argument("--instruction", choices=["env", "program"], default=None,
                    help="Task instruction source. 'program' uses the program's make_instruction(spec) and never "
                         "shows the env's instruction. Default: 'program' if the program has that hook, else 'env'.")
parser.add_argument("--fb_level", choices=["facts", "direction", "action"], default=None,
                    help="How prescriptive the program is (default: facts). Only with --feedback_program.")
args = parser.parse_args()

def normalize_env_name(name):
    return name if name.startswith("llf-") else f"llf-metaworld-{name}-v2"

ENV_NAMES = [normalize_env_name(n) for n in args.env_names]
N_RUNS = args.n_runs
SEED_START = args.seed_start
MAX_STEPS = args.max_steps
HISTORY_LEN = None if str(args.history_len).lower() == "all" else int(args.history_len)
BACKEND = args.backend
IMAGE_LEN = args.image_len if args.image_len is not None else (1 if BACKEND == "gemini" else 0)
MODEL = args.model
MIN_INTERVAL = args.min_interval if args.min_interval is not None else (4.5 if BACKEND == "gemini" else 0.0)
RUNS_ROOT = pathlib.Path(args.runs_root)
SHOW = not args.no_display
if args.feedback_program is None and args.fb_level is not None:
    raise SystemExit("--fb_level only applies together with --feedback_program")
FB_LEVEL = args.fb_level or "facts"

if args.instruction == "program" and args.feedback_program is None:
    raise SystemExit("--instruction program needs --feedback_program")

FEEDBACK_MODE = "original"
PROG = PROG_PATH = PROG_SHA = None
if args.feedback_program:
    PROG, PROG_PATH, PROG_SHA = load_feedback_program(args.feedback_program)
    FEEDBACK_MODE = "program"
    if hasattr(PROG, "supports"):
        unsupported = [e for e in ENV_NAMES if not PROG.supports(e)]
        if unsupported:
            raise SystemExit(f"{pathlib.Path(PROG_PATH).name} does not support: {unsupported}")
    if args.instruction == "program" and not hasattr(PROG, "make_instruction"):
        raise SystemExit(f"{pathlib.Path(PROG_PATH).name} has no make_instruction(spec); use --instruction env")
    # Snapshot the exact program used, so results stay reproducible after you keep editing it
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    snap = RUNS_ROOT / f"feedback_program_{PROG_SHA}.py"
    if not snap.exists():
        shutil.copy(PROG_PATH, snap)
    _pp = pathlib.Path(PROG_PATH)
    for f in PROG_FILES:                          # its local modules too (mw_feedback/, mw_tasks.py)
        if f != _pp:
            d = RUNS_ROOT / f"feedback_program_{PROG_SHA}_files" / f.relative_to(_pp.parent)
            if not d.exists():
                d.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, d)
    # ...and the learned knowledge it reads, if any (it changes as more play is analyzed)
    if hasattr(PROG, "knowledge_path"):
        for e in ENV_NAMES:
            kp = pathlib.Path(PROG.knowledge_path(e))
            if kp.exists():
                ksha = hashlib.sha1(kp.read_bytes()).hexdigest()[:10]
                ks = RUNS_ROOT / f"knowledge_{e}_{ksha}.json"
                if not ks.exists():
                    shutil.copy(kp, ks)

INSTRUCTION_SOURCE = args.instruction or ("program" if PROG is not None and hasattr(PROG, "make_instruction") else "env")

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

if BACKEND == "gemini":
    from google import genai
    from google.genai import types
    # Key pool: GEMINI_KEYS (comma/space separated) if set, starting at GEMINI_API_KEY; a per-minute 429 moves to
    # the next key, a daily-quota 429 drops the key. Keys are never printed.
    _keys = [k for k in re.split(r"[,\s]+", os.environ.get("GEMINI_KEYS", "")) if k] or [os.environ["GEMINI_API_KEY"]]
    _ki = _keys.index(os.environ["GEMINI_API_KEY"]) if os.environ.get("GEMINI_API_KEY") in _keys else 0
    _dead = set()
    _clients = {}
    def _client():
        if _ki not in _clients:
            _clients[_ki] = genai.Client(api_key=_keys[_ki])
        return _clients[_ki]
    def _next_key(drop=False):
        """Move to the next live key; returns False when every key is out of daily quota."""
        global _ki
        if drop:
            _dead.add(_ki)
        live = [i for i in range(len(_keys)) if i not in _dead]
        if not live:
            return False
        _ki = min((i for i in live if i > _ki), default=live[0])
        return True
    MODEL_INFO = dict(backend="gemini")
else:
    import requests
    if MODEL.startswith("gemini"):
        raise SystemExit("--backend ollama needs --model <ollama model tag>, e.g. qwen2.5:7b")
    try:
        _show = requests.post(f"{args.ollama_url}/api/show", json={"model": MODEL}, timeout=30)
    except requests.ConnectionError:
        raise SystemExit(f"No Ollama server at {args.ollama_url}. Start the Ollama app or run `ollama serve`.")
    if _show.status_code != 200:
        raise SystemExit(f"Ollama has no model {MODEL!r}. Run: ollama pull {MODEL}")
    _det = _show.json().get("details", {})
    _tags = requests.get(f"{args.ollama_url}/api/tags", timeout=30).json().get("models", [])
    MODEL_INFO = dict(backend="ollama", ollama_url=args.ollama_url, num_ctx=args.num_ctx, think=args.think,
                      parameter_size=_det.get("parameter_size"), quantization=_det.get("quantization_level"),
                      family=_det.get("family"),
                      digest=next((m.get("digest") for m in _tags if m.get("name") == MODEL), None),
                      vision="vision" in (_show.json().get("capabilities") or []))
    if IMAGE_LEN > 0 and not MODEL_INFO["vision"]:
        raise SystemExit(f"{MODEL} cannot read images; use --image_len 0 or a vision model (e.g. qwen2.5vl:7b)")

# NOTE: actions are ABSOLUTE hand targets in this env, not deltas.
SYSTEM = (
    "You control a Sawyer robot arm in a Meta-World task. "
    "Each turn you get the task instruction (shown once, at the start), the recorded history of steps "
    "(each with the action that led to it, its reward, the feedback, and the numeric observation), "
    "and the image(s) for the most recent step(s). The last recorded step is the current one. "
    "Reply with ONLY an action as a list of 4 floats: [x, y, z, gripper]. x, y, z is the ABSOLUTE target "
    "position of the robot's hand (not a change); the hand moves toward it each step. "
    "gripper is a value in [-1, 1]; follow the instruction and feedback for what it does. "
    "Example: [0.1, 0.6, 0.2, 0.5]. No explanation."
)

def parse_action(text):
    nums = re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", text)
    if len(nums) < 4:
        return None
    vals = [max(-1.0, min(1.0, float(x))) for x in nums[:4]]
    return str(vals)

def obs_to_text(o):
    """Prompt/log-safe text for the observation (never dumps image arrays into the prompt)."""
    if isinstance(o, str):
        return o
    if isinstance(o, dict):
        o = {k: v for k, v in o.items() if not (isinstance(v, np.ndarray) and v.ndim >= 2)}
    return json.dumps(o, cls=NpEncoder)

def hand_from_obs(obs):
    """Current hand position from the observation text, or None if the task has no hand_pos."""
    m = re.search(r"""["']hand_pos\\*["']\s*:\s*\\*["']([^"'\\]*)""", str(obs))   # also JSON-in-JSON (escaped quotes)
    if not m:
        return None
    v = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", m.group(1))]
    return v[:3] if len(v) >= 3 else None

def hold_action(obs, last_gripper):
    """Invalid reply -> keep the hand where it is (a zero action would send it to the origin)."""
    h = hand_from_obs(obs)
    if h is None:
        return "[0.0, 0.0, 0.0, 0.0]"
    return str([round(x, 3) for x in h] + [float(last_gripper)])

def encode_frame(frame):
    small = cv2.resize(np.ascontiguousarray(frame), (256, 256))
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    return jpg.tobytes()     # JPEG bytes; each backend wraps them its own way

def format_record(r):
    lines = [f"[Step {r['t']}]"]
    if r["action"] is not None:
        lines.append(f"Your action: {r['action']}" + (" (invalid reply, hand held in place)" if r["invalid"] else ""))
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
    for r in (records[-IMAGE_LEN:] if IMAGE_LEN > 0 else []):    # [-0:] would mean ALL steps
        if r["frame"] is not None:
            parts.append(f"Image for step {r['t']}:")
            parts.append(encode_frame(r["frame"]))
    return parts

# ---------------- LLM calls ----------------
_last_call = 0.0

def call_llm(contents):
    return call_gemini(contents) if BACKEND == "gemini" else call_ollama(contents)

def call_ollama(contents, max_retries=3):
    """Same system prompt and user text as Gemini; images (if any) go in the message's images field."""
    global _last_call
    wait = MIN_INTERVAL - (time.time() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.time()
    text = "\n".join(c for c in contents if isinstance(c, str))
    images = [base64.b64encode(c).decode() for c in contents if isinstance(c, bytes)]
    msg = {"role": "user", "content": text}
    if images:
        msg["images"] = images
    body = dict(model=MODEL, stream=False, keep_alive="30m",
                messages=[{"role": "system", "content": SYSTEM}, msg],
                options=dict(temperature=0, num_ctx=args.num_ctx, num_predict=256))
    if args.think is not None:
        body["think"] = args.think == "on"
    for attempt in range(max_retries):
        try:
            r = requests.post(f"{args.ollama_url}/api/chat", json=body, timeout=900)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            out = r.json()
            if out.get("prompt_eval_count", 0) >= args.num_ctx - 300:
                print(f"WARNING: prompt ~{out['prompt_eval_count']} tokens fills num_ctx={args.num_ctx}; "
                      f"raise --num_ctx or lower --history_len", flush=True)
            return (out.get("message", {}).get("content") or "").strip()
        except Exception as e:
            print(f"Ollama error (attempt {attempt + 1}/{max_retries}):", e, flush=True)
            time.sleep(5)
    return ""

def call_gemini(contents, max_retries=30):
    global _last_call
    contents = [types.Part.from_bytes(data=c, mime_type="image/jpeg") if isinstance(c, bytes) else c
                for c in contents]
    tried = 0          # keys tried since the last wait
    waits = 0
    empty_tries = 0
    while waits < max_retries:
        wait = MIN_INTERVAL - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.time()
        try:
            resp = _client().models.generate_content(
                model=MODEL,
                contents=contents,
                config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0),
            )
            text = (resp.text or "").strip()
            if not text and empty_tries < 2:      # an empty answer is usually transient: ask again (max 2x)
                empty_tries += 1
                print(f"Gemini returned an empty reply; asking again ({empty_tries}/2)", flush=True)
                time.sleep(5)
                continue
            return text
        except Exception as e:
            msg = str(e)
            for k in _keys:
                msg = msg.replace(k, "<key>")
            if "PerDay" in msg or "per day" in msg.lower():
                m = re.search(r"retry in ([\w.]+)", msg)
                print(f"Key {_ki + 1}/{len(_keys)}: daily quota exhausted; dropping it", flush=True)
                if not _next_key(drop=True):
                    raise RuntimeError(f"Daily Gemini quota exhausted on every key (resets in {m.group(1) if m else '?'}); "
                                       f"re-run the same command later - finished seeds are skipped.")
                tried = 0
                continue
            code = msg[:3]
            if (code in ("401", "403") or "UNAUTHENTICATED" in msg or "PERMISSION_DENIED" in msg
                    or "API_KEY_INVALID" in msg or "ACCOUNT_STATE_INVALID" in msg):
                # disabled or invalid key: drop it for good instead of feeding the agent empty replies
                print(f"Key {_ki + 1}/{len(_keys)}: rejected ({msg[:40]}...); dropping it", flush=True)
                if not _next_key(drop=True):
                    raise RuntimeError("Every Gemini key is out of quota or rejected; stopping.")
                tried = 0
                continue
            if code in ("500", "503") or "UNAVAILABLE" in msg:
                # server overloaded: wait and ask again rather than give the agent an empty reply
                waits += 1
                print(f"Gemini busy (wait {waits}/{max_retries}); waiting 20s", flush=True)
                time.sleep(20)
                continue
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                live = len(_keys) - len(_dead)
                tried += 1
                if tried < live:          # another key may still have per-minute room
                    _next_key()
                    continue
                m = re.search(r"retry in ([\d.]+)s", msg)
                wait = float(m.group(1)) + 1 if m else min(15 * (1 + waits // 5), 60)
                waits += 1
                print(f"Rate limited on all {live} keys (wait {waits}/{max_retries}); waiting {wait:.0f}s", flush=True)
                time.sleep(wait)
                tried = 0
                _next_key()
                continue
            # anything else (network timeout, connection reset, ...): wait and ask again; never hand the agent
            # an empty reply. Gives up after max_retries waits (the episode is then redone on the next run).
            waits += 1
            print(f"Gemini error (wait {waits}/{max_retries}); waiting 20s:", msg[:200], flush=True)
            time.sleep(20)
            continue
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

    prog = PROG

    observation, info = __import__("mw_env").reset(env, seed)   # as the bench: also clears physics left by the last episode
    env_instruction = str(observation['instruction'])
    first_instruction = env_instruction

    # ---- Feedback at t=0: program text replaces the env's (usually empty) initial feedback ----
    orig_fb = observation['feedback']
    if prog:
        spec = prog.make_spec(env_name, MAX_STEPS)
        if INSTRUCTION_SOURCE == "program":
            first_instruction = prog.make_instruction(spec)   # the env's instruction is not shown at all
        state = prog.parse_state(observation['observation'], spec)
        traj = [prog.Record(state=state, info=info, stage=prog.infer_stage(spec, state, info))]
        fb = prog.make_feedback(spec, state, info, traj, level=FB_LEVEL)
    else:
        fb = orig_fb

    with open(run_dir / "meta.json", "w") as f:
        json.dump(dict(
            env=env_name, run=run_idx, seed=seed, model=MODEL, max_steps=MAX_STEPS,
            history_len=HISTORY_LEN, image_len=IMAGE_LEN, image_size=[256, 256],
            min_interval=MIN_INTERVAL, temperature=0, **MODEL_INFO,
            feedback_mode=FEEDBACK_MODE, feedback_level=FB_LEVEL if prog else None,
            feedback_program=PROG_PATH, feedback_program_sha=PROG_SHA,
            invalid_fallback="hold_position",
            system_prompt=SYSTEM, first_instruction=first_instruction,
            instruction_source=INSTRUCTION_SOURCE, env_instruction=env_instruction,
            start_time=datetime.datetime.now().isoformat(),
        ), f, indent=2, cls=NpEncoder)

    frame0 = get_frame(env, observation)
    records = [dict(
        t=0, action=None, invalid=False, reward=None,
        feedback=fb, obs=obs_to_text(observation['observation']), frame=frame0,
    )]
    log_step(dict(
        t=0, prompt=None, raw_reply=None, action=None, invalid=False, reward=None,
        terminated=False, truncated=False, info=info,
        feedback=fb, feedback_original=orig_fb, observation=obs_to_text(observation['observation']),
        frame=save_frame(frame0, run_dir / "frames" / "step_000.png"),
    ))

    done = False
    cumulative_reward = 0.0
    t = 0
    n_invalid = 0
    success = False
    last_gripper = 0.0

    try:
        while not done and t < MAX_STEPS:
            frame = records[-1]["frame"]
            if SHOW and frame is not None:
                cv2.imshow("Meta-World", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                cv2.waitKey(1)

            contents = build_contents(first_instruction, records)
            t0 = time.time()
            raw_reply = call_llm(contents)
            latency = time.time() - t0

            action = parse_action(raw_reply)
            invalid = action is None
            if invalid:
                action = hold_action(records[-1]["obs"], last_gripper)   # still counts as a step
                n_invalid += 1
            last_gripper = json.loads(action)[3]

            observation, reward, terminated, truncated, info = env.step(action)
            t += 1
            cumulative_reward += reward
            new_frame = get_frame(env, observation)

            # ---- THE REPLACEMENT: the agent sees the program's feedback, never the env's ----
            orig_fb = observation['feedback']
            if prog:
                state = prog.parse_state(observation['observation'], spec)
                traj.append(prog.Record(
                    state=state, info=info, action=np.array(json.loads(action), dtype=float),
                    invalid=invalid, reward=reward, stage=prog.infer_stage(spec, state, info)))
                fb = prog.make_feedback(spec, state, info, traj, level=FB_LEVEL)
            else:
                fb = orig_fb

            records.append(dict(
                t=t, action=action, invalid=invalid, reward=reward,
                feedback=fb, obs=obs_to_text(observation['observation']), frame=new_frame,
            ))
            log_step(dict(
                t=t, prompt=contents[0],
                raw_reply=raw_reply, action=action, invalid=invalid,
                reward=reward, terminated=terminated, truncated=truncated, info=info,
                feedback=fb, feedback_original=orig_fb, observation=obs_to_text(observation['observation']),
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
                shutil.rmtree(run_dir)

            reward, success = run_episode(env, env_name, run_dir, seed, k)
            print(f"== {env_name} run {k} seed {seed}: reward={reward:.2f} success={success}")
    finally:
        env.close()
        write_aggregate(task_dir)

cv2.destroyAllWindows()
print(f"Done. Results in {RUNS_ROOT}/")
