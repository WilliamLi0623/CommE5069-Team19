# Second LLF-Bench Domain: `llf-gridworld-v0` Leakage Audit & Online Feedback Program (`P0-4`)

Evaluated on `llf-gridworld-v0` (`20` rooms, `horizon = 20`, action mapping `0=north, 1=east, 2=west, 3=south`, `100` episodes per condition; **note:** `llf-gridworld-v0` never sets `terminated=True` upon reaching the treasure, instead setting `info['success']=True` and `reward=1.0` once on entry before truncating at `horizon=20`).

## 1. Default-Feedback Action-Leakage Audit (`seeds 1..100`, `2,000` Steps/Mode)

| Mode (`instruction_type`, `feedback_type`) | Direction Mention (`%`) | Explicit Command / Critique Leak (`%`) | Sample Feedback |
|---|---:|---:|---|
| `('b', 'fp')` (future positive) | **`92.45%`** | **`92.45%`** | `"Now that you are in toilet-3, make sure to follow the west direction."` |
| `('b', 'fn')` (future negative) | **`92.45%`** | **`92.45%`** | `"You are now in toilet-3 and must not go in the direction of north while you are here."` |
| `('b', 'm')` (mixed default) | **`75.35%`** | **`62.70%`** | `"You are now in toilet-3 and must not go in the direction of north while you are here."` |
| `('b', 'hn')` (hindsight negative) | **`93.35%`** | `58.85%` | `"Good job at avoiding the east direction in your last action."` |
| `('b', ('r','hn','hp'))` (reward + hindsight) | **`93.35%`** | **`84.60%`** | `"You followed the right direction north in bedroom-3. Not going towards the east direction was a good idea."` |
| `('c', 'm')` (complete instruction + mixed) | **`75.35%`** | **`62.70%`** | *(Note: `instruction_type='c'` additionally embeds the full shortest path in the instruction.)* |

Just like Meta-World (`99.19%–99.80%`), LLF-Bench's default `llf-gridworld-v0` feedback routinely reveals optimal/forbidden cardinal actions, even under hindsight-only settings (`('r','hn','hp')`).

## 2. Strictly Online Partially-Observable Program (`scripts/gridworld/feedback_gridworld.py`)

Verified by AST inspection to contain **zero privileged attribute accesses** (`bfs_path`, `goal_room`, `current_scene`, `env`): it parses room names (including multi-word names like `"drawing room-3"`) and doors strictly from `obs["observation"]` text, builds an episodic room-door adjacency graph, tracks visited rooms and dead-ends, and emits nested `gen0_facts`, `gen1_facts`, `direction`, and `action` levels.

**Held-out CPU evaluation (`seeds 101..200`, `100` episodes, `instruction_type='b'`, `info['success']`):**

| Controller | Horizon | Solved (`/100`) | Runtime Errors | Mean Solved Steps |
|---|---:|---:|---:|---:|
| Random valid door | `20` | `14` (`14.0%`) | `0` | `10.93` |
| Naive `fp` regex (`"follow the <dir>"`) | `20` | `31` (`31.0%`) | `0` | `13.94` |
| **`feedback_gridworld.py` (`action`, online BFS)** | **`20`** | **`75` (`75.0%`)** | **`0`** | **`12.35`** |
| **`feedback_gridworld.py` (`action`, online BFS)** | **`40`** | **`100` (`100.0%`)** | **`0`** | **`15.69`** |
| **`feedback_gridworld.py` (`action`, online BFS)** | **`60`** | **`100` (`100.0%`)** | **`0`** | **`15.69`** |

## 3. GPU LLM Evaluation (`SLURM Job 9503`, `00:19:33 = 0.33 h` L40S, `0` Summary Mismatches)

Held-out `seeds 101..200` (`100` episodes/arm, `horizon=20`, standalone online program ceiling `75/100`):

| Feedback Arm | `Gemma-4-E4B-it` (`/100`, inv, steps) | `Qwen3.5-9B` (`/100`, inv, steps) |
|---|---:|---:|
| `none` (no feedback) | `37` (`1`, `15.55`) | `48` (`0`, `15.14`) |
| `hn` (LLF-Bench hindsight) | `37` (`33`, `16.59`) | `40` (`13`, `16.51`) |
| `gen0_facts` | `46` (`0`, `15.23`) | `53` (`0`, `14.57`) |
| **`gen1_facts`** | **`68` (`0`, `14.47`)** | **`74` (`3`, `14.03`)** |
| `direction` | `67` (`60`, `14.70`) | `75` (`0`, `14.26`) |
| `action` | `75` (`0`, `14.26`) | `73` (`0`, `14.45`) |
| `default_fp` (`92.45%` leak) | `99` (`0`, `6.07`) | `100` (`0`, `6.19`) |

**Paired exact McNemar contrasts (`n=100`):**
- `gen1_facts vs gen0_facts`: `E4B` **`+22` (`+22.0 [+10.8,+32.3]` pp, `29/7`, `p=3.13e-4`, `h=+0.448`)**; `9B` **`+21` (`+21.0 [+9.2,+31.9]` pp, `30/9`, `p=1.07e-3`, `h=+0.441`)**.
- `gen1_facts vs hn`: `E4B` **`+31` (`+31.0 [+18.1,+42.3]` pp, `40/9`, `p=9.26e-6`, `h=+0.631`)**; `9B` **`+34` (`+34.0 [+22.3,+44.3]` pp, `39/5`, `p=1.41e-7`, `h=+0.702`)**.
- `gen1_facts vs none`: `E4B` **`+31` (`40/9`, `p=9.26e-6`, `h=+0.631`)**; `9B` **`+26` (`34/8`, `p=6.88e-5`, `h=+0.541`)**.
- `direction vs gen1_facts`: `E4B` `-1` (`11/12`, `p=1.0`); `9B` `+1` (`9/8`, `p=1.0`).
- `action vs direction`: `E4B` `+8` (`8/0`, `p=0.0078`); `9B` `-2` (`0/2`, `p=0.50`).

Default `fp` leaks the shortest path on `92.45%` of steps and saturates both models (`99–100/100`). Our strictly online action-free `gen1_facts` substantially beats both `gen0_facts` (`+22/+21`, `p<=1.07e-3`) and `hn` (`+31/+34`, `p<=9.26e-6`), approaching the `75/100` online program ceiling on both models.
