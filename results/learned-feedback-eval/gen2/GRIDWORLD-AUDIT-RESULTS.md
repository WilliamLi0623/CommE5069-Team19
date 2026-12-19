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

Queued GPU evaluation suite: SLURM Job **`9503`** (`tlf-mt-gridworld`, chained `afterany:9495`), evaluating `Gemma-4-E4B-it` and `Qwen3.5-9B` across `none`, `default_fp`, `hn`, `gen0_facts`, `gen1_facts`, `direction`, and `action` on `seeds 101..200`.
