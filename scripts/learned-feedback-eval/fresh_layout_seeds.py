"""fresh_layout_seeds.py - evaluation seeds whose start layout no development seed has used.

A new seed is not a new episode here. llfbench's Meta-World wrapper holds 50 layouts per task (object and goal
positions; mw_env.make fixes the pool) and reset(seed) only picks one of them:

    random.seed(seed); task = random.choice(benchmark.train_tasks)

So the layout index depends on the seed alone, and it is the same index for every task. Seeds 101-130 (the seeds all
results so far were run and analysed on) hit 18 distinct layouts, and 15 of the seeds 201-230 hit one of those 18
again. This script lists, for every layout index the development seeds never used, the smallest seed >= --start that
selects it: one seed per unseen layout, no layout twice.

    python fresh_layout_seeds.py                         # the list, '+'-joined for SEEDS= in run_vllm_eval.sbatch
    python fresh_layout_seeds.py --verify reach push     # also reset the envs and compare the start observations
"""
import argparse
import random

N_LAYOUTS = 50   # len(benchmark.train_tasks) for every Meta-World MT1 task


def layout_index(seed, n=N_LAYOUTS):
    random.seed(seed)
    return random.choice(range(n))


def fresh_seeds(dev, start, n=N_LAYOUTS):
    used = {layout_index(s, n) for s in dev}
    first = {}
    seed = start
    while len(first) < n - len(used):
        i = layout_index(seed, n)
        if i not in used and i not in first:
            first[i] = seed
        seed += 1
    return sorted(first.values()), used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="101-130", help="development seed range, inclusive")
    ap.add_argument("--start", type=int, default=201)
    ap.add_argument("--verify", nargs="*", default=None, help="task names: check the layouts in the simulator")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.dev.split("-"))
    dev = list(range(lo, hi + 1))
    seeds, used = fresh_seeds(dev, a.start)
    print(f"development seeds {a.dev}: {len(dev)} seeds, {len(used)} distinct layouts")
    print(f"fresh-layout seeds from {a.start}: {len(seeds)} seeds, one per unused layout")
    print("+".join(str(s) for s in seeds))
    for task in a.verify or []:
        import mw_env
        name = task if task.startswith("llf-") else f"llf-metaworld-{task}-v2"
        env = mw_env.make(name)
        start_obs = lambda s: str(mw_env.reset(env, s)[0]["observation"])
        by_index = {}
        for s in dev:
            by_index.setdefault(layout_index(s), set()).add(start_obs(s))
        dev_obs = set().union(*by_index.values())
        new_obs = [start_obs(s) for s in seeds]
        env.close()
        # positive control: development seeds with the same predicted index must start identically. The distinct
        # counts are informative only: two layouts can show the same start observation (the drawer tasks do)
        rule_ok = all(len(v) == 1 for v in by_index.values())
        ok = rule_ok and not dev_obs & set(new_obs)
        print(f"{name}: seed->layout rule {'holds' if rule_ok else 'FAILS'} on the development seeds; "
              f"{len(dev_obs)} distinct development layouts, {len(set(new_obs))} distinct fresh layouts, "
              f"{len(dev_obs & set(new_obs))} shared -> {'ok' if ok else 'MISMATCH'}")
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
