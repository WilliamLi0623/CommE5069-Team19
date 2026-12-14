"""Tests of build_teacher_sft.py on synthetic run trees."""
import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
EVAL_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL_DIR))

import build_teacher_sft as bt  # noqa: E402

C = "c" * 40
SHA = "5356fb6a3d51"


def write_episode(root, env, k, seed, success=True, steps=2, invalid=0, finished=True, commit=C, sha=SHA,
                  style="team", level="facts"):
    d = pathlib.Path(root) / level / env / f"run_{k:02d}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps({
        "run": k, "seed": seed, "steps": steps, "success": success, "invalid_replies": invalid,
        "finished_normally": finished}), encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({
        "env": env, "seed": seed, "model": "teacher", "eval_style": style, "feedback_level": level,
        "feedback_program_sha": sha, "code_commit": commit, "env_instruction": " Do the task. "}), encoding="utf-8")
    rows = [{"t": 0, "prompt": None, "raw_reply": None, "action": None, "invalid": False,
             "observation": json.dumps({"hand_pos": f"[0.{seed} 0.6 0.2]"})}]
    for t in range(1, steps + 1):
        rows.append({"t": t, "prompt": "PROMPT WITH FEEDBACK TEXT", "raw_reply": "prose [9, 9, 9, 9]",
                     "action": str([0.1 * t, 0.6, 0.25, 1.0]), "invalid": False,
                     "observation": json.dumps({"hand_pos": f"[0.{seed} 0.6 0.{t}]"})})
    (d / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def pairs_file(tmp, pairs):
    p = pathlib.Path(tmp) / "pairs.jsonl"
    p.write_text("".join(json.dumps({"env": e, "seed": s}) + "\n" for e, s in pairs), encoding="utf-8")
    return p


def run_main(args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = bt.main(args)
    return rc, buf.getvalue()


class BuildTeacherSft(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = pathlib.Path(self.tmp.name)
        self.env_a, self.env_b = "llf-metaworld-reach-wall-v2", "llf-metaworld-sweep-v2"
        self.pairs = [(self.env_a, 1), (self.env_a, 2), (self.env_b, 1), (self.env_b, 2)]
        self.common = ["--pairs-from", str(pairs_file(self.t, self.pairs)), "--expect-program-sha", SHA,
                       "--expect-commit", C, "--min-conversations", "1", "--work-dir", str(EVAL_DIR)]

    def tearDown(self):
        self.tmp.cleanup()

    def tree(self, name="runs", **kw):
        root = self.t / name
        write_episode(root, self.env_a, 1, 1, steps=2)
        write_episode(root, self.env_a, 2, 2, success=False, steps=30)
        write_episode(root, self.env_b, 1, 1, steps=3, **kw)
        write_episode(root, self.env_b, 2, 2, steps=1)
        write_episode(root, self.env_b, 3, 99, steps=1)          # a seed outside the pair list
        return root

    def test_keeps_solved_pairs_in_the_registered_format(self):
        root, out = self.tree(), self.t / "out" / "d.jsonl"
        rc, text = run_main(["--runs", str(root), "--out", str(out)] + self.common)
        self.assertEqual(rc, 0, text)
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(r["env"], r["seed"]) for r in rows],
                         [(self.env_a, 1), (self.env_b, 1), (self.env_b, 2)])
        m = rows[0]["messages"]
        self.assertEqual([x["role"] for x in m], ["system", "user", "assistant", "user", "assistant"])
        self.assertEqual(m[0]["content"], "Do the task.\n\n" + bt.FORMAT_HINT_MW)
        self.assertEqual(m[1]["content"], 'Observation: {"hand_pos": "[0.1 0.6 0.2]"}')
        self.assertEqual(m[2]["content"], "Action: [0.100, 0.600, 0.250, 1.000]")
        self.assertEqual(m[3]["content"], 'Observation: {"hand_pos": "[0.1 0.6 0.1]"}')
        self.assertEqual(m[4]["content"], "Action: [0.200, 0.600, 0.250, 1.000]")
        self.assertNotIn("PROMPT", json.dumps(rows))
        self.assertNotIn("prose", json.dumps(rows))
        self.assertEqual(rows[0]["num_steps"], 2)
        self.assertEqual(len(rows[0]["goal"][0]), 64)
        stats = json.loads(pathlib.Path(str(out) + ".stats.json").read_text(encoding="utf-8"))
        self.assertEqual((stats["pairs_listed"], stats["teacher_success"], stats["total_conversations"],
                          stats["total_assistant_turns"], stats["episodes_outside_the_pair_list"]), (4, 3, 3, 6, 1))
        self.assertEqual(stats["per_task"]["reach-wall"]["success"], 1)

    def test_drops_a_solved_episode_with_an_invalid_reply(self):
        root, out = self.tree(invalid=1), self.t / "d.jsonl"
        rc, text = run_main(["--runs", str(root), "--out", str(out)] + self.common)
        self.assertEqual(rc, 0, text)
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(r["env"], r["seed"]) for r in rows], [(self.env_a, 1), (self.env_b, 2)])

    def test_refuses_a_wrong_commit_program_style_and_an_unfinished_episode(self):
        cases = ((dict(commit="e" * 40), "code_commit"), (dict(finished=False), "not finished"),
                 (dict(sha="000000000000"), "feedback_program_sha"), (dict(style="multiturn_sft"), "eval_style"))
        for i, (kw, word) in enumerate(cases):
            with self.subTest(kw=kw):
                root, out = self.tree(name=f"case{i}", **kw), self.t / f"d{i}.jsonl"
                rc, text = run_main(["--runs", str(root), "--out", str(out)] + self.common)
                self.assertEqual(rc, 1)
                self.assertIn(word, text)
                self.assertFalse(out.exists())

    def test_refuses_a_missing_pair_and_a_pair_that_was_run_twice(self):
        root = self.t / "runs2"
        write_episode(root, self.env_a, 1, 1)
        rc, text = run_main(["--runs", str(root), "--out", str(self.t / "e.jsonl")] + self.common)
        self.assertEqual(rc, 1)
        self.assertIn("0 episode folders", text)
        self.assertFalse((self.t / "e.jsonl").exists())
        first, second = self.tree(name="a"), self.tree(name="b")
        rc, text = run_main(["--runs", str(first), str(second), "--out", str(self.t / "f.jsonl")] + self.common)
        self.assertEqual(rc, 1)
        self.assertIn("2 episode folders", text)

    def test_two_run_roots_are_read_together(self):
        a, b = self.t / "ra", self.t / "rb"
        write_episode(a, self.env_a, 1, 1, steps=2)
        write_episode(a, self.env_a, 2, 2, steps=1)
        write_episode(b, self.env_b, 1, 1, steps=1)
        write_episode(b, self.env_b, 2, 2, success=False, steps=30)
        out = self.t / "g.jsonl"
        rc, text = run_main(["--runs", str(a), str(b), "--out", str(out)] + self.common)
        self.assertEqual(rc, 0, text)
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(r["env"], r["seed"]) for r in rows], [(self.env_a, 1), (self.env_a, 2), (self.env_b, 1)])

    def test_refuses_too_few_conversations_and_an_existing_output(self):
        root, out = self.tree(), self.t / "d.jsonl"
        args = ["--runs", str(root), "--out", str(out)] + self.common
        args[args.index("--min-conversations") + 1] = "4"
        rc, text = run_main(args)
        self.assertEqual(rc, 1)
        self.assertIn("fewer than", text)
        self.assertFalse(out.exists())
        out.write_text("x", encoding="utf-8")
        rc, text = run_main(["--runs", str(root), "--out", str(out)] + self.common)
        self.assertEqual(rc, 1)
        self.assertIn("already exists", text)


    def test_cost_ratio_against_the_reference_dataset(self):
        root, ref = self.tree(), self.t / "ref.jsonl"
        ref_rows = [{"env": e, "seed": s, "messages": [
            {"role": "system", "content": "s" * 10}, {"role": "user", "content": "u" * 10},
            {"role": "assistant", "content": "a" * 10}]} for e, s in self.pairs]
        ref.write_text("".join(json.dumps(r) + "\n" for r in ref_rows), encoding="utf-8")
        self.assertEqual(bt.training_cost(ref_rows), 4 * 30)
        self.assertEqual(bt.training_cost([{"messages": ref_rows[0]["messages"] + [
            {"role": "user", "content": "u" * 5}, {"role": "assistant", "content": "a" * 5}]}]), 30 + 40)
        args = ["--runs", str(root), "--pairs-from", str(ref), "--expect-program-sha", SHA, "--expect-commit", C,
                "--min-conversations", "1", "--work-dir", str(EVAL_DIR)]
        rc, text = run_main(args + ["--out", str(self.t / "h.jsonl"), "--max-cost-ratio", "1.5"])
        self.assertEqual(rc, 1)
        self.assertIn("above --max-cost-ratio", text)
        self.assertFalse((self.t / "h.jsonl").exists())
        rc, text = run_main(args + ["--out", str(self.t / "i.jsonl"), "--max-cost-ratio", "1000"])
        self.assertEqual(rc, 0, text)
        stats = json.loads((self.t / "i.jsonl.stats.json").read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in (self.t / "i.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(stats["training_cost_chars"], bt.training_cost(rows))
        self.assertEqual(stats["reference_training_cost_chars"], 120)

    def test_action_text_validation_and_clamping(self):
        self.assertEqual(bt.action_text([2.5, -1.5, 0.1234, 1.0]), "Action: [1.000, -1.000, 0.123, 1.000]")
        for bad in ([float("nan"), 0.0, 0.0, 1.0], [float("inf"), 0.0, 0.0, 1.0], [0.0, 0.0, 0.0]):
            with self.assertRaises(ValueError):
                bt.action_text(bad)

    def test_edge_case_rejections(self):
        # Missing summary.json on an episode dir leaves pair missing
        r1 = self.tree(name="miss")
        (r1 / "facts" / self.env_a / "run_01" / "summary.json").unlink()
        rc, text = run_main(["--runs", str(r1), "--out", str(self.t / "m1.jsonl")] + self.common)
        self.assertEqual(rc, 1)
        self.assertIn("0 episode folders", text)

        # Wrong meta on failed episode still rejected
        r2 = self.tree(name="badmeta")
        mp = r2 / "facts" / self.env_a / "run_02" / "meta.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        m["feedback_level"] = "original"
        mp.write_text(json.dumps(m), encoding="utf-8")
        rc, text = run_main(["--runs", str(r2), "--out", str(self.t / "m2.jsonl")] + self.common)
        self.assertEqual(rc, 1)
        self.assertIn("feedback_level", text)

        # Corrupt steps.jsonl row ordering rejected
        r3 = self.tree(name="badsteps")
        sp = r3 / "facts" / self.env_a / "run_01" / "steps.jsonl"
        lines = sp.read_text(encoding="utf-8").splitlines()
        row0 = json.loads(lines[0])
        row0["t"] = 1
        sp.write_text(json.dumps(row0) + "\n" + "\n".join(lines[1:]) + "\n", encoding="utf-8")
        rc, text = run_main(["--runs", str(r3), "--out", str(self.t / "m3.jsonl")] + self.common)
        self.assertEqual(rc, 1)
        self.assertIn("reset row", text)

        # Duplicate pair in --pairs-from rejected
        dup_pairs = self.t / "dup_pairs.jsonl"
        dup_pairs.write_text(
            "".join(json.dumps({"env": e, "seed": s}) + "\n" for e, s in self.pairs + [self.pairs[0]]),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            bt.load_pairs(dup_pairs)


if __name__ == "__main__":
    unittest.main()
