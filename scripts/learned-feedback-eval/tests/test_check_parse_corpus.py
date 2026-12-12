"""check_parse_corpus.py on synthetic run trees."""
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from fake_runs import write_run  # noqa: E402


def check(*args):
    return subprocess.run([sys.executable, str(HERE / "check_parse_corpus.py"), *map(str, args)],
                          capture_output=True, text=True)


def tree(tmp_path):
    write_run(tmp_path, "gemma-4-e4b-gen1", "drawer-close", 1, 205,
              ["[0.006, 0.58, 0.14 - 0.05, 0.0]", "[0.1, 0.2, 0.3, 1]", "no idea"], False, "5356fb6a3d51")
    write_run(tmp_path, "gemma-4-e4b-gen0", "reach", 1, 201,
              ["[0.03  0.628 0.15 -1.0]", "Action: [0.1, 0.2, 0.3, 1]"], True, "88c72993b4fc")
    return tmp_path


def test_clean_tree_reports_counts_and_the_changed_reply(tmp_path):
    out = check(tree(tmp_path))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "replies checked: 5" in out.stdout
    assert "stored action not reproduced: 0" in out.stdout
    assert "parse changes with the rule: 1" in out.stdout
    assert "gemma-4-e4b-gen1 | drawer-close | seed 205 | step 1" in out.stdout
    assert "[0.006, 0.58, 0.09, 0.0]" in out.stdout


def test_space_separated_list_is_listed_as_outside_the_grammar_not_as_a_change(tmp_path):
    out = check(tree(tmp_path))
    assert "operator-like form outside the grammar: 1" in out.stdout
    assert "gemma-4-e4b-gen0 | reach | seed 201 | step 1" in out.stdout


def test_a_stored_action_that_the_parser_does_not_reproduce_fails(tmp_path):
    root = tree(tmp_path)
    f = root / "gemma-4-e4b-gen0/facts/llf-metaworld-reach-v2/run_01/steps.jsonl"
    rows = [json.loads(l) for l in f.read_text().splitlines()]
    rows[2]["action"] = "[0.1, 0.2, 0.3, 0.5]"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = check(root)
    assert out.returncode == 1
    assert "stored action not reproduced: 1" in out.stdout


def test_expected_number_of_changes_is_enforced(tmp_path):
    root = tree(tmp_path)
    assert check(root, "--expect-changes", 1).returncode == 0
    out = check(root, "--expect-changes", 12)
    assert out.returncode == 1
    assert "expected 12" in out.stdout


def test_a_run_made_with_the_flag_is_checked_against_the_flag_on_parse(tmp_path):
    write_run(tmp_path, "gemma-4-e4b-gen1", "drawer-close", 1, 205,
              ["[0.006, 0.58, 0.14 - 0.05, 0.0]"], False, "5356fb6a3d51", arithmetic=True)
    out = check(tmp_path)
    assert out.returncode == 0, out.stdout
    assert "stored action not reproduced: 0" in out.stdout
    assert "parse changes with the rule: 1" in out.stdout


def test_an_empty_tree_fails(tmp_path):
    out = check(tmp_path)
    assert out.returncode == 1
    assert "no steps.jsonl" in out.stdout
