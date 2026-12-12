"""run_vllm_eval.sbatch passes --parse_arithmetic only when PARSE_ARITHMETIC=1.

The part of the script that builds the evaluator command is run under `bash -u` with
`python` replaced by `echo`; no Slurm, conda or GPU is needed.
"""
import os
import pathlib
import subprocess

SBATCH = pathlib.Path(__file__).resolve().parents[1] / "run_vllm_eval.sbatch"
BASE_ENV = {
    "PATH": os.environ["PATH"], "ROOT": "/tmp", "PORT": "8123", "RUNS_ROOT": "runs_x", "MODEL_TAG": "m",
    "TASKS": "reach+push", "LEVELS": "facts", "SEEDS": "201+202", "CODE_COMMIT": "abc",
    "FEEDBACK_PROGRAM": "feedback_mw_gen1.py",
}


def command(extra_env):
    text = SBATCH.read_text()
    block = text[text.index('TASKS_SPACED='):text.index("rc=$?")]
    block = block.replace("conda activate llf\n", "").replace("python run_vllm_meta.py", "echo run_vllm_meta.py")
    out = subprocess.run(["bash", "-u", "-c", block], env={**BASE_ENV, **extra_env},
                         capture_output=True, text=True, check=True)
    assert out.stderr == ""
    return out.stdout.strip()


def test_unset_gives_the_registered_command_line():
    cmd = command({})
    assert "--parse_arithmetic" not in cmd
    assert cmd == ("run_vllm_meta.py --env_names reach push --levels facts --eval_style team --seeds 201,202 "
                   "--code_commit abc --max_steps 30 --max_tokens 256 --feedback_program feedback_mw_gen1.py "
                   "--instruction program --runs_root runs_x --base_url http://localhost:8123/v1 --model m")


def test_one_adds_the_flag_and_changes_nothing_else():
    off, on = command({}), command({"PARSE_ARITHMETIC": "1"})
    assert on.split() == off.split()[:off.split().index("--max_steps")] + ["--parse_arithmetic"] + \
        off.split()[off.split().index("--max_steps"):]


def test_other_values_do_not_add_the_flag():
    assert command({"PARSE_ARITHMETIC": "0"}) == command({})
    assert command({"PARSE_ARITHMETIC": ""}) == command({})
