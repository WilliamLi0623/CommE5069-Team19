"""Shared configuration paths and source revision for experiment records."""

from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs" / "assembly"


def git_commit():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT, text=True,
            capture_output=True, check=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()
