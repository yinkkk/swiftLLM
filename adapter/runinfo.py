"""GPU and git info recorded alongside measurements"""

import os
import subprocess

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def physical_gpu() -> str:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return visible.split(",")[0].strip() if visible else "0"


def query_gpu() -> tuple[str, str]:
    """(SM MHz, temperature C) of the GPU in use"""
    out = subprocess.run(
        ["nvidia-smi", "-i", physical_gpu(), "--query-gpu=clocks.sm,temperature.gpu", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    parts = [p.strip() for p in out.split(",")]
    return (parts[0], parts[1]) if len(parts) == 2 else ("?", "?")


def git_commit() -> str:
    def git(*a):
        return subprocess.run(["git", "-C", REPO_ROOT, *a], capture_output=True, text=True, check=False).stdout.strip()
    commit = git("rev-parse", "--short", "HEAD")
    return commit + ("+dirty" if git("status", "--porcelain", "--untracked-files=no") else "")
