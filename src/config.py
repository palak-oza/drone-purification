"""Load configs/config.yaml and resolve paths relative to the repo root."""
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = "configs/config.yaml") -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return cfg


def p(rel: str | Path) -> Path:
    """Turn a path from the config into an absolute path inside the repo."""
    rel = Path(rel)
    return rel if rel.is_absolute() else REPO_ROOT / rel


def snapshot_run(out_dir: str | Path, config_path: str | Path = "configs/config.yaml") -> None:
    """Copy the config and record the git commit next to a run's results,
    so every result can be traced back to the exact code and settings."""
    out_dir = p(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(p(config_path), out_dir / "config_used.yaml")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT,
                               capture_output=True, text=True).stdout.strip() != ""
    except FileNotFoundError:
        commit, dirty = "unknown", False
    (out_dir / "run_info.txt").write_text(
        f"time: {datetime.now().isoformat(timespec='seconds')}\n"
        f"git_commit: {commit or 'unknown'}\n"
        f"uncommitted_changes: {dirty}\n")
