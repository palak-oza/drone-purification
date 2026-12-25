"""Load configs/config.yaml and resolve paths relative to the repo root."""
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
