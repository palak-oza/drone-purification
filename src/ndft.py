"""Altitude labels from the NDFT VisDrone meta-data (Wu et al., ICCV 2019).

The release (meta_data.tar.gz) has no documented format. Run
scripts/inspect_ndft.py first, then fill the `ndft:` block in the config
(file, delimiter, name_col, altitude_col, has_header). This loader then maps
image name -> altitude label. Nothing is labelled by hand.
"""
from pathlib import Path
import json


def load_altitude_map(ndft_cfg: dict, repo_root: Path) -> dict:
    """Return {image_stem: altitude_label}. Empty dict if not configured."""
    if not ndft_cfg or not ndft_cfg.get("file"):
        print("[ndft] no file configured; altitude column will be empty")
        return {}
    path = Path(ndft_cfg["file"])
    if not path.is_absolute():
        path = repo_root / path

    if path.suffix == ".json":
        data = json.loads(path.read_text())
        # Expect {image_name: label} or {image_name: {"altitude": label}}
        out = {}
        for k, v in data.items():
            label = v.get("altitude") if isinstance(v, dict) else v
            out[Path(k).stem] = str(label)
        return out

    delim = ndft_cfg.get("delimiter")
    name_col = int(ndft_cfg.get("name_col", 0))
    alt_col = int(ndft_cfg.get("altitude_col", 1))
    lines = path.read_text().strip().splitlines()
    if ndft_cfg.get("has_header"):
        lines = lines[1:]
    out = {}
    for line in lines:
        parts = line.split(delim) if delim else line.split()
        if len(parts) <= max(name_col, alt_col):
            continue
        out[Path(parts[name_col].strip()).stem] = parts[alt_col].strip()
    print(f"[ndft] loaded altitude labels for {len(out)} images from {path}")
    return out
