"""Altitude labels from the NDFT VisDrone meta-data (Wu et al., ICCV 2019).

The archive has one text file per image holding nine 0/1 flags, for example
    1,0,  0,1,0,  1,0,0,0
      |     |        +-- view angle (4 options)
      |     +----------- altitude: low, medium, high
      +----------------- lighting / weather (2 options)

The format is not documented. The altitude reading is inferred from:
- the authors' UAVDT_txt2xml.py, which stores weather, altitude, angle in that order
  with altitude flags 100 = low, 010 = medium, 001 = high;
- VisDrone val itself: median pedestrian height is about 41, 41 and 16 px (at 1920 px
  width) for the three groups, and sample images look low, medium and high.
Nothing is labelled by hand. A few files are cut short; those images get no label.
"""
import re
from pathlib import Path

ALTITUDES = ("low", "medium", "high")
FLAGS = re.compile(r"[01](,[01]){8}")


def parse_altitude(text: str) -> str | None:
    """Altitude label from one file's text, or None if the file is not valid."""
    text = text.strip()
    if not FLAGS.fullmatch(text):
        return None
    flags = [int(v) for v in text.split(",")][2:5]
    return ALTITUDES[flags.index(1)] if sum(flags) == 1 else None


def load_altitude_map(label_dir: Path, names) -> dict:
    """{image name: altitude} for the images that have a valid label file."""
    out = {}
    for name in names:
        f = Path(label_dir) / f"{name}.txt"
        label = parse_altitude(f.read_text()) if f.exists() else None
        if label:
            out[name] = label
    return out
