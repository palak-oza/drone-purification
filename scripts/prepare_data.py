"""Step 1: choose the evaluation images and write one row per person box.

Output: outputs/eval_set.txt and outputs/boxes.csv (with size bucket and,
the NDFT altitude label). No hand labelling.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import load_config, p, snapshot_run
from src.data import build_eval_set
from src.ndft import load_altitude_map


def main():
    cfg = load_config()
    val = p(cfg["paths"]["visdrone_val"])
    altitudes = load_altitude_map(p(cfg["paths"]["ndft_meta"]),
                                  [f.stem for f in (val / "images").glob("*.jpg")])
    boxes = build_eval_set(val, altitudes, cfg["data"]["images_per_altitude"],
                           cfg["data"]["seed"], cfg["data"]["size_edges"])

    out = p(cfg["paths"]["boxes_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    boxes.to_csv(out, index=False)
    images = sorted(boxes["image"].unique())
    p(cfg["paths"]["eval_list"]).write_text("\n".join(images) + "\n")

    snapshot_run(out.parent / "prepare")
    print(f"[prepare] {len(images)} images, {len(boxes)} person boxes -> {out}")
    print(boxes.groupby("altitude")["image"].nunique().to_string())
    print(pd.crosstab(boxes["altitude"], boxes["bucket"]).to_string())


if __name__ == "__main__":
    main()
