"""Step 1: choose the evaluation images and write one row per person box.

Output: outputs/eval_set.txt and outputs/boxes.csv (with size bucket and,
the NDFT altitude label where there is one). No hand labelling.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config, p, snapshot_run
from src.data import build_eval_set
from src.ndft import load_altitude_map


def main():
    cfg = load_config()
    boxes = build_eval_set(p(cfg["paths"]["visdrone_val"]), cfg["data"]["n_images"],
                           cfg["data"]["seed"], cfg["data"]["size_edges"])
    alt = load_altitude_map(p(cfg["paths"]["ndft_meta"]), boxes["image"].unique())
    boxes["altitude"] = boxes["image"].map(alt)
    missing = boxes.loc[boxes["altitude"].isna(), "image"].nunique()
    print(f"[prepare] {missing} images have no altitude label")

    out = p(cfg["paths"]["boxes_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    boxes.to_csv(out, index=False)
    images = sorted(boxes["image"].unique())
    p(cfg["paths"]["eval_list"]).write_text("\n".join(images) + "\n")

    snapshot_run(out.parent / "prepare")
    print(f"[prepare] {len(images)} images, {len(boxes)} person boxes -> {out}")
    print(boxes["bucket"].value_counts().to_string())
    print("images per altitude:")
    print(boxes.groupby("altitude")["image"].nunique().to_string())


if __name__ == "__main__":
    main()
