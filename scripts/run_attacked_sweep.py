"""Step 5: purify the attacked images at every noise level and measure recovered recall.

Uses the partner's purify() from src/purify.py. Until that exists, run with
--identity to test the pipeline (purification then does nothing).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import load_config, p, snapshot_run
from src.data import load_rgb, save_rgb
from src.detector import Detector
from src.evaluate import evaluate, save_results
from src.metrics import summarise
from src import purify as purify_mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--identity", action="store_true", help="skip real purification (pipeline test)")
    ap.add_argument("--save-images", action="store_true", help="keep purified images on disk")
    args = ap.parse_args()

    cfg = load_config()
    d = cfg["detector"]
    det = Detector(str(p(d["weights"])), d["imgsz"], d["conf"], d["iou_nms"], d["device"])
    purify = purify_mod.identity_purify if args.identity else purify_mod.purify
    adv_dir = p(cfg["paths"]["outputs"]) / "attacked"
    boxes = pd.read_csv(p(cfg["paths"]["boxes_csv"]))
    boxes = boxes[boxes["image"].apply(lambda n: (adv_dir / f"{n}.png").exists())]
    out = p(cfg["paths"]["outputs"]) / "attacked_sweep"
    snapshot_run(out)
    only_people = cfg["purify"].get("person_tiles_only", True)
    box_cols = ["x1", "y1", "x2", "y2"]

    tables = []
    for t_star in cfg["purify"]["t_stars"]:
        save_dir = out / f"images_t{t_star:.2f}"

        def get_image(name, t_star=t_star, save_dir=save_dir):
            b = boxes.loc[boxes.image == name, box_cols].to_numpy() if only_people else None
            img = purify(load_rgb(adv_dir / f"{name}.png"), t_star, seed=0, boxes=b)
            if args.save_images:
                save_rgb(save_dir / f"{name}.png", img)
            return img

        res = evaluate(det, boxes, get_image, cfg["matching"], f"attacked+purify_t{t_star:.2f}")
        save_results(res, out, f"t{t_star:.2f}")
        tables.append(summarise(res, by=("bucket", "altitude")).assign(t_star=t_star))

    table = pd.concat(tables, ignore_index=True)
    table.to_csv(out / "attacked_sweep_recall.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
