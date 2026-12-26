"""Step 5: purify the attacked images at every noise level and measure recovered recall.

--identity skips purification to test the pipeline. Those results go to a separate
outputs/identity_test folder so they can never be mistaken for real ones.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import purify as purify_mod
from src.config import load_config, p
from src.data import load_rgb
from src.detector import Detector
from src.sweep import limit_images, limited, run_sweep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--identity", action="store_true", help="skip real purification (pipeline test)")
    ap.add_argument("--save-images", action="store_true", help="keep purified images on disk")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N images")
    args = ap.parse_args()

    cfg = load_config()
    d = cfg["detector"]
    adv_dir = p(cfg["paths"]["outputs"]) / "attacked"
    boxes = limit_images(pd.read_csv(p(cfg["paths"]["boxes_csv"])), args.limit)
    missing = [n for n in boxes["image"].unique() if not (adv_dir / f"{n}.png").exists()]
    if missing:
        sys.exit(f"{len(missing)} attacked images are missing (e.g. {missing[0]}). "
                 "Finish scripts/run_attack.py first, so every condition uses the same images.")

    det = Detector(str(p(d["weights"])), d["imgsz"], d["conf"], d["iou_nms"], d["device"])
    if args.identity:
        purify, folder, label = purify_mod.identity_purify, "identity_test", "attacked+IDENTITY"
    else:
        purify, folder, label = purify_mod.purify, "attacked_sweep", "attacked+purify"
    out = p(cfg["paths"]["outputs"]) / limited(folder, args.limit)
    run_sweep(det, boxes, lambda n: load_rgb(adv_dir / f"{n}.png"), purify, cfg, out, label,
              f"{folder}_recall.csv", args.save_images, extra_settings=dict(attack=cfg["attack"]))


if __name__ == "__main__":
    main()
