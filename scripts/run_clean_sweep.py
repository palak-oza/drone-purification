"""Step 6: purify the ORIGINAL images at every noise level (Plot 1, the headline result).

Nothing is attacked here, so any person who disappears was erased by purification.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import load_config, p
from src.data import load_rgb
from src.detector import Detector
from src.purify import purify
from src.sweep import limit_images, limited, run_sweep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-images", action="store_true", help="keep purified images on disk")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N images")
    args = ap.parse_args()

    cfg = load_config()
    d = cfg["detector"]
    det = Detector(str(p(d["weights"])), d["imgsz"], d["conf"], d["iou_nms"], d["device"])
    boxes = limit_images(pd.read_csv(p(cfg["paths"]["boxes_csv"])), args.limit)
    img_dir = p(cfg["paths"]["visdrone_val"]) / "images"
    out = p(cfg["paths"]["outputs"]) / limited("clean_sweep", args.limit)
    run_sweep(det, boxes, lambda n: load_rgb(img_dir / f"{n}.jpg"), purify, cfg, out,
              "clean+purify", "clean_sweep_recall.csv", args.save_images)


if __name__ == "__main__":
    main()
