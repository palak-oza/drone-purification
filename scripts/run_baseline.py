"""Step 2: clean baseline. Detector on the original images, recall per bucket/altitude."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import load_config, p, snapshot_run
from src.data import load_rgb
from src.detector import Detector
from src.evaluate import detections_per_image, evaluate, save_results
from src.metrics import summarise


def main():
    cfg = load_config()
    d = cfg["detector"]
    det = Detector(str(p(d["weights"])), d["imgsz"], d["conf"], d["iou_nms"], d["device"])
    boxes = pd.read_csv(p(cfg["paths"]["boxes_csv"]))
    img_dir = p(cfg["paths"]["visdrone_val"]) / "images"

    res = evaluate(det, boxes, lambda n: load_rgb(img_dir / f"{n}.jpg"), cfg["matching"], "clean")
    out = p(cfg["paths"]["outputs"]) / "baseline"
    snapshot_run(out)
    save_results(res, out, "clean")
    table = summarise(res, by=("bucket", "altitude")).assign(**detections_per_image(res))
    table.to_csv(out / "clean_recall.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
