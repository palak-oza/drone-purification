"""Step 4: PGD "make people vanish" attack on every evaluation image.

Saves attacked images as PNG (lossless) in outputs/attacked/ and reports
attacked recall. The partner's purification and the attacked sweep read them.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from tqdm import tqdm

from src.attack import pgd_vanish
from src.config import check_settings, load_config, p, snapshot_run
from src.data import load_rgb, save_rgb, to_tensor, to_uint8
from src.detector import Detector
from src.evaluate import detections_per_image, evaluate, save_results
from src.metrics import summarise
from src.sweep import limit_images, limited


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="attack only the first N images")
    args = ap.parse_args()

    cfg = load_config()
    d, a = cfg["detector"], cfg["attack"]
    det = Detector(str(p(d["weights"])), d["imgsz"], d["conf"], d["iou_nms"], d["device"])
    boxes = limit_images(pd.read_csv(p(cfg["paths"]["boxes_csv"])), args.limit)
    img_dir = p(cfg["paths"]["visdrone_val"]) / "images"
    adv_dir = p(cfg["paths"]["outputs"]) / "attacked"

    # Existing images are reused, so stop if they were made with other attack settings.
    check_settings(adv_dir, dict(attack=a, weights=d["weights"], imgsz=d["imgsz"]))

    names = sorted(boxes["image"].unique())
    for name in tqdm(names, desc="PGD"):
        out_path = adv_dir / f"{name}.png"
        if out_path.exists():
            continue  # resume after a job timeout
        x = to_tensor(load_rgb(img_dir / f"{name}.jpg"), det.device)
        x_adv = pgd_vanish(det.person_scores, x, a["eps"], a["alpha"], a["steps"], a["score_floor"])
        save_rgb(out_path, to_uint8(x_adv))

    res = evaluate(det, boxes, lambda n: load_rgb(adv_dir / f"{n}.png"), cfg["matching"], "attacked")
    out = p(cfg["paths"]["outputs"]) / limited("attack", args.limit)
    snapshot_run(out)
    save_results(res, out, "attacked")
    table = summarise(res, by=("bucket", "altitude")).assign(**detections_per_image(res))
    table.to_csv(out / "attacked_recall.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
