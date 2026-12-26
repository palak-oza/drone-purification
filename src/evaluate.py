"""Shared evaluation loop: detect on a set of images, match to GT, return per-box rows."""
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from tqdm import tqdm

from .metrics import match_gt


def evaluate(detector, boxes: pd.DataFrame, get_image: Callable[[str], np.ndarray],
             mcfg: dict, tag: str) -> pd.DataFrame:
    """boxes: one row per GT person box (columns image, x1..y2, bucket, altitude).
    get_image(name) -> RGB uint8 image to run the detector on.
    Returns boxes with a boolean 'found' column and a 'condition' tag, plus two
    per-image counts repeated on each row: n_det (person detections) and n_unmatched
    (detections that match no person box)."""
    rows = []
    for name, g in tqdm(boxes.groupby("image"), desc=f"eval[{tag}]"):
        det = detector.predict(get_image(name))
        gt = g[["x1", "y1", "x2", "y2"]].to_numpy(np.float32)
        found = match_gt(gt, det, mcfg["small_px"], mcfg["iou_small"], mcfg["iou_default"])
        rows.append(g.assign(found=found, condition=tag, n_det=len(det),
                             n_unmatched=len(det) - int(found.sum())))
    return pd.concat(rows, ignore_index=True)


def detections_per_image(df: pd.DataFrame) -> dict:
    """Mean detections and unmatched detections per image. Compare these between
    conditions only: VisDrone has ignored regions, so this is not true precision."""
    per_image = df.groupby("image")[["n_det", "n_unmatched"]].first()
    return dict(det_per_image=per_image["n_det"].mean(),
                unmatched_per_image=per_image["n_unmatched"].mean())


def save_results(df: pd.DataFrame, out_dir: Path, name: str) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}_per_box.csv", index=False)
