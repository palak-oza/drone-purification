"""Purification sweep shared by the clean and attacked experiments."""
import hashlib
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .config import check_settings, snapshot_run
from .data import save_rgb
from .evaluate import detections_per_image, evaluate, save_results
from .metrics import summarise

BOX_COLS = ["x1", "y1", "x2", "y2"]


def limit_images(boxes: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    """Keep only the first `limit` images (all of them if limit is None)."""
    return boxes[boxes["image"].isin(sorted(boxes["image"].unique())[:limit])]


def limited(name: str, limit: int | None) -> str:
    """Folder name for a run: small test runs never share a folder with full runs."""
    return name if limit is None else f"{name}_limit{limit}"


def boxes_hash(boxes: pd.DataFrame) -> str:
    text = boxes[["image", *BOX_COLS]].to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def run_sweep(detector, boxes: pd.DataFrame, load_image: Callable[[str], np.ndarray],
              purify: Callable, cfg: dict, out: Path, label: str, table_name: str,
              save_images: bool = False, extra_settings: dict | None = None) -> pd.DataFrame:
    """Purify every image at every noise level, then measure recall.
    Each finished noise level is saved, so a restarted job skips it."""
    pur = cfg["purify"]
    settings = {k: v for k, v in pur.items() if k != "t_stars"}   # levels may be added later
    check_settings(out, dict(label=label, purify=settings, detector=cfg["detector"],
                             matching=cfg["matching"], boxes=boxes_hash(boxes),
                             **(extra_settings or {})))
    snapshot_run(out)

    tables = []
    for t_star in pur["t_stars"]:
        name = f"t{t_star:.2f}"
        done = out / f"{name}_per_box.csv"
        if done.exists():
            print(f"[sweep] {name} already done, reusing {done}")
            res = pd.read_csv(done)
        else:
            seconds = {}

            def get_image(image_name):
                img = load_image(image_name)
                b = None
                if pur["person_tiles_only"]:
                    b = boxes.loc[boxes["image"] == image_name, BOX_COLS].to_numpy()
                start = time.perf_counter()
                img = purify(img, t_star, seed=0, boxes=b)
                seconds[image_name] = time.perf_counter() - start
                if save_images:
                    save_rgb(out / f"images_{name}" / f"{image_name}.png", img)
                return img

            res = evaluate(detector, boxes, get_image, cfg["matching"], f"{label}_{name}")
            res["purify_seconds"] = res["image"].map(seconds)
            save_results(res, out, name)

        sec = res.groupby("image")["purify_seconds"].first().mean()
        tables.append(summarise(res, by=("bucket", "altitude")).assign(
            t_star=t_star, **detections_per_image(res), seconds_per_image=sec))
        table = pd.concat(tables, ignore_index=True)
        table.to_csv(out / table_name, index=False)
    print(table.to_string(index=False))
    return table
