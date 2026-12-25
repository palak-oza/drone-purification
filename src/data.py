"""VisDrone loading: person boxes, size buckets and the evaluation subset.

VisDrone DET annotation line format (one object per line):
    bbox_left, bbox_top, bbox_width, bbox_height, score, object_category, truncation, occlusion
object_category: 0 ignored region, 1 pedestrian, 2 people, 3 bicycle, ... 11 others.
score: 1 = object is evaluated, 0 = ignore.
"""
from pathlib import Path
import random

import cv2
import numpy as np
import pandas as pd

PERSON_CATEGORIES = {1: "pedestrian", 2: "people"}


def read_person_boxes(ann_file: Path) -> np.ndarray:
    """Return an (N, 4) array of person boxes as x1, y1, x2, y2 in pixels."""
    boxes = []
    for line in Path(ann_file).read_text().strip().splitlines():
        vals = [int(v) for v in line.strip().rstrip(",").split(",")[:8]]
        left, top, w, h, score, cat = vals[:6]
        if cat in PERSON_CATEGORIES and score == 1 and w > 0 and h > 0:
            boxes.append([left, top, left + w, top + h])
    return np.array(boxes, dtype=np.float32).reshape(-1, 4)


def size_bucket(height_px: float, edges=(16, 32)) -> str:
    """Bucket a box by its height: small / medium / large."""
    if height_px < edges[0]:
        return "small"
    if height_px < edges[1]:
        return "medium"
    return "large"


def build_eval_set(visdrone_dir: Path, n_images: int, seed: int, edges) -> pd.DataFrame:
    """Pick n_images val images that contain people; one row per person box."""
    visdrone_dir = Path(visdrone_dir)
    ann_dir = visdrone_dir / "annotations"
    img_dir = visdrone_dir / "images"
    candidates = []
    for ann in sorted(ann_dir.glob("*.txt")):
        if len(read_person_boxes(ann)) > 0 and (img_dir / f"{ann.stem}.jpg").exists():
            candidates.append(ann.stem)
    random.Random(seed).shuffle(candidates)
    chosen = sorted(candidates[:n_images])

    rows = []
    for name in chosen:
        for x1, y1, x2, y2 in read_person_boxes(ann_dir / f"{name}.txt"):
            h = y2 - y1
            rows.append(dict(image=name, x1=x1, y1=y1, x2=x2, y2=y2,
                             height=h, bucket=size_bucket(h, edges)))
    return pd.DataFrame(rows)


def load_rgb(path: Path) -> np.ndarray:
    """Read an image as H x W x 3 uint8 RGB."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    """Save an RGB uint8 image losslessly (PNG keeps the attack intact)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def to_tensor(rgb: np.ndarray, device) -> "torch.Tensor":
    """H x W x 3 uint8 RGB -> (1, 3, H, W) float in [0, 1]."""
    import torch
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].float().div(255).to(device)


def to_uint8(x) -> np.ndarray:
    """(1, 3, H, W) float in [0, 1] -> H x W x 3 uint8 RGB."""
    return (x[0].detach().permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
