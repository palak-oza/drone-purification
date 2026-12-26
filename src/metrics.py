"""Matching detections to ground truth and summarising recall."""
import numpy as np
import pandas as pd


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box in a (N,4) and b (M,4), boxes as x1,y1,x2,y2."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match_gt(gt: np.ndarray, det: np.ndarray, small_px=16, iou_small=0.3,
             iou_default=0.5) -> np.ndarray:
    """Greedy matching, most confident detection first.
    Tiny boxes (height < small_px) use the looser iou_small threshold.
    Returns a boolean array: was each ground-truth box found?"""
    found = np.zeros(len(gt), dtype=bool)
    if len(gt) == 0 or len(det) == 0:
        return found
    thr = np.where(gt[:, 3] - gt[:, 1] < small_px, iou_small, iou_default)
    ious = iou_matrix(det[:, :4], gt)
    for d in np.argsort(-det[:, 4]):
        cand = np.where(~found & (ious[d] >= thr))[0]
        if len(cand):
            found[cand[np.argmax(ious[d, cand])]] = True
    return found


def summarise(df: pd.DataFrame, by=("bucket",)) -> pd.DataFrame:
    """df has one row per GT box with a boolean 'found'. Recall per group + overall.
    With several groupings, a combined table (e.g. bucket x altitude) is added, because
    people also look smaller from higher up and the separate tables mix both effects."""
    groups = [c for c in by if c in df.columns and df[c].notna().any()]
    parts = [df.groupby(g)["found"].agg(recall="mean", n="size").reset_index()
             .rename(columns={g: "group"}).assign(by=g) for g in groups]
    if len(groups) > 1:
        cross = df.groupby(groups)["found"].agg(recall="mean", n="size").reset_index()
        cross["group"] = cross[groups].astype(str).agg(" / ".join, axis=1)
        parts.append(cross.assign(by=" x ".join(groups)))
    overall = pd.DataFrame([dict(group="all", by="all", recall=df["found"].mean(), n=len(df))])
    return pd.concat(parts + [overall], ignore_index=True)[["by", "group", "recall", "n"]]
