"""Step 6: honest (adaptive) evaluation. EOT-PGD through the fast differentiable
purifier on 512x512 crops around people, compared with the non-adaptive attack.

Conditions reported on the same crops:
  clean            : no attack, no purification (baseline)
  pgd              : attack, no purification (shows the attack works on these crops)
  clean+purify     : no attack, fast purification
  pgd+purify       : attack ignores purification (non-adaptive), then purify
  eot+purify       : attack differentiates through purification (adaptive), then purify
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.attack import eot_pgd, pgd_vanish
from src.config import load_config, p, snapshot_run
from src.data import load_rgb, to_tensor, to_uint8
from src.detector import Detector
from src.metrics import match_gt, summarise
from src.purify_fast import FastPurifier, load_diffusion_model
from src.sweep import limited


def crop_around_person(img, g, size, rng):
    """Pick a random person box and cut a size x size crop centred on it."""
    h, w = img.shape[:2]
    r = g.iloc[rng.integers(len(g))]
    cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
    x0 = int(np.clip(cx - size / 2, 0, max(w - size, 0)))
    y0 = int(np.clip(cy - size / 2, 0, max(h - size, 0)))
    crop = img[y0:y0 + size, x0:x0 + size]
    inside = g[(g.x1 >= x0) & (g.y1 >= y0) & (g.x2 <= x0 + size) & (g.y2 <= y0 + size)].copy()
    inside[["x1", "x2"]] -= x0
    inside[["y1", "y2"]] -= y0
    return crop, inside


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="use only the first N images")
    args = ap.parse_args()

    cfg = load_config()
    d, a, e, dif = cfg["detector"], cfg["attack"], cfg["eot"], cfg["diffusion"]
    det = Detector(str(p(d["weights"])), d["imgsz"], d["conf"], d["iou_nms"], d["device"])
    model = load_diffusion_model(str(p(dif["repo_dir"])), str(p(dif["ckpt"])), det.device, dif["use_fp16"],
                                 use_checkpoint=True)   # fits the backward pass in GPU memory
    purifier = FastPurifier(model, e["t_star"], e["ddim_steps"], cfg["purify"]["tile"], cfg["purify"]["overlap"])

    boxes = pd.read_csv(p(cfg["paths"]["boxes_csv"]))
    img_dir = p(cfg["paths"]["visdrone_val"]) / "images"
    rng = np.random.default_rng(cfg["data"]["seed"])
    # random order: the first names alphabetically come from only a few scenes
    names = rng.permutation(sorted(boxes["image"].unique()))[: args.limit or e["n_images"]]
    full_imgsz = d["imgsz"]

    seed = cfg["data"]["seed"]
    out = p(cfg["paths"]["outputs"]) / limited("eot", args.limit)
    snapshot_run(out)

    rows = []
    for k, name in enumerate(tqdm(names, desc="EOT")):
        torch.manual_seed(seed + k)          # repeatable attack noise for each image
        start = time.perf_counter()
        img = load_rgb(img_dir / f"{name}.jpg")
        crop, gt_df = crop_around_person(img, boxes[boxes.image == name], e["crop"], rng)
        if gt_df.empty:
            continue
        # keep the same pixel scale the detector sees on full images
        scale = full_imgsz / max(img.shape[:2])
        det.imgsz = max(32, int(round(e["crop"] * scale / 32)) * 32)

        x = to_tensor(crop, det.device)
        x_pgd = pgd_vanish(det.person_scores, x, a["eps"], a["alpha"], a["steps"], a["score_floor"])
        gt = gt_df[["x1", "y1", "x2", "y2"]].to_numpy(np.float32)
        purify_crop = lambda z: purifier(z, boxes=gt)   # only tiles with people, as in the sweeps
        x_eot = eot_pgd(det.person_scores, purify_crop, x, a["eps"], a["alpha"], e["steps"],
                        e["n_samples"], a["score_floor"])

        for tag, xin, use_purifier in [("clean", x, False), ("pgd", x_pgd, False),
                                       ("clean+purify", x, True), ("pgd+purify", x_pgd, True),
                                       ("eot+purify", x_eot, True)]:
            # Same noise for every condition (fair comparison), but not the attack's noise.
            torch.manual_seed(10_000 + seed + k)
            with torch.no_grad():
                shown = to_uint8(purify_crop(xin) if use_purifier else xin)
            found = match_gt(gt, det.predict(shown), cfg["matching"]["small_px"],
                             cfg["matching"]["iou_small"], cfg["matching"]["iou_default"])
            rows.append(gt_df.assign(found=found, condition=tag))
        det.imgsz = full_imgsz
        res = pd.concat(rows, ignore_index=True)
        res.to_csv(out / "eot_per_box.csv", index=False)      # keep partial results on a timeout
        tqdm.write(f"[eot] {name}: {time.perf_counter() - start:.0f} s")

    if torch.cuda.is_available():
        print(f"[eot] peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    table = pd.concat([summarise(g, by=("bucket",)).assign(condition=c)
                       for c, g in res.groupby("condition")], ignore_index=True)
    table.to_csv(out / "eot_recall.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
