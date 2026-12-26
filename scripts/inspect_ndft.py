"""Check the NDFT altitude labels against VisDrone val: counts per altitude, images
without a valid label, and median pedestrian height (it should shrink with altitude)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.config import load_config, p
from src.data import load_rgb, read_person_boxes
from src.ndft import ALTITUDES, load_altitude_map


def main():
    cfg = load_config()
    val = p(cfg["paths"]["visdrone_val"])
    names = sorted(f.stem for f in (val / "images").glob("*.jpg"))
    labels = load_altitude_map(p(cfg["paths"]["ndft_meta"]), names)
    print(f"{len(labels)} of {len(names)} VisDrone val images have an altitude label")
    print("no valid label:", ", ".join(n for n in names if n not in labels))
    for alt in ALTITUDES:
        chosen = [n for n in names if labels.get(n) == alt]
        medians = []
        for n in chosen:
            b = read_person_boxes(val / "annotations" / f"{n}.txt")
            if len(b):
                width = load_rgb(val / "images" / f"{n}.jpg").shape[1]
                medians.append(np.median(b[:, 3] - b[:, 1]) * 1920 / width)
        print(f"{alt:7s} {len(chosen):4d} images, median person height "
              f"{np.median(medians):.0f} px (at 1920 px width)")


if __name__ == "__main__":
    main()
