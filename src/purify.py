"""PARTNER'S FILE: full diffusion purification (tile -> purify -> stitch).

Palak's scripts only rely on the function signature below. The partner
replaces the body; keep the signature and the input/output types unchanged.

Contract
--------
purify(image, t_star, seed=None) -> image
    image  : H x W x 3 uint8 RGB, full VisDrone resolution (no resizing!)
    t_star : noise level as a fraction of the 1000 diffusion steps (e.g. 0.1)
    seed   : optional int for reproducible noise
    return : H x W x 3 uint8 RGB, same size

Steps the partner implements: cut into 256x256 tiles with 32 px overlap,
add noise to level t_star, run the reverse diffusion process on each tile,
stitch tiles back with blending in the overlaps.
"""
import numpy as np


def purify(image: np.ndarray, t_star: float, seed: int | None = None) -> np.ndarray:
    raise NotImplementedError(
        "purify() is the partner's part. Until it exists, run the attacked sweep "
        "with --identity to test the pipeline end to end.")


def identity_purify(image: np.ndarray, t_star: float, seed: int | None = None) -> np.ndarray:
    """Stand-in that returns the image unchanged, for pipeline tests only."""
    return image.copy()
