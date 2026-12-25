"""PARTNER'S FILE: diffusion purification (tile -> purify -> stitch).

Palak's scripts only rely on the function signature below. The partner
replaces the body; keep the signature and the input/output types unchanged.

Contract
--------
purify(image, t_star, seed=None, boxes=None) -> image
    image  : H x W x 3 uint8 RGB, full VisDrone resolution (no resizing!)
    t_star : noise level as a fraction of the 1000 diffusion steps (e.g. 0.1)
    seed   : optional int for reproducible noise
    boxes  : optional (N, 4) person boxes x1, y1, x2, y2 in pixels. If given,
             purify only the tiles that touch a box and leave other pixels as they are.
    return : H x W x 3 uint8 RGB, same size

Suggested implementation (reuses src/purify_fast.py so both purifiers match):
    model    = load_diffusion_model(repo_dir, ckpt, device)        # load once, cache it
    abar     = linear_alphas_cumprod(device)
    fn       = lambda tiles: ddim_purify_tiles(model, tiles, t_star, 20, abar)
    with torch.no_grad():
        y = tile_apply(to_tensor(image) * 2 - 1, fn, 256, 32, boxes)
    return to_uint8((y + 1) / 2)
Settings come from the `purify:` and `diffusion:` blocks of configs/config.yaml
(ddim_steps: 20, tile: 256, overlap: 32, person_tiles_only: true).
The partner can swap in blending with a linear ramp, batching or fp16 for speed.
"""
import numpy as np


def purify(image: np.ndarray, t_star: float, seed: int | None = None,
           boxes: np.ndarray | None = None) -> np.ndarray:
    raise NotImplementedError(
        "purify() is the partner's part. Until it exists, run the attacked sweep "
        "with --identity to test the pipeline end to end.")


def identity_purify(image: np.ndarray, t_star: float, seed: int | None = None,
                    boxes: np.ndarray | None = None) -> np.ndarray:
    """Stand-in that returns the image unchanged, for pipeline tests only."""
    return image.copy()
