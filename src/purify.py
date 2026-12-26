"""Diffusion purification of a full-resolution image: tile -> noise -> denoise -> stitch.

purify(image, t_star, seed=None, boxes=None) -> image
    image  : H x W x 3 uint8 RGB, full VisDrone resolution (never resized)
    t_star : noise level as a fraction of the 1000 diffusion steps (e.g. 0.1)
    seed   : optional int for reproducible noise
    boxes  : optional (N, 4) person boxes x1, y1, x2, y2 in pixels. If given, only
             tiles that touch a box are purified; other pixels stay as they are.
    return : H x W x 3 uint8 RGB, same size

Built from the same pieces as the EOT purifier (src/purify_fast.py) so both match.
Settings come from the `purify:` and `diffusion:` blocks of configs/config.yaml.
"""
from functools import lru_cache

import numpy as np
import torch

from .config import load_config, p
from .data import to_tensor, to_uint8
from .purify_fast import ddim_purify_tiles, linear_alphas_cumprod, load_diffusion_model, tile_apply


@lru_cache(maxsize=1)
def _load():
    """Load the diffusion model once. Returns (model, abar, purify settings, device)."""
    cfg = load_config()
    pur, dif = cfg["purify"], cfg["diffusion"]
    device = cfg["detector"]["device"] if torch.cuda.is_available() else "cpu"
    model = load_diffusion_model(str(p(dif["repo_dir"])), str(p(dif["ckpt"])), device,
                                 use_fp16=pur["use_fp16"])
    return model, linear_alphas_cumprod(device), pur, device


def purify(image: np.ndarray, t_star: float, seed: int | None = None,
           boxes: np.ndarray | None = None) -> np.ndarray:
    model, abar, pur, device = _load()

    def purify_in_batches(tiles):
        # A 1920x1080 image has 45 tiles, too many for one pass through the UNet.
        return torch.cat([ddim_purify_tiles(model, chunk, t_star, pur["ddim_steps"], abar)
                          for chunk in tiles.split(pur["batch_size"])])

    # fork_rng: seeding here must not disturb random numbers used elsewhere
    gpus = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.no_grad(), torch.random.fork_rng(devices=gpus):
        if seed is not None:
            torch.manual_seed(seed)
        x = to_tensor(image, device) * 2 - 1                     # diffusion model works in [-1, 1]
        y = tile_apply(x, purify_in_batches, pur["tile"], pur["overlap"], boxes)
    return to_uint8((y + 1) / 2)


def identity_purify(image: np.ndarray, t_star: float, seed: int | None = None,
                    boxes: np.ndarray | None = None) -> np.ndarray:
    """Stand-in that returns the image unchanged, for pipeline tests only."""
    return image.copy()
