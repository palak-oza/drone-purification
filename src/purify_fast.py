"""Differentiable, few-step diffusion purification for the EOT adaptive attack.

Uses OpenAI's pretrained ImageNet 256x256 unconditional model (guided-diffusion).
Full purification (partner's purify.py) runs every reverse step; here a short
DDIM schedule (e.g. 4 steps) keeps backpropagation affordable. State this
simplification in the report.
"""
import sys
from pathlib import Path

import numpy as np
import torch

T = 1000  # training steps of the guided-diffusion model


def linear_alphas_cumprod(device) -> torch.Tensor:
    """Same 'linear' beta schedule guided-diffusion uses for 1000 steps."""
    betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
    return torch.cumprod(1.0 - betas, dim=0).float().to(device)


def load_diffusion_model(repo_dir: str, ckpt: str, device: str, use_fp16: bool = False):
    """Build the 256x256 unconditional UNet and load its weights (inference only)."""
    sys.path.insert(0, str(Path(repo_dir).resolve()))
    from guided_diffusion.script_util import create_model_and_diffusion, model_and_diffusion_defaults

    args = model_and_diffusion_defaults()
    args.update(dict(  # official flags for 256x256_diffusion_uncond.pt
        attention_resolutions="32,16,8", class_cond=False, diffusion_steps=1000,
        image_size=256, learn_sigma=True, noise_schedule="linear", num_channels=256,
        num_head_channels=64, num_res_blocks=2, resblock_updown=True,
        use_fp16=use_fp16, use_scale_shift_norm=True))
    model, _ = create_model_and_diffusion(**args)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    if use_fp16:
        model.convert_to_fp16()
    model.to(device).eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    return model


def ddim_purify_tiles(model, tiles: torch.Tensor, t_star: float, n_steps: int,
                      abar: torch.Tensor) -> torch.Tensor:
    """tiles: (B,3,256,256) in [-1,1]. Noise to step t_star*T, then n_steps DDIM steps
    back to a clean image. Differentiable w.r.t. tiles; new noise on every call."""
    t0 = max(1, int(round(t_star * T))) - 1
    ts = sorted(set(np.linspace(t0, 0, n_steps).round().astype(int).tolist()), reverse=True)
    a0 = abar[t0]
    x = a0.sqrt() * tiles + (1 - a0).sqrt() * torch.randn_like(tiles)   # forward noising
    for i, t in enumerate(ts):
        a_t = abar[t]
        a_prev = abar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=x.device)
        t_batch = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
        eps = model(x, t_batch)[:, :3]                 # model also predicts variance; drop it
        x0_hat = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1, 1)
        x = a_prev.sqrt() * x0_hat + (1 - a_prev).sqrt() * eps
    return x


def tile_apply(x: torch.Tensor, fn, tile: int = 256, overlap: int = 32) -> torch.Tensor:
    """Apply fn to overlapping tiles of x (1,3,H,W) and average the overlaps.
    Differentiable. Images smaller than a tile are reflect-padded first."""
    _, c, h, w = x.shape
    ph, pw = max(0, tile - h), max(0, tile - w)
    if ph or pw:
        x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
    H, W = x.shape[-2:]
    stride = tile - overlap

    def starts(n):
        s = list(range(0, max(n - tile, 0) + 1, stride))
        if s[-1] + tile < n:
            s.append(n - tile)  # last tile touches the edge
        return s

    coords = [(i, j) for i in starts(H) for j in starts(W)]
    tiles = torch.cat([x[:, :, i:i + tile, j:j + tile] for i, j in coords], dim=0)
    out_tiles = fn(tiles)
    out = torch.zeros_like(x)
    weight = torch.zeros_like(x[:, :1])
    for k, (i, j) in enumerate(coords):
        out[:, :, i:i + tile, j:j + tile] = out[:, :, i:i + tile, j:j + tile] + out_tiles[k:k + 1]
        weight[:, :, i:i + tile, j:j + tile] = weight[:, :, i:i + tile, j:j + tile] + 1
    out = out / weight
    return out[:, :, :h, :w]


class FastPurifier:
    """Callable used by eot_pgd: x (1,3,H,W) in [0,1] -> purified x in [0,1]."""

    def __init__(self, model, t_star: float, n_steps: int, tile=256, overlap=32):
        self.model, self.t_star, self.n_steps = model, t_star, n_steps
        self.tile, self.overlap = tile, overlap
        self.abar = linear_alphas_cumprod(next(model.parameters()).device)

    def __call__(self, x01: torch.Tensor) -> torch.Tensor:
        fn = lambda tiles: ddim_purify_tiles(self.model, tiles, self.t_star, self.n_steps, self.abar)
        y = tile_apply(x01 * 2 - 1, fn, self.tile, self.overlap)
        return ((y + 1) / 2).clamp(0, 1)
