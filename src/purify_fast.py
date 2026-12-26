"""Differentiable, few-step diffusion purification for the EOT adaptive attack.

Uses OpenAI's pretrained ImageNet 256x256 unconditional model (guided-diffusion).
The partner's purify.py uses the same pieces with a 20-step DDIM schedule and
no gradients. Here a 4-step schedule keeps backpropagation through the UNet
affordable for EOT. State both choices in the report.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint as torch_checkpoint

T = 1000  # training steps of the guided-diffusion model


def linear_alphas_cumprod(device) -> torch.Tensor:
    """Same 'linear' beta schedule guided-diffusion uses for 1000 steps."""
    betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
    return torch.cumprod(1.0 - betas, dim=0).float().to(device)


def _safe_checkpoint(func, inputs, params, flag):
    """Replacement for guided-diffusion's checkpoint(). The original asks for gradients
    of the weights, which crashes when the weights are frozen (as ours are). It is
    always on in the attention blocks, so the EOT attack would fail without this."""
    if flag and torch.is_grad_enabled():
        return torch_checkpoint(func, *inputs, use_reentrant=False)
    return func(*inputs)


def import_guided_diffusion(repo_dir: str):
    """Make guided_diffusion importable and patch its gradient checkpointing."""
    repo = str(Path(repo_dir).resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import guided_diffusion.unet as unet
    unet.checkpoint = _safe_checkpoint
    return unet


def load_diffusion_model(repo_dir: str, ckpt: str, device: str, use_fp16: bool = False,
                         use_checkpoint: bool = False):
    """Build the 256x256 unconditional UNet and load its frozen weights.
    use_checkpoint recomputes activations in the backward pass: slower, far less
    GPU memory. Only useful when gradients are needed (EOT)."""
    import_guided_diffusion(repo_dir)
    from guided_diffusion.script_util import create_model_and_diffusion, model_and_diffusion_defaults

    args = model_and_diffusion_defaults()
    args.update(dict(  # official flags for 256x256_diffusion_uncond.pt
        attention_resolutions="32,16,8", class_cond=False, diffusion_steps=1000,
        image_size=256, learn_sigma=True, noise_schedule="linear", num_channels=256,
        num_head_channels=64, num_res_blocks=2, resblock_updown=True,
        use_checkpoint=use_checkpoint, use_fp16=use_fp16, use_scale_shift_norm=True))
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


def tile_starts(n: int, tile: int, overlap: int) -> list[int]:
    """Top-left offsets of overlapping tiles along one side; last tile touches the edge."""
    stride = tile - overlap
    s = list(range(0, max(n - tile, 0) + 1, stride))
    if s[-1] + tile < n:
        s.append(n - tile)
    return s


def tile_apply(x: torch.Tensor, fn, tile: int = 256, overlap: int = 32,
               boxes=None) -> torch.Tensor:
    """Apply fn to overlapping tiles of x (1,3,H,W) and average the overlaps.
    If boxes (N,4: x1,y1,x2,y2 in pixels) are given, only tiles touching a box
    are processed and every other pixel is returned unchanged (saves GPU time).
    Differentiable. Images smaller than a tile are reflect-padded first."""
    _, c, h, w = x.shape
    ph, pw = max(0, tile - h), max(0, tile - w)
    xp = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
    H, W = xp.shape[-2:]

    coords = [(i, j) for i in tile_starts(H, tile, overlap) for j in tile_starts(W, tile, overlap)]
    if boxes is not None:
        b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        coords = [(i, j) for i, j in coords
                  if np.any((b[:, 0] < j + tile) & (b[:, 2] > j) & (b[:, 1] < i + tile) & (b[:, 3] > i))]
        if not coords:
            return x

    tiles = torch.cat([xp[:, :, i:i + tile, j:j + tile] for i, j in coords], dim=0)
    out_tiles = fn(tiles)
    out = torch.zeros_like(xp)
    weight = torch.zeros_like(xp[:, :1])
    for k, (i, j) in enumerate(coords):
        out[:, :, i:i + tile, j:j + tile] = out[:, :, i:i + tile, j:j + tile] + out_tiles[k:k + 1]
        weight[:, :, i:i + tile, j:j + tile] = weight[:, :, i:i + tile, j:j + tile] + 1
    out = torch.where(weight > 0, out / weight.clamp(min=1), xp)  # untouched pixels keep their value
    return out[:, :, :h, :w]


class FastPurifier:
    """Callable used by eot_pgd: x (1,3,H,W) in [0,1] -> purified x in [0,1]."""

    def __init__(self, model, t_star: float, n_steps: int, tile=256, overlap=32):
        self.model, self.t_star, self.n_steps = model, t_star, n_steps
        self.tile, self.overlap = tile, overlap
        self.abar = linear_alphas_cumprod(next(model.parameters()).device)

    def _step(self, x, t):
        """One UNet pass. When gradients are needed, recompute it in the backward pass
        instead of storing it, so memory does not grow with the number of steps."""
        if torch.is_grad_enabled():
            return torch_checkpoint(self.model, x, t, use_reentrant=False)
        return self.model(x, t)

    def __call__(self, x01: torch.Tensor, boxes=None) -> torch.Tensor:
        fn = lambda tiles: ddim_purify_tiles(self._step, tiles, self.t_star, self.n_steps, self.abar)
        y = tile_apply(x01 * 2 - 1, fn, self.tile, self.overlap, boxes)
        return ((y + 1) / 2).clamp(0, 1)
