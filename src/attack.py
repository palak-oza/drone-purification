"""PGD attacks that make the detector miss people. Only pixels change.

pgd_vanish : standard (non-adaptive) attack on the detector alone.
eot_pgd    : adaptive attack through a randomised purifier (Expectation over
             Transformation): average the gradient over several purification runs.
"""
from typing import Callable

import torch


def vanish_loss(scores: torch.Tensor, floor: float) -> torch.Tensor:
    """Sum of person scores above `floor`. Minimising it hides people."""
    return (scores * (scores > floor)).sum()


def pgd_vanish(score_fn: Callable, x: torch.Tensor, eps: float, alpha: float,
               steps: int, floor: float = 0.05) -> torch.Tensor:
    """x: (1,3,H,W) in [0,1]. score_fn(x) -> person scores. Returns adversarial x."""
    x0 = x.detach()
    delta = torch.zeros_like(x0, requires_grad=True)
    for _ in range(steps):
        loss = vanish_loss(score_fn((x0 + delta).clamp(0, 1)), floor)
        grad, = torch.autograd.grad(loss, delta)
        with torch.no_grad():
            delta -= alpha * grad.sign()          # step down the loss
            delta.clamp_(-eps, eps)               # stay inside the L-inf ball
            delta.copy_((x0 + delta).clamp(0, 1) - x0)  # keep a valid image
    return (x0 + delta).detach().clamp(0, 1)


def eot_pgd(score_fn: Callable, purify_fn: Callable, x: torch.Tensor, eps: float,
            alpha: float, steps: int, n_samples: int, floor: float = 0.05) -> torch.Tensor:
    """Adaptive attack: gradients flow through purify_fn (random each call)."""
    x0 = x.detach()
    delta = torch.zeros_like(x0, requires_grad=True)
    for _ in range(steps):
        grad_sum = torch.zeros_like(x0)
        for _ in range(n_samples):
            purified = purify_fn((x0 + delta).clamp(0, 1))
            loss = vanish_loss(score_fn(purified), floor)
            grad, = torch.autograd.grad(loss, delta)
            grad_sum += grad
        with torch.no_grad():
            delta -= alpha * grad_sum.sign()
            delta.clamp_(-eps, eps)
            delta.copy_((x0 + delta).clamp(0, 1) - x0)
    return (x0 + delta).detach().clamp(0, 1)
