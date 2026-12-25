"""Fast checks that need no data, no GPU and no downloaded models.
Run:  python tests/test_units.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.attack import eot_pgd, pgd_vanish
from src.data import size_bucket, to_tensor, to_uint8
from src.metrics import iou_matrix, match_gt
from src.data import build_eval_set, read_person_boxes
from src.purify_fast import ddim_purify_tiles, linear_alphas_cumprod, tile_apply


def test_size_bucket():
    assert size_bucket(10) == "small" and size_bucket(20) == "medium" and size_bucket(40) == "large"


def test_iou_and_matching():
    gt = np.array([[0, 0, 10, 10], [50, 50, 60, 70]], np.float32)
    det = np.array([[1, 1, 10, 10, 0.9]], np.float32)
    assert abs(iou_matrix(gt[:1], det[:, :4])[0, 0] - 0.81) < 1e-4
    assert match_gt(gt, det).tolist() == [True, False]
    # a tiny box with IoU ~0.54 passes the small-box threshold (0.3) but not 0.6
    tiny = np.array([[0, 0, 4, 10]], np.float32)
    shifted = np.array([[0, 3, 4, 13, 0.8]], np.float32)
    assert match_gt(tiny, shifted, small_px=16, iou_small=0.3, iou_default=0.6)[0]


def test_tiling_identity():
    for h, w in [(300, 700), (256, 256), (200, 180), (513, 1025)]:
        x = torch.rand(1, 3, h, w)
        y = tile_apply(x, lambda t: t, tile=256, overlap=32)
        assert y.shape == x.shape and torch.allclose(x, y, atol=1e-6), (h, w)


def test_tiling_gradients():
    x = torch.rand(1, 3, 300, 400, requires_grad=True)
    tile_apply(x, lambda t: t * 2, 256, 32).sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, 2.0))


def test_tiling_only_person_tiles():
    x = torch.rand(1, 3, 600, 800)
    boxes = np.array([[10, 10, 20, 30]], np.float32)   # one person near the top-left
    y = tile_apply(x, lambda t: t * 0, 256, 32, boxes)
    assert torch.all(y[:, :, :200, :200] == 0)          # purified region (inside the first tile)
    assert torch.equal(y[:, :, 300:, 300:], x[:, :, 300:, 300:])  # far away: untouched
    assert torch.equal(tile_apply(x, lambda t: t * 0, 256, 32, np.zeros((0, 4))), x)


def test_schedule():
    abar = linear_alphas_cumprod("cpu")
    assert abar.shape == (1000,) and abar[0] > 0.999 and abar[-1] < 1e-3


def test_attacks_reduce_score():
    torch.manual_seed(0)
    w = torch.randn(1, 3, 1, 1)
    score_fn = lambda x: torch.sigmoid((x * w).sum(1).flatten(1) * 5)  # fake detector
    x = torch.rand(1, 3, 32, 32)
    before = score_fn(x).sum().item()
    adv = pgd_vanish(score_fn, x, eps=8 / 255, alpha=1 / 255, steps=10, floor=0.0)
    assert score_fn(adv).sum().item() < before
    assert (adv - x).abs().max() <= 8 / 255 + 1e-6
    noisy = lambda z: (z + 0.01 * torch.randn_like(z)).clamp(0, 1)   # fake random purifier
    adv2 = eot_pgd(score_fn, noisy, x, 8 / 255, 1 / 255, 5, 2, floor=0.0)
    assert score_fn(adv2).sum().item() < before


def test_ddim_shapes():
    class Dummy(torch.nn.Module):          # stands in for the guided-diffusion UNet
        def forward(self, x, t):
            return torch.cat([torch.zeros_like(x), torch.zeros_like(x)], 1)
    tiles = torch.rand(2, 3, 256, 256) * 2 - 1
    out = ddim_purify_tiles(Dummy(), tiles, 0.1, 4, linear_alphas_cumprod("cpu"))
    assert out.shape == tiles.shape and torch.isfinite(out).all()


def test_visdrone_parsing(tmp=Path("/tmp/visdrone_test")):
    import cv2
    (tmp / "annotations").mkdir(parents=True, exist_ok=True)
    (tmp / "images").mkdir(exist_ok=True)
    # pedestrian (kept), car (dropped), ignored-score person (dropped), people (kept)
    (tmp / "annotations" / "a.txt").write_text(
        "10,20,5,12,1,1,0,0\n100,100,40,20,1,4,0,0\n5,5,8,8,0,1,0,0\n50,60,10,40,1,2,0,1\n")
    cv2.imwrite(str(tmp / "images" / "a.jpg"), np.zeros((200, 300, 3), np.uint8))
    boxes = read_person_boxes(tmp / "annotations" / "a.txt")
    assert boxes.tolist() == [[10, 20, 15, 32], [50, 60, 60, 100]]
    df = build_eval_set(tmp, n_images=5, seed=0, edges=(16, 32))
    assert df["bucket"].tolist() == ["small", "large"]


def test_uint8_roundtrip():
    img = (np.random.rand(20, 30, 3) * 255).astype(np.uint8)
    assert np.array_equal(to_uint8(to_tensor(img, "cpu")), img)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"all {len(tests)} tests passed")
