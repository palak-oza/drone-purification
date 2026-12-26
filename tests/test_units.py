"""Fast checks that need no data, no GPU and no downloaded models.
Run:  python tests/test_units.py
"""
import inspect
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from src.attack import eot_pgd, pgd_vanish
from src.data import load_rgb, save_rgb, size_bucket, to_tensor, to_uint8
from src.config import check_settings
from src.metrics import iou_matrix, match_gt, summarise
from src.data import build_eval_set, read_person_boxes
from src import purify as purify_mod
from src.ndft import load_altitude_map, parse_altitude
from src.purify_fast import (FastPurifier, ddim_purify_tiles, import_guided_diffusion, linear_alphas_cumprod,
                             tile_apply)
from src.sweep import run_sweep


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


def test_visdrone_parsing(tmp_path):
    tmp = tmp_path
    import cv2
    (tmp / "annotations").mkdir(parents=True, exist_ok=True)
    (tmp / "images").mkdir(exist_ok=True)
    # pedestrian (kept), car (dropped), ignored-score person (dropped), people (kept)
    (tmp / "annotations" / "a.txt").write_text(
        "10,20,5,12,1,1,0,0\n100,100,40,20,1,4,0,0\n5,5,8,8,0,1,0,0\n50,60,10,40,1,2,0,1\n")
    cv2.imwrite(str(tmp / "images" / "a.jpg"), np.zeros((200, 300, 3), np.uint8))
    boxes = read_person_boxes(tmp / "annotations" / "a.txt")
    assert boxes.tolist() == [[10, 20, 15, 32], [50, 60, 60, 100]]
    df = build_eval_set(tmp, {"a": "high"}, {"high": 1}, seed=0, edges=(16, 32))
    assert set(df["altitude"]) == {"high"}
    assert df["bucket"].tolist() == ["small", "large"]


def test_save_is_lossless(tmp_path):
    img = (np.random.default_rng(0).random((40, 50, 3)) * 255).astype(np.uint8)
    save_rgb(tmp_path / "new" / "a.png", img)
    assert np.array_equal(load_rgb(tmp_path / "new" / "a.png"), img)


def test_uint8_roundtrip():
    img = (np.random.rand(20, 30, 3) * 255).astype(np.uint8)
    assert np.array_equal(to_uint8(to_tensor(img, "cpu")), img)


class PullToGrey(torch.nn.Module):
    """Fake diffusion UNet; records batch sizes."""
    batches = []

    def forward(self, x, t):
        self.batches.append(len(x))
        return torch.cat([x * 0.5, x], 1)


def _with_fake_model(fn):
    real = purify_mod._load
    pur = dict(ddim_steps=3, batch_size=4, tile=256, overlap=32)
    PullToGrey.batches = []
    purify_mod._load = lambda: (PullToGrey(), linear_alphas_cumprod("cpu"), pur, "cpu")
    try:
        return fn()
    finally:
        purify_mod._load = real


def test_purify():
    img = (np.random.default_rng(0).random((300, 700, 3)) * 255).astype(np.uint8)

    def run():
        torch.manual_seed(5)
        expected_next = torch.rand(1)
        torch.manual_seed(5)
        a = purify_mod.purify(img, 0.1, seed=0)
        assert torch.equal(torch.rand(1), expected_next)      # outside randomness undisturbed
        b = purify_mod.purify(img, 0.1, seed=0)
        c = purify_mod.purify(img, 0.1, seed=1)
        assert a.shape == img.shape and a.dtype == np.uint8
        assert np.array_equal(a, b) and not np.array_equal(a, c)
        assert max(PullToGrey.batches) <= 4
        one = purify_mod.purify(img, 0.1, seed=0, boxes=np.array([[5, 5, 15, 25]]))
        assert np.array_equal(one[:, 300:], img[:, 300:])     # tiles without people untouched
        assert not np.array_equal(one[:200, :200], img[:200, :200])
    _with_fake_model(run)


def test_frozen_unet_gradients():
    """EOT needs gradients through the real UNet code while its weights are frozen."""
    repo = Path(__file__).resolve().parents[1] / "third_party" / "guided-diffusion"
    if not repo.exists():
        print("   (skipped: guided-diffusion not downloaded)")
        return
    unet = import_guided_diffusion(str(repo))
    for use_checkpoint in (False, True):
        net = unet.UNetModel(image_size=32, in_channels=3, model_channels=32, out_channels=6,
                             num_res_blocks=1, attention_resolutions=(2,), channel_mult=(1, 2),
                             num_head_channels=32, use_checkpoint=use_checkpoint).eval()
        for name, prm in net.named_parameters():
            torch.nn.init.normal_(prm, std=0.05)              # some layers start at zero
            prm.requires_grad_(False)
        x = (torch.rand(1, 3, 32, 32) * 2 - 1).requires_grad_(True)
        out = ddim_purify_tiles(net, x, 0.1, 2, linear_alphas_cumprod("cpu"))
        grad, = torch.autograd.grad(out.sum(), x)
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_fast_purifier_checkpointing_keeps_gradients():
    torch.manual_seed(0)
    net = torch.nn.Conv2d(3, 6, 3, padding=1).requires_grad_(False)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, x, t):
            return torch.tanh(self.net(x))

    x = torch.rand(1, 3, 40, 40, requires_grad=True)
    pur = FastPurifier(Net(), 0.1, 4, tile=32, overlap=8)
    torch.manual_seed(1)
    saved, = torch.autograd.grad(pur(x).square().sum(), x)
    pur._step = pur.model                                      # same maths, nothing recomputed
    torch.manual_seed(1)
    plain, = torch.autograd.grad(pur(x).square().sum(), x)
    assert torch.allclose(saved, plain, atol=1e-6) and plain.abs().sum() > 0


def test_check_settings(tmp_path):
    out = tmp_path / "run"
    check_settings(out, dict(eps=0.03, steps=20))
    check_settings(out, dict(eps=0.03, steps=20))             # same settings: may resume
    try:
        check_settings(out, dict(eps=0.03, steps=10))
    except RuntimeError as e:
        assert "steps" in str(e)
    else:
        raise AssertionError("changed settings were accepted")


def test_altitude_labels(tmp_path):
    assert parse_altitude("1,0,1,0,0,1,0,0,0\n") == "low"
    assert parse_altitude("0,1,0,1,0,0,0,0,1") == "medium"
    assert parse_altitude("1,0,0,0,1,0,0,1,0") == "high"
    for broken in ("", "1,0,", "1,0,0,0,0,0,1", "1,0,1,1,0,1,0,0,0"):   # cut short / two altitudes
        assert parse_altitude(broken) is None
    (tmp_path / "a.txt").write_text("1,0,0,0,1,0,0,1,0")
    (tmp_path / "b.txt").write_text("1,0,")
    assert load_altitude_map(tmp_path, ["a", "b", "c"]) == {"a": "high"}


def test_combined_table():
    df = pd.DataFrame(dict(bucket=["small", "small", "large"], altitude=["high", "low", "low"],
                           found=[False, True, True]))
    t = summarise(df, by=("bucket", "altitude")).set_index("group")
    assert t.loc["small / high", "recall"] == 0 and t.loc["small / low", "recall"] == 1
    assert t.loc["all", "n"] == 3
    assert " x " not in "".join(summarise(df.assign(altitude=None), by=("bucket", "altitude"))["by"])


def test_sweep_and_resume(tmp_path):
    class FakeDetector:
        calls = 0

        def predict(self, img):                                # one hit, one false detection
            FakeDetector.calls += 1
            return np.array([[0, 0, 10, 20, 0.9], [50, 50, 60, 70, 0.8]], np.float32)

    boxes = pd.DataFrame(dict(image=["a", "b"], x1=0.0, y1=0.0, x2=10.0, y2=20.0,
                              height=20.0, bucket="medium", altitude=None))
    cfg = dict(detector={}, matching=dict(small_px=16, iou_small=0.3, iou_default=0.5),
               purify=dict(t_stars=[0.05, 0.10], person_tiles_only=True))
    args = (FakeDetector(), boxes, lambda n: np.zeros((80, 80, 3), np.uint8),
            purify_mod.identity_purify, cfg, tmp_path / "sweep", "test", "recall.csv")
    first = run_sweep(*args)
    assert FakeDetector.calls == 4 and (first["recall"] == 1).all()
    assert (first["unmatched_per_image"] == 1).all()
    second = run_sweep(*args)                                  # finished levels are reused
    assert FakeDetector.calls == 4 and second["recall"].equals(first["recall"])


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        if inspect.signature(t).parameters:                    # test wants a temporary folder
            with tempfile.TemporaryDirectory() as tmp_dir:
                t(Path(tmp_dir))
        else:
            t()
        print("ok ", t.__name__)
    print(f"all {len(tests)} tests passed")
