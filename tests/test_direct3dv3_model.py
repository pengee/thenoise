"""End-to-end CPU smoke test for the ported SparseDiT + sampler (milestone M5 core).

Builds a tiny SparseDiT with the real code path (split-window self-attention, 3-D
RoPE, cross-attention, pixel-attention decoder) and one consistency sample step,
all through the portable flash_attn shim. No weights, no CUDA: this proves the
ported model runs and produces a clamped SDF of the right shape.
"""
import torch

from thenoise.dit.direct3dv3.sampler import sample_x0
from thenoise.dit.direct3dv3.sparse_dit import SparseDiT

# Small but valid geometry: head_dim 32 (<=128, %8==0), even heads (split-window),
# one skip connection (depth 3), tiny decoder.
CONFIG = dict(
    in_channels=1,
    hidden_size=64,
    context_dim=16,
    depth=3,
    num_heads=2,
    patch_size=2,
    decoder_hidden_size=4,
    num_decoder_blocks=1,
    window_size=4,
    shift_window=2,
    time_factor=1.0,
    qk_norm=True,
    qkv_bias=False,
)


def _coords(n=24, extent=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    xyz = torch.randint(0, extent, (n, 3), generator=g)
    batch = torch.zeros(n, 1, dtype=torch.long)
    return torch.cat((batch, xyz), dim=1)


def test_sparse_dit_forward_shape_and_range():
    torch.manual_seed(0)
    model = SparseDiT(**CONFIG).eval()
    index = _coords()
    n = index.shape[0]
    x = torch.randn(n, CONFIG["in_channels"] * CONFIG["patch_size"] ** 3)
    t = torch.tensor([0.5])
    cond = torch.randn(1, 5, CONFIG["context_dim"])
    layout = [slice(0, n)]

    with torch.no_grad():
        sdf = model(x, index, layout, t, cond)

    assert sdf.shape == (n, CONFIG["patch_size"] ** 3)
    assert bool(torch.isfinite(sdf).all())
    assert bool((sdf >= -1.0).all() and (sdf <= 1.0).all()), "output must be clamped to [-1, 1]"


def test_consistency_sample_step_runs():
    torch.manual_seed(1)
    model = SparseDiT(**CONFIG).eval()
    index = _coords(n=16)
    gen = torch.Generator().manual_seed(3)
    seen = []

    with torch.no_grad():
        out = sample_x0(
            model, index, cond=torch.randn(1, 5, CONFIG["context_dim"]), generator=gen,
            patch_size=CONFIG["patch_size"], steps=2, guidance_scale=4.0,
            cfg_interval=(0.1, 0.9), resolution=CONFIG["patch_size"],
            on_sampling_step=lambda stage, done, total: seen.append((stage, done, total)),
        )
    assert out.shape == (index.shape[0], CONFIG["patch_size"] ** 3 * model.out_channels)
    assert bool(torch.isfinite(out).all())
    assert seen == [(CONFIG["patch_size"], 1, 2), (CONFIG["patch_size"], 2, 2)]


def test_camera_head_forward():
    cfg = dict(CONFIG, cam_channels=4)
    torch.manual_seed(2)
    model = SparseDiT(**cfg).eval()
    index = _coords(n=12)
    n = index.shape[0]
    x = torch.randn(n, cfg["in_channels"] * cfg["patch_size"] ** 3)
    t = torch.tensor([0.2])
    cond = torch.randn(1, 5, cfg["context_dim"])
    with torch.no_grad():
        sdf, cam = model(x, index, [slice(0, n)], t, cond, return_camera=True)
    assert sdf.shape == (n, cfg["patch_size"] ** 3)
    assert cam.shape == (1, cfg["cam_channels"])
    assert bool(torch.isfinite(cam).all())
