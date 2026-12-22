"""CPU test for the Direct3D-V3 cascade orchestration (milestone M5's ``solve`` heart).

Runs the real control flow — voxelization -> (stub) DINOv3 -> a real tiny ``SparseDiT``
sampled by ``sample_x0`` -> real sparse marching cubes — for one stage, then chains two
stages, and checks the override plumbing. No weights, no CUDA, no ``transformers``: the
image encoder is a fixed-size stub; everything else is the code the adapter actually runs.
"""
import pytest

torch = pytest.importorskip("torch")

from torch import nn

from thenoise.dit.direct3dv3.cascade import CascadeStage, run_cascade
from thenoise.dit.direct3dv3.sparse_dit import SparseDiT

CONTEXT_DIM = 16


class _Centered(nn.Module):
    """A tiny denoiser whose SDF straddles zero, so untrained weights still cut a surface.

    Only the wiring is under test here; a random-init model can predict a field that never
    crosses the marching-cubes threshold, which is a fixture problem, not a cascade one.
    """

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.out_channels = inner.out_channels

    def forward(self, x, index, layout, t, cond, **kwargs):
        out = self.inner(x, index, layout, t, cond, **kwargs)
        return out - out.mean()


def _tiny_denoiser(seed=0):
    torch.manual_seed(seed)
    inner = SparseDiT(
        in_channels=1, hidden_size=64, context_dim=CONTEXT_DIM, depth=3, num_heads=2,
        patch_size=2, decoder_hidden_size=4, num_decoder_blocks=1, window_size=4,
        shift_window=2, time_factor=1.0, qk_norm=True, qkv_bias=False,
    ).eval()
    return _Centered(inner).eval()


def _stage(resolution, denoiser):
    return CascadeStage(
        resolution=resolution, denoiser=denoiser,
        denoiser_kwargs={"patch_size": 2},
        image_size=resolution, mc_threshold=0.0,
        sampling={"steps": 2, "guidance_scale": 1.0, "cfg_interval": (0.0, 1.0),
                  "clamp_range": (-1.0, 1.0)},
    )


def _cube():
    v = torch.tensor([[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5],
                      [-0.5, 0.5, -0.5], [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5],
                      [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]], dtype=torch.float32)
    f = torch.tensor([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                      [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]],
                     dtype=torch.long)
    return v, f


def _encode(pixels, image_size):
    return torch.zeros(1, 5, CONTEXT_DIM)


def test_cascade_single_stage_produces_a_surface():
    verts, faces = _cube()
    out_v, out_f = run_cascade(
        [_stage(8, _tiny_denoiser())],
        encode=_encode, pixels=torch.zeros(1, 3, 8, 8),
        vertices=verts, faces=faces,
        generator=torch.Generator().manual_seed(0),
        resolution=8, max_tokens=4096,
    )
    assert out_v.ndim == 2 and out_v.shape[1] == 3
    assert out_f.ndim == 2 and out_f.shape[1] == 3
    assert out_f.shape[0] > 0
    assert int(out_f.max()) < out_v.shape[0]
    assert bool(torch.isfinite(out_v).all())


def test_cascade_chains_stages():
    verts, faces = _cube()
    seen = []
    out_v, out_f = run_cascade(
        [_stage(8, _tiny_denoiser(1)), _stage(16, _tiny_denoiser(2))],
        encode=_encode, pixels=torch.zeros(1, 3, 16, 16),
        vertices=verts, faces=faces,
        generator=torch.Generator().manual_seed(0),
        resolution=16, max_tokens=8192,
        on_stage=lambda res, steps: seen.append((res, steps)),
    )
    assert seen == [(8, 2), (16, 2)]     # both stages ran, ascending
    assert out_f.shape[0] > 0


def test_cascade_stops_before_higher_stages():
    verts, faces = _cube()
    seen = []
    run_cascade(
        [_stage(8, _tiny_denoiser(1)), _stage(16, _tiny_denoiser(2))],
        encode=_encode, pixels=torch.zeros(1, 3, 8, 8),
        vertices=verts, faces=faces,
        generator=torch.Generator().manual_seed(0),
        resolution=8, max_tokens=8192,
        on_stage=lambda res, steps: seen.append(res),
    )
    assert seen == [8]                    # 16 > requested resolution: never ran


def test_cascade_scalar_step_override_reaches_model():
    verts, faces = _cube()
    seen = []
    run_cascade(
        [_stage(8, _tiny_denoiser())],
        encode=_encode, pixels=torch.zeros(1, 3, 8, 8),
        vertices=verts, faces=faces,
        generator=torch.Generator().manual_seed(0),
        resolution=8, max_tokens=4096, steps=3, guidance_scale=1.0,
        on_step=lambda res, done, total: seen.append(total),
    )
    assert set(seen) == {3}               # sample_x0 walked 3 steps, not the default 2


def test_cascade_rejects_unreachable_resolution():
    verts, faces = _cube()
    with pytest.raises(ValueError):
        run_cascade(
            [_stage(8, _tiny_denoiser())], encode=_encode, pixels=torch.zeros(1, 3, 8, 8),
            vertices=verts, faces=faces, generator=torch.Generator().manual_seed(0),
            resolution=1024, max_tokens=4096,
        )
