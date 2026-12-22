"""Checkpoint loader round-trip test (milestone M5/M6 support).

Saves a tiny randomly-initialised SparseDiT to safetensors and reloads it through
``load_denoiser`` — checking exact weight equality, dtype application, and the
wrapped-prefix path — without any real weights.
"""
import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from thenoise.dit.direct3dv3.checkpoint import load_denoiser
from thenoise.dit.direct3dv3.sparse_dit import SparseDiT

CONFIG = dict(
    in_channels=1, hidden_size=32, context_dim=8, depth=2, num_heads=2, patch_size=2,
    decoder_hidden_size=4, num_decoder_blocks=1, window_size=4, shift_window=2,
    time_factor=1.0, qk_norm=False, qkv_bias=True,
)


def test_load_denoiser_roundtrip(tmp_path):
    src = SparseDiT(**CONFIG).eval()
    path = tmp_path / "model.safetensors"
    safetensors_torch.save_file({k: v.contiguous() for k, v in src.state_dict().items()}, str(path))

    loaded = load_denoiser(str(path), CONFIG, dtype=torch.bfloat16)

    dst = loaded.state_dict()
    assert set(dst.keys()) == set(src.state_dict().keys())
    for key, want in src.state_dict().items():
        got = dst[key]
        assert got.dtype == torch.bfloat16
        # load_denoiser casts to the requested dtype; compare against that cast exactly.
        assert torch.equal(got, want.to(torch.bfloat16))


def test_load_denoiser_accepts_wrapped_prefix(tmp_path):
    src = SparseDiT(**CONFIG).eval()
    wrapped = {"model." + k: v.contiguous() for k, v in src.state_dict().items()}
    path = tmp_path / "wrapped.safetensors"
    safetensors_torch.save_file(wrapped, str(path))

    loaded = load_denoiser(str(path), CONFIG, dtype=torch.float32, allow_wrapped=True)
    assert torch.allclose(loaded.state_dict()["x_embedder.weight"], src.state_dict()["x_embedder.weight"])


def test_load_denoiser_rejects_mismatch(tmp_path):
    src = SparseDiT(**CONFIG).eval()
    bad = {("nope." + k): v for k, v in src.state_dict().items()}
    path = tmp_path / "bad.safetensors"
    safetensors_torch.save_file(bad, str(path))
    with pytest.raises(ValueError):
        load_denoiser(str(path), CONFIG, dtype=torch.float32)
