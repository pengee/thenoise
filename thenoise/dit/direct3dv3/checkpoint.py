"""Load a Direct3D-V3 stage denoiser from its ``config.json`` + ``model.safetensors``.

Port of ``direct3d/models/checkpoint.py``. Each cascade stage ships a
``config.json`` (the ``denoiser`` block is the ``SparseDiT`` kwargs) and an FP32
``model.safetensors``; ``load_denoiser`` builds the model on the meta device from
the config and assigns the weights at the requested dtype. It also tolerates the
``model.`` / ``model.model.`` prefixes a wrapped single-file checkpoint may carry.
"""
from __future__ import annotations

import torch
from safetensors import safe_open

from .sparse_dit import SparseDiT


def load_denoiser(path, config, dtype, *, allow_wrapped=False):
    with torch.device("meta"):
        model = SparseDiT(**config)
    keys = model.state_dict().keys()
    with safe_open(path, framework="pt", device="cpu") as archive:
        names = set(archive.keys())
        prefix = ""
        if names != set(keys):
            prefixes = ("", "model.", "model.model.") if allow_wrapped else ()
            for candidate in prefixes:
                if all(candidate + key in names for key in keys):
                    prefix = candidate
                    break
            else:
                raise ValueError(f"Checkpoint {path} does not match the configured SparseDiT parameters.")
        tensors = {key: archive.get_tensor(prefix + key).to(dtype=dtype) for key in keys}
    model.load_state_dict(tensors, assign=True, strict=True)
    return model.eval()


__all__ = ["load_denoiser"]
