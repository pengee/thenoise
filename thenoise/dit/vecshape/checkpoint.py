"""Load VecShape stages from their ``config.json`` + ``model.safetensors``.

Port of ``vecshape/models/checkpoint.py`` in the style of
:mod:`thenoise.dit.direct3dv3.checkpoint`: build the model on the meta device from
the stage config, then assign the safetensors at the requested dtype. Upstream
loaded at FP32 and half-cast its linears for autocast; TheNoise runs the modules at
their served dtype with no autocast, so every weight — normalisation included —
arrives at that one dtype (a mixed load would refuse the first half-precision
forward). A ``model.`` wrapper on an otherwise bare file is tolerated.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open


def read_config(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_model(model_type, config, path, dtype: torch.dtype = torch.float32):
    """``model_type(**config)`` built on meta, filled from ``path`` at ``dtype``."""
    with torch.device("meta"):
        model = model_type(**config)
    keys = model.state_dict().keys()
    with safe_open(str(path), framework="pt", device="cpu") as archive:
        names = set(archive.keys())
        prefix = ""
        if names != set(keys):
            for candidate in ("", "model.", "model.model."):
                if all(candidate + key in names for key in keys):
                    prefix = candidate
                    break
            else:
                raise ValueError(
                    f"Checkpoint {path} does not match the configured {model_type.__name__} parameters.")
            # A wrapped file can still carry extra tensors beside the prefix; the
            # assignment below only ever reads the model's own keys.
        tensors = {key: archive.get_tensor(prefix + key).to(dtype=dtype) for key in keys}
    model.load_state_dict(tensors, assign=True, strict=True)
    return model.eval().requires_grad_(False)


__all__ = ["load_model", "read_config"]
