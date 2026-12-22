"""The Direct3D-V3 cascade: the orchestration the adapter's ``solve`` drives.

Kept as a free function over plain callables and tensors (no TheNoise medium, no
residency, no ``transformers``) so it runs and is tested anywhere: each stage is

    coarse mesh -> mesh_patches -> DINOv3 context -> sample_x0 -> sparse_mc_infer

and its surface becomes the next stage's coarse mesh, until the requested output
resolution is reached. The adapter supplies the ``encode`` callable (the DINOv3 tower,
with its device moves and autocast) and the resident stage denoisers; everything here
is the fixed control flow ported from upstream ``Direct3DV3Pipeline.__call__`` /
``_generate_stage``.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

import torch

from .sampler import sample_x0
from .sparse_mc import sparse_mc_infer
from .voxelization import mesh_patches

#: A no-op autocast for a caller (or a CPU test) that runs without mixed precision.
_NO_AUTOCAST = nullcontext


@dataclass(frozen=True)
class CascadeStage:
    """One resident denoiser plus the stage config that sizes and samples it."""

    resolution: int
    denoiser: object
    denoiser_kwargs: dict          # SparseDiT build kwargs (for patch_size / out_channels)
    image_size: int
    mc_threshold: float
    sampling: dict                 # steps, guidance_scale, cfg_interval, clamp_range

    @property
    def patch_size(self) -> int:
        return self.denoiser_kwargs["patch_size"]


def _overrides(value) -> dict:
    """A scalar or a ``{resolution: value}`` map, keyed by resolution, like upstream."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    return None if value is None else {"*": value}


def _pick(overrides: dict, resolution: int, default):
    if resolution in overrides:
        return overrides[resolution]
    return overrides["*"] if "*" in overrides else default


def run_cascade(
    stages: Iterable[CascadeStage],
    *,
    encode: Callable[[torch.Tensor, int], torch.Tensor],
    pixels: torch.Tensor,
    vertices: torch.Tensor,
    faces: torch.Tensor,
    generator: torch.Generator,
    resolution: int,
    max_tokens: int,
    steps=None,
    guidance_scale=None,
    clamp_range=None,
    mc_threshold: Optional[float] = None,
    autocast: Optional[Callable[[], object]] = None,
    on_stage=None,
    on_step=None,
    cancel=None,
):
    """Refine ``vertices``/``faces`` through every stage up to ``resolution``.

    ``stages`` must ascend by resolution and cover the requested one. ``encode`` maps the
    prepared reference ``pixels`` and a stage's ``image_size`` to a cross-attention
    context ``[1, tokens, context_dim]``. ``on_step(stage, done, total)`` reports diffusion
    progress; ``cancel`` is checked before each stage. Returns ``(vertices, faces)`` of the
    final stage's surface, on the denoisers' device.
    """
    ordered = sorted(stages, key=lambda one: one.resolution)
    if not ordered:
        raise ValueError("the cascade has no stages")
    if resolution not in [one.resolution for one in ordered]:
        raise ValueError(f"no stage produces resolution {resolution}")
    autocast = autocast or _NO_AUTOCAST
    step_over, guidance_over, clamp_over = _overrides(steps), _overrides(guidance_scale), _overrides(clamp_range)

    for stage in ordered:
        if stage.resolution > resolution:
            break
        if cancel is not None:
            cancel()
        patch_size = stage.patch_size
        coords = mesh_patches(vertices, faces, stage.resolution, patch_size, max_tokens)

        with autocast():
            context = encode(pixels, stage.image_size)

        sampling = dict(stage.sampling)
        sampling["steps"] = int(_pick(step_over, stage.resolution, sampling["steps"]))
        sampling["guidance_scale"] = float(
            _pick(guidance_over, stage.resolution, sampling["guidance_scale"]))
        if clamp_over:
            sampling["clamp_range"] = _pick(clamp_over, stage.resolution, sampling["clamp_range"])
        threshold = stage.mc_threshold if mc_threshold is None else mc_threshold

        if on_stage is not None:
            on_stage(stage.resolution, sampling["steps"])

        with autocast():
            sdf = sample_x0(
                stage.denoiser, coords.int(), context, generator,
                patch_size=patch_size, resolution=stage.resolution,
                on_sampling_step=on_step, **sampling,
            )
        vertices, faces = sparse_mc_infer(
            sdf.float(), coords[:, 1:], stage.resolution, patch_size, mc_threshold=threshold
        )
    return vertices, faces


__all__ = ["CascadeStage", "run_cascade"]
