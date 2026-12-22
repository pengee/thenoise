"""Geometry and identifiers for Direct3D-V3 stages, read from their ``config.json``.

Unlike the single-file TheNoise models, a Direct3D-V3 stage is a *directory* in the HF
repo (``shape_transformers_512/config.json`` + ``model.safetensors``). The stage config
carries the whole ``SparseDiT`` constructor as its ``denoiser`` block and the sampling
ladder as its ``sampling`` block, so geometry comes from the JSON, not from tensor-name
archaeology. :data:`STAGE_SIGNATURE` still lets a safetensors header be claimed as a
Direct3D-V3 denoiser when there is no JSON beside it.

Nothing here imports ``torch``: this module has to run before a stage is built.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from thenoise.utils.safetensors import Signature

#: The cascade, small to large. A run stops at the requested output resolution.
RESOLUTIONS: tuple[int, ...] = (512, 1024, 1536)

DEFAULT_MODEL_ID = "wushuang98/Direct3D-V3-1.1"
DEFAULT_IMAGE_ENCODER_ID = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
DEFAULT_BIREFNET_ID = "ZhengPeng7/BiRefNet"
DEFAULT_VECSHAPE_MODEL_ID = "wushuang98/VecShape"

#: Upstream's per-stage token ceiling; over it, ``mesh_patches`` shrinks the mesh.
DEFAULT_MAX_TOKENS = 180_000

#: A denoiser's own weights, minus any ``model.`` wrapper the loader already stripped.
STAGE_SIGNATURE = Signature(
    "Direct3D-V3 SparseDiT",
    keys=("x_embedder.weight", "blocks.0.attn2.to_k.weight", "decoder.input_proj.weight"),
)

# Keys the released ``denoiser`` block must supply to build a SparseDiT.
_DENOISER_REQUIRED = (
    "in_channels", "hidden_size", "context_dim", "depth", "num_heads", "patch_size",
    "decoder_hidden_size", "num_decoder_blocks", "window_size", "shift_window",
    "time_factor", "qk_norm", "qkv_bias",
)


@dataclass(frozen=True)
class SparseDiTStage:
    """One cascade stage: the denoiser's build kwargs and its sampling defaults."""

    resolution: int
    image_size: int
    mc_threshold: float
    denoiser: Mapping[str, Any]
    sampling: Mapping[str, Any]

    @property
    def patch_size(self) -> int:
        return self.denoiser["patch_size"]

    @property
    def steps(self) -> int:
        return self.sampling["steps"]

    @property
    def guidance_scale(self) -> float:
        return self.sampling["guidance_scale"]

    @property
    def cfg_interval(self) -> tuple[float, float]:
        return tuple(self.sampling["cfg_interval"])

    @property
    def clamp_range(self) -> tuple[float, float]:
        return tuple(self.sampling.get("clamp_range", (-1.0, 1.0)))


def stage_from_config(config: Mapping[str, Any], *, resolution: int | None = None) -> SparseDiTStage:
    """Validate a stage ``config.json`` and split it into denoiser + sampling.

    ``resolution`` is checked against the config when both are known, so a mismatched
    folder is refused here rather than at the first forward.
    """
    declared = config.get("resolution")
    if resolution is not None and declared is not None and declared != resolution:
        raise ValueError(f"expected the {resolution} stage config, got resolution={declared}")
    if declared is None:
        raise ValueError("stage config has no 'resolution'")
    denoiser = config.get("denoiser")
    if not isinstance(denoiser, Mapping):
        raise ValueError("stage config has no 'denoiser' block")
    missing = [key for key in _DENOISER_REQUIRED if key not in denoiser]
    if missing:
        raise ValueError(f"stage denoiser config is missing {', '.join(missing)}")
    heads = denoiser["num_heads"]
    if heads % 2:
        raise ValueError("split-window attention needs an even num_heads")
    if denoiser["hidden_size"] % heads:
        raise ValueError("hidden_size is not a whole number of heads")
    sampling = config.get("sampling", {})
    return SparseDiTStage(
        resolution=declared,
        image_size=config.get("image_size", declared),
        mc_threshold=float(config.get("mc_threshold", 0.0)),
        denoiser=dict(denoiser),
        sampling=dict(sampling),
    )


def stage_folder(resolution: int) -> str:
    """The HF repo subfolder holding a stage's config and weights."""
    if resolution not in RESOLUTIONS:
        raise ValueError(f"resolution must be one of {RESOLUTIONS}")
    return f"shape_transformers_{resolution}"


@dataclass(frozen=True)
class ModelDirectory:
    """What a downloaded Direct3D-V3 repo directory says about itself."""

    stages: tuple[SparseDiTStage, ...]
    image_encoder: str | None      # an HF model id, or a path/subfolder under ``root``
    inference_dtype: str | None    # ``float16`` or ``bfloat16`` if the index names one


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _image_encoder_id(index: Mapping[str, Any], root: Path) -> str | None:
    """The DINOv3 id from the model index, following the old two-file layout if needed."""
    if "image_encoder" in index:
        model = index["image_encoder"]
    elif "image_encoder_config" in index:
        inner = _read_json(root / index["image_encoder_config"])
        model = inner["image_encoder"]["model_name_or_path"]
    else:
        return None
    if str(model).startswith("./"):
        return str((root / str(model)[2:]).resolve())
    return str(model)


#: The released 1.1 stage configs, so ``models download`` needs only the three safetensors
#: (the store fetches safetensors, not ``config.json``). An on-disk ``config.json`` beside a
#: stage weight always wins, so a full-repo download with a newer config is read from disk.
DEFAULT_STAGE_CONFIGS: dict[int, dict] = {
    512: {
        "resolution": 512, "mc_threshold": 0.1, "image_size": 512,
        "denoiser": {"in_channels": 1, "hidden_size": 1536, "context_dim": 5120, "depth": 22,
                     "num_heads": 16, "patch_size": 8, "decoder_hidden_size": 4,
                     "num_decoder_blocks": 2, "qk_norm": True, "qkv_bias": False,
                     "window_size": 32, "shift_window": 16, "time_factor": 1000.0},
        "sampling": {"clamp_range": [-1.0, 1.0], "steps": 15, "guidance_scale": 4.0,
                     "cfg_interval": [0.1, 0.9]},
    },
    1024: {
        "resolution": 1024, "mc_threshold": 0.0, "image_size": 1024,
        "denoiser": {"in_channels": 1, "hidden_size": 1536, "context_dim": 5120, "depth": 22,
                     "num_heads": 16, "patch_size": 8, "decoder_hidden_size": 4,
                     "num_decoder_blocks": 2, "qk_norm": True, "qkv_bias": False,
                     "window_size": 64, "shift_window": 32, "time_factor": 1000.0},
        "sampling": {"clamp_range": [-1.0, 1.0], "steps": 15, "guidance_scale": 4.0,
                     "cfg_interval": [0.1, 0.9]},
    },
    1536: {
        "resolution": 1536, "mc_threshold": 0.0, "image_size": 1536,
        "denoiser": {"in_channels": 1, "hidden_size": 1536, "context_dim": 5120, "depth": 22,
                     "num_heads": 16, "patch_size": 8, "decoder_hidden_size": 4,
                     "num_decoder_blocks": 2, "qk_norm": True, "qkv_bias": False,
                     "window_size": 96, "shift_window": 48, "time_factor": 1000.0},
        "sampling": {"clamp_range": [-1.0, 1.0], "steps": 15, "guidance_scale": 4.0,
                     "cfg_interval": [0.1, 0.9]},
    },
}

#: Which recipe role names which stage; ``main`` doubles as the detection file and 512.
ROLE_RESOLUTION: dict[str, int] = {"main": 512, "shape_512": 512,
                                   "shape_1024": 1024, "shape_1536": 1536}


def _stage_from_weight(resolution: int, weight: Path) -> SparseDiTStage:
    config = weight.parent / "config.json"
    raw = _read_json(config) if config.is_file() else DEFAULT_STAGE_CONFIGS.get(resolution)
    if raw is None:
        raise ValueError(f"no config for Direct3D-V3 stage {resolution}")
    return stage_from_config(raw, resolution=resolution)


def resolve_stages(paths: Mapping[str, str], *,
                   root: str | Path | None = None) -> list[tuple[SparseDiTStage, Path]]:
    """Map role→safetensors into ``[(stage, weight)]`` ascending by resolution.

    A recipe names the stages it fetched (``main``=512, ``shape_1024``, ``shape_1536``);
    with one weight and no roles, a full-repo download is scanned beside it. Each stage's
    config comes from ``config.json`` beside its weight, else the embedded 1.1 table — so
    the store's safetensors-only fetch is enough to load the cascade.
    """
    weights: dict[int, Path] = {}
    for role, resolution in ROLE_RESOLUTION.items():
        given = paths.get(role)
        if given:
            weights.setdefault(resolution, Path(given).expanduser())
    if not weights and root is not None:
        root = Path(root).expanduser()
        for resolution in RESOLUTIONS:
            candidate = root / stage_folder(resolution) / "model.safetensors"
            if candidate.is_file():
                weights[resolution] = candidate
    if not weights:
        raise ValueError("no Direct3D-V3 stage weight was given")
    return [(_stage_from_weight(resolution, weights[resolution]), weights[resolution])
            for resolution in sorted(weights)]


def resolve_directory(root: str | Path) -> ModelDirectory:
    """Parse a Direct3D-V3 model directory: every stage config plus the model index.

    A stage is present when ``shape_transformers_<res>/config.json`` exists, so a
    single-stage download resolves to one stage. The image-encoder id and inference
    dtype come from ``model_index.json`` (older releases point at a separate config).
    """
    root = Path(root).expanduser()
    index_path = root / "config.json"
    index: dict = {}
    if index_path.is_file():
        index = _read_json(index_path)
        if "model_index" in index:
            index = {**index, **_read_json(root / index["model_index"])}
    elif (root / "model_index.json").is_file():
        index = _read_json(root / "model_index.json")

    stages = []
    for resolution in RESOLUTIONS:
        config = root / stage_folder(resolution) / "config.json"
        if config.is_file():
            stages.append(stage_from_config(_read_json(config), resolution=resolution))
    if not stages:
        raise ValueError(f"{root} holds no Direct3D-V3 stage (shape_transformers_*/config.json)")
    return ModelDirectory(
        stages=tuple(stages),
        image_encoder=_image_encoder_id(index, root),
        inference_dtype=index.get("inference_dtype"),
    )


__all__ = [
    "DEFAULT_BIREFNET_ID",
    "DEFAULT_IMAGE_ENCODER_ID",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_MODEL_ID",
    "DEFAULT_STAGE_CONFIGS",
    "DEFAULT_VECSHAPE_MODEL_ID",
    "RESOLUTIONS",
    "ROLE_RESOLUTION",
    "STAGE_SIGNATURE",
    "ModelDirectory",
    "SparseDiTStage",
    "resolve_directory",
    "resolve_stages",
    "stage_folder",
    "stage_from_config",
]
