"""Geometry and identifiers for the VecShape stages, read from their ``config.json``s.

Like Direct3D-V3, VecShape ships per-component *directories* in its HF repo
(``dit/config.json`` + ``model.safetensors`` for the VecSetDiT, ``vae_decoder/`` for
the shape VAE's decode half), described by a ``model_index.json`` that also carries
the sampling ladder and the DINOv2 conditioning. Geometry therefore comes from the
JSON rather than tensor-name archaeology; :data:`SHAPE_SIGNATURE` still lets a bare
safetensors header be claimed as a VecShape DiT when no JSON sits beside it.

The released configs are embedded below so a safetensors-only store fetch still
resolves; a ``config.json`` on disk beside a stage always wins, exactly as in
:mod:`thenoise.dit.direct3dv3.keys`.

Nothing here imports ``torch``: this module has to run before a stage is built.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from thenoise.utils.safetensors import Signature

DEFAULT_MODEL_ID = "wushuang98/VecShape"
DEFAULT_DINOV2_ID = "facebook/dinov2-large"

#: The released ``dit/config.json`` (VecSetDiT's own constructor kwargs).
DEFAULT_DIT_CONFIG: dict[str, Any] = {
    "latent_dim": 64, "width": 3072, "context_width": 1024,
    "heads": 24, "depth": 25, "mlp_ratio": 4,
}

#: The released ``vae_decoder/config.json``: the decoder build block, the latent
#: dequantisation, and the nested-lattice mesh defaults.
DEFAULT_DECODER_CONFIG: dict[str, Any] = {
    "architecture": {
        "latent_dim": 64, "width": 1536, "heads": 24, "depth": 20, "mlp_ratio": 4,
        "num_frequencies": 8, "readout_eps": 1e-05, "key_divisor": 3,
        "coarse_stride": 100, "fine_stride": 50,
    },
    "latent_scale": 0.76,
    "latent_shift": 0.0,
    "mesh": {
        "resolution": 512, "min_resolution": 63, "tiles_per_axis": 4,
        "query_budget": 10000, "spatial_bins": 6, "bounds": 1.01,
        "band_width": 0.95, "iso_level": 0.0,
    },
}

#: The released ``model_index.json`` blocks. ``training_timesteps`` cancels out of
#: the model's own time (timesteps * 1000 are divided back before the forward); it
#: is kept because the released loop states it.
DEFAULT_SAMPLING: dict[str, Any] = {
    "num_latents": 4096, "steps": 50, "guidance_scale": 5.0, "training_timesteps": 1000,
}
DEFAULT_CONDITIONING: dict[str, Any] = {
    "model": DEFAULT_DINOV2_ID, "image_size": 518, "canvas_size": 1024,
}

#: The VecSet DiT's own weights, minus any ``model.`` wrapper the loader strips.
#: A decoder file (``transformer.*``/``field.*``) and a Direct3D-V3 stage
#: (``blocks.*``/``decoder.*``) both fail this, so one signature claims one file.
SHAPE_SIGNATURE = Signature(
    "VecShape VecSetDiT",
    keys=("x_embedder.weight", "t_embedder.mlp.2.weight",
          "layers.0.self_attn.query_norm.weight", "layers.0.cross_attn.key.weight",
          "out_proj.weight"),
)

#: Keys the released ``dit/config.json`` must supply to build a VecSetDiT.
_DIT_REQUIRED = ("latent_dim", "width", "context_width", "heads", "depth", "mlp_ratio")


@dataclass(frozen=True)
class VecShapeDiTParams:
    """The VecSet DiT's geometry; ``build_kwargs`` are its constructor verbatim."""

    latent_dim: int
    width: int
    context_width: int
    heads: int
    depth: int
    mlp_ratio: int
    norm_eps: float = 1e-6
    time_period: int = 10000

    @property
    def head_dim(self) -> int:
        return self.width // self.heads

    @property
    def build_kwargs(self) -> dict[str, Any]:
        return {
            "latent_dim": self.latent_dim, "width": self.width,
            "context_width": self.context_width, "heads": self.heads,
            "depth": self.depth, "mlp_ratio": self.mlp_ratio,
            "norm_eps": self.norm_eps, "time_period": self.time_period,
        }


@dataclass(frozen=True)
class VecShapeMeshParams:
    """The nested-lattice defaults the released pipeline cuts its surface with.

    ``tiles_per_axis`` and ``spatial_bins`` are the released tiled sampler's own;
    TheNoise carves with its octree (whose corner lattice and 63-level floor match),
    so ``resolution``/``bounds``/``band_width``/``iso_level``/``query_budget``/
    ``min_resolution`` are the ones the adapter reads.
    """

    resolution: int
    min_resolution: int
    tiles_per_axis: int
    query_budget: int
    spatial_bins: int
    bounds: float
    band_width: float
    iso_level: float


@dataclass(frozen=True)
class VecShapeDecoderParams:
    """The shape VAE's decode half: build block, dequantisation, mesh defaults."""

    latent_dim: int
    width: int
    heads: int
    depth: int
    mlp_ratio: int
    num_frequencies: int
    readout_eps: float
    key_divisor: int
    coarse_stride: int
    fine_stride: int
    latent_scale: float
    latent_shift: float
    mesh: VecShapeMeshParams

    @property
    def build_kwargs(self) -> dict[str, Any]:
        return {
            "latent_dim": self.latent_dim, "width": self.width, "heads": self.heads,
            "depth": self.depth, "mlp_ratio": self.mlp_ratio,
            "num_frequencies": self.num_frequencies, "readout_eps": self.readout_eps,
            "key_divisor": self.key_divisor, "coarse_stride": self.coarse_stride,
            "fine_stride": self.fine_stride,
        }


@dataclass(frozen=True)
class VecShapeSampling:
    """The released sampling defaults."""

    num_latents: int
    steps: int
    guidance_scale: float
    training_timesteps: float = 1000.0


@dataclass(frozen=True)
class VecShapeConditioning:
    """The DINOv2 tower the picture goes through, and the canvas it is fitted to."""

    model: str
    image_size: int
    revision: str | None = None
    canvas_size: int = 1024


@dataclass(frozen=True)
class ModelDirectory:
    """What a VecShape model directory (or a store fetch of it) says about itself."""

    root: Path
    dit: VecShapeDiTParams
    decoder: VecShapeDecoderParams
    sampling: VecShapeSampling
    conditioning: VecShapeConditioning
    #: ``vae_decoder/model.safetensors`` when the directory holds it, else ``None``.
    decoder_weight: Path | None = None


def dit_params(config: Mapping[str, Any]) -> VecShapeDiTParams:
    """Validate a ``dit/config.json`` into the build kwargs of a ``VecSetDiT``."""
    missing = [key for key in _DIT_REQUIRED if key not in config]
    if missing:
        raise ValueError(f"VecShape dit config is missing {', '.join(missing)}")
    params = VecShapeDiTParams(**{key: config[key] for key in _DIT_REQUIRED},
                               **{key: config[key] for key in ("norm_eps", "time_period")
                                  if key in config})
    if params.width % params.heads:
        raise ValueError("width is not a whole number of heads")
    if params.width % 2:
        raise ValueError("VecSetDiT width must be even")
    if params.heads < 1 or params.depth < 1:
        raise ValueError("heads and depth must be positive")
    return params


def decoder_params(config: Mapping[str, Any]) -> VecShapeDecoderParams:
    """Validate a ``vae_decoder/config.json`` (build block + scale/shift + mesh)."""
    architecture = config.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ValueError("VecShape vae_decoder config has no 'architecture' block")
    mesh = {**DEFAULT_DECODER_CONFIG["mesh"], **config.get("mesh", {})}
    params = VecShapeDecoderParams(
        **dict(architecture),
        latent_scale=float(config.get("latent_scale", 1.0)),
        latent_shift=float(config.get("latent_shift", 0.0)),
        mesh=VecShapeMeshParams(**mesh),
    )
    if params.width % params.heads:
        raise ValueError("decoder width is not a whole number of heads")
    if params.latent_scale <= 0.0:
        raise ValueError("latent_scale must be positive")
    return params


def sampling_params(config: Mapping[str, Any]) -> VecShapeSampling:
    return VecShapeSampling(**{**DEFAULT_SAMPLING, **config})


def conditioning_params(config: Mapping[str, Any]) -> VecShapeConditioning:
    given = {**DEFAULT_CONDITIONING, **config}
    return VecShapeConditioning(model=str(given["model"]),
                                image_size=int(given["image_size"]),
                                revision=given.get("revision"),
                                canvas_size=int(given.get("canvas_size", 1024)))


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _index(root: Path) -> dict:
    """The model index: ``model_index.json``, or the ``config.json`` that points at it."""
    config = root / "config.json"
    if config.is_file():
        index = _read_json(config)
        if "model_index" in index:
            return {**index, **_read_json(root / index["model_index"])}
        return index
    if (root / "model_index.json").is_file():
        return _read_json(root / "model_index.json")
    return {}


def resolve_directory(root: str | Path, paths: Mapping[str, str] | None = None
                      ) -> ModelDirectory:
    """Parse a VecShape model directory into build-ready parameters.

    ``paths`` is what the runtime hands an adapter (role → safetensors); the
    ``vae_decoder`` role names the decoder weight when the recipe fetched it. A
    ``config.json`` beside each stage wins; without one — a safetensors-only store
    fetch — the embedded released configs answer.
    """
    root = Path(root).expanduser()
    index = _index(root)
    dit_dir = str(index.get("dit", "dit")).strip("/")
    vae_dir = str(index.get("vae_decoder", "vae_decoder")).strip("/")

    dit_config = index.get("dit_config") or _stage_config(root / dit_dir, DEFAULT_DIT_CONFIG)
    vae_config = index.get("vae_config") or _stage_config(root / vae_dir,
                                                          DEFAULT_DECODER_CONFIG)
    decoder_weight = _decoder_weight(root, vae_dir, paths or {})
    directory = ModelDirectory(
        root=root,
        dit=dit_params(dit_config),
        decoder=decoder_params(vae_config),
        sampling=sampling_params(index.get("sampling", {})),
        conditioning=conditioning_params(index.get("conditioning", {})),
        decoder_weight=decoder_weight,
    )
    if directory.dit.latent_dim != directory.decoder.latent_dim:
        raise ValueError("the dit and the vae_decoder disagree on the latent width")
    return directory


def _stage_config(folder: Path, embedded: dict) -> dict:
    config = folder / "config.json"
    return _read_json(config) if config.is_file() else embedded


def _decoder_weight(root: Path, vae_dir: str,
                    paths: Mapping[str, str]) -> Path | None:
    given = paths.get("shape_vae") or paths.get("vae_decoder") or paths.get("decoder")
    if given:
        return Path(given).expanduser()
    candidate = root / vae_dir / "model.safetensors"
    return candidate if candidate.is_file() else None


__all__ = [
    "DEFAULT_CONDITIONING",
    "DEFAULT_DECODER_CONFIG",
    "DEFAULT_DINOV2_ID",
    "DEFAULT_DIT_CONFIG",
    "DEFAULT_MODEL_ID",
    "DEFAULT_SAMPLING",
    "SHAPE_SIGNATURE",
    "ModelDirectory",
    "VecShapeConditioning",
    "VecShapeDecoderParams",
    "VecShapeDiTParams",
    "VecShapeMeshParams",
    "VecShapeSampling",
    "conditioning_params",
    "decoder_params",
    "dit_params",
    "resolve_directory",
    "sampling_params",
]
