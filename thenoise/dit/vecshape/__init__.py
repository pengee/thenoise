"""VecShape: one image to a coarse shape, ported to run without CUDA-only pieces.

VecShape generates dense VecSet latents (``[1, num_latents, 64]``) with a
``VecSetDiT`` cross-attending to DINOv2 picture features, then queries a
``ShapeVAEDecoder`` field over an octree lattice to cut a surface — structurally
the Hunyuan3D-2.1 shape recipe with its own checkpoint layout and sampler.

The shipped model needs no CUDA-only library: attention goes through the portable
shim in :mod:`thenoise.dit.direct3dv3.flash_attn_compat`, ``transformers`` is
imported lazily inside :class:`.image_encoder.DINOv2FeatureExtractor`, and the
reference fit is PIL + numpy (no ``torchvision``, no ``cv2``). The released
ascending-velocity sampler maps onto TheNoise's euler walk; see
:mod:`.sampler` for the exact statement and the parity anchor.

The adapter that runs all of this lives at ``thenoise/models/vecshape.py``.
"""
from __future__ import annotations

from .checkpoint import load_model, read_config
from .decoder import DecoderBlock, FourierEmbedder, GeoDecoder, ShapeVAEDecoder, attend_region
from .dit import MLP, Attention, TimestepEmbedder, Timesteps, VecSetDiT, VecSetDiTBlock
from .image_encoder import (DINOv2FeatureExtractor, IMAGENET_MEAN, IMAGENET_STD,
                            dino_normalize, fit_reference, pil_to_unit)
from .keys import (DEFAULT_CONDITIONING, DEFAULT_DECODER_CONFIG, DEFAULT_DINOV2_ID,
                   DEFAULT_DIT_CONFIG, DEFAULT_MODEL_ID, DEFAULT_SAMPLING,
                   SHAPE_SIGNATURE, ModelDirectory, VecShapeConditioning,
                   VecShapeDecoderParams, VecShapeDiTParams, VecShapeMeshParams,
                   VecShapeSampling, conditioning_params, decoder_params, dit_params,
                   resolve_directory, sampling_params)
from .sampler import guided_velocity, sample_velocity, schedule, sigma_grid, velocity

__all__ = [
    "DEFAULT_CONDITIONING",
    "DEFAULT_DECODER_CONFIG",
    "DEFAULT_DINOV2_ID",
    "DEFAULT_DIT_CONFIG",
    "DEFAULT_MODEL_ID",
    "DEFAULT_SAMPLING",
    "SHAPE_SIGNATURE",
    "Attention",
    "DINOv2FeatureExtractor",
    "DecoderBlock",
    "FourierEmbedder",
    "GeoDecoder",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "MLP",
    "ModelDirectory",
    "ShapeVAEDecoder",
    "TimestepEmbedder",
    "Timesteps",
    "VecShapeConditioning",
    "VecShapeDecoderParams",
    "VecShapeDiTParams",
    "VecShapeMeshParams",
    "VecShapeSampling",
    "VecSetDiT",
    "VecSetDiTBlock",
    "attend_region",
    "conditioning_params",
    "decoder_params",
    "dino_normalize",
    "dit_params",
    "fit_reference",
    "guided_velocity",
    "load_model",
    "pil_to_unit",
    "read_config",
    "resolve_directory",
    "sample_velocity",
    "schedule",
    "sigma_grid",
    "velocity",
]
