"""Direct3D-V3 shape adapter: a latent-free sparse-voxel cascade as a TheNoise mesh model.

Three ``SparseDiT`` stages (512/1024/1536) refine an aligned coarse mesh, conditioned by a
DINOv3 picture, into a surface. It is unlike every other TheNoise model in two ways that
shape this file:

* The sampler is a **consistency sample-and-renoise** loop with interval-gated CFG, not an
  euler/unipc walk, so :meth:`solve` replaces the base entirely and drives the tested
  :func:`thenoise.dit.direct3dv3.cascade.run_cascade`.
* It needs a **coarse mesh** beside the picture. That arrives on ``ResolvedMesh.coarse_mesh``
  — from the VecShape auto-chain, or from a supplied file — so a bare image request is
  refused with the chain's name, and the surface it produces is written by the shared mesh
  writer / finish chain like any other shape.

Per-stage fidelity is preserved: ``mc_threshold`` falls back to each stage's own config
(0.1 / 0.0 / 0.0) and decimation to the finish chain unless a request overrides them.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, ClassVar, Mapping

import torch

from thenoise.dit.direct3dv3.checkpoint import load_denoiser
from thenoise.dit.direct3dv3.cascade import CascadeStage, run_cascade
from thenoise.dit.direct3dv3.image_encoder import DINOv3FeatureExtractor
from thenoise.dit.direct3dv3.image_prep import BackgroundRemover, prepare_image
from thenoise.dit.direct3dv3.keys import (
    DEFAULT_IMAGE_ENCODER_ID,
    STAGE_SIGNATURE,
    resolve_directory,
    resolve_stages,
)
from thenoise.mesh.extract import Mesh
from thenoise.mesh.read import load_coarse
from thenoise.models.base import Conditioning
from thenoise.models.config import EncodePromptArgs
from thenoise.models.mesh_base import MeshModel, Phase, picture_room
from thenoise.mesh.options import CONDITION, SAMPLING

logger = logging.getLogger(__name__)

_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}


class Direct3DV3ShapeModel(MeshModel):
    name = "direct3dv3"

    MESH_FIELDS = ("scale", "resolution", "max_tokens")

    #: Beside the primary DiT (``main`` = the 512 stage), a full cascade fetch lands the
    #: other two stage safetensors under these roles; the runtime refuses a role a model
    #: does not name, so declaring them is what lets the recipe hand all three in.
    COMPONENT_ROLES = ("shape_512", "shape_1024", "shape_1536")

    #: Its own sampler, so no shared ladder (see :attr:`WALKS_LADDER`).
    WALKS_LADDER = False

    #: The cascade is one resident phase that loops internally; the consistency sampler
    #: does not fit the euler/unipc ``denoise_step`` contract, so ``solve`` replaces it.
    #: The picture is fitted/segmented first (its own residency for BiRefNet), then every
    #: stage denoiser and the DINOv3 tower are held together for the cascade.
    MESH_PHASES = (
        Phase(CONDITION, (), "prepare", picture_room, reads=("guidance_scale",)),
        Phase(SAMPLING, ("dit", "dit_1024", "dit_1536", "encoder"), "solve",
              reads=("seed", "steps", "guidance_scale")),
    )

    SIGNATURE = STAGE_SIGNATURE

    CAPABILITIES = {**MeshModel.CAPABILITIES,
                    "mesh": {"i2d": True, "t2d": False, "coarse": True}}

    #: ``None`` answers mean "per stage config" (mc_threshold) or "the finish chain"
    #: (target_faces), so the default path reproduces the released pipeline exactly.
    DEFAULT_PREFS = {**MeshModel.DEFAULT_PREFS,
                     "steps": 15, "guidance_scale": 4.0,
                     "resolution": 1024, "max_tokens": 180_000,
                     # ``None`` keeps the per-stage config value (mc_threshold) or defers to
                     # the finish chain (target_faces). Neither is a wire field or a recipe
                     # option — the medium has no per-stage default to carry them — so they
                     # change only here or via a checkpoint marker.
                     "mc_threshold": None, "target_faces": None,
                     "sampler": "euler"}

    def __init__(self, *, config):
        super().__init__(config=config)
        root = self._model_root(config.dit_path)
        self.root = root
        resolved = resolve_stages(config.paths, root=root)
        self.stages = {stage.resolution: stage for stage, _ in resolved}
        self.available = tuple(self.stages)

        # The DINOv3 id and inference dtype come from a model_index.json when the whole
        # repo is on disk; a safetensors-only store fetch falls back to the 1.1 defaults.
        encoder_id, dtype_name = None, None
        if (root / "model_index.json").is_file() or (root / "config.json").is_file():
            directory = resolve_directory(root)
            encoder_id, dtype_name = directory.image_encoder, directory.inference_dtype
        dtype = _DTYPES.get(dtype_name or "", config.dtype)
        self.autocast_dtype = dtype
        self.encoder_id = encoder_id or DEFAULT_IMAGE_ENCODER_ID

        logger.info("Loading Direct3D-V3 stages %s (%s)", list(self.available), dtype)
        self.denoisers = {}
        for stage, weight in resolved:
            self.denoisers[stage.resolution] = load_denoiser(str(weight), stage.denoiser, dtype)

        # ``dit`` is the smallest stage (the LoRA target); the rest are named by resolution.
        self.dit = self.denoisers[self.available[0]]
        self.memory.register("dit", self.dit)
        for resolution in self.available[1:]:
            self.memory.register(f"dit_{resolution}", self.denoisers[resolution])

        logger.info("Loading its DINOv3 conditioner (%s)", self.encoder_id)
        self.encoder = DINOv3FeatureExtractor(self.encoder_id, dtype=dtype)
        self.memory.register("encoder", self.encoder)
        self.remover = None
        logger.info("Direct3D-V3 ready on %s (%s)", config.device, config.dtype)

    @staticmethod
    def _model_root(dit_path: str) -> Path:
        """The repo directory beside a stage's ``model.safetensors``."""
        return Path(dit_path).expanduser().resolve().parent.parent

    # ---------------------------------------------------------------- residency
    def _ensure_remover(self):
        """BiRefNet is built on first use and self-manages its device (it parks on CPU
        between images), so it is not held by the residency manager."""
        if self.remover is None:
            self.remover = BackgroundRemover()
        return self.remover

    # ---------------------------------------------------------------- image front
    def prepare(self, carrier, run):
        """The reference as the encoder wants it: background removed, then the fixed fit."""
        image = run.images[0]
        foreground = self._ensure_remover()(image, torch.device(self.device))
        return prepare_image(foreground)

    # ---------------------------------------------------------------- solve
    def mesh_work(self, fields: Mapping[str, Any]) -> int:
        """The token ceiling upper-bounds the cascade's cost, so it claims the room."""
        return fields["max_tokens"]

    def solve(self, carrier, run) -> Mesh:
        spec = run.spec
        if spec.coarse_mesh is None:
            raise ValueError(
                f"{self.name} refines a coarse mesh: chain VecShape to generate one, or "
                "send an aligned mesh as coarse_mesh")
        resolution = spec.fields["resolution"]
        if resolution not in self.available:
            raise ValueError(f"{self.name} has no {resolution} stage loaded (have "
                             f"{', '.join(map(str, self.available))})")
        coarse = load_coarse(spec.coarse_mesh)
        device = torch.device(self.device)
        vertices = coarse.vertices.to(device=device, dtype=torch.float32)
        faces = coarse.faces.to(device=device, dtype=torch.long)
        pixels = carrier.to(device)
        generator = torch.Generator(device=device).manual_seed(spec.seed)

        cascade = [CascadeStage(stage.resolution, self.denoisers[stage.resolution],
                                dict(stage.denoiser), stage.image_size, stage.mc_threshold,
                                dict(stage.sampling))
                   for stage in self.stages.values()]

        out_v, out_f = run_cascade(
            cascade,
            encode=lambda image, image_size: self.encoder(image, image_size),
            pixels=pixels, vertices=vertices, faces=faces, generator=generator,
            resolution=resolution, max_tokens=spec.fields["max_tokens"],
            steps=run.params.steps, guidance_scale=spec.guidance_scale,
            mc_threshold=self._stage_threshold(spec), autocast=self._autocast,
            on_step=self._progress(run, resolution),
        )
        mesh = Mesh(out_v, out_f)
        target = self._target_faces(spec)
        if target:
            from thenoise.mesh.finish.simplify import reduce_to
            keep = min(1.0, target / max(1, mesh.faces.shape[0]))
            mesh = reduce_to(mesh, keep)
        return mesh

    def _stage_threshold(self, spec) -> float | None:
        """A requested threshold wins; otherwise each stage keeps its own config value."""
        return self.pref("mc_threshold") if "mc_threshold" in self.default_prefs else None

    def _target_faces(self, spec) -> int | None:
        return self.pref("target_faces") if "target_faces" in self.default_prefs else None

    def _progress(self, run, resolution):
        def report(stage, done, total):
            run.progress(f"{SAMPLING}:{stage}", done, total)
        return report

    def _autocast(self):
        if str(self.device).startswith("cuda"):
            return torch.autocast("cuda", dtype=self.autocast_dtype)
        from contextlib import nullcontext
        return nullcontext()

    # ---------------------------------------------------------------- unused kernels
    # The consistency sampler and the in-``solve`` cut do not use the walk's pieces; the
    # base declares them abstract, so they say so plainly rather than pretend to run.
    def encode_prompt(self, args: EncodePromptArgs) -> Conditioning:
        raise NotImplementedError(f"{self.name} conditions with DINOv3 inside solve")

    def init_latents(self, params):
        raise NotImplementedError(f"{self.name} samples sparse voxels, not a dense latent")

    def schedule(self, params):
        raise NotImplementedError(f"{self.name} uses a consistency ladder, not the walk")

    def denoise_step(self, latents, t, cond, guidance_scale, i):
        raise NotImplementedError(f"{self.name} samples inside solve")

    def decode_mesh(self, latents, fields: Mapping[str, Any]) -> Mesh:
        raise NotImplementedError(f"{self.name} cuts its surface inside solve")


__all__ = ["Direct3DV3ShapeModel"]
