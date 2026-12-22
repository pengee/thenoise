"""VecShape shape adapter: one picture to a coarse mesh through VecSet latents.

Mirrors ``Hunyuan3D21ShapeModel``: dense VecSet tokens ``[1, N, latent_dim]`` are
sampled with the euler walk against a ``VecSetDiT`` cross-attending to DINOv2
picture features, then the ``ShapeVAEDecoder`` field is carved by the shared octree
and ``mesh/extract``. It is the coarse mesh the Direct3D-V3 cascade refines.

The released sampler is the walk under a time inversion — the base ``solve`` runs
it, no override (the full statement and the parity anchor are in
``thenoise.dit.vecshape.sampler``). The judgments that carry it:

* The DiT counts up (``t`` 0 at noise, 1 at clean), so ``_velocity`` evaluates at
  ``1 - sigma`` and negates, the same move Hunyuan3D21 makes for its own count-up
  DiT. The ladder is the uniform one, at ``steps + 1`` grid points: the released
  loop's terminal evaluation has ``dt = 0`` and is not repeated, so the engine's
  ``steps`` (one denoise iteration each) is upstream's count minus one. Hunyuan3D21
  makes the same call for the same reason.
* CFG composes the released way — ``v_uncond + s·(v_cond - v_uncond)`` — with the
  unconditional context zeros like upstream's, gated by the house rule
  (``guidance_scale > 1.0``) rather than upstream's ``> 0``.
* Field sign: the GeoDecoder field is negative inside (upstream carved marching
  cubes over the sign-flipped ``tanh`` and reversed the winding). TheNoise's octree
  treats ``values < level`` as solid, so the field is passed as ``tanh(field)`` with
  no negation, at level 0 — the same surface, wound outward like upstream's.
* Opaque pictures get the same BiRefNet cutout Direct3D-V3 uses before DINOv2 sees
  them (lazy, best-effort: without it the fit runs on the picture as given); an
  alpha channel is used directly, matching upstream's RGBA path.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import torch

from thenoise.dit.vecshape import (
    SHAPE_SIGNATURE,
    DINOv2FeatureExtractor,
    ShapeVAEDecoder,
    VecSetDiT,
    fit_reference,
    guided_velocity,
    load_model,
    pil_to_unit,
    resolve_directory,
    sigma_grid,
)
from thenoise.mesh.extract import Mesh, extract_surface
from thenoise.mesh.octree import sample_sdf
from thenoise.mesh.options import CONDITION, CUT, SAMPLING
from thenoise.mesh.spec import ResolvedMesh
from thenoise.models.base import Conditioning, Step, VISION_REF_METHOD
from thenoise.models.config import EncodePromptArgs, ModelConfig, SamplingParams
from thenoise.models.mesh_base import MeshModel, Phase, picture_room
from thenoise.samplers import sigma_steps
from thenoise.utils.image_tensor import has_alpha
from thenoise.utils.math import time_shift

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VecShapeSamplingParams(SamplingParams):
    num_latents: int = field(kw_only=True)


class VecShapeShapeModel(MeshModel):
    name = "vecshape"

    REF_METHODS = (VISION_REF_METHOD,)

    CAPABILITIES = {**MeshModel.CAPABILITIES,
                    "mesh": {"i2d": True, "t2d": False}}

    #: Dense latents and an octree cut, so the shared shape fields answer; the
    #: cascade's coarse-mesh/resolution fields belong to Direct3D-V3.
    MESH_FIELDS = ("scale", "latents", "octree_resolution", "bounds", "mc_level")

    #: The shape VAE's decode half arrives as its own role beside the DiT; the
    #: engine's role word for it is ``shape_vae`` (see ``store.recipes.ROLES``).
    COMPONENT_ROLES = ("shape_vae",)

    MESH_PHASES = (
        Phase(CONDITION, ("conditioner",), "condition", picture_room,
              reads=("guidance_scale",)),
        Phase(SAMPLING, ("dit",), "solve",
              reads=("seed", "steps", "sigmas", "flow_shift", "sampler", "optimizations",
                     "lora_specs")),
        Phase(CUT, ("decoder",), "cut"),
    )

    SIGNATURE = SHAPE_SIGNATURE

    #: The released ``model_index.json`` sampling block and the ``vae_decoder``
    #: mesh defaults; ``target_faces`` defers to the finish chain unless pinned.
    DEFAULT_PREFS = {**MeshModel.DEFAULT_PREFS,
                     "steps": 50,
                     "guidance_scale": 5.0,
                     "latents": 4096,
                     "octree_resolution": 512,
                     "bounds": 1.01,
                     "mc_level": 0.0,
                     "target_faces": None}

    def __init__(self, *, config: ModelConfig):
        super().__init__(config=config)
        root = Path(config.dit_path).expanduser().resolve().parent.parent
        directory = resolve_directory(root, config.paths)
        self.directory = directory
        self.dit_params = directory.dit
        self.decoder_params = directory.decoder

        logger.info("Loading VecShape DiT from %s", config.dit_path)
        self.dit = load_model(VecSetDiT, self.dit_params.build_kwargs, config.dit_path,
                              dtype=config.dtype)
        if directory.decoder_weight is None:
            raise ValueError(f"{root} holds no VecShape vae_decoder weight; fetch the "
                             "'shape_vae' role beside the DiT")
        logger.info("Loading its shape VAE decoder (%d latent layers)",
                    self.decoder_params.depth)
        self.decoder = load_model(ShapeVAEDecoder, self.decoder_params.build_kwargs,
                                  directory.decoder_weight, dtype=config.dtype)

        conditioning = directory.conditioning
        logger.info("Loading its DINOv2 conditioner (%s @ %d)", conditioning.model,
                    conditioning.image_size)
        self.conditioner = DINOv2FeatureExtractor(
            conditioning.model, revision=conditioning.revision,
            image_size=conditioning.image_size, dtype=config.dtype)
        self.remover: Any = None

        self.memory.register("dit", self.dit)
        self.memory.register("decoder", self.decoder)
        self.memory.register("conditioner", self.conditioner)
        logger.info("VecShape ready on %s (%s)", config.device, config.dtype)

    # ------------------------------------------------------------ reference front
    def prepare_reference(self, image: Image.Image) -> Image.Image:
        """The released fit: foreground bbox, white composite, square canvas."""
        return fit_reference(image, self.directory.conditioning.canvas_size)

    def _fitted(self, image):
        """Fit one source picture; opaque ones are cut out first, as upstream did."""
        if not has_alpha(image):
            cutout = self._segment(image)
            if cutout is not None:
                image = cutout
        return self.prepare_reference(image)

    def _segment(self, image):
        """BiRefNet, built on first opaque picture and self-parked on CPU between them;
        a build failure (offline, no remote code) is logged once and the picture is
        used as given. Not held by the residency manager, same as Direct3D-V3's."""
        if self.remover is False:
            return None
        if self.remover is None:
            try:
                from thenoise.dit.direct3dv3.image_prep import BackgroundRemover
                self.remover = BackgroundRemover()
            except Exception as error:  # transformers missing, offline, remote-code refused
                logger.warning("%s: background removal unavailable (%s); conditioning "
                               "on the picture as given", self.name, error)
                self.remover = False
                return None
        return self.remover(image, torch.device(self.device))

    # ------------------------------------------------------------ kernels
    def encode_prompt(self, args: EncodePromptArgs) -> Conditioning:
        """No text: the reference picture is the only conditioning."""
        images = args.image if isinstance(args.image, list) else (
            [] if args.image is None else [args.image])
        if not images:
            raise ValueError(f"{self.name} conditions on a picture: an image is required")
        pixels = torch.cat([pil_to_unit(self._fitted(image)) for image in images])
        cond = self.conditioner(pixels).to(self.dtype)
        null = self.conditioner.unconditional(cond) if args.guidance_scale > 1.0 else None
        return Conditioning(cond=cond, null=null)

    def init_latents(self, params: VecShapeSamplingParams) -> torch.Tensor:
        dev = torch.device(self.device)
        generator = torch.Generator(device=dev).manual_seed(params.seed)
        shape = (1, params.num_latents, self.dit_params.latent_dim)
        return torch.randn(shape, generator=generator, device=dev, dtype=self.dtype)

    def mesh_work(self, fields: Mapping[str, Any]) -> int:
        """Tokens, because attention over them is quadratic."""
        return fields["latents"]

    def mesh_sampling_params(self, resolved: ResolvedMesh) -> VecShapeSamplingParams:
        return VecShapeSamplingParams(**self.sampling_fields(resolved),
                                      num_latents=resolved.fields["latents"])

    def schedule(self, params: VecShapeSamplingParams) -> list[Step]:
        """``Step.t`` is the sigma. A requested grid replaces this in ``run_schedule``.

        The engine's contract is one ``Step`` per denoise iteration, so its ``steps`` is
        ``steps + 1`` grid points. Upstream's ``linspace(0, 1, steps)`` travels in
        ``steps - 1`` of them because its last evaluation has ``dt = 0``: the released
        step count is ours minus one, at a rung of ``1/(steps-1)`` rather than
        ``1/steps``. Same ladder, one iteration finer, which is what makes a request for
        50 steps do 50 of them and a progress bar reach its end.
        """
        grid = sigma_grid(params.steps + 1)
        shift = params.flow_shift
        if shift is not None:
            self.warn_off_release_ladder(shift, "its uniform ladder shifted, where the "
                                                "released sampler shifts nothing")
            grid = [time_shift(one, shift) for one in grid]
        return sigma_steps(grid, torch.device(self.device), torch.float32)

    def denoise_step(
        self,
        latents: torch.Tensor,
        t: torch.Tensor,
        cond: Conditioning,
        guidance_scale: float,
        i: int,
    ) -> torch.Tensor:
        """The DiT counts up and predicts ``data - noise``, so clock and flow both
        invert; CFG composes upstream's way. See ``dit/vecshape/sampler.py``."""
        return guided_velocity(self.dit, latents, t, cond.cond, cond.null,
                               guidance_scale)

    # ------------------------------------------------------------ the mesh half
    def decode_mesh(self, latents: torch.Tensor, fields: Mapping[str, Any]) -> Mesh:
        """Dequantise, take the field's tanh (the released grid), and carve it."""
        dequantised = (1.0 / self.decoder_params.latent_scale) * latents \
            + self.decoder_params.latent_shift
        features = self.decoder(dequantised)
        field_fn = self.decoder.field
        grid = self.decoder_params.mesh

        def sdf(points: torch.Tensor) -> torch.Tensor:
            """``[M, 3] -> [M]``; negative inside, exactly as the released grid reads."""
            return torch.tanh(field_fn(points[None], features)[0]).float()

        volume = sample_sdf(sdf, fields["octree_resolution"], device=self.device,
                            bounds=fields["bounds"], level=fields["mc_level"],
                            chunk=grid.query_budget, start=grid.min_resolution,
                            band=grid.band_width)
        surface = extract_surface(volume)
        if surface.is_empty:
            seen = latents.float()
            raise RuntimeError(
                f"no corner changed sign across level {fields['mc_level']}: the field "
                f"spanned {volume.span()} over {volume.queries} queries of "
                f"±{fields['bounds']}, latents mean {seen.mean():.3f} std {seen.std():.3f}")
        target = self.pref("target_faces") if "target_faces" in self.default_prefs else None
        if target:
            from thenoise.mesh.finish.simplify import reduce_to
            keep = min(1.0, target / max(1, surface.faces.shape[0]))
            surface = reduce_to(surface, keep)
        return surface


__all__ = ["VecShapeSamplingParams", "VecShapeShapeModel"]
