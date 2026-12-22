"""VecShape's flow-velocity sampler, mapped onto TheNoise's euler walk.

**Decision: (a) — the released ``sample_velocity`` loop IS the walk, under a time
inversion, so the base ``MeshModel.solve``/``walk`` runs it** via the adapter's
``schedule()``/``denoise_step()``. No solve override is needed. The released loop:

``sigmas = linspace(0, 1, steps)``; ``timesteps = sigmas * training_timesteps``;
``delta = cat(sigmas[1:], 1) - sigmas``; per iteration the model is called with
``t = timesteps / training_timesteps`` (the 1000s cancel — the DiT's own clock is
``sigma_v ∈ 0 → 1``) and the latents move ``x += delta * v``. So upstream counts
**up**: noise at 0, clean at 1, velocity ``data - noise``.

TheNoise's walk counts **down** a sigma grid (1 noise → 0 clean) and moves
``x -= delta * v``, expecting ``v = noise - data``. The two are one curve seen from
opposite ends: with the walk's sigma ``σ = 1 - sigma_v`` and the model's velocity
negated, every update is term-for-term the same. Hence:

* :func:`sigma_grid` answers the walk's ladder as the released ``linspace(0, 1,
  steps)`` reversed — ``steps`` grid points, ``steps - 1`` walk steps. The released
  loop evaluates once more, at the terminal ``sigma_v = 1``, with ``delta = 0``;
  that evaluation changes nothing, so the walk skips it and the result is identical.
  ``steps == 1`` is the exception upstream makes with its appended ``1``: one full
  step from ``sigma_v = 0``, expressed here as the grid ``[1.0, 0.0]``. The adapter
  therefore asks for ``steps + 1`` points, so the engine's ``steps`` counts walk steps
  — one ``denoise_step`` each, which is what every other adapter serves and what a
  progress bar counts down — rather than upstream's ``steps - 1``.
* :func:`velocity` performs the double inversion — DiT called at ``t = 1 - σ``,
  answer negated — exactly as ``Hunyuan3D21ShapeModel._velocity`` does for its
  own count-up DiT.
* :func:`guided_velocity` composes CFG the released way, ``v_uncond + s·(v_cond -
  v_uncond)``, with the unconditional context the zeros the DINOv2 extractor hands
  (upstream ran both branches in one batch-2 forward; per-row attention makes the
  two separate forwards numerically identical). The gate is the house rule
  ``guidance_scale > 1.0`` rather than upstream's ``> 0``; between 0 and 1 upstream
  would down-weight the condition toward the zero context while TheNoise serves the
  plain conditional branch — at the released scale (5.0) both agree.

Ladder values agree to within an ulp or two: upstream walks ``t_i`` from an
ascending linspace and derives each step's sigma by subtraction, while the walk
samples a descending one directly.

``sample_velocity`` below is kept as a faithful standalone port of the released
loop: it is the parity anchor the CPU tests hold the walk mapping against, not the
production path.
"""
from __future__ import annotations

import numpy as np
import torch
from tqdm import tqdm

from thenoise.samplers import Step, sigma_steps


def sigma_grid(steps: int) -> list[float]:
    """The walk's descending sigma ladder: the released ladder seen from clean's end.

    ``steps`` grid points (``steps - 1`` walk steps) reproduce the released
    ``linspace(0, 1, steps)`` with its zero-length final step; ``steps == 1`` keeps
    the released single full step.
    """
    return [float(one) for one in torch.linspace(1.0, 0.0, max(2, int(steps)))]


def schedule(steps: int, device, dtype=torch.float32) -> list[Step]:
    """:func:`sigma_grid` as one ``Step`` per gap, in the run's device and dtype."""
    return sigma_steps(sigma_grid(steps), device, dtype)


def velocity(dit, latents: torch.Tensor, sigma: torch.Tensor,
             context: torch.Tensor) -> torch.Tensor:
    """The DiT at upstream time ``t = 1 - sigma``, negated into the walk's frame."""
    t = (1.0 - sigma).expand(latents.shape[0])
    return -dit(latents, t, context)


def guided_velocity(dit, latents: torch.Tensor, sigma: torch.Tensor,
                    cond: torch.Tensor, null: torch.Tensor | None,
                    guidance_scale: float) -> torch.Tensor:
    """One walk step's velocity, with the released CFG composition."""
    predicted = velocity(dit, latents, sigma, cond)
    if guidance_scale > 1.0 and null is not None:
        unguided = velocity(dit, latents, sigma, null)
        return unguided + guidance_scale * (predicted - unguided)
    return predicted


def sample_velocity(model, latents, cond, *, steps, guidance_scale, training_timesteps):
    """Euler sampling with image-conditioned tokens first in the CFG batch.

    Verbatim port of ``vecshape/schedulers/velocity_prediction_sampler.py`` — the
    reference the walk mapping (module docstring) is tested against.
    """
    sigmas = torch.from_numpy(np.linspace(0, 1, steps)).to(device=latents.device, dtype=torch.float32)
    timesteps = sigmas * training_timesteps
    delta_sigmas = torch.cat((sigmas[1:], sigmas.new_ones(1))) - sigmas
    use_cfg = guidance_scale > 0
    if not use_cfg:
        cond = cond[:1]
    for t, dt in tqdm(zip(timesteps, delta_sigmas), total=steps, desc="Sampling VecShape"):
        model_input = torch.cat((latents, latents)) if use_cfg else latents
        timestep = t.expand(len(model_input)).to(latents.dtype) / training_timesteps
        velocity = model(model_input, timestep, cond)
        if use_cfg:
            v_cond, v_uncond = velocity.chunk(2)
            velocity = v_uncond + guidance_scale * (v_cond - v_uncond)
        latents = (latents.float() + dt * velocity).to(velocity.dtype)
    return latents


__all__ = ["guided_velocity", "sample_velocity", "schedule", "sigma_grid", "velocity"]
