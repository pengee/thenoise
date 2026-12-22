"""CPU tests for the VecShape port: tiny models, the walk mapping, config keys.

No released weights, no ``transformers``/``torchvision``/``flash_attn`` — the lazy
import contract is asserted too. Run with::

    cd "D:\\DEV\\VS Projects\\thenoise\\thenoise_repo"
    $env:PYTHONPATH = "D:\\DEV\\VS Projects\\thenoise\\thenoise_repo"
    & "D:\\DEV\\VS Projects\\.venv-cpu\\Scripts\\python.exe" -m pytest tests/test_vecshape_dit.py -v --noconftest

``models/vecshape.py`` itself pulls the full catalog and cannot import here; it is
validated on device, like ``models/direct3dv3.py``.
"""
import json
import sys
import textwrap
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from thenoise.dit.vecshape import (
    DEFAULT_DECODER_CONFIG,
    DEFAULT_DIT_CONFIG,
    SHAPE_SIGNATURE,
    DINOv2FeatureExtractor,
    ShapeVAEDecoder,
    VecSetDiT,
    decoder_params,
    dino_normalize,
    dit_params,
    fit_reference,
    guided_velocity,
    load_model,
    pil_to_unit,
    resolve_directory,
    sample_velocity,
    sigma_grid,
    velocity,
)
from thenoise.samplers import sigma_steps, walk
from thenoise.utils.safetensors import read_header

TINY = dict(latent_dim=8, width=16, context_width=8, heads=2, depth=4, mlp_ratio=2)


def test_import_contract_without_cuda_only_packages():
    """The whole package loads with no transformers/torchvision/flash_attn present.

    In a child interpreter, and with the three names refused by an import hook: the
    suite runs in one process, and the conftest's own text encoder stub already pulled
    ``transformers`` in, so asserting on this process' ``sys.modules`` would only prove
    which test file ran first. Blocking them is the actual contract — a lazy import is
    worth nothing on a machine that happens to have the wheel.
    """
    import subprocess

    child = textwrap.dedent("""
        import sys

        BANNED = ("transformers", "torchvision", "flash_attn")

        class NotHere:
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in BANNED:
                    raise ImportError(f"{name} is not installed here")
                return None

        sys.meta_path.insert(0, NotHere())
        import thenoise.dit.vecshape as vecshape
        assert vecshape.VecSetDiT and vecshape.ShapeVAEDecoder
        assert vecshape.DINOv2FeatureExtractor and vecshape.sample_velocity
        leaked = [name for name in BANNED if name in sys.modules]
        assert not leaked, f"{leaked} leaked into a module load"
    """)
    result = subprocess.run([sys.executable, "-c", child],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr.strip()


def tiny_dit(seed=0) -> VecSetDiT:
    model = VecSetDiT(**TINY)
    with torch.no_grad():
        generator = torch.Generator().manual_seed(seed)
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.05, generator=generator)
    return model.eval()


def tiny_decoder(seed=1) -> ShapeVAEDecoder:
    model = ShapeVAEDecoder(latent_dim=8, width=16, heads=2, depth=1, mlp_ratio=2,
                            num_frequencies=3)
    with torch.no_grad():
        generator = torch.Generator().manual_seed(seed)
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.05, generator=generator)
    return model.eval()


# ---------------------------------------------------------------------- the DiT
def test_tiny_dit_output_matches_the_latent_shape_and_is_finite():
    dit = tiny_dit()
    latents = torch.randn(1, 5, TINY["latent_dim"])
    time = torch.zeros(1)
    context = torch.randn(1, 3, TINY["context_width"])
    with torch.no_grad():
        out = dit(latents, time, context)
    assert out.shape == latents.shape
    assert torch.isfinite(out).all()


def test_dit_runs_a_cfg_batch_of_two_with_zeros_as_the_null_context():
    dit = tiny_dit()
    latents = torch.randn(2, 4, TINY["latent_dim"])
    context = torch.cat((torch.randn(1, 3, TINY["context_width"]), torch.zeros(1, 3, TINY["context_width"])))
    with torch.no_grad():
        out = dit(latents, torch.full((2,), 0.25), context)
    assert out.shape == latents.shape
    assert torch.isfinite(out).all()


# -------------------------------------------------------------------- the decoder
def test_decoder_tokens_and_field_query():
    """Mirror the upstream field call: features, then points on a tiny lattice."""
    decoder = tiny_decoder()
    latents = torch.randn(1, 6, 8)
    with torch.no_grad():
        features = decoder(latents)
    assert features.shape == (1, 6, 16)

    axis = torch.linspace(-1.01, 1.01, 4)
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1)
    points = grid.reshape(-1, 3)
    with torch.no_grad():
        values = decoder.field(points[None], features)
    assert values.shape == (1, points.shape[0])
    assert torch.isfinite(values).all()


def test_field_region_split_path_answers_whole_query_set():
    decoder = tiny_decoder()
    with torch.no_grad():
        features = decoder(torch.randn(1, 6, 8))
        points = torch.randn(1, 17, 3)
        whole = decoder.field(points, features)
        split = decoder.field(points, features, region_sizes=[7, 10])
    assert whole.shape == split.shape == (1, 17)
    assert torch.isfinite(split).all()


# ---------------------------------------------------------------------- the walk
def test_sigma_grid_is_the_released_ladder_inverted():
    import numpy as np
    grid = sigma_grid(6)
    assert grid[0] == pytest.approx(1.0) and grid[-1] == 0.0
    assert len(grid) == 6
    upstream = np.linspace(0, 1, 6)[::-1]
    assert max(abs(one - float(other)) for one, other in zip(grid, upstream)) < 1e-6
    assert sigma_grid(1) == [1.0, 0.0]  # upstream's single full step
    assert sigma_grid(2) == [1.0, 0.0]


class WalkHarness:
    """The pieces ``samplers.walk`` asks an adapter for, built from the port's helpers."""

    def __init__(self, dit):
        self.dit = dit

    def begin_sampling(self, schedule):
        pass

    def denoise_step(self, latents, t, cond, guidance_scale, i):
        """The exact body ``VecShapeShapeModel.denoise_step`` runs."""
        return guided_velocity(self.dit, latents, t, cond.cond, cond.null,
                               guidance_scale)


def test_one_denoise_step_returns_a_finite_latent_of_the_same_shape():
    dit = tiny_dit()
    latents = torch.randn(1, 5, TINY["latent_dim"])
    context = torch.randn(1, 3, TINY["context_width"])
    with torch.no_grad():
        v = guided_velocity(dit, latents, torch.tensor(1.0), context,
                            torch.zeros_like(context), 5.0)
    assert v.shape == latents.shape
    assert torch.isfinite(v).all()


def test_velocity_is_the_released_velocity_negated_at_the_inverted_clock():
    dit = tiny_dit()
    latents = torch.randn(1, 4, TINY["latent_dim"])
    context = torch.randn(1, 3, TINY["context_width"])
    sigma = torch.tensor(0.3)
    with torch.no_grad():
        walked = velocity(dit, latents, sigma, context)
        upstream = dit(latents, (1.0 - sigma).expand(1), context)
    assert torch.equal(walked, -upstream)


def test_sample_velocity_runs_and_returns_a_finite_latent():
    dit = tiny_dit()
    latents = torch.randn(1, 5, TINY["latent_dim"])
    context = torch.randn(1, 3, TINY["context_width"])
    cond = torch.cat((context, torch.zeros_like(context)))
    with torch.no_grad():
        out = sample_velocity(dit, latents, cond, steps=5, guidance_scale=3.5,
                              training_timesteps=1000)
    assert out.shape == latents.shape
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("steps, guidance", [(6, 3.5), (3, 0.0), (2, 5.0)])
def test_the_walk_reproduces_the_released_loop(steps, guidance):
    """Mapping decision (a), checked: euler on sigma_grid == the ascending sample_velocity."""
    dit = tiny_dit(seed=steps)
    generator = torch.Generator().manual_seed(7)
    latents = torch.randn(1, 5, TINY["latent_dim"], generator=generator)
    context = torch.randn(1, 3, TINY["context_width"], generator=generator)
    null = torch.zeros_like(context)

    with torch.no_grad():
        schedule = sigma_steps(sigma_grid(steps), torch.device("cpu"), torch.float32)
        walked = walk(WalkHarness(dit), latents.clone(), schedule,
                      SimpleNamespace(cond=context, null=null), guidance, 0,
                      sampler="euler")
        reference = sample_velocity(dit, latents.clone(),
                                    torch.cat((context, null)), steps=steps,
                                    guidance_scale=guidance, training_timesteps=1000)
    assert torch.allclose(walked, reference, rtol=1e-4, atol=1e-5), \
        (walked - reference).abs().max()


# --------------------------------------------------------------------- config keys
def test_real_configs_parse_and_build_the_released_geometry_on_meta():
    dit = dit_params(DEFAULT_DIT_CONFIG)
    assert (dit.latent_dim, dit.width, dit.context_width) == (64, 3072, 1024)
    assert dit.heads == 24 and dit.head_dim == 128  # inside the flash head-width cap
    assert dit.depth == 25 and dit.mlp_ratio == 4
    with torch.device("meta"):
        model = VecSetDiT(**dit.build_kwargs)
    assert len(model.layers) == 25

    decoder = decoder_params(DEFAULT_DECODER_CONFIG)
    assert decoder.width == 1536 and decoder.depth == 20
    assert decoder.latent_scale == pytest.approx(0.76)
    assert decoder.mesh.resolution == 512 and decoder.mesh.bounds == pytest.approx(1.01)
    assert decoder.mesh.band_width == pytest.approx(0.95) and decoder.mesh.iso_level == 0.0
    with torch.device("meta"):
        ShapeVAEDecoder(**decoder.build_kwargs)


def test_key_validation_refuses_broken_configs():
    with pytest.raises(ValueError):
        dit_params({k: v for k, v in DEFAULT_DIT_CONFIG.items() if k != "heads"})
    with pytest.raises(ValueError):
        dit_params({**DEFAULT_DIT_CONFIG, "width": 3073})
    with pytest.raises(ValueError):
        decoder_params({**DEFAULT_DECODER_CONFIG, "latent_scale": 0.0})
    with pytest.raises(ValueError):
        decoder_params({"latent_dim": 64})  # no 'architecture' block


def test_signature_detects_a_dit_file_and_refuses_the_decoder(tmp_path):
    tensors = {
        "x_embedder.weight": torch.zeros(16, 8),
        "t_embedder.mlp.2.weight": torch.zeros(16, 32),
        "layers.0.self_attn.query_norm.weight": torch.zeros(8),
        "layers.0.cross_attn.key.weight": torch.zeros(16, 8),
        "out_proj.weight": torch.zeros(8, 16),
    }
    path = tmp_path / "dit.safetensors"
    safetensors_torch.save_file(tensors, str(path))
    assert read_header(str(path)).identifies(SHAPE_SIGNATURE)

    decoder_file = tmp_path / "vae_decoder.safetensors"
    safetensors_torch.save_file({
        "x_embedder.weight": torch.zeros(16, 8),
        "transformer.0.packed.weight": torch.zeros(48, 16),
        "field.coordinate_input.weight": torch.zeros(16, 51),
    }, str(decoder_file))
    assert not read_header(str(decoder_file)).identifies(SHAPE_SIGNATURE)


def test_mesh_signatures_are_mutually_exclusive(tmp_path):
    """Hunyuan, VecShape and Direct3D-V3 all descend from VecSet/SparseDiT, and the
    catalog detects on first signature match — so one file must claim exactly one model.
    Each signature's keys are written into a bare file; each file must answer to its own
    signature and to none of the others. VecShape and Direct3D-V3 are always checked;
    Hunyuan folds in on a device venv (its package imports ``comfy_kitchen``)."""
    from thenoise.dit.direct3dv3.keys import STAGE_SIGNATURE as DIRECT3DV3

    mesh = {"vecshape": SHAPE_SIGNATURE, "direct3dv3": DIRECT3DV3}
    try:
        from thenoise.dit.hunyuan3d21.keys import SHAPE_SIGNATURE as HUNYUAN
    except ModuleNotFoundError:      # the Hunyuan dit package is not lazy (ROCm-only dep)
        HUNYUAN = None
    if HUNYUAN is not None:
        mesh["hunyuan"] = HUNYUAN
    headers = {}
    for who, signature in mesh.items():
        path = tmp_path / f"{who}.safetensors"
        safetensors_torch.save_file({key: torch.zeros(1) for key in signature.keys}, str(path))
        headers[who] = read_header(str(path))
    for who, header in headers.items():
        for other, signature in mesh.items():
            assert header.identifies(signature) == (who == other), \
                f"a {who} file claimed the {other} model"


def test_checkpoint_load_roundtrip(tmp_path):
    dit = tiny_dit()
    path = tmp_path / "model.safetensors"
    safetensors_torch.save_file({key: value.clone()
                                 for key, value in dit.state_dict().items()}, str(path))
    loaded = load_model(VecSetDiT, TINY, path, dtype=torch.float32)
    for mine, theirs in zip(dit.state_dict().values(), loaded.state_dict().values()):
        assert torch.equal(mine, theirs)
    assert not any(parameter.requires_grad for parameter in loaded.parameters())


def _write_repo(root):
    (root / "dit").mkdir()
    (root / "vae_decoder").mkdir()
    (root / "model_index.json").write_text(json.dumps({
        "_class_name": "VecShapePipeline", "dit": "dit", "vae_decoder": "vae_decoder",
        "conditioning": {"model": "facebook/dinov2-large", "image_size": 518},
        "sampling": {"num_latents": 4096, "steps": 50, "guidance_scale": 5.0,
                     "training_timesteps": 1000},
    }), encoding="utf-8")
    (root / "dit" / "config.json").write_text(json.dumps(DEFAULT_DIT_CONFIG), encoding="utf-8")
    (root / "vae_decoder" / "config.json").write_text(
        json.dumps(DEFAULT_DECODER_CONFIG), encoding="utf-8")


def test_resolve_directory_reads_the_released_layout(tmp_path):
    _write_repo(tmp_path)
    weight = tmp_path / "vae_decoder" / "model.safetensors"
    weight.write_bytes(b"")
    directory = resolve_directory(tmp_path)
    assert directory.sampling.steps == 50 and directory.sampling.num_latents == 4096
    assert directory.conditioning.model == "facebook/dinov2-large"
    assert directory.conditioning.image_size == 518
    assert directory.decoder_weight == weight
    assert directory.dit.width == 3072


def test_resolve_directory_embeds_defaults_and_honours_named_roles(tmp_path):
    directory = resolve_directory(tmp_path)  # a safetensors-only store fetch: no JSONs
    assert directory.dit.width == 3072 and directory.decoder.mesh.resolution == 512
    assert directory.sampling.guidance_scale == pytest.approx(5.0)
    assert directory.decoder_weight is None

    given = tmp_path / "given.safetensors"
    given.write_bytes(b"")
    named = resolve_directory(tmp_path, {"shape_vae": str(given)})
    assert named.decoder_weight == given


def test_the_shipped_recipe_parses_with_the_shared_role_vocabulary():
    """The recipe is engine-legible: roles from ``store.recipes.ROLES``, size, name."""
    from pathlib import Path as _Path

    from thenoise.store.recipes import ROLES, parse_recipe

    path = _Path(__file__).resolve().parents[1] / "recipes" / "vecshape" / "VecShape.json"
    recipe = parse_recipe(path)
    assert recipe.name == "user.VecShape"
    assert recipe.medium_hint == "mesh"
    assert set(recipe.components) <= set(ROLES)
    assert "main" in recipe.components and "shape_vae" in recipe.components
    assert recipe.components["main"].path == "dit/model.safetensors"
    assert recipe.components["shape_vae"].path == "vae_decoder/model.safetensors"
    assert recipe.size > 0


# ------------------------------------------------------------------ the image front
def test_fit_reference_crops_to_alpha_and_pads_a_white_square():
    from PIL import Image
    image = Image.new("RGBA", (8, 4), (0, 0, 0, 0))
    for x in range(2, 6):  # a 4x2 opaque block inside the 8x4 frame
        for y in range(1, 3):
            image.putpixel((x, y), (255, 0, 0, 255))
    fitted = fit_reference(image, canvas_size=16)
    assert fitted.size == (16, 16) and fitted.mode == "RGB"
    pixels = pil_to_unit(fitted)
    assert pixels.shape == (1, 3, 16, 16)
    assert 0.0 <= float(pixels.min()) and float(pixels.max()) <= 1.0
    # The block is composited over white: a corner is white, the middle is red.
    assert float(pixels[0, 0, 0, 0]) == pytest.approx(1.0, abs=1e-3)
    assert float(pixels[0, 0, 8, 8]) > 0.9 and float(pixels[0, 1, 8, 8]) < 0.2


def test_dino_normalize_matches_the_imagenet_numbers():
    pixels = torch.full((1, 3, 2, 2), 0.5)
    out = dino_normalize(pixels)
    expected = (0.5 - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) \
        / torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    assert torch.allclose(out, expected.expand_as(out))
    assert hasattr(DINOv2FeatureExtractor, "unconditional")
