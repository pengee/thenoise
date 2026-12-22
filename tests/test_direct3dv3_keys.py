"""CPU tests for Direct3D-V3 stage config parsing + detection (milestone M5/M6 support).

The 512-stage config is the real released geometry (hidden 1536 / heads 16 / window 32);
it is fed straight into ``SparseDiT`` to prove the parsed kwargs actually build the model
the checkpoint expects, and the tensor-name signature is checked against a real file.
"""
import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from thenoise.dit.direct3dv3.keys import (
    RESOLUTIONS,
    STAGE_SIGNATURE,
    SparseDiTStage,
    resolve_directory,
    resolve_stages,
    stage_folder,
    stage_from_config,
)
from thenoise.dit.direct3dv3.sparse_dit import SparseDiT

REAL_512 = {
    "resolution": 512,
    "mc_threshold": 0.1,
    "image_size": 512,
    "denoiser": {
        "in_channels": 1, "hidden_size": 1536, "context_dim": 5120, "depth": 22,
        "num_heads": 16, "patch_size": 8, "decoder_hidden_size": 4, "num_decoder_blocks": 2,
        "qk_norm": True, "qkv_bias": False, "window_size": 32, "shift_window": 16,
        "time_factor": 1000.0,
    },
    "sampling": {"clamp_range": [-1.0, 1.0], "steps": 15, "guidance_scale": 4.0,
                 "cfg_interval": [0.1, 0.9]},
}


def test_parses_real_stage_config():
    stage = stage_from_config(REAL_512, resolution=512)
    assert isinstance(stage, SparseDiTStage)
    assert stage.resolution == 512
    assert stage.patch_size == 8
    assert stage.image_size == 512
    assert stage.mc_threshold == pytest.approx(0.1)
    assert stage.steps == 15
    assert stage.guidance_scale == pytest.approx(4.0)
    assert stage.cfg_interval == (0.1, 0.9)
    assert stage.clamp_range == (-1.0, 1.0)


def test_parses_and_builds_sparsedit_on_meta(tmp_path):
    """The parsed kwargs must be exactly what ``SparseDiT`` accepts — on meta to stay light."""
    stage = stage_from_config(REAL_512)
    with torch.device("meta"):
        model = SparseDiT(**stage.denoiser)
    assert model.patch_size == 8
    assert model.window_size == 32
    assert model.shift_window == 16
    assert len(model.blocks) == 22


def test_rejects_resolution_mismatch():
    with pytest.raises(ValueError):
        stage_from_config(REAL_512, resolution=1024)


def test_rejects_missing_denoiser_keys():
    broken = {**REAL_512, "denoiser": {k: v for k, v in REAL_512["denoiser"].items() if k != "window_size"}}
    with pytest.raises(ValueError):
        stage_from_config(broken)


def test_rejects_odd_heads_and_indivisible_hidden():
    odd = {**REAL_512, "denoiser": {**REAL_512["denoiser"], "num_heads": 15}}
    with pytest.raises(ValueError):
        stage_from_config(odd)
    indiv = {**REAL_512, "denoiser": {**REAL_512["denoiser"], "hidden_size": 1537}}
    with pytest.raises(ValueError):
        stage_from_config(indiv)


def test_stage_folder():
    assert stage_folder(512) == "shape_transformers_512"
    assert stage_folder(1536) == "shape_transformers_1536"
    with pytest.raises(ValueError):
        stage_folder(768)


def test_signature_detects_a_stage_file(tmp_path):
    from thenoise.utils.safetensors import read_header

    tensors = {
        "x_embedder.weight": torch.zeros(1536, 512),
        "blocks.0.attn2.to_k.weight": torch.zeros(1536, 5120),
        "decoder.input_proj.weight": torch.zeros(4, 1),
    }
    path = tmp_path / "model.safetensors"
    safetensors_torch.save_file(tensors, str(path))
    assert read_header(str(path)).identifies(STAGE_SIGNATURE)
    # A file missing one of the signature keys is not a stage.
    (tmp_path / "partial.safetensors")
    partial = tmp_path / "partial.safetensors"
    safetensors_torch.save_file({"x_embedder.weight": torch.zeros(8, 8)}, str(partial))
    assert not read_header(str(partial)).identifies(STAGE_SIGNATURE)


def _write_stage(root, resolution, patch_size, window_size):
    folder = root / stage_folder(resolution)
    folder.mkdir(parents=True)
    denoiser = {**REAL_512["denoiser"], "window_size": window_size,
                "shift_window": window_size // 2, "patch_size": patch_size}
    (folder / "config.json").write_text(__import__("json").dumps({
        "resolution": resolution, "mc_threshold": REAL_512["mc_threshold"],
        "image_size": resolution, "denoiser": denoiser, "sampling": REAL_512["sampling"],
    }), encoding="utf-8")


def test_resolve_directory_reads_every_stage(tmp_path):
    _write_stage(tmp_path, 512, 8, 32)
    _write_stage(tmp_path, 1024, 8, 64)
    (tmp_path / "model_index.json").write_text(__import__("json").dumps({
        "image_encoder": "facebook/dinov3-vith16plus-pretrain-lvd1689m",
        "inference_dtype": "bfloat16",
    }), encoding="utf-8")

    directory = resolve_directory(tmp_path)
    assert [s.resolution for s in directory.stages] == [512, 1024]
    assert directory.stages[1].denoiser["window_size"] == 64
    assert directory.image_encoder == "facebook/dinov3-vith16plus-pretrain-lvd1689m"
    assert directory.inference_dtype == "bfloat16"


def test_resolve_directory_single_stage(tmp_path):
    _write_stage(tmp_path, 1024, 8, 64)
    directory = resolve_directory(tmp_path)
    assert [s.resolution for s in directory.stages] == [1024]
    assert directory.image_encoder is None


def test_resolve_directory_rejects_empty(tmp_path):
    with pytest.raises(ValueError):
        resolve_directory(tmp_path)


def test_resolve_stages_from_recipe_roles(tmp_path):
    # A safetensors-only store fetch: no config.json on disk, so the embedded table answers.
    weights = {res: tmp_path / f"s{res}.safetensors" for res in (512, 1024, 1536)}
    for path in weights.values():
        path.write_bytes(b"")  # resolve_stages reads only the config, never the weights
    paths = {"main": str(weights[512]), "shape_1024": str(weights[1024]),
             "shape_1536": str(weights[1536])}
    resolved = resolve_stages(paths)
    assert [stage.resolution for stage, _ in resolved] == [512, 1024, 1536]
    windows = {stage.resolution: stage.denoiser["window_size"] for stage, _ in resolved}
    assert windows == {512: 32, 1024: 64, 1536: 96}
    thresholds = {stage.resolution: stage.mc_threshold for stage, _ in resolved}
    assert thresholds == {512: 0.1, 1024: 0.0, 1536: 0.0}


def test_resolve_stages_scans_local_repo(tmp_path):
    _write_stage(tmp_path, 512, 8, 32)
    _write_stage(tmp_path, 1024, 8, 64)
    (tmp_path / stage_folder(512) / "model.safetensors").write_bytes(b"")
    (tmp_path / stage_folder(1024) / "model.safetensors").write_bytes(b"")
    resolved = resolve_stages({}, root=tmp_path)
    assert [stage.resolution for stage, _ in resolved] == [512, 1024]


def test_resolve_stages_prefers_disk_config_over_embedded(tmp_path):
    _write_stage(tmp_path, 1024, 8, 64)              # a real config.json beside the weight
    weight = tmp_path / stage_folder(1024) / "model.safetensors"
    weight.write_bytes(b"")
    resolved = resolve_stages({"shape_1024": str(weight)})
    assert resolved[0][0].denoiser["window_size"] == 64   # from disk, not embedded default


def test_resolve_stages_rejects_nothing():
    with pytest.raises(ValueError):
        resolve_stages({})
