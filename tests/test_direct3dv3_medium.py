"""CPU tests for the mesh-medium changes Direct3D-V3 needs (milestone M5/M11 wire).

All additive: they prove the four new D3V3 ``ShapeOptions`` validate, that a model which
does not list them still refuses them (so Hunyuan3D is untouched), that the shared
coarse-mesh reader round-trips a mesh through the existing writer, and that a resolved
request can carry a coarse mesh.
"""
import types

import pytest

torch = pytest.importorskip("torch")

from thenoise.mesh.options import ShapeOptions, fields_of, in_stage, SAMPLING, CUT
from thenoise.mesh.read import load_coarse
from thenoise.mesh.write import write_glb, write_obj
from thenoise.mesh.extract import Mesh

D3V3_FIELDS = ("scale", "resolution", "max_tokens")


def _model(fields, name="fake"):
    return types.SimpleNamespace(MESH_FIELDS=fields, name=name)


def _pref(defaults, request=None):
    """Mimic the model's pref chain: a set request value wins, else the declared default."""
    def pref(name):
        if request is not None:
            value = getattr(request, name, None)
            if value is not None:
                return value
        if name not in defaults:
            raise KeyError(name)
        return defaults[name]
    return pref


def _request(**over):
    base = {one: None for one in ShapeOptions.__dataclass_fields__}
    base.update(over)
    return types.SimpleNamespace(**base)


def test_new_fields_declared_in_stage():
    # The two live D3V3 per-request knobs land in the sampling stage.
    assert in_stage(SAMPLING) == ("latents", "resolution", "max_tokens")


def test_d3v3_model_resolves_its_fields():
    request = _request(resolution=1024, max_tokens=100000)
    model = _model(D3V3_FIELDS)
    fields = fields_of(request, model, _pref({"scale": 1.0, "resolution": 1024,
                                              "max_tokens": 180000}, request))
    assert fields["resolution"] == 1024
    assert fields["max_tokens"] == 100000


def test_d3v3_defaults_apply_when_unset():
    request = _request()
    fields = fields_of(request, _model(D3V3_FIELDS),
                       _pref({"scale": 1.0, "resolution": 1024, "max_tokens": 180000}, request))
    assert fields["resolution"] == 1024 and fields["max_tokens"] == 180000


def test_hunyuan_style_model_still_refuses_d3v3_fields():
    # A model that lists only its own fields must refuse the new ones.
    hunyuan = _model(("scale", "latents", "octree_resolution", "bounds", "mc_level"))
    with pytest.raises(ValueError):
        fields_of(_request(resolution=512), hunyuan,
                  _pref({"scale": 1.0, "latents": 4096, "octree_resolution": 384,
                         "bounds": 1.0, "mc_level": 0.002}))


def test_resolution_choice_enforced():
    with pytest.raises(ValueError):
        ShapeOptions(resolution=768)


def test_bounds_enforced():
    with pytest.raises(ValueError):
        ShapeOptions(max_tokens=0)


def _cube():
    v = torch.tensor([[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5],
                      [-0.5, 0.5, -0.5], [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5],
                      [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]], dtype=torch.float32)
    f = torch.tensor([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                      [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]],
                     dtype=torch.long)
    return Mesh(v, f)


def test_load_coarse_roundtrips_glb(tmp_path):
    cube = _cube()
    path = tmp_path / "coarse.glb"
    write_glb(cube, path)
    got = load_coarse(path.read_bytes(), extension="glb")
    assert got.faces.shape[0] == 12
    # glb stores positions/normals; vertices match to float precision.
    assert torch.allclose(got.vertices.sort(dim=0).values, cube.vertices.sort(dim=0).values, atol=1e-5)


def test_load_coarse_roundtrips_obj(tmp_path):
    cube = _cube()
    path = tmp_path / "coarse.obj"
    write_obj(cube, path)
    got = load_coarse(path.read_bytes(), extension="obj")
    assert got.faces.shape[0] == 12
    assert int(got.faces.max()) < got.vertices.shape[0]


def test_load_coarse_rejects_garbage():
    with pytest.raises(ValueError):
        load_coarse(b"not a mesh at all")


def test_resolved_mesh_carries_and_publishes_coarse_flag():
    from thenoise.mesh.spec import ResolvedMesh
    from thenoise.mesh.finish.options import MeshFinishOptions
    rm = ResolvedMesh(
        images=(), steps=15, sigmas=None, flow_shift=None, guidance_scale=4.0,
        sampler="euler", optimizations=(), seed=1, output_format="glb", fields={},
        lora_specs={}, finish=MeshFinishOptions(), coarse_mesh=b"glTF....",
    )
    assert rm.public()["coarse_mesh"] is True
