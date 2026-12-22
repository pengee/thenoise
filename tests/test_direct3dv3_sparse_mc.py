"""CPU tests for the ported Direct3D-V3 sparse marching cubes and hole filling.

``fill_holes`` is pure torch/numpy and must run everywhere; the ``sparse_mc`` mesh
extraction test pulls the classic triangle table from scikit-image, so it skips
gracefully when skimage is absent, while a companion test proves the module still
imports without it.
"""
import sys
import warnings

import pytest
import torch

from thenoise.dit.direct3dv3.fill_holes import fill_holes_torch

VOXEL_SIZE = 8
PATCH_SIZE = 2


def _boundary_edges(faces):
    # Directed half-edges grouped undirected; a boundary edge is owned by exactly one face.
    edges = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    keys = edges.amin(1).long() * 100000 + edges.amax(1)
    _, counts = torch.unique(keys, return_counts=True)
    return int((counts == 1).sum())


def _square_ring():
    """Flat frame around a unit square hole: its inner and outer loops are open."""
    #       H--G          outer square E..H, inner square A..D (the hole), all z = 0
    #       |  |
    #   E---A--B---F
    #       |  |
    #       D--C
    vertices = torch.tensor([
        [0.0, 0.0, 0.0],   # A
        [1.0, 0.0, 0.0],   # B
        [1.0, 1.0, 0.0],   # C
        [0.0, 1.0, 0.0],   # D
        [-1.0, -1.0, 0.0], # E
        [2.0, -1.0, 0.0],  # F
        [2.0, 2.0, 0.0],   # G
        [-1.0, 2.0, 0.0],  # H
    ])
    faces = torch.tensor([
        [0, 1, 5], [0, 5, 4],  # strip AB / FE
        [1, 2, 6], [1, 6, 5],  # strip BC / GF
        [2, 3, 7], [2, 7, 6],  # strip CD / HG
        [3, 0, 4], [3, 4, 7],  # strip DA / EH
    ], dtype=torch.long)
    return vertices, faces


def test_fill_holes_triangulates_square_hole():
    vertices, faces = _square_ring()
    assert _boundary_edges(faces) == 8  # inner square + outer square
    filled = fill_holes_torch(vertices, faces)
    assert len(filled) > len(faces)
    assert len(filled) == len(faces) + 4  # one fan of two triangles per closed loop
    new_faces = filled[len(faces):]
    # New faces must reference only existing vertices and leave no boundary edge behind.
    assert int(new_faces.min()) >= 0 and int(new_faces.max()) < len(vertices)
    assert bool(torch.equal(filled[: len(faces)], faces))
    assert _boundary_edges(filled) == 0


def test_fill_holes_respects_max_edge_length():
    vertices, faces = _square_ring()
    # Every loop edge here is longer than 0.1, so (like the CUDA kernel) no loop is filled.
    unchanged = fill_holes_torch(vertices, faces, max_edge_length=0.1)
    assert len(unchanged) == len(faces)


def test_fill_holes_keeps_closed_mesh_untouched():
    vertices = torch.tensor([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    faces = torch.tensor([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=torch.long)
    filled = fill_holes_torch(vertices, faces)
    assert filled.shape == faces.shape
    assert _boundary_edges(filled) == 0


def _toy_latent():
    """Sphere-like SDF over the eight 2x2x2 patches covering voxels [0, 4) ** 3."""
    latent_index = torch.tensor(
        [[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=torch.long)
    i = torch.arange(PATCH_SIZE**3)
    offsets = torch.stack((i // PATCH_SIZE**2, i // PATCH_SIZE % PATCH_SIZE, i % PATCH_SIZE), 1)
    coords = latent_index[:, None] * PATCH_SIZE + offsets
    centre = torch.tensor([1.5, 1.5, 1.5])
    latent_sdf = ((coords - centre) ** 2).sum(-1) - 2.25  # negative inside radius 1.5
    return latent_sdf.float(), latent_index


def test_sparse_mc_infer_extracts_toy_surface():
    # Carves on the vendored marching-cubes table; needs no scikit-image.
    from thenoise.dit.direct3dv3.sparse_mc import sparse_mc_infer

    latent_sdf, latent_index = _toy_latent()
    assert latent_sdf.shape == (len(latent_index), PATCH_SIZE**3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # hole filling must not warn-and-skip
        vertices, faces = sparse_mc_infer(latent_sdf, latent_index, VOXEL_SIZE, PATCH_SIZE, 0.0)

    assert vertices.ndim == 2 and vertices.shape[1] == 3
    assert vertices.is_floating_point()
    assert faces.ndim == 2 and faces.shape[1] == 3
    assert not faces.is_floating_point()
    assert len(faces) > 0
    assert int(faces.min()) >= 0 and int(faces.max()) < len(vertices)
    assert bool(torch.isfinite(vertices).all())
    # get_mesh maps the voxel grid onto the unit cube, so coords stay inside [-0.5, 0.5].
    assert bool((vertices >= -0.5 - 1e-6).all() and (vertices <= 0.5 + 1e-6).all())


def test_sparse_mc_infer_rejects_empty_input():
    from thenoise.dit.direct3dv3.sparse_mc import sparse_mc_infer

    with pytest.raises(ValueError, match="empty"):
        sparse_mc_infer(torch.zeros(0, PATCH_SIZE**3), torch.zeros(0, 3, dtype=torch.long),
                        VOXEL_SIZE, PATCH_SIZE, 0.0)


def test_sparse_mc_runs_without_skimage(monkeypatch):
    """The vendored table means the cascade needs no scikit-image, import or invoke."""
    import builtins
    import importlib

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "skimage" or name.startswith("skimage."):
            raise ImportError(f"simulated absence of {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", fake_import)
    saved = {k: m for k, m in sys.modules.items() if k == "skimage" or k.startswith("skimage.")}
    saved_mc = sys.modules.pop("thenoise.dit.direct3dv3.sparse_mc", None)
    for name in saved:
        del sys.modules[name]
    try:
        module = importlib.import_module("thenoise.dit.direct3dv3.sparse_mc")
        table = module._cases_classic()          # served from the vendored npz, not skimage
        assert table.shape == (256, 16)
        latent_sdf, latent_index = _toy_latent()
        verts, faces = module.sparse_mc_infer(latent_sdf, latent_index, VOXEL_SIZE, PATCH_SIZE, 0.0)
        assert verts.shape[1] == 3 and faces.shape[1] == 3 and verts.shape[0] > 0
    finally:
        for name in list(sys.modules):
            if name == "skimage" or name.startswith("skimage."):
                del sys.modules[name]
        if saved_mc is not None:                 # restore the shared, table-warm module
            sys.modules["thenoise.dit.direct3dv3.sparse_mc"] = saved_mc
        sys.modules.update(saved)
        if saved_mc is not None:
            sys.modules["thenoise.dit.direct3dv3.sparse_mc"] = saved_mc
