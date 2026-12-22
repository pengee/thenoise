"""Tests for the pure-PyTorch cudavoxelize port in thenoise.dit.direct3dv3.voxelization.

The brute-force reference below re-implements voxel_kernel.cu directly (per-triangle
AABB -> inflate by int(8.0+1)=9 -> 13-axis triangle-vs-cube SAT per cell, then the
reference's dilation-and-patch step) so the ported vectorized SAT can be checked
exactly on tiny grids.
"""
import math
from itertools import product

import pytest
import torch

from thenoise.dit.direct3dv3 import voxelization
from thenoise.dit.direct3dv3.voxelization import mesh_patches, voxelize


def _octahedron():
    r = 0.45
    vertices = torch.tensor(
        [
            [r, 0.0, 0.0],
            [-r, 0.0, 0.0],
            [0.0, r, 0.0],
            [0.0, -r, 0.0],
            [0.0, 0.0, r],
            [0.0, 0.0, -r],
        ],
        dtype=torch.float32,
    )
    faces = torch.tensor(
        [
            [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
            [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5],
        ],
        dtype=torch.int32,
    )
    return vertices, faces


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sat(rel, half):
    """Triangle (relative to cube center) vs cube of half width `half`: 13 SAT axes."""
    e0 = _sub(rel[1], rel[0])
    e1 = _sub(rel[2], rel[1])
    e2 = _sub(rel[0], rel[2])
    axes = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), _cross(e0, e1)]
    for e in (e0, e1, e2):
        axes.append((0.0, -e[2], e[1]))
        axes.append((e[2], 0.0, -e[0]))
        axes.append((-e[1], e[0], 0.0))
    for ax in axes:
        if ax[0] == 0.0 and ax[1] == 0.0 and ax[2] == 0.0:
            continue  # A zero vector cannot define a separating axis.
        proj = [_dot(v, ax) for v in rel]
        r = half * (abs(ax[0]) + abs(ax[1]) + abs(ax[2]))
        if min(proj) > r or max(proj) < -r:
            return False
    return True


def _brute_patches(vertices, faces, dim, patch_size):
    """Straightforward per-triangle/per-voxel port of the CUDA kernel + patch step."""
    verts = [tuple(float(c) * 0.5 for c in vertices[i]) for i in range(len(vertices))]
    half = 0.5 / (dim - 1)
    pad = int(8.0 + 1)
    occupied = set()
    for face in faces:
        tri = [verts[int(face[a])] for a in range(3)]
        box = []
        for a in range(3):
            gmin = max(0, int(math.floor((min(v[a] for v in tri) + 0.5) * (dim - 1))))
            gmax = min(dim - 1, int(math.floor((max(v[a] for v in tri) + 0.5) * (dim - 1))))
            box.append((max(0, gmin - pad), min(dim - 1, gmax + pad)))
        for i in range(box[0][0], box[0][1] + 1):
            for j in range(box[1][0], box[1][1] + 1):
                for k in range(box[2][0], box[2][1] + 1):
                    center = tuple(g / (dim - 1) - 0.5 + half for g in (i, j, k))
                    rel = [_sub(v, center) for v in tri]
                    if _sat(rel, half):
                        occupied.add((i, j, k))
    grid = dim // patch_size
    patches = set()
    for p in occupied:
        lo = tuple(c // patch_size for c in p)
        hi = tuple(min(c + 1, dim - 1) // patch_size for c in p)
        for corner in product(*zip(lo, hi)):
            patches.add((0,) + corner)
    return patches


def _check_shape(coords, dim, patch_size):
    grid = dim // patch_size
    assert coords.ndim == 2 and coords.shape[1] == 4
    assert coords.dtype == torch.long
    assert len(coords) > 0
    assert torch.count_nonzero(coords[:, 0]) == 0  # batch column is all zeros
    assert bool(((coords[:, 1:] >= 0) & (coords[:, 1:] < grid)).all())
    assert len(set(map(tuple, coords.tolist()))) == len(coords)  # no duplicate tokens


def test_exports():
    assert voxelization.__all__ == ["voxelize", "mesh_patches"]


def test_octahedron_token_grid():
    vertices, faces = _octahedron()
    dim, patch = 32, 8
    coords = mesh_patches(vertices, faces, resolution=dim, patch_size=patch, max_tokens=64)
    _check_shape(coords, dim, patch)


def test_single_triangle_matches_brute_force():
    # One big triangle in the z=0 plane covering the grid center (x0.5 -> +-0.2 world).
    vertices = torch.tensor(
        [[-0.4, -0.4, 0.0], [0.4, -0.4, 0.0], [0.0, 0.4, 0.0]], dtype=torch.float32
    )
    faces = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    dim, patch = 16, 4
    coords = voxelize(vertices, faces, dim=dim, patch_size=patch)
    _check_shape(coords, dim, patch)
    assert set(map(tuple, coords.tolist())) == _brute_patches(vertices, faces, dim, patch)


def test_octahedron_matches_brute_force():
    vertices, faces = _octahedron()
    dim, patch = 16, 8
    coords = voxelize(vertices, faces, dim=dim, patch_size=patch)
    _check_shape(coords, dim, patch)
    assert set(map(tuple, coords.tolist())) == _brute_patches(vertices, faces, dim, patch)


def test_scale_down_never_exceeds_max_tokens():
    vertices, faces = _octahedron()
    try:
        coords = mesh_patches(vertices, faces, resolution=32, patch_size=8, max_tokens=1)
    except ValueError:
        pass  # The reference raises when the mesh cannot free enough patches.
    else:
        assert len(coords) <= 1


def test_scale_down_raises_when_packs_into_one_patch():
    # grid == 1, so at least one token is always occupied: max_tokens=0 must hit the
    # reference's "needs at least" ValueError, not an infinite loop.
    vertices, faces = _octahedron()
    with pytest.raises(ValueError, match="needs at least"):
        mesh_patches(vertices, faces, resolution=8, patch_size=8, max_tokens=0)


def test_zero_extent_raises():
    vertices = torch.zeros(4, 3)
    faces = torch.tensor([[0, 1, 2], [1, 3, 0]], dtype=torch.int32)
    with pytest.raises(ValueError, match="zero extent"):
        mesh_patches(vertices, faces, resolution=16, patch_size=8, max_tokens=64)
