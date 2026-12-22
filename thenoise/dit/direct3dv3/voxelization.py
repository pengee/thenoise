"""Pure-PyTorch replacement for the ``cudavoxelize`` CUDA extension of Direct3D-V3.

The reference wrapper (``Direct3D-V3/direct3d/utils/voxelization.py``) allocates a
``dim ** 3`` boolean grid and fills it with ``cudavoxelize.voxelize(vertices, faces,
voxel, len(faces), dim, 8.0)``. The kernel (``third_party/voxelization/src/voxel_kernel.cu``)
processes one triangle per thread:

1. Compute the triangle AABB in grid coordinates with ``i = floorf((x + 0.5) * (dim - 1))``
   (grid spans ``[-0.5, 0.5]``, point ``i`` maps to ``i / (dim - 1) - 0.5``).
2. Inflate the AABB by ``int(threshold + 1) == 9`` cells per axis (threshold is the
   hard-coded ``8.0``), clamped to ``[0, dim - 1]``.
3. For every cell in the inflated box, treat the cell as a cube of half width
   ``half = 0.5 / (dim - 1)`` centered at ``i / (dim - 1) - 0.5 + half`` and mark the
   cell ``True`` iff the cube intersects the triangle. The test is the standard
   triangle-vs-AABB separating-axis test over 13 axes: the 3 cube axes, the triangle
   normal ``cross(e0, e1)``, and the 9 ``cross(edge, cube_axis)`` axes. A zero-length
   axis never separates. All arithmetic is ``float`` (float32).

This module reproduces that occupancy bit-for-bit in float32, but vectorizes the SAT
over (triangle, candidate-cell) pairs instead of one thread per triangle. The pair
list is processed in bounded windows purely to cap peak memory; the marking is a
scatter of ``True`` exactly like the kernel's ``voxel[idx] = true``, so the window
size cannot change the result.

The dilation-and-patch step (occupied voxel -> dilated patch tokens) is kept verbatim
from the reference, as is ``mesh_patches``.
"""
from itertools import product

import torch

__all__ = ["voxelize", "mesh_patches"]

# The reference launches the kernel with threshold=8.0, so each triangle's grid AABB
# is inflated by int(8.0 + 1) = 9 cells along every axis before the SAT test.
_THRESHOLD = 8.0

# Maximum number of (triangle, cell) SAT pairs evaluated per vectorized batch. This
# only bounds peak memory; results are independent of it.
_PAIR_BUDGET = 1 << 20


def _occupancy(vertices, faces, dim):
    """Boolean ``[dim ** 3]`` grid: a voxel is True iff its cube intersects a triangle.

    ``vertices`` are float32 world coordinates (already scaled by 0.5 by the caller),
    ``faces`` an int64 ``[F, 3]`` index tensor. Mirrors ``updateSDF()`` +
    ``triangleIntersectsCube()`` from voxel_kernel.cu.
    """
    device = vertices.device
    voxel = torch.zeros(dim**3, device=device, dtype=torch.bool)
    if faces.shape[0] == 0:
        return voxel

    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]  # [F, 3] float32

    step = dim - 1
    mins = torch.minimum(torch.minimum(v0, v1), v2)
    maxs = torch.maximum(torch.maximum(v0, v1), v2)
    # int(floorf((coord + 0.5f) * (DIM-1))) in float32, then clamp + inflate + clamp.
    lo = torch.floor((mins + 0.5) * step).to(torch.int64)
    hi = torch.floor((maxs + 0.5) * step).to(torch.int64)
    pad = int(_THRESHOLD + 1)
    lo = (lo - pad).clamp_(0, dim - 1)
    hi = (hi + pad).clamp_(0, dim - 1)

    ni = hi[:, 0] - lo[:, 0] + 1
    nj = hi[:, 1] - lo[:, 1] + 1
    nk = hi[:, 2] - lo[:, 2] + 1
    counts = ni * nj * nk
    starts = counts.cumsum(0) - counts
    total = int(counts.sum())
    half = vertices.new_tensor(0.5) / step

    pos = 0
    while pos < total:
        end = min(pos + _PAIR_BUDGET, total)
        # Triangles with at least one rank inside [pos, end), and their slice bounds.
        sel = ((starts < end) & (starts + counts > pos)).nonzero().flatten()
        a = starts[sel].clamp_min(pos)
        b = (starts[sel] + counts[sel]).clamp_max(end)
        n = b - a
        tri = torch.repeat_interleave(sel, n)
        # Rank within each triangle's (i, j, k) enumeration, offset by the window cut.
        base = torch.repeat_interleave(a - starts[sel], n)
        local = torch.arange(int(n.sum()), device=device) - torch.repeat_interleave(
            n.cumsum(0) - n, n
        )
        rank = base + local

        gi = lo[tri, 0] + rank // (ni[tri] * nj[tri])
        gj = lo[tri, 1] + (rank // nk[tri]) % nj[tri]
        gk = lo[tri, 2] + rank % nk[tri]

        # queryPoint = i/(DIM-1) - 0.5; box_center = queryPoint + 0.5f/(DIM-1).
        center = (
            torch.stack((gi, gj, gk), dim=1).to(torch.float32) / step - 0.5 + half
        )
        tv = torch.stack((v0[tri], v1[tri], v2[tri]), dim=1) - center.unsqueeze(1)
        hit = _sat_hit(tv, half)
        voxel[((gi * dim + gj) * dim + gk)[hit]] = True
        pos = end
    return voxel


def _sat_hit(tv, half):
    """13-axis SAT: True per pair where the triangle ``tv`` [P, 3, 3] touches the cube.

    ``tv`` are triangle vertices relative to the cube center; ``half`` is the cube
    half width (a float32 scalar tensor). Follows ``overlapOnAxis``: overlap iff the
    triangle's projection interval meets ``[-r, r]`` with ``r = half * |axis|_1``;
    a strictly zero axis never separates (matching the kernel's zero check).
    """
    e0 = tv[:, 1] - tv[:, 0]
    e1 = tv[:, 2] - tv[:, 1]
    e2 = tv[:, 0] - tv[:, 2]
    zeros = torch.zeros_like(e0[:, :1])
    axes = (
        # Three cube axes.
        tv.new_tensor((1.0, 0.0, 0.0)),
        tv.new_tensor((0.0, 1.0, 0.0)),
        tv.new_tensor((0.0, 0.0, 1.0)),
        # Triangle normal.
        torch.linalg.cross(e0, e1, dim=-1),
        # Nine cross products of triangle edges and cube axes (sign irrelevant to
        # this test; component order mirrors the kernel verbatim).
        torch.stack((zeros, -e0[:, 2:3], e0[:, 1:2]), dim=-1),
        torch.stack((zeros, -e1[:, 2:3], e1[:, 1:2]), dim=-1),
        torch.stack((zeros, -e2[:, 2:3], e2[:, 1:2]), dim=-1),
        torch.stack((e0[:, 2:3], zeros, -e0[:, 0:1]), dim=-1),
        torch.stack((e1[:, 2:3], zeros, -e1[:, 0:1]), dim=-1),
        torch.stack((e2[:, 2:3], zeros, -e2[:, 0:1]), dim=-1),
        torch.stack((-e0[:, 1:2], e0[:, 0:1], zeros), dim=-1),
        torch.stack((-e1[:, 1:2], e1[:, 0:1], zeros), dim=-1),
        torch.stack((-e2[:, 1:2], e2[:, 0:1], zeros), dim=-1),
    )

    hit = torch.ones(tv.shape[0], dtype=torch.bool, device=tv.device)
    for axis in axes:
        axis = axis.reshape(-1, 3)
        proj = (tv * axis.unsqueeze(1)).sum(-1)  # [P, 3] vertex projections
        r = half * axis.abs().sum(-1)
        overlap = (proj.min(dim=1).values <= r) & (proj.max(dim=1).values >= -r)
        # A zero vector cannot define a separating axis.
        overlap |= (axis == 0).all(dim=1)
        hit &= overlap
    return hit


def voxelize(vertices, faces, dim, patch_size):
    vertices = vertices.to(torch.float32).contiguous() * 0.5
    faces = faces.to(device=vertices.device, dtype=torch.int32).contiguous()
    voxel = _occupancy(vertices, faces.long(), dim)
    voxel = voxel.view(dim, dim, dim)
    grid = dim // patch_size
    occupied = torch.zeros(grid**3, device=vertices.device, dtype=torch.bool)
    # Dilate each occupied voxel by one positive neighbor along each axis.
    # Accumulate directly in patch space so the full dilated voxel set is never materialized.
    for start in range(0, dim, 128):
        points = voxel[start : start + 128].nonzero()
        points[:, 0] += start
        lo = points // patch_size
        hi = (points + 1).clamp_max_(dim - 1) // patch_size
        for x, y, z in product((lo, hi), repeat=3):
            occupied[(x[:, 0] * grid + y[:, 1]) * grid + z[:, 2]] = True
    coords = occupied.reshape(grid, grid, grid).nonzero()
    return torch.cat((torch.zeros_like(coords[:, :1]), coords), dim=1)


def mesh_patches(vertices, faces, resolution, patch_size, max_tokens):
    low, high = vertices.amin(dim=0), vertices.amax(dim=0)
    extent = (high - low).max()
    if extent <= 0:
        raise ValueError("The coarse mesh has zero extent.")
    centered = (vertices - (low + high) / 2) * (1.9 / extent)
    scale = 1.0
    while True:
        coords = voxelize(centered * scale, faces, dim=resolution, patch_size=patch_size)
        if not len(coords):
            raise ValueError(f"No occupied patches at resolution {resolution}.")
        if len(coords) <= max_tokens:
            return coords
        # Once the centered mesh fits inside the central voxel, further scaling cannot free patches.
        if scale < 1 / (resolution - 1):
            raise ValueError(f"At resolution {resolution} the mesh needs at least {len(coords)} tokens.")
        scale *= 0.99
