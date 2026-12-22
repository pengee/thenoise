"""Hole filling for sparse marching-cubes meshes (CPU port of ``fillhole_cpp``).

Faithful port of Direct3D-V3's ``direct3d/utils/fill_holes.py``: the torch-side
boundary detection, the pruning of faces that own shared/boundary edges, and the
``fill_holes_torch`` signature are unchanged. The only difference is that the CUDA
extension call (``fillhole_cpp.fill_hole_cuda1``) is replaced by a pure-PyTorch/CPU
ear-clipping triangulation of each closed boundary loop, ported from
``third_party/fill_holes/src/fillhole.cpp`` (loop building) and
``fillhole_kernel.cu`` (Newell normals, reflex-aware angle scores, the
``edge_within_limit`` guard and the existing-edge penalty).

The fill is best-effort polish: a loop that cannot be closed or clipped without a
degenerate triangle is skipped instead of failing the whole call, mirroring how
upstream treats hole filling as optional (warn-and-skip). Unlike the CUDA kernel,
candidate ears whose new diagonal crosses a remaining loop edge are also rejected,
which keeps the emitted fan non-self-intersecting at negligible cost.
"""
import math

import numpy as np
import torch

__all__ = ["fill_holes_torch"]

_EPS = 1e-9


def _group_edges(faces, num_vertices):
    # Keep directed edges for the boundary winding, group their undirected keys.
    edges = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    keys = edges.amin(1).long() * num_vertices + edges.amax(1)
    unique, inverse, counts = torch.unique(keys, return_inverse=True, return_counts=True)
    first = torch.full_like(unique, len(edges))
    first.scatter_reduce_(0, inverse, torch.arange(len(edges), device=faces.device), reduce="amin")
    return edges, unique, counts, first


def fill_holes_torch(vertices, faces, *, max_edge_length=None):
    """Fill complete boundary loops whose triangle edges fit the limit in vertex units."""
    if not faces.numel():
        return faces
    num_vertices = len(vertices)
    edges, unique, counts, first = _group_edges(faces, num_vertices)
    face_ids = first[counts == 1] % len(faces)
    ids, number = torch.unique(face_ids, return_counts=True)
    keep = torch.ones(len(faces), device=faces.device, dtype=torch.bool)
    keep[ids[number == 2]] = False
    # Edges were concatenated by side, so the owning face is the index modulo face count.
    keep[first[counts > 2] % len(faces)] = False
    if not keep.all():
        faces = faces[keep]
        if not len(faces):
            return faces
        edges, unique, counts, first = _group_edges(faces, num_vertices)

    boundary = first[counts == 1]
    if not len(boundary):
        return faces
    _, inverse, counts = torch.unique(boundary % len(faces), return_inverse=True, return_counts=True)
    boundary_edges = edges[boundary[counts[inverse] < 3]][:, [1, 0]]
    if not len(boundary_edges):
        return faces
    unique_edges = torch.stack((unique // num_vertices, unique % num_vertices), dim=1)
    filled = _triangulate_loops(vertices, boundary_edges, unique_edges, max_edge_length)
    if filled is None or not filled.numel():
        return faces
    # Some builds return a sentinel triangle when no closed loop is found.
    if filled.shape == (1, 3) and (filled == -1).all():
        return faces
    low, high = torch.aminmax(filled)
    if low < 0 or high >= num_vertices:
        raise RuntimeError("Hole filling returned a face with an invalid vertex index.")
    return torch.cat((faces, filled.to(device=faces.device, dtype=faces.dtype)))


def _triangulate_loops(vertices, boundary_edges, unique_edges, max_edge_length):
    """Ear-clip every closed boundary loop, returning new faces as (K, 3) int32."""
    loops = _build_boundary_loops(boundary_edges.cpu().tolist())
    if not loops:
        return torch.empty((0, 3), dtype=torch.int32, device=vertices.device)
    positions = vertices.detach().double().cpu().numpy()
    # Same membership set the CUDA kernel binary-searches over (min, max) endpoint pairs.
    edge_keys = frozenset((u, v) if u <= v else (v, u) for u, v in unique_edges.cpu().tolist())
    limit_sq = None if max_edge_length is None else float(max_edge_length) ** 2
    triangles = []
    for loop in loops:
        try:
            clipped = _ear_clip_loop(loop, positions, edge_keys, limit_sq)
        except Exception:  # noqa: BLE001 - one bad loop must never sink the whole mesh
            clipped = None
        if clipped:
            triangles.extend(clipped)
    if not triangles:
        return torch.empty((0, 3), dtype=torch.int32, device=vertices.device)
    return torch.tensor(triangles, dtype=torch.int32, device=vertices.device)


def _build_boundary_loops(boundary_edges):
    # Port of build_boundary_loops1(): follow the directed boundary edges so each walk
    # that returns to its start vertex becomes one closed loop of >= 3 vertices.
    edge_map = {}
    edge_stat = {}
    for v0, v1 in boundary_edges:
        edge_map.setdefault(v0, []).append(v1)
        edge_stat[v0] = 0
        edge_stat[v1] = 0
    visited = set()
    loops = []
    for start in sorted(edge_map):  # std::map iterates by key in the C++ original
        if start in visited:
            continue
        loop = [start]
        temp_visited = {start}
        visited.add(start)
        curr, prev, next_v = start, -1, -1
        while True:
            neighbors = edge_map.get(curr)
            if not neighbors:
                break
            if len(neighbors) == 1 or prev == -1:
                next_v = neighbors[0]
            else:
                # Vertices where loops touch: alternate between the two outgoing edges.
                next_v = neighbors[edge_stat.get(curr, 0) % 2]
            if next_v == -1 or next_v in temp_visited:
                break
            loop.append(next_v)
            temp_visited.add(next_v)
            prev, curr = curr, next_v
        if next_v != loop[0]:
            # The walk died on an open path: bump the alternation state and give up here.
            edge_stat[next_v] = edge_stat.get(next_v, 0) + 1
            continue
        if len(loop) >= 3:
            for v in loop:
                edge_stat[v] += 1
                visited.add(v)
            loops.append(loop)
    return loops


def _ear_clip_loop(loop, positions, edge_keys, limit_sq):
    """Clip one closed loop into triangles; return None when the loop is unusable."""
    n = len(loop)
    if n < 3:
        return None
    if limit_sq is not None:
        # The CUDA kernel skips a whole loop when any of its own edges exceeds the limit.
        for i in range(n):
            if _dist_sq(positions[loop[i]], positions[loop[(i + 1) % n]]) > limit_sq:
                return None
    normal = _newell_normal(loop, positions)
    projected = _project(loop, positions, normal)
    remaining = list(loop)
    triangles = []
    while len(remaining) > 2:
        m = len(remaining)
        best_angle, best = float("inf"), -1
        for i in range(m):
            prev_v, curr_v, next_v = remaining[i - 1], remaining[i], remaining[(i + 1) % m]
            # The two existing sides were checked earlier; only the new diagonal needs a check.
            if limit_sq is not None and _dist_sq(positions[prev_v], positions[next_v]) > limit_sq:
                continue
            if _diagonal_crosses(projected, remaining, i):
                continue
            angle = _angle_score(positions[prev_v], positions[curr_v], positions[next_v], normal)
            diagonal = (prev_v, next_v) if prev_v <= next_v else (next_v, prev_v)
            if diagonal in edge_keys:
                angle += 10.0  # Penalise diagonals that already exist as mesh edges.
            if angle < best_angle:
                best_angle, best = angle, i
        if best < 0:
            return None  # No valid ear left: abandon the loop, discarding its triangles.
        m = len(remaining)
        triangles.append((remaining[best - 1], remaining[best], remaining[(best + 1) % m]))
        del remaining[best]
    return triangles


def _newell_normal(loop, positions):
    # compute_oriented_loop_normal(): sum of cross(v_i, v_{i+1}) over the loop, normalised.
    normal = np.zeros(3)
    n = len(loop)
    for i in range(n):
        normal += np.cross(positions[loop[i]], positions[loop[(i + 1) % n]])
    return normal / (np.linalg.norm(normal) + 1e-12)


def _project(loop, positions, normal):
    # Map the loop into its own plane so the diagonal/edge intersection test is 2-D.
    if np.linalg.norm(normal) < 1e-9:
        basis = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # Degenerate loop: any plane works.
    else:
        up = np.zeros(3)
        up[int(np.argmin(np.abs(normal)))] = 1.0
        u = np.cross(normal, up)
        u /= np.linalg.norm(u) + 1e-12
        v = np.cross(normal, u)
        v /= np.linalg.norm(v) + 1e-12
        basis = np.stack((u, v))
    flat = basis @ positions[list(loop)].T
    return {v: flat[:, i] for i, v in enumerate(loop)}


def _angle_score(prev_pos, curr_pos, next_pos, normal):
    # compute_angle_score_device1(): interior angle in [0, 2pi), reflex angles scored above pi.
    v1 = curr_pos - prev_pos
    v2 = next_pos - curr_pos
    dot = -(v1 @ v2) / ((np.linalg.norm(v1) + 1e-8) * (np.linalg.norm(v2) + 1e-8))
    theta = math.acos(max(-1.0, min(1.0, float(dot))))
    if float(np.cross(v1, v2) @ normal) < 0.0:
        theta = 2.0 * math.pi - theta
    return theta


def _dist_sq(a, b):
    delta = a - b
    return float(delta @ delta)


def _diagonal_crosses(projected, remaining, i):
    # The candidate diagonal joins remaining[i-1] to remaining[i+1]; every loop edge
    # except the four touching its endpoints must stay clear of it.
    m = len(remaining)
    a = projected[remaining[i - 1]]
    b = projected[remaining[(i + 1) % m]]
    skip = {(i - 2) % m, (i - 1) % m, i % m, (i + 1) % m}
    for j in range(m):
        if j in skip:
            continue
        if _segments_cross(a, b, projected[remaining[j]], projected[remaining[(j + 1) % m]]):
            return True
    return False


def _segments_cross(a, b, c, d):
    d1 = _cross2d(a, b, c)
    d2 = _cross2d(a, b, d)
    d3 = _cross2d(c, d, a)
    d4 = _cross2d(c, d, b)
    opposite1 = (d1 > _EPS and d2 < -_EPS) or (d1 < -_EPS and d2 > _EPS)
    opposite2 = (d3 > _EPS and d4 < -_EPS) or (d3 < -_EPS and d4 > _EPS)
    if opposite1 and opposite2:
        return True
    return (
        _touches_open_segment(a, b, c)
        or _touches_open_segment(a, b, d)
        or _touches_open_segment(c, d, a)
        or _touches_open_segment(c, d, b)
    )


def _cross2d(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _touches_open_segment(a, b, p):
    # True when p lies strictly inside segment a-b (collinear overlap/touch).
    pqx, pqy = b[0] - a[0], b[1] - a[1]
    length_sq = pqx * pqx + pqy * pqy
    if length_sq <= _EPS * _EPS:
        return False
    t = ((p[0] - a[0]) * pqx + (p[1] - a[1]) * pqy) / length_sq
    if not _EPS < t < 1.0 - _EPS:
        return False
    offset = pqx * (p[1] - a[1]) - pqy * (p[0] - a[0])
    return offset * offset <= (_EPS * _EPS) * length_sq
