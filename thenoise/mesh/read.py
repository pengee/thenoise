"""A dependency-free coarse-mesh reader — the one non-trimesh exception TheNoise allows.

Direct3D-V3 refines an aligned coarse mesh, so something has to turn a ``.glb``/``.obj``
back into ``vertices``/``faces``. This reads precisely what :mod:`thenoise.mesh.write`
produces (one mesh, one primitive, interleaved-free) plus ordinary OBJ, with no third-party
loader. Upstream's ``load_coarse`` does no normalisation either — ``mesh_patches`` recenters
and rescales to its own extent — so this validates and hands the raw triangles over:
position alignment to the reference image is the producer's job (VecShape's output, made
from that same image, is aligned by construction).
"""
from __future__ import annotations

import json
import struct

import numpy as np
import torch

from .extract import Mesh

_GLB_MAGIC = 0x46546C67
_JSON_CHUNK = 0x4E4F534A
_BIN_CHUNK = 0x004E4942
# glTF componentType -> (numpy dtype, byte width).
_COMPONENTS = {
    5120: ("<i1", 1), 5121: ("<u1", 1), 5122: ("<i2", 2), 5123: ("<u2", 2),
    5125: ("<u4", 4), 5126: ("<f4", 4),
}
_TYPE_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _read_glb(data: bytes) -> Mesh:
    if len(data) < 12:
        raise ValueError("not a glb: shorter than a header")
    magic, version, _total = struct.unpack("<III", data[:12])
    if magic != _GLB_MAGIC:
        raise ValueError("not a glb: bad magic")
    offset, document, binary = 12, None, b""
    while offset + 8 <= len(data):
        length, kind = struct.unpack("<II", data[offset:offset + 8])
        chunk = data[offset + 8: offset + 8 + length]
        if kind == _JSON_CHUNK:
            document = json.loads(chunk.decode("utf-8"))
        elif kind == _BIN_CHUNK:
            binary = chunk
        offset += 8 + length
    if document is None:
        raise ValueError("not a glb: no JSON chunk")
    buffers = document.get("buffers", [])
    if not buffers or buffers[0].get("byteLength", len(binary)) > len(binary):
        raise ValueError("glb has no binary buffer for its accessors")
    return _first_primitive(document, binary)


def _accessor(document, binary, index):
    accessors = document["accessors"]
    view = document["bufferViews"][accessors[index]["bufferView"]]
    accessor = accessors[index]
    dtype, width = _COMPONENTS[accessor["componentType"]]
    elements = _TYPE_WIDTH[accessor["type"]]
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    stride = view.get("byteStride", 0) or width * elements
    count = accessor["count"]
    if stride != width * elements:
        raise ValueError("this reader reads non-interleaved glb accessors only")
    return np.frombuffer(binary[start: start + stride * count], dtype=dtype).reshape(count, elements)


def _first_primitive(document, binary) -> Mesh:
    meshes = document.get("meshes") or []
    if not meshes:
        raise ValueError("glb carries no mesh")
    primitive = meshes[0]["primitives"][0]
    positions = _accessor(document, binary, primitive["attributes"]["POSITION"])
    if "indices" in primitive:
        indices = _accessor(document, binary, primitive["indices"]).reshape(-1)
    else:
        indices = np.arange(positions.shape[0])
    vertices = torch.as_tensor(np.array(positions, copy=True), dtype=torch.float32)
    faces = torch.as_tensor(np.array(indices, copy=True), dtype=torch.long).reshape(-1, 3)
    return Mesh(vertices, faces)


def _read_obj(data: bytes) -> Mesh:
    text = data.decode("utf-8", errors="replace").splitlines()
    positions, faces = [], []
    for line in text:
        if line.startswith("v "):
            parts = line.split()
            positions.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif line.startswith("f "):
            # ``f a``, ``f a/b``, ``f a//c``, ``f a/b/c`` — the first number is the vertex,
            # 1-based (or negative, counted from the end).
            corners = []
            for token in line.split()[1:]:
                index = int(token.split("/")[0])
                corners.append(index - 1 if index > 0 else len(positions) + index)
            # A polygon fan triangulates a face; a triangle face contributes one.
            for i in range(1, len(corners) - 1):
                faces.append((corners[0], corners[i], corners[i + 1]))
    if not positions or not faces:
        raise ValueError("obj carries no triangles")
    vertices = torch.tensor(positions, dtype=torch.float32)
    return Mesh(vertices, torch.tensor(faces, dtype=torch.long))


def load_coarse(data: bytes, *, extension: str | None = None) -> Mesh:
    """Parse glb/obj bytes into a validated ``Mesh`` of triangles (no normalisation)."""
    if data[:4] == b"glTF" or (extension or "").lower() in ("glb", "gltf"):
        mesh = _read_glb(data)
    elif (extension or "").lower() == "obj" or data[:2] in (b"v ", b"# "):
        mesh = _read_obj(data)
    else:
        raise ValueError("choose a coarse mesh in OBJ or GLB format")
    if mesh.is_empty or mesh.vertices.shape[0] == 0:
        raise ValueError("the coarse mesh must contain triangles")
    if not bool(torch.isfinite(mesh.vertices).all()):
        raise ValueError("the coarse mesh contains vertices that are not numbers")
    if int(mesh.faces.min()) < 0 or int(mesh.faces.max()) >= mesh.vertices.shape[0]:
        raise ValueError("the coarse mesh contains invalid face indices")
    return mesh


__all__ = ["load_coarse"]
