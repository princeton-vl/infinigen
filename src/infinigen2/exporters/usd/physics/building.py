# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan

from dataclasses import dataclass

import numpy as np
import trimesh

from .config import PhysicsConfig
from .shapes import (
    RECTANGLE,
    Box,
    Shape,
    connected_parts,
    convex,
    hull_of,
    rectangle,
    slab,
)

PLANE_ANGLE, PLANE_TOL = 0.1, 0.002
PLANES = 64
MERGE_TRIANGLES = 4096


@dataclass(frozen=True)
class Region:
    faces: np.ndarray
    normal: np.ndarray
    offset: float


def _flat_regions(m: trimesh.Trimesh) -> list[Region] | None:
    n, area, center = m.face_normals, m.area_faces, m.triangles_center
    label = np.full(len(m.faces), -1)
    todo = np.nonzero(area > 1e-12)[0]
    todo = todo[np.argsort(-area[todo], kind="stable")]
    planes = 0
    while len(todo):
        near = todo[n[todo] @ n[todo[0]] > np.cos(np.radians(PLANE_ANGLE))]
        d = (n[near] * area[near, None]).sum(0)
        offset = center[near] @ (d / np.linalg.norm(d))
        order = np.argsort(offset, kind="stable")
        jumps = np.nonzero(np.diff(offset[order]) > PLANE_TOL)[0] + 1
        for group in np.split(near[order], jumps):
            label[group] = planes
            planes += 1
        if planes > PLANES:
            return None
        todo = todo[label[todo] < 0]
    adj = m.face_adjacency
    adj = adj[(label[adj[:, 0]] == label[adj[:, 1]]) & (label[adj[:, 0]] >= 0)]
    groups = trimesh.graph.connected_components(
        edges=adj, nodes=np.nonzero(label >= 0)[0], min_len=1
    )
    if len(groups) > PLANES:
        return None
    v, f, out = m.vertices.view(np.ndarray), m.faces.view(np.ndarray), []
    for faces in groups:
        faces = np.sort(np.asarray(faces))
        d = (n[faces] * area[faces, None]).sum(0)
        d /= np.linalg.norm(d)
        offset = float(np.average(center[faces] @ d, weights=area[faces]))
        if np.abs(v[np.unique(f[faces])] @ d - offset).max() > PLANE_TOL:
            return None
        out.append(Region(faces, d, offset))
    return out


def _splice(p: list[int], q: list[int], i: int, j: int) -> list[int] | None:
    k = p.index(i)
    if p[(k + 1) % len(p)] != j:
        i, j = j, i
        k = p.index(i)
        if p[(k + 1) % len(p)] != j:
            return None
    a, b = p.index(j), q.index(i)
    p, q = p[a:] + p[:a], q[b:] + q[:b]
    if q[-1] != j:
        return None
    out = p + q[1:-1]
    return out if len(set(out)) == len(out) else None


def _convex_ccw(pts: np.ndarray) -> bool:
    e = np.roll(pts, -1, 0) - pts
    f = np.roll(e, -1, 0)
    turn = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
    tol = 1e-9 * np.linalg.norm(e, axis=1) * np.linalg.norm(f, axis=1)
    return bool((turn >= -tol).all())


def _convex_polygons(uv: np.ndarray, tri: np.ndarray) -> list[np.ndarray]:
    p = uv[tri]
    d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    h = convex(uv)
    if h is None:
        return [uv]
    if np.abs(cross).sum() / 2 >= (1 - 1e-3) * h.volume or len(tri) > MERGE_TRIANGLES:
        return [uv[h.vertices]]
    tri = np.where((cross < 0)[:, None], tri[:, [0, 2, 1]], tri).tolist()
    polys, parent = dict(enumerate(tri)), list(range(len(tri)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges = {}
    for t, (a, b, c) in enumerate(tri):
        for e in ((a, b), (b, c), (c, a)):
            edges.setdefault(tuple(sorted(e)), []).append(t)
    shared = sorted(
        ((e, ts) for e, ts in edges.items() if len(ts) == 2),
        key=lambda et: -np.linalg.norm(uv[et[0][0]] - uv[et[0][1]]),
    )
    for (i, j), (s, t) in shared:
        s, t = find(s), find(t)
        if s == t:
            continue
        merged = _splice(polys[s], polys[t], i, j)
        if merged is not None and _convex_ccw(uv[merged]):
            polys[s] = merged
            del polys[t]
            parent[t] = s
    return [uv[q] for q in polys.values()]


def _slab(
    poly: np.ndarray,
    basis: np.ndarray,
    n: np.ndarray,
    offset: float,
    thickness: float,
    config: PhysicsConfig,
) -> Shape:
    fit = rectangle(poly, basis, n)
    if fit is not None:
        x, y = poly.T
        area = abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
        if area >= RECTANGLE * fit.extents[0] * fit.extents[1]:
            box = slab(fit, (offset - thickness / 2) * n, thickness)
            return Box(box.transform, np.maximum(box.extents, config.min_thickness))
    prism = poly @ basis + offset * n
    return hull_of(np.concatenate([prism, prism - thickness * n]))


def _partition(m: trimesh.Trimesh, config: PhysicsConfig) -> list[Shape] | None:
    regions = _flat_regions(m)
    if regions is None:
        return None
    v, f = m.vertices.view(np.ndarray), m.faces.view(np.ndarray)
    out = []
    for region in regions:
        n = region.normal
        behind = region.offset - float((v @ n).min())
        thickness = config.wall_thickness
        if behind > config.min_thickness:
            thickness = min(thickness, behind)
        a = np.cross(n, (1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else (0.0, 1.0, 0.0))
        a /= np.linalg.norm(a)
        basis = np.stack([a, np.cross(n, a)])
        used, tri = np.unique(f[region.faces], return_inverse=True)
        polygons = _convex_polygons(v[used] @ basis.T, tri.reshape(-1, 3))
        out += [_slab(p, basis, n, region.offset, thickness, config) for p in polygons]
    return out


def _bounding_box(m: trimesh.Trimesh, config: PhysicsConfig) -> Box:
    lo, hi = m.bounds
    transform = np.eye(4)
    transform[:3, 3] = (lo + hi) / 2
    return Box(transform, np.maximum(hi - lo, config.min_thickness))


def building_shapes(m: trimesh.Trimesh, config: PhysicsConfig) -> list[Shape]:
    parts = connected_parts(m) or [m]
    return _partition(m, config) or [_bounding_box(part, config) for part in parts]
