# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, QhullError

TOUCH = 0.001
RECTANGLE = 1 - 1e-3
_SIGNS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


@dataclass(frozen=True)
class Box:
    transform: np.ndarray
    extents: np.ndarray

    @property
    def points(self) -> np.ndarray:
        T = self.transform
        return (_SIGNS * self.extents / 2) @ T[:3, :3].T + T[:3, 3]


@dataclass(frozen=True)
class Hull:
    vertices: np.ndarray
    faces: np.ndarray

    @property
    def points(self) -> np.ndarray:
        return np.asarray(self.vertices, np.float64)


Shape = Box | Hull


def cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def threaded(fn: Callable, items: list) -> list:
    if len(items) < 2:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(min(cpus(), len(items))) as pool:
        return list(pool.map(fn, items))


def convex(pts: np.ndarray) -> ConvexHull | None:
    try:
        return ConvexHull(pts)
    except (QhullError, ValueError):
        return None


def hull(pts: np.ndarray, h: ConvexHull | None) -> Hull:
    if h is None:
        return Hull(pts, np.zeros((0, 3), np.int64))
    tri = h.simplices.copy()
    a, b, c = (pts[tri[:, i]] for i in range(3))
    flip = (np.cross(b - a, c - a) * h.equations[:, :3]).sum(1) < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    used, inv = np.unique(tri, return_inverse=True)
    return Hull(pts[used], inv.reshape(-1, 3))


def hull_of(pts: np.ndarray) -> Hull:
    pts = np.asarray(pts)
    return hull(pts, convex(pts))


def connected_parts(m: trimesh.Trimesh) -> list[trimesh.Trimesh]:
    parts = trimesh.graph.connected_components(
        edges=m.face_adjacency, nodes=np.arange(len(m.faces)), min_len=1
    )
    faces, vertices = m.faces.view(np.ndarray), m.vertices.view(np.ndarray)
    mask = np.arange(len(vertices))
    out = []
    for index in parts:
        current = faces[index]
        unique = np.unique(current.reshape(-1))
        if len(unique) >= 4:
            mask[unique] = np.arange(len(unique))
            out.append(trimesh.Trimesh(vertices[unique], mask[current], process=False))
    return out


def flat_box(pts: np.ndarray) -> Box:
    mean = pts.mean(0)
    _, _, axes = np.linalg.svd(pts - mean, full_matrices=False)
    if len(axes) < 3:
        axes = np.eye(3)
    if np.linalg.det(axes) < 0:
        axes[2] = -axes[2]
    proj = (pts - mean) @ axes.T
    lo, hi = proj.min(0), proj.max(0)
    T = np.eye(4)
    T[:3, :3] = axes.T
    T[:3, 3] = mean + ((lo + hi) / 2) @ axes
    return Box(T, hi - lo)


def rectangle(uv: np.ndarray, basis: np.ndarray, n: np.ndarray) -> Box | None:
    try:
        to_rect, e = trimesh.bounds.oriented_bounds_2D(uv)
    except (QhullError, ValueError):
        return None
    rect = np.linalg.inv(to_rect)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = rect[:2, 0] @ basis, rect[:2, 1] @ basis, n
    if np.linalg.det(T[:3, :3]) < 0:
        T[:3, 1] = -T[:3, 1]
    T[:3, 3] = rect[:2, 2] @ basis
    return Box(T, np.array([e[0], e[1], 0.0]))


def slab(flat: Box, centre: np.ndarray, thickness: float) -> Box:
    T = flat.transform.copy()
    T[:3, 3] += centre
    return Box(T, np.array([flat.extents[0], flat.extents[1], thickness]))
