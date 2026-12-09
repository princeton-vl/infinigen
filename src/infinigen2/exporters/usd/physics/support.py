# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan

import logging
from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom

from .config import PhysicsConfig
from .shapes import TOUCH, convex, hull, threaded
from .stage import Body

logger = logging.getLogger(__name__)

PLANE_CHUNK = 1 << 22


@dataclass(frozen=True)
class Triangles:
    owner: np.ndarray
    tris: np.ndarray
    tree: object | None

    @classmethod
    def of(cls, bodies: list[Body]) -> "Triangles":
        owner = np.repeat(np.arange(len(bodies)), [len(b.mesh.faces) for b in bodies])
        if not bodies:
            return cls(owner, np.empty((0, 3, 3)), None)
        tris = np.concatenate([b.mesh.triangles for b in bodies])
        return cls(owner, tris, trimesh.triangles.bounds_tree(tris))

    def near(self, lo: list[float], hi: list[float]) -> np.ndarray:
        if self.tree is None:
            return np.empty(0, np.int64)
        return np.fromiter(self.tree.intersection((*lo, *hi)), dtype=np.int64)


@dataclass(frozen=True)
class Footprint:
    lo: np.ndarray
    hi: np.ndarray
    start: float

    @classmethod
    def of(cls, body: Body) -> "Footprint":
        lo, hi = body.mesh.bounds
        return cls(lo, hi, lo[2] + min(0.03, (hi[2] - lo[2]) / 2))

    def below(self, gap: float) -> np.ndarray:
        return np.array([[*self.lo[:2], self.lo[2] - gap], [*self.hi[:2], self.start]])


def _around_centre(pts: np.ndarray, over: np.ndarray) -> bool:
    centre = len(pts) // 2
    if over[centre]:
        return True
    d = pts[over] - pts[centre]
    if len(d) < 2:
        return False
    angles = np.sort(np.arctan2(d[:, 1], d[:, 0]))
    gaps = np.diff(np.append(angles, angles[0] + 2 * np.pi))
    return bool(gaps.max() <= np.pi + 1e-9)


def _supported(
    body: Body, under: Triangles, gap: float, skip: int | None = None
) -> bool:
    foot = Footprint.of(body)
    lo, hi, start = foot.lo, foot.hi, foot.start
    xs, ys = np.linspace(lo[0], hi[0], 5)[1:-1], np.linspace(lo[1], hi[1], 5)[1:-1]
    pts = np.array([[x, y] for x in xs for y in ys])
    near = under.near(*foot.below(gap).tolist())
    if skip is not None:
        near = near[under.owner[near] != skip]
    tris = under.tris[near]
    over = np.zeros(len(pts), bool)
    for i in range(0, len(tris), 100_000):
        t = tris[i : i + 100_000]
        a, ab, ac = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        det = ab[:, 0] * ac[:, 1] - ac[:, 0] * ab[:, 1]
        keep = np.abs(det) > 1e-12
        a, ab, ac, det = a[keep], ab[keep], ac[keep], det[keep, None]
        d = pts[None] - a[:, None, :2]
        u = (d[..., 0] * ac[:, None, 1] - ac[:, None, 0] * d[..., 1]) / det
        v = (ab[:, None, 0] * d[..., 1] - d[..., 0] * ab[:, None, 1]) / det
        z = a[:, None, 2] + u * ab[:, None, 2] + v * ac[:, None, 2]
        hit = (u >= 0) & (v >= 0) & (u + v <= 1) & (z <= start)
        over |= (hit & (z > lo[2] - gap)).any(axis=0)
    return _around_centre(pts, over)


def _unsupported(bodies: list[Body], candidates: list[Body], gap: float) -> set[Body]:
    if not candidates:
        return set()
    small = set(candidates)
    boxes = np.array([Footprint.of(b).below(gap) for b in candidates])
    boxes = boxes + [[-TOUCH], [TOUCH]]
    near = []
    for b in bodies:
        lo, hi = b.bounds
        if b not in small and ((lo <= boxes[:, 1]) & (hi >= boxes[:, 0])).all(1).any():
            near.append(b)
    rest = Triangles.of(near)
    left = [b for b in candidates if not _supported(b, rest, gap)]
    if not left:
        return set()
    others = Triangles.of(candidates)
    index = {b: i for i, b in enumerate(candidates)}
    return {b for b in left if not _supported(b, others, gap, skip=index[b])}


def assign_roles(bodies: list[Body], config: PhysicsConfig) -> list[Body]:
    small = [
        b for b in bodies if b.tag is None and b.extents.max() <= config.furniture_size
    ]
    hanging = _unsupported(bodies, small, config.mount_gap)
    free = set(small) - hanging
    out = []
    for b in bodies:
        role = b.tag or "furniture"
        if b in free:
            role = "object"
        elif b in hanging:
            role = "fixture"
        out.append(replace(b, role=role))
    return out


@dataclass(frozen=True)
class Convex:
    planes: np.ndarray | None
    samples: np.ndarray


@dataclass(frozen=True)
class Fixed:
    points: list[np.ndarray]
    lo: np.ndarray
    hi: np.ndarray
    convex: dict[int, Convex]

    def near(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        return np.nonzero((self.lo <= hi).all(1) & (self.hi >= lo).all(1))[0]

    def hulls(self, idx: list[int]) -> list[Convex]:
        todo = [int(i) for i in idx if int(i) not in self.convex]
        found = _convex_pieces([self.points[i] for i in todo])
        self.convex.update(zip(todo, found, strict=True))
        return [self.convex[int(i)] for i in idx]


@dataclass(frozen=True)
class Depenetration:
    moved: int
    wedged: set[Body]


def _samples(pts: np.ndarray, tri: np.ndarray) -> np.ndarray:
    if not len(tri):
        return pts
    a, b, c = (pts[tri[:, i]] for i in range(3))
    return np.concatenate([pts, (a + b + c) / 3, (a + b) / 2, (b + c) / 2, (c + a) / 2])


def _convex_pieces(pieces: list[np.ndarray]) -> list[Convex]:
    out = []
    for w, h in zip(pieces, threaded(convex, pieces), strict=True):
        mesh = hull(w, h)
        planes = None if h is None else h.equations
        out.append(Convex(planes, _samples(mesh.vertices, mesh.faces)))
    return out


def _fixed_pieces(bodies: list[Body], points: dict) -> Fixed:
    pts = [
        b.to_world(v)
        for b in bodies
        if b.role != "object"
        for v in points.get((b.key, b.role), [])
    ]
    lo = np.reshape([w.min(0) for w in pts], (-1, 3))
    hi = np.reshape([w.max(0) for w in pts], (-1, 3))
    return Fixed(pts, lo, hi, {})


def _in_box(pts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return pts[(pts >= lo).all(1) & (pts <= hi).all(1)]


def _inside(pts: np.ndarray, eq: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    step = max(1, PLANE_CHUNK // len(eq))
    for k in range(0, len(pts), step):
        s = pts[k : k + step] @ eq[:, :3].T + eq[:, 3]
        s = s[(s < -TOUCH).all(1)]
        if len(s):
            face = np.argmax(s, axis=1)
            yield -s[np.arange(len(s)), face], face


def _push_out(pts: np.ndarray, fixed: Fixed) -> np.ndarray:
    push = np.zeros(3)
    for i in fixed.near(pts.min(0), pts.max(0)):
        p = _in_box(pts, fixed.lo[i], fixed.hi[i])
        if not len(p):
            continue
        eq = fixed.hulls([i])[0].planes
        if eq is None:
            continue
        depth, face = 0.0, None
        for d, f in _inside(p, eq):
            j = int(np.argmax(d))
            if d[j] > depth:
                depth, face = d[j], f[j]
        if face is None:
            continue
        step = eq[face, :3] * depth
        push = np.where(np.abs(step) > np.abs(push), step, push)
    return push


def _translate(stage: Usd.Stage, path: Sdf.Path, shift: np.ndarray) -> None:
    xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
    parent = np.asarray(
        UsdGeom.XformCache(0).GetParentToWorldTransform(xf.GetPrim()), np.float64
    )
    local = shift @ np.linalg.inv(parent[:3, :3])
    ops = xf.GetOrderedXformOps()
    if ops and ops[0].GetOpType() == UsdGeom.XformOp.TypeTranslate:
        v = ops[0].Get()
        ops[0].Set(type(v)(*(np.asarray(v, np.float64) + local)))
        return
    m = np.asarray(xf.GetLocalTransformation(), np.float64)
    m[3, :3] += local
    if len(ops) == 1 and ops[0].GetOpType() == UsdGeom.XformOp.TypeTransform:
        ops[0].Set(Gf.Matrix4d(*m.ravel()))
    else:
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(Gf.Matrix4d(*m.ravel()))


def _overlaps(
    pieces: list[np.ndarray],
    convexes: list[Convex],
    fixed: Fixed,
    shift: np.ndarray,
    pts: np.ndarray | None = None,
) -> bool:
    if pts is not None and _push_out(pts + shift, fixed).any():
        return True
    for w, piece in zip(pieces, convexes, strict=True):
        eq = piece.planes
        if eq is None:
            continue
        lo, hi = w.min(0) + shift, w.max(0) + shift
        moved = np.column_stack([eq[:, :3], eq[:, 3] - eq[:, :3] @ shift])
        for other in fixed.hulls(fixed.near(lo, hi)):
            if other.planes is None:
                continue
            s = _in_box(other.samples, lo, hi)
            if len(s) and next(_inside(s, moved), None) is not None:
                return True
    return False


def depenetrate(
    stage: Usd.Stage, bodies: list[Body], points: dict, config: PhysicsConfig
) -> Depenetration:
    fixed = _fixed_pieces(bodies, points)
    free = [b for b in bodies if b.role == "object" and points.get((b.key, b.role))]
    world = [[b.to_world(v) for v in points[(b.key, b.role)]] for b in free]
    found = iter(_convex_pieces([w for pieces in world for w in pieces]))
    near = set()
    for pieces in world:
        lo = np.min([w.min(0) for w in pieces], 0)
        hi = np.max([w.max(0) for w in pieces], 0)
        near.update(fixed.near(lo, hi).tolist())
    fixed.hulls(sorted(near))
    moved, wedged = 0, set()
    for body, pieces in zip(free, world, strict=True):
        convexes = [next(found) for _ in pieces]
        pts = np.concatenate([c.samples for c in convexes])
        shift = np.zeros(3)
        for _ in range(8):
            push = _push_out(pts + shift, fixed)
            if not push.any():
                break
            shift += push
        if not shift.any() and not _overlaps(pieces, convexes, fixed, shift):
            continue
        if np.linalg.norm(shift) > config.depenetrate_max or _overlaps(
            pieces, convexes, fixed, shift, pts
        ):
            wedged.add(body)
            logger.info(
                f"{body.name}: overlaps fixed colliders, cannot move out; fixed"
            )
            continue
        _translate(stage, body.prim.GetPath(), shift)
        moved += 1
    return Depenetration(moved, wedged)
