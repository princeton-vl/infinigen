# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan

import logging
from dataclasses import dataclass

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull, QhullError, cKDTree

from infinigen2.exporters.usd.physical_materials import PhysicalMaterial

from .building import building_shapes
from .config import Decomposition, PhysicsConfig
from .decompose import Job, decompose
from .shapes import (
    RECTANGLE,
    TOUCH,
    Box,
    Hull,
    Shape,
    connected_parts,
    convex,
    flat_box,
    hull,
    hull_of,
    rectangle,
    slab,
    threaded,
)
from .stage import Body, physical_material

logger = logging.getLogger(__name__)

HULL_TOLERANCE = 2e-4
SUPPORT_TOLERANCE = 5e-5
_HULL_SEEDS = np.array(
    [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)],
    float,
)
COLLIDER = Sdf.TokenListOp.Create(prependedItems=["PhysicsCollisionAPI"])
MESH_COLLIDER = Sdf.TokenListOp.Create(
    prependedItems=["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
)
TYPES = Sdf.ValueTypeNames
PlanKey = tuple[Sdf.Path, str]


@dataclass(frozen=True)
class Part:
    mesh: trimesh.Trimesh
    hull: ConvexHull | None
    decomposition: Decomposition | None


@dataclass(frozen=True)
class Draft:
    shapes: list[Shape]
    parts: list[Part]


@dataclass(frozen=True)
class Plan:
    owner: Body
    shapes: list[Shape]


@dataclass(frozen=True)
class Colliders:
    points: dict[PlanKey, list[np.ndarray]]
    classes: set[int]

    @property
    def count(self) -> int:
        return sum(len(v) for v in self.points.values())


def _fill(m: trimesh.Trimesh, h: ConvexHull | None, least: float) -> float | None:
    if h is None or not h.volume > least or not m.is_volume:
        return None
    return m.volume / h.volume


def _outermost(parts: list[Part]) -> list[Part]:
    lo = np.array([np.min(p.mesh.vertices, axis=0) for p in parts])
    hi = np.array([np.max(p.mesh.vertices, axis=0) for p in parts])
    volume = np.array(
        [
            0.0 if p.hull is None or p.decomposition else float(p.hull.volume)
            for p in parts
        ]
    )
    keep = np.ones(len(parts), bool)
    for outer in np.argsort(-volume, kind="stable"):
        if not volume[outer] > 0:
            break
        if not keep[outer]:
            continue
        within = (lo >= lo[outer] - TOUCH).all(1) & (hi <= hi[outer] + TOUCH).all(1)
        within &= keep
        within[outer] = False
        equations = parts[outer].hull.equations
        normals, offsets = equations[:, :3], equations[:, 3]
        for inner in np.nonzero(within)[0]:
            h, v = parts[inner].hull, np.asarray(parts[inner].mesh.vertices)
            if h is not None:
                v = v[h.vertices]
            keep[inner] = (v @ normals.T + offsets > TOUCH).any()
    return [parts[i] for i in np.nonzero(keep)[0]]


def _furniture_part(m: trimesh.Trimesh, config: PhysicsConfig) -> Part:
    h = convex(np.asarray(m.vertices))
    fill = _fill(m, h, 1e-6)
    concave = fill is not None and fill < config.concave_fill
    return Part(m, h, config.furniture_decomposition if concave else None)


def _object_part(m: trimesh.Trimesh, config: PhysicsConfig) -> Part:
    h = convex(np.asarray(m.vertices))
    fill = _fill(m, h, 0.0) if m.euler_number == 2 else None
    whole = fill is not None and fill >= config.convex_fill
    return Part(m, h, None if whole else config.object_decomposition)


def _draft(body: Body, config: PhysicsConfig) -> Draft:
    if body.role == "static":
        return Draft(building_shapes(body.local, config), [])
    if body.role == "object":
        return Draft([], [_object_part(body.local, config)])
    parts = [_furniture_part(m, config) for m in connected_parts(body.local)]
    return Draft([], _outermost(parts) if len(parts) > 1 else parts)


def _whole(part: Part) -> list[Hull]:
    if part.decomposition is None:
        return [hull(np.asarray(part.mesh.vertices), part.hull)]
    return [hull_of(m.vertices) for m in connected_parts(part.mesh)]


def _grow(
    h: ConvexHull,
    v: np.ndarray,
    idx: list[int],
    among: np.ndarray | slice,
    limit: int,
    tolerance: float,
) -> None:
    which, pts = np.arange(len(v))[among], v[among]
    while len(idx) < limit:
        out = (pts @ h.equations[:, :3].T + h.equations[:, 3]).max(1)
        i = int(out.argmax())
        if out[i] <= tolerance:
            break
        h.add_points(pts[i : i + 1])
        idx.append(int(which[i]))


def _capped(piece: Hull, down: np.ndarray | None, limit: int) -> Hull:
    v = np.asarray(piece.vertices, np.float64)
    if len(v) <= len(_HULL_SEEDS) * 2 or len(piece.faces) == 0:
        return piece
    along = v @ _HULL_SEEDS.T
    idx = list(np.unique(np.concatenate([along.argmax(0), along.argmin(0)])))
    try:
        # Q12: else qhull refuses a point in the plane of a wide facet (QH6347)
        h = ConvexHull(v[idx], incremental=True, qhull_options="Q12")
    except (QhullError, ValueError):
        return piece
    try:
        if down is not None:
            depth = v @ down
            under = np.flatnonzero(depth >= depth.max() - TOUCH)
            _grow(h, v, idx, under, limit // 2, SUPPORT_TOLERANCE)
        _grow(h, v, idx, slice(None), limit, HULL_TOLERANCE)
    except QhullError:
        logger.debug(f"hull cap stopped at {len(idx)} of {len(v)} vertices")
    finally:
        h.close()
    return hull_of(np.asarray(piece.vertices)[idx])


def plan_colliders(bodies: list[Body], config: PhysicsConfig) -> list[Plan]:
    owners: dict[PlanKey, Body] = {}
    for body in bodies:
        if body.role != "no_collision":
            owners.setdefault((body.key, body.role), body)
    drafts = threaded(lambda body: _draft(body, config), list(owners.values()))
    jobs = [
        Job(part.mesh, part.decomposition)
        for draft in drafts
        for part in draft.parts
        if part.decomposition
    ]
    done = iter(decompose(jobs, config))
    plans = []
    for owner, draft in zip(owners.values(), drafts, strict=True):
        hulls: list[Hull] = []
        for part in draft.parts:
            found = next(done) if part.decomposition else None
            hulls += found or _whole(part)
        down = -owner.world[:3, 2] if owner.role == "object" else None
        capped = threaded(
            lambda h, down=down: _capped(h, down, config.hull_vertices), hulls
        )
        plans.append(Plan(owner, draft.shapes + capped))
    return plans


def _spec(
    parent: Sdf.PrimSpec, name: str, type_name: str, schemas: Sdf.TokenListOp
) -> Sdf.PrimSpec:
    spec = Sdf.PrimSpec(parent, name, Sdf.SpecifierDef, type_name)
    spec.SetInfo("apiSchemas", schemas)
    return spec


def _set(
    spec: Sdf.PrimSpec,
    name: str,
    type_name: Sdf.ValueTypeName,
    value: object,
    uniform: bool = False,
) -> None:
    var = Sdf.VariabilityUniform if uniform else Sdf.VariabilityVarying
    Sdf.AttributeSpec(spec, name, type_name, var).default = value


def _author_box(parent: Sdf.PrimSpec, name: str, box: Box) -> Sdf.PrimSpec:
    cube = _spec(parent, name, "Cube", COLLIDER)
    _set(cube, UsdGeom.Tokens.size, TYPES.Double, 1.0)
    _set(cube, UsdGeom.Tokens.purpose, TYPES.Token, UsdGeom.Tokens.guide, True)
    m = np.eye(4)
    m[:3, :3] = box.transform[:3, :3] * box.extents
    m[:3, 3] = box.transform[:3, 3]
    op = "xformOp:transform"
    _set(cube, op, TYPES.Matrix4d, Gf.Matrix4d(*m.T.ravel()))
    _set(cube, UsdGeom.Tokens.xformOpOrder, TYPES.TokenArray, [op], True)
    return cube


def _thin(v: np.ndarray, limit: float) -> bool:
    if (v.max(0) - v.min(0)).min() < limit:
        return True
    c = v - v.mean(0)
    return np.ptp(c @ np.linalg.svd(c, full_matrices=False)[2][-1]) < limit


def _flat_solid(
    pts: np.ndarray, inside: np.ndarray | None, config: PhysicsConfig
) -> Shape | None:
    mean = pts.mean(0)
    _, _, axes = np.linalg.svd(pts - mean, full_matrices=False)
    if len(axes) < 3:
        return None
    if np.linalg.det(axes) < 0:
        axes[2] = -axes[2]
    basis, n = axes[:2], axes[2]
    uv = (pts - mean) @ basis.T
    outline = convex(uv)
    fit = rectangle(uv, basis, n) if outline is not None else None
    if fit is None:
        return None
    d = (pts - mean) @ n
    mid = (d.min() + d.max()) / 2
    thick = max(d.max() - d.min(), config.min_thickness)
    if inside is not None:
        grow = (thick - (d.max() - d.min())) / 2
        mid += grow * np.sign((inside - mean) @ n - mid)
    poly = uv[outline.vertices] @ basis + mean
    prism = np.concatenate([poly + (mid + s * thick / 2) * n for s in (1, -1)])
    h = convex(prism)
    e = fit.extents[:2]
    if (
        outline.volume >= RECTANGLE * e[0] * e[1]
        or e.min() < config.min_thickness
        or h is None
    ):
        return slab(fit, mean + mid * n, thick)
    return hull(prism, h)


def _author_hull(
    parent: Sdf.PrimSpec,
    name: str,
    piece: Hull,
    inside: np.ndarray | None,
    config: PhysicsConfig,
) -> Sdf.PrimSpec:
    v, f = np.asarray(piece.vertices), np.asarray(piece.faces)
    # MuJoCo refuses a flat mesh: it becomes a thin solid
    if len(v) < 4 or len(f) == 0 or _thin(v, config.min_thickness):
        solid = _flat_solid(v, inside, config) or flat_box(v)
        if isinstance(solid, Box):
            extents = np.maximum(solid.extents, config.min_thickness)
            return _author_box(parent, name, Box(solid.transform, extents))
        v, f = solid.vertices, solid.faces
    mesh = _spec(parent, name, "Mesh", MESH_COLLIDER)
    points = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v, np.float32))
    _set(mesh, UsdGeom.Tokens.points, TYPES.Point3fArray, points)
    counts = Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32))
    _set(mesh, UsdGeom.Tokens.faceVertexCounts, TYPES.IntArray, counts)
    idx = Vt.IntArray.FromNumpy(np.ascontiguousarray(f, np.int32).ravel())
    _set(mesh, UsdGeom.Tokens.faceVertexIndices, TYPES.IntArray, idx)
    _set(mesh, UsdGeom.Tokens.purpose, TYPES.Token, UsdGeom.Tokens.guide, True)
    approx = UsdPhysics.Tokens.convexHull
    _set(mesh, UsdPhysics.Tokens.physicsApproximation, TYPES.Token, approx, True)
    return mesh


def _bind(spec: Sdf.PrimSpec, material: Sdf.Path) -> None:
    # UsdPhysics reads no inherited binding: each collider binds its material
    rel = Sdf.RelationshipSpec(spec, "material:binding:physics", False)
    rel.targetPathList.explicitItems = [material]
    schemas = spec.GetInfo("apiSchemas")
    items = [*schemas.prependedItems, "MaterialBindingAPI"]
    spec.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=items))


def _shape_classes(body: Body, shapes: list[Shape]) -> list[int]:
    if body.role == "static":
        return [body.dominant_class()] * len(shapes)
    if len(np.unique(body.classes)) == 1:
        return [int(body.classes[0])] * len(shapes)
    tree = cKDTree(body.local.triangles_center)
    area = body.local.area_faces
    out = []
    for shape in shapes:
        pts = shape.points.reshape(-1, 3)
        if isinstance(shape, Hull) and len(shape.faces):
            pts = np.concatenate([pts, pts[np.asarray(shape.faces, np.int64)].mean(1)])
        _, near = tree.query(pts)
        votes = np.bincount(body.classes[near], area[near])
        out.append(int(np.argmax(votes)))
    return out


def _author_shapes(
    folder: Sdf.PrimSpec,
    body: Body,
    shapes: list[Shape],
    classes: list[int],
    materials: dict[int, Sdf.Path],
    config: PhysicsConfig,
) -> None:
    inside = None if body.role == "static" else body.local.bounds.mean(0)
    for i, (shape, cls) in enumerate(zip(shapes, classes, strict=True)):
        if isinstance(shape, Box):
            spec = _author_box(folder, f"piece_{i}", shape)
        else:
            spec = _author_hull(folder, f"piece_{i}", shape, inside, config)
        _bind(spec, materials[cls])


def author_colliders(
    layer: Sdf.Layer,
    bodies: list[Body],
    plans: list[Plan],
    materials: dict[int, Sdf.Path],
    config: PhysicsConfig,
) -> Colliders:
    out = Colliders({}, set())
    sharing: dict[PlanKey, list[Body]] = {}
    variants: dict[Sdf.Path, set] = {}
    for body in bodies:
        sharing.setdefault((body.key, body.role), []).append(body)
        variants.setdefault(body.key, set()).add(
            (body.role, physical_material(body.prim))
        )
    for plan in plans:
        owner = plan.owner
        key = (owner.key, owner.role)
        targets = [(owner, owner.key)]
        if len(variants[owner.key]) > 1:
            targets = [(body, body.prim.GetPath()) for body in sharing[key]]
            for _, target in targets:
                Sdf.CreatePrimInLayer(layer, target).instanceable = False
        classes: dict[PhysicalMaterial | None, list[int]] = {}
        for body, target in targets:
            override = physical_material(body.prim)
            if override not in classes:
                classes[override] = _shape_classes(body, plan.shapes)
            out.classes.update(classes[override])
            folder = Sdf.CreatePrimInLayer(layer, target.AppendChild("collision"))
            folder.specifier, folder.typeName = Sdf.SpecifierDef, "Scope"
            # a guide: Blender's importer skips it (else it adds an empty per object)
            guide = UsdGeom.Tokens.guide
            _set(folder, UsdGeom.Tokens.purpose, TYPES.Token, guide, True)
            _author_shapes(
                folder, body, plan.shapes, classes[override], materials, config
            )
        out.points[key] = [shape.points for shape in plan.shapes]
    return out


def author_materials(
    stage: Usd.Stage,
    materials: dict[int, Sdf.Path],
    classes: set[int],
    table: list[PhysicalMaterial],
) -> None:
    folder = materials[0].GetParentPath()
    UsdGeom.Scope.Define(stage, folder).CreatePurposeAttr(UsdGeom.Tokens.guide)
    for cls in sorted(classes):
        v = table[cls]
        mat = UsdShade.Material.Define(stage, materials[cls])
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(v.static_friction)
        api.CreateDynamicFrictionAttr(v.dynamic_friction)
        api.CreateDensityAttr(v.density)
