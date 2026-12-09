# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

from infinigen2.exporters.usd import instancing, physical_materials
from infinigen2.exporters.usd.physical_materials import PhysicalMaterial

ROLE_PROP = "userProperties:" + physical_materials.ROLE_PROP
ROLES = ("static", "fixture", "furniture", "object", "no_collision")
MATERIAL_PROP = "userProperties:" + physical_materials.PROP


@dataclass(frozen=True)
class Triangulated:
    mesh: trimesh.Trimesh
    polygons: np.ndarray


def _triangulated(mesh: UsdGeom.Mesh, to_root: np.ndarray) -> Triangulated | None:
    pts = mesh.GetPointsAttr().Get()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    idx = mesh.GetFaceVertexIndicesAttr().Get()
    if not pts or not counts:
        return None
    pts = np.asarray(pts, np.float64) @ to_root[:3, :3] + to_root[3, :3]
    counts, idx = np.asarray(counts, np.int64), np.asarray(idx, np.int64)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    tris, polygons = [], []
    for k in range(3, int(counts.max()) + 1):
        polygons.append(np.flatnonzero(counts >= k))
        s = starts[polygons[-1]]
        tris.append(np.stack([idx[s], idx[s + k - 2], idx[s + k - 1]], 1))
    if not tris:
        return None
    faces, polygons = np.concatenate(tris), np.concatenate(polygons)
    valid = np.isfinite(pts[faces]).all(axis=(1, 2))
    if not valid.any():
        return None
    out = trimesh.Trimesh(pts, faces[valid], process=False)
    out.remove_unreferenced_vertices()
    out.merge_vertices()
    keep = trimesh.triangles.nondegenerate(out.triangles)
    if not keep.any():
        return None
    out.update_faces(keep)
    out.remove_unreferenced_vertices()
    return Triangulated(out, polygons[valid][keep])


def physical_material(prim: Usd.Prim | None) -> PhysicalMaterial | None:
    a = prim.GetAttribute(MATERIAL_PROP) if prim else None
    v = a.Get() if a else None
    if v is None or isinstance(v, str) or len(v) != 4:
        return None
    return PhysicalMaterial(*map(float, v))


def _index(table: list[PhysicalMaterial], material: PhysicalMaterial | None) -> int:
    if material is None:
        return 0
    if material not in table:
        table.append(material)
    return table.index(material)


def _polygon_classes(
    prim: Usd.Prim, n: int, table: list[PhysicalMaterial]
) -> np.ndarray:
    def bound(p: Usd.Prim) -> int:
        mat, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
        return _index(table, physical_material(mat.GetPrim()) if mat else None)

    out = np.full(n, bound(prim), np.int32)
    subsets = UsdGeom.Subset.GetGeomSubsets(
        UsdGeom.Imageable(prim), UsdGeom.Tokens.face, UsdShade.Tokens.materialBind
    )
    for subset in subsets:
        idx = np.asarray(subset.GetIndicesAttr().Get() or [], np.int64)
        out[idx[(idx >= 0) & (idx < n)]] = bound(subset.GetPrim())
    return out


def _reference_target(prim: Usd.Prim) -> Sdf.Path | None:
    # an instance's prototype cannot be authored to: the prim it references can
    refs = prim.GetMetadata("references")
    if refs is None:
        return None
    for ref in (*refs.prependedItems, *refs.explicitItems, *refs.appendedItems):
        if ref.primPath and not ref.assetPath:
            return ref.primPath
    return None


@dataclass(frozen=True)
class Geometry:
    mesh: trimesh.Trimesh
    classes: np.ndarray


def _geometry(
    prim: Usd.Prim, cache: UsdGeom.XformCache, table: list[PhysicalMaterial]
) -> Geometry | None:
    local, classes = [], []
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.Mesh):
            rel, _ = cache.ComputeRelativeTransform(p, prim)
            tri = _triangulated(UsdGeom.Mesh(p), np.asarray(rel, np.float64))
            if tri is not None:
                local.append(tri.mesh)
                n = int(tri.polygons.max()) + 1
                classes.append(_polygon_classes(p, n, table)[tri.polygons])
    if not local:
        return None
    return Geometry(trimesh.util.concatenate(local), np.concatenate(classes))


def _tag(prim: Usd.Prim) -> str | None:
    for p in (prim, *prim.GetChildren()):
        a = p.GetAttribute(ROLE_PROP)
        if a and a.Get() in ROLES:
            return a.Get()
    return None


@dataclass(frozen=True, eq=False)
class Body:
    prim: Usd.Prim
    world: np.ndarray
    key: Sdf.Path
    local: trimesh.Trimesh
    classes: np.ndarray
    tag: str | None
    table: list[PhysicalMaterial]
    role: str | None = None

    @property
    def name(self) -> str:
        return self.prim.GetName()

    def dominant_class(self, faces: np.ndarray | slice = slice(None)) -> int:
        area = np.bincount(self.classes[faces], self.local.area_faces[faces])
        return int(np.argmax(area)) if area.any() else 0

    def material(self, faces: np.ndarray | slice = slice(None)) -> PhysicalMaterial:
        return self.table[self.dominant_class(faces)]

    @cached_property
    def mesh(self) -> trimesh.Trimesh:
        m = trimesh.Trimesh(self.local.vertices, self.local.faces, process=False)
        return m.apply_transform(self.world.T)

    @property
    def bounds(self) -> np.ndarray:
        corners = trimesh.bounds.corners(self.local.bounds)
        w = corners @ self.world[:3, :3] + self.world[3, :3]
        return np.stack([w.min(0), w.max(0)])

    @property
    def extents(self) -> np.ndarray:
        b = self.bounds
        return b[1] - b[0]

    def to_world(self, points: np.ndarray) -> np.ndarray:
        return points @ self.world[:3, :3] + self.world[3, :3]


def _body(
    prim: Usd.Prim, cache: UsdGeom.XformCache, shared: dict, table: list
) -> Body | None:
    key = (_reference_target(prim) if prim.IsInstance() else None) or prim.GetPath()
    if key not in shared:
        shared[key] = _geometry(prim, cache, table)
    geometry = shared[key]
    if geometry is None or not len(geometry.mesh.faces):
        return None
    classes = geometry.classes
    override = physical_material(prim)
    if override is not None:
        classes = np.full(len(geometry.mesh.faces), _index(table, override), np.int32)
    world = np.asarray(cache.GetLocalToWorldTransform(prim), np.float64)
    return Body(prim, world, key, geometry.mesh, classes, _tag(prim), table)


def open_export(usd_file: Path) -> Usd.Stage:
    stage = Usd.Stage.Open(instancing.open_from_disk(usd_file))
    tops = list(stage.GetPseudoRoot().GetChildren())
    if stage.GetDefaultPrim():
        tops += stage.GetDefaultPrim().GetChildren()
    if any(p.IsA(UsdPhysics.Scene) for p in tops):
        raise ValueError(f"{usd_file} has physics already")
    return stage


def read_bodies(stage: Usd.Stage, table: list[PhysicalMaterial]) -> list[Body]:
    cache, shared = UsdGeom.XformCache(0), {}
    root = stage.GetDefaultPrim() or next(iter(stage.GetPseudoRoot().GetChildren()))
    prims = [p for p in root.GetChildren() if p.IsActive() and not p.IsAbstract()]
    bodies = [_body(prim, cache, shared, table) for prim in prims]
    return [b for b in bodies if b is not None]


def root_path(stage: Usd.Stage) -> Sdf.Path:
    root = stage.GetDefaultPrim()
    return root.GetPath() if root else Sdf.Path.absoluteRootPath


def new_layer(base: Usd.Stage, usd_file: Path) -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    ours, export = stage.GetRootLayer().pseudoRoot, base.GetRootLayer().pseudoRoot
    for key in export.ListInfoKeys():
        if key not in ("subLayers", "subLayerOffsets"):
            ours.SetInfo(key, export.GetInfo(key))
    stage.GetRootLayer().subLayerPaths.append(str(usd_file.resolve()))
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    # under the root prim: a second root prim makes Blender's importer add an empty
    scene = UsdPhysics.Scene.Define(stage, root_path(base).AppendChild("PhysicsScene"))
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr(9.81 / UsdGeom.GetStageMetersPerUnit(base))
    return stage


def _relative(path: Path, layer_file: Path) -> str:
    target, folder = path.resolve(), layer_file.resolve().parent
    if target.anchor != folder.anchor:
        return target.as_posix()
    parent = next(p for p in (folder, *folder.parents) if target.is_relative_to(p))
    rel = Path(
        *(".." for _ in folder.relative_to(parent).parts), target.relative_to(parent)
    )
    return rel.as_posix() if rel.parts[:1] == ("..",) else "./" + rel.as_posix()


def save(
    stage: Usd.Stage, colliders: Sdf.Layer, usd_file: Path, out_file: Path
) -> None:
    # a copy, free of the stage: new sublayers would recompose it
    layer = Sdf.Layer.CreateAnonymous(".usda")
    layer.TransferContent(stage.GetRootLayer())
    layer.subLayerPaths = [colliders.identifier, str(usd_file.resolve())]

    def anchored(source: Sdf.Layer, path: str) -> str:
        if source.anonymous or not path.startswith(("./", "../")):
            return path
        return _relative(Path(source.ComputeAbsolutePath(path)), out_file)

    merged = UsdUtils.FlattenLayerStack(Usd.Stage.Open(layer), anchored)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_name(f".{out_file.stem}.tmp{out_file.suffix}")
    try:
        merged.Export(str(tmp))
        tmp.replace(out_file)
    finally:
        tmp.unlink(missing_ok=True)
    old = Sdf.Layer.Find(str(out_file))
    if old is not None:
        old.Reload(force=True)
