# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdShade, Vt

ROOT = "/Robot"
PEDESTAL_RGBA = (0.32, 0.33, 0.35, 1.0)


def _material(stage, cache: dict, rgba, rough=0.45) -> UsdShade.Material:
    key = tuple(np.round(rgba, 3))
    if key in cache:
        return cache[key]
    path = f"{ROOT}/Looks/mat_{len(cache):03d}"
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*map(float, rgba[:3]))
    )
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    if rgba[3] < 1:
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(rgba[3]))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    cache[key] = mat
    return mat


def _xform_ops(prim, pos, quat_wxyz, scale=None):
    x = UsdGeom.Xformable(prim)
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    w, *v = map(float, quat_wxyz)
    x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, Gf.Vec3d(*v)))
    if scale is not None:
        x.AddScaleOp().Set(Gf.Vec3f(*map(float, scale)))


def _write_geom(stage, m, g, gpath, mats):
    rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
    mat = _material(stage, mats, rgba)
    t = m.geom_type[g]
    size = m.geom_size[g]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[g]
        va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
        v = m.mesh_vert[va : va + vn].astype(np.float64)
        f = m.mesh_face[fa : fa + fn]
        mesh = UsdGeom.Mesh.Define(stage, gpath)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(fn, 3, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(
            Vt.IntArray.FromNumpy(f.ravel().astype(np.int32))
        )
        na = m.mesh_normaladr[mid]
        fnrm = m.mesh_facenormal[fa : fa + fn].ravel()
        nrm = m.mesh_normal[na + fnrm].astype(np.float32)
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(nrm))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        prim = mesh.GetPrim()
        _xform_ops(prim, m.geom_pos[g], m.geom_quat[g])
    elif t == mujoco.mjtGeom.mjGEOM_BOX:
        prim = UsdGeom.Cube.Define(stage, gpath).GetPrim()
        UsdGeom.Cube(prim).CreateSizeAttr(2.0)
        _xform_ops(prim, m.geom_pos[g], m.geom_quat[g], size)
    elif t in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
        cls = (
            UsdGeom.Cylinder if t == mujoco.mjtGeom.mjGEOM_CYLINDER else UsdGeom.Capsule
        )
        c = cls.Define(stage, gpath)
        c.CreateRadiusAttr(float(size[0]))
        c.CreateHeightAttr(float(2 * size[1]))
        c.CreateAxisAttr("Z")
        prim = c.GetPrim()
        _xform_ops(prim, m.geom_pos[g], m.geom_quat[g])
    elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
        c = UsdGeom.Sphere.Define(stage, gpath)
        c.CreateRadiusAttr(float(size[0]))
        prim = c.GetPrim()
        _xform_ops(prim, m.geom_pos[g], m.geom_quat[g])
    else:
        return
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def write(
    model: mujoco.MjModel,
    out: Path,
    pedestal: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, str]:
    m = model
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, ROOT).GetPrim())
    mats: dict = {}
    column = UsdGeom.Cube.Define(stage, f"{ROOT}/Pedestal")
    column.CreateSizeAttr(2.0)
    _xform_ops(column.GetPrim(), *pedestal)
    UsdShade.MaterialBindingAPI.Apply(column.GetPrim()).Bind(
        _material(stage, mats, PEDESTAL_RGBA)
    )
    bodies = {}
    for b in range(1, m.nbody):
        geoms = [
            g
            for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0
        ]
        if not geoms:
            continue
        path = f"{ROOT}/{Tf.MakeValidIdentifier(m.body(b).name)}"
        UsdGeom.Xform.Define(stage, path)
        bodies[path] = m.body(b).name
        for k, g in enumerate(geoms):
            _write_geom(stage, m, g, f"{path}/g{k}", mats)
    stage.GetRootLayer().Export(str(out))
    return bodies
