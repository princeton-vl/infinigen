# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

from __future__ import annotations

import struct
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import OpenEXR
from config import SimConfig
from pxr import Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

SKIP = {"_materials", "_prototypes"}
MAX_TEX = 1024
# triangles per visual geom: MuJoCo's rasterizer slows down on very large meshes
MAX_GEOM_FACES = 1 << 18
VISUAL_GROUP, COLLISION_GROUP = 2, 3


def _rigid(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u, _, vt = np.linalg.svd(M[:3, :3])
    R = u @ vt
    if np.linalg.det(R) < 0:
        u[:, -1] *= -1
        R = u @ vt
    return R, M[3, :3].copy()


def _quat_wxyz(R_row: np.ndarray) -> list[float]:
    # R_row maps row vectors (p @ R_row); MuJoCo wants the column-vector rotation
    return Rotation.from_matrix(R_row.T).as_quat(scalar_first=True).tolist()


def _fmt(a) -> str:
    return " ".join(f"{float(x):.6g}" for x in np.ravel(a))


def _el(tag: str, **attributes) -> ET.Element:
    return ET.Element(
        tag, {k.rstrip("_"): str(v) for k, v in attributes.items() if v is not None}
    )


def _srgb(linear: np.ndarray) -> np.ndarray:
    lin = np.clip(np.asarray(linear, np.float32), 0.0, 1.0)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def _read_rgb8(path: str) -> np.ndarray:
    if path.lower().endswith(".exr"):
        with OpenEXR.File(path) as f:
            channels = f.channels()
            linear = channels["RGB" if "RGB" in channels else "RGBA"].pixels[..., :3]
        return (_srgb(linear) * 255 + 0.5).astype(np.uint8)
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"cannot read the texture {path}")
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    if img.dtype == np.uint16:
        img = (img // 257).astype(np.uint8)
    return np.ascontiguousarray(img[..., 2::-1])


class _Assets:
    def __init__(self, out_dir: Path):
        self.dir = out_dir / "assets"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.elements: list[ET.Element] = []
        self._meshes: dict = {}
        self._materials: dict = {}
        self._textures: dict = {}

    def visual_mesh(self, key, verts, normals, uv, faces) -> str:
        if key in self._meshes:
            return self._meshes[key]
        name = f"vis_{len(self._meshes):05d}"
        counts = (
            len(verts),
            len(verts) * (normals is not None),
            len(verts) * (uv is not None),
            len(faces),
        )
        with (self.dir / f"{name}.msh").open("wb") as f:
            f.write(struct.pack("4i", *counts))
            f.write(np.asarray(verts, np.float32).tobytes())
            if normals is not None:
                f.write(np.asarray(normals, np.float32).tobytes())
            if uv is not None:  # MuJoCo's v runs down the image, USD's up
                uv = np.asarray(uv, np.float32) * (1.0, -1.0) + (0.0, 1.0)
                f.write(uv.astype(np.float32).tobytes())
            f.write(np.asarray(faces, np.int32).tobytes())
        # shell inertia: MuJoCo refuses a flat mesh (a wall's face) as a solid
        self.elements.append(
            _el("mesh", name=name, file=f"{name}.msh", inertia="shell")
        )
        self._meshes[key] = name
        return name

    def hull_mesh(self, key, verts) -> str:
        if key not in self._meshes:
            self._meshes[key] = f"col_{len(self._meshes):05d}"
            self.elements.append(
                _el("mesh", name=self._meshes[key], vertex=_fmt(verts))
            )
        return self._meshes[key]

    def _texture(self, path: str) -> str:
        if path in self._textures:
            return self._textures[path]
        img = _read_rgb8(path)
        scale = MAX_TEX / max(img.shape[:2])
        if scale < 1:
            size = (
                max(1, int(img.shape[1] * scale)),
                max(1, int(img.shape[0] * scale)),
            )
            img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        name = f"tex_{len(self._textures):04d}"
        cv2.imwrite(str(self.dir / f"{name}.png"), img[..., ::-1])
        self.elements.append(_el("texture", name=name, type="2d", file=f"{name}.png"))
        self._textures[path] = name
        return name

    def material(self, usd_mat: UsdShade.Material | None) -> str:
        key = str(usd_mat.GetPath()) if usd_mat else None
        if key in self._materials:
            return self._materials[key]
        name = f"mat_{len(self._materials):04d}"
        rgb, texture = (0.7, 0.7, 0.7), None
        surface = usd_mat.ComputeSurfaceSource()[0] if usd_mat else None
        colour = surface.GetInput("diffuseColor") if surface else None
        if colour and colour.HasConnectedSource():
            source = colour.GetConnectedSources()[0][0].source
            file = UsdShade.Shader(source.GetPrim()).GetInput("file").Get()
            rgb, texture = (1.0, 1.0, 1.0), self._texture(file.resolvedPath)
        elif colour and colour.Get() is not None:
            rgb = colour.Get()
        self.elements.append(
            _el("material", name=name, rgba=_fmt([*rgb, 1.0]), texture=texture)
        )
        self._materials[key] = name
        return name


def _smooth_normals(pts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    fn = np.cross(
        pts[faces[:, 1]] - pts[faces[:, 0]], pts[faces[:, 2]] - pts[faces[:, 0]]
    )
    vn = np.zeros_like(pts)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def _mesh_arrays(mesh: UsdGeom.Mesh):
    pts_raw = mesh.GetPointsAttr().Get()
    counts_raw = mesh.GetFaceVertexCountsAttr().Get()
    idx_raw = mesh.GetFaceVertexIndicesAttr().Get()
    if not pts_raw or not counts_raw or not idx_raw:
        return None
    pts = np.asarray(pts_raw, np.float64)
    counts = np.asarray(counts_raw, np.int64)
    idx = np.asarray(idx_raw, np.int64)
    tri_count = np.maximum(counts - 2, 0)
    tri_face = np.repeat(np.arange(len(counts)), tri_count)
    if not len(tri_face):
        return None
    first = (np.cumsum(counts) - counts)[tri_face]
    fan_start = (np.cumsum(tri_count) - tri_count)[tri_face]
    second = first + 1 + np.arange(len(tri_face)) - fan_start
    tri_corners = np.column_stack((first, second, second + 1))

    st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("st")
    uv, uv_interp = None, None
    if st and st.HasValue():
        uv = np.asarray(st.ComputeFlattened(), np.float64)
        uv_interp = st.GetInterpolation()
    nrm = mesh.GetNormalsAttr().Get()
    n_interp = mesh.GetNormalsInterpolation() if nrm is not None else None
    nrm = np.asarray(nrm, np.float64) if nrm is not None else None

    corner_vert = idx[tri_corners]
    if uv_interp == "faceVarying" or n_interp == "faceVarying":
        V = pts[corner_vert].reshape(-1, 3)
        U = None
        if uv is not None:
            U = (
                uv[tri_corners].reshape(-1, 2)
                if uv_interp == "faceVarying"
                else uv[corner_vert].reshape(-1, 2)
            )
        if nrm is not None and n_interp == "faceVarying":
            N = nrm[tri_corners].reshape(-1, 3)
        elif nrm is not None and n_interp in ("vertex", "varying"):
            N = nrm[corner_vert].reshape(-1, 3)
        else:
            N = _smooth_normals(pts, corner_vert)[corner_vert].reshape(-1, 3)
        F = np.arange(len(V)).reshape(-1, 3)
    else:
        V, F = pts, corner_vert
        U = uv if uv is not None and uv_interp in ("vertex", "varying") else None
        N = nrm if nrm is not None and n_interp in ("vertex", "varying") else None
    return V, N, U, F, tri_face


def _subsets(
    mesh: UsdGeom.Mesh,
) -> list[tuple[np.ndarray | None, UsdShade.Material | None]]:
    out = []
    for s in UsdShade.MaterialBindingAPI(mesh.GetPrim()).GetMaterialBindSubsets():
        m = UsdShade.MaterialBindingAPI(s.GetPrim()).ComputeBoundMaterial()[0]
        out.append((np.asarray(s.GetIndicesAttr().Get(), np.int64), m if m else None))
    if not out:
        m = UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()[0]
        out.append((None, m if m else None))
    return out


def _mesh_key(prim: Usd.Prim, matrix: np.ndarray) -> tuple:
    source = prim.GetPrimInPrototype() if prim.IsInstanceProxy() else prim
    rounded = np.round(matrix, 6)
    rounded[rounded == 0] = 0
    return str(source.GetPath()), rounded.tobytes()


def _inertial(obj: Usd.Prim, scale: np.ndarray) -> ET.Element | None:
    api = UsdPhysics.MassAPI(obj)
    mass, inertia = api.GetMassAttr().Get(), api.GetDiagonalInertiaAttr().Get()
    if not mass or inertia is None or not min(inertia) > 0:
        return None
    # when unauthored, centerOfMass reads as -inf and principalAxes as the zero quaternion
    com, axes = api.GetCenterOfMassAttr().Get(), api.GetPrincipalAxesAttr().Get()
    com = np.asarray(com if np.isfinite(com).all() else (0, 0, 0), np.float64) * scale
    turned = axes.GetLength() > 0
    quat = [axes.GetReal(), *axes.GetImaginary()] if turned else [1, 0, 0, 0]
    return _el(
        "inertial",
        pos=_fmt(com),
        quat=_fmt(quat),
        mass=f"{float(mass):.6g}",
        diaginertia=_fmt(inertia),
    )


def _friction(prim: Usd.Prim, config: SimConfig) -> str | None:
    binding = prim.GetRelationship("material:binding:physics")
    targets = binding.GetTargets() if binding else []
    if not targets:
        return None
    material = UsdPhysics.MaterialAPI(prim.GetStage().GetPrimAtPath(targets[0]))
    mu = material.GetStaticFrictionAttr().Get() if material else None
    return None if mu is None else _fmt([mu, *config.friction[1:]])


def _collision_geom(assets, prim, name, M, config) -> ET.Element | None:
    common = dict(class_="col", name=name, friction=_friction(prim, config))
    if prim.IsA(UsdGeom.Cube):
        size = UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0
        half = np.maximum(np.linalg.norm(M[:3, :3], axis=1) * size / 2, 1e-4)
        R, t = _rigid(M)
        return _el(
            "geom",
            type="box",
            size=_fmt(half),
            pos=_fmt(t),
            quat=_fmt(_quat_wxyz(R)),
            **common,
        )
    points = (
        UsdGeom.Mesh(prim).GetPointsAttr().Get() if prim.IsA(UsdGeom.Mesh) else None
    )
    if points is None or len(points) < 4:
        return None
    vertices = np.asarray(points, np.float64) @ M[:3, :3] + M[3, :3]
    mesh = assets.hull_mesh(("col", *_mesh_key(prim, M)), vertices)
    return _el("geom", type="mesh", mesh=mesh, **common)


def _visual_geoms(assets, prim, M):
    arrays = _mesh_arrays(UsdGeom.Mesh(prim))
    if arrays is None:
        return
    V, N, U, F, tri_face = arrays
    V = V @ M[:3, :3] + M[3, :3]
    if N is not None:
        N = N @ np.linalg.inv(M[:3, :3]).T
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    for si, (faces, usd_mat) in enumerate(_subsets(UsdGeom.Mesh(prim))):
        Fs = F if faces is None else F[np.isin(tri_face, faces)]
        # MuJoCo requires at least 4 vertices per mesh
        if len(np.unique(Fs)) < 4:
            continue
        material = assets.material(usd_mat)
        chunks = np.array_split(Fs, max(1, -(-len(Fs) // MAX_GEOM_FACES)))
        for ci, Fc in enumerate(chunks):
            used, inverse = np.unique(Fc.ravel(), return_inverse=True)
            mesh = assets.visual_mesh(
                ("vis", si, ci, *_mesh_key(prim, M)),
                V[used],
                None if N is None else N[used],
                None if U is None else U[used],
                inverse.reshape(-1, 3),
            )
            yield _el("geom", class_="vis", type="mesh", mesh=mesh, material=material)


def _body(obj: Usd.Prim, xforms, assets, config) -> ET.Element | None:
    if obj.GetName() in SKIP or not obj.IsA(UsdGeom.Xformable):
        return None
    if obj.HasAPI(UsdLux.LightAPI) or obj.IsA(UsdGeom.Camera):
        return None
    name, free = obj.GetName(), obj.HasAPI(UsdPhysics.RigidBodyAPI)
    M_obj = np.array(xforms.GetLocalToWorldTransform(obj))
    R_obj, t_obj = _rigid(M_obj)
    to_body = np.eye(4)
    to_body[:3, :3] = R_obj.T
    geoms = []
    for prim in Usd.PrimRange(
        obj, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)
    ):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        M = np.array(xforms.GetLocalToWorldTransform(prim))
        M[3, :3] -= t_obj
        M = M @ to_body
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            geom = _collision_geom(assets, prim, f"{name}_c{len(geoms)}", M, config)
            geoms += [] if geom is None else [geom]
        elif prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputePurpose() in (
            "default",
            "render",
        ):
            geoms += _visual_geoms(assets, prim, M)
    if not geoms:
        return None
    body = _el("body", name=name, pos=_fmt(t_obj), quat=_fmt(_quat_wxyz(R_obj)))
    if free:
        body.append(_el("freejoint", name=f"{name}_jnt"))
        inertial = _inertial(obj, np.linalg.norm(M_obj[:3, :3], axis=1))
        body.extend([] if inertial is None else [inertial])
    body.extend(geoms)
    return body


def _settings(config: SimConfig) -> list[ET.Element]:
    option = _el(
        "option",
        timestep=config.timestep,
        integrator=config.integrator,
        cone=config.cone,
        impratio=config.impratio,
        iterations=config.iterations,
        ls_iterations=config.ls_iterations,
        tolerance=config.tolerance,
        ls_tolerance=config.ls_tolerance,
    )
    enable = {True: "enable", False: "disable"}
    option.append(
        _el("flag", multiccd=enable[config.multiccd], sleep=enable[config.sleeping])
    )
    visual = _el("visual")
    visual.append(_el("map", znear=0.001))
    visual.append(
        _el("headlight", ambient="0.4 0.4 0.4", diffuse="0.6 0.6 0.6", specular="0 0 0")
    )
    default = _el("default")
    hidden = dict(contype=0, conaffinity=0, density=0, group=VISUAL_GROUP)
    contact = dict(
        friction=_fmt(config.friction),
        condim=config.condim,
        solref=_fmt(config.solref),
        solimp=_fmt(config.solimp),
        margin=config.margin,
        gap=config.gap,
        group=COLLISION_GROUP,
        rgba="0.8 0.2 0.2 0.4",
    )
    for name, geom in (("vis", hidden), ("col", contact)):
        default.append(_el("default", class_=name))
        default[-1].append(_el("geom", **geom))
    return [option, visual, default]


def export_mjcf(export_dir: str | Path, out_dir: str | Path) -> Path:
    """Write an export as an MJCF for stock MuJoCo and return its path
    (`out_dir/scene.xml`, meshes and textures in `out_dir/assets`).

    The file holds the bodies with their colliders (geom group 3), masses,
    inertias and friction, the visual meshes with their base-color textures
    (group 2, opaque), a headlight and the default `SimConfig` as its options.
    """
    export_dir, out_dir = Path(export_dir), Path(out_dir)
    stage = Usd.Stage.Open(str(export_dir / "scene.usdc"))
    xforms = UsdGeom.XformCache(Usd.TimeCode.Default())
    assets, config = _Assets(out_dir), SimConfig()
    world = _el("worldbody")
    for obj in stage.GetDefaultPrim().GetChildren():
        body = _body(obj, xforms, assets, config)
        world.extend([] if body is None else [body])
    asset = _el("asset")
    asset.extend(assets.elements)
    root = _el("mujoco", model=export_dir.name)
    root.append(
        _el(
            "compiler",
            angle="radian",
            meshdir="assets",
            texturedir="assets",
            autolimits="true",
            balanceinertia="true",
        )
    )
    root.extend([*_settings(config), asset, world])
    ET.indent(root, space="  ")
    path = out_dir / "scene.xml"
    path.write_text(ET.tostring(root, encoding="unicode") + "\n")
    return path
