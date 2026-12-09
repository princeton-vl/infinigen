# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan

from dataclasses import dataclass

import numpy as np
import trimesh
from pxr import Gf, Usd, UsdPhysics
from scipy.spatial.transform import Rotation

from .config import PhysicsConfig
from .stage import Body

# MuJoCo refuses a body whose two smaller moments do not sum to over the largest
INERTIA_SLACK = 1e-4


@dataclass(frozen=True)
class PartMass:
    mass: float
    centre: np.ndarray
    inertia: np.ndarray
    closed: bool


@dataclass(frozen=True)
class MassProperties:
    mass: float
    centre: np.ndarray
    moments: np.ndarray
    axes: np.ndarray


@dataclass(frozen=True)
class Weighed:
    properties: MassProperties | None
    closed: int
    open: int


def _solid(tri: np.ndarray, density: float) -> PartMass:
    p = trimesh.triangles.mass_properties(tri, density=density)
    sign = np.sign(p["volume"])
    return PartMass(sign * p["mass"], p["center_mass"], sign * p["inertia"], True)


def _shell(tri: np.ndarray, density: float, thickness: float) -> PartMass:
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    m = density * thickness * np.linalg.norm(cross, axis=1) / 2
    mass = float(m.sum())
    centre = (m[:, None] * tri.mean(1)).sum(0) / mass
    r = tri - centre
    s = r.sum(1)
    outer = np.einsum("nki,nkj->nij", r, r) + np.einsum("ni,nj->nij", s, s)
    second = np.einsum("n,nij->ij", m / 12, outer)
    return PartMass(mass, centre, np.trace(second) * np.eye(3) - second, False)


def _part_masses(body: Body, vertices: np.ndarray) -> list[PartMass]:
    faces = body.local.faces.view(np.ndarray)
    parts = trimesh.graph.connected_components(
        edges=body.local.face_adjacency, nodes=np.arange(len(faces)), min_len=1
    )
    out = []
    for idx in parts:
        material = body.material(idx)
        part = trimesh.Trimesh(vertices, faces[idx], process=False)
        if part.is_watertight and part.is_winding_consistent:
            out.append(_solid(vertices[faces[idx]], material.density))
        else:
            tri = vertices[faces[idx]]
            out.append(_shell(tri, material.density, material.thickness))
    return out


def _floored(
    mass: float, centre: np.ndarray, inertia: np.ndarray, config: PhysicsConfig
) -> MassProperties | None:
    moments, axes = np.linalg.eigh(inertia)
    if not moments.max() > 0:
        return None
    if np.linalg.det(axes) < 0:
        axes[:, 0] = -axes[:, 0]
    moments = np.maximum(moments, config.min_inertia * moments.max())
    short = (1 + INERTIA_SLACK) * moments[2] - moments[0] - moments[1]
    if short > 0:
        moments[:2] += short / 2
    if mass < config.min_mass:
        moments, mass = moments * (config.min_mass / mass), config.min_mass
    return MassProperties(mass, centre, moments, axes)


def weigh(body: Body, config: PhysicsConfig) -> Weighed:
    scale = np.linalg.norm(body.world[:3, :3], axis=1)
    if not (np.isfinite(scale).all() and np.all(scale > 0)):
        return Weighed(None, 0, 0)
    vertices = body.local.vertices.view(np.ndarray) * scale
    origin = vertices.mean(axis=0)
    parts = _part_masses(body, vertices - origin)
    closed = sum(p.closed for p in parts)
    heavy = [p for p in parts if p.mass > 0]
    mass = sum(p.mass for p in heavy)
    if not mass > 0:
        return Weighed(None, closed, len(parts) - closed)
    centre = sum(p.mass * p.centre for p in heavy) / mass
    inertia = np.zeros((3, 3))
    for p in heavy:
        d = p.centre - centre
        inertia += p.inertia + p.mass * (d @ d * np.eye(3) - np.outer(d, d))
    # Newton scales an authored center of mass by the body's scale, as USD's spec does
    properties = _floored(mass, (centre + origin) / scale, inertia, config)
    return Weighed(properties, closed, len(parts) - closed)


def author_mass(prim: Usd.Prim, body: Body, props: MassProperties | None) -> None:
    api = UsdPhysics.MassAPI.Apply(prim)
    if props is None:
        api.CreateDensityAttr(body.material().density)
        return
    x, y, z, w = Rotation.from_matrix(props.axes).as_quat()
    api.CreateMassAttr(float(props.mass))
    api.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, props.centre)))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, props.moments)))
    api.CreatePrincipalAxesAttr(Gf.Quatf(float(w), float(x), float(y), float(z)))
