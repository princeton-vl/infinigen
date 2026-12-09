# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan

"""Add UsdPhysics colliders, rigid bodies and a physics scene to an exported USD."""

import logging
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdPhysics

from .colliders import author_colliders, author_materials, plan_colliders
from .config import PhysicsConfig
from .mass import Weighed, author_mass, weigh
from .stage import (
    ROLE_PROP,
    ROLES,
    Body,
    new_layer,
    open_export,
    physical_material,
    read_bodies,
    root_path,
    save,
)
from .support import assign_roles, depenetrate

__all__ = ["ROLES", "ROLE_PROP", "PhysicsConfig", "add_physics"]

logger = logging.getLogger(__name__)


def _author_bodies(
    stage: Usd.Stage, bodies: list[Body], config: PhysicsConfig
) -> tuple[list[Weighed], list[Weighed]]:
    known: dict[tuple, Weighed] = {}
    weighed = []
    for body in bodies:
        if body.role != "object":
            continue
        prim = stage.OverridePrim(body.prim.GetPath())
        UsdPhysics.RigidBodyAPI.Apply(prim)
        scale = np.linalg.norm(body.world[:3, :3], axis=1)
        key = (body.key, *np.round(scale, 6), physical_material(body.prim))
        if key not in known:
            known[key] = weigh(body, config)
        author_mass(prim, body, known[key].properties)
        weighed.append(known[key])
    return weighed, list(known.values())


def _summary(bodies: list[Body], weighed: list[Weighed], meshes: list[Weighed]) -> str:
    roles = {role: sum(b.role == role for b in bodies) for role in ROLES}
    masses = sorted(w.properties.mass for w in weighed if w.properties)
    span = ""
    if masses:
        span = f"({masses[0]:.3g}-{masses[-1]:.3g} kg, {sum(masses):.3g} kg in all) "
    return (
        f"{ {k: v for k, v in roles.items() if v} }; {len(masses)} bodies weighed "
        f"{span}from {sum(w.closed for w in meshes)} closed and "
        f"{sum(w.open for w in meshes)} open parts"
    )


def add_physics(
    usd_file: Path, out: Path | None = None, config: PhysicsConfig = PhysicsConfig()
) -> Path:
    """Add UsdPhysics colliders, rigid bodies, and a physics scene to usd_file.

    Writes the result to out (or overwrites usd_file if out is None) and returns out.

    Object roles come from the `infinigen_physics_role` property:
    - `static`: fixed building geometry (slabs behind flat faces, falling back to
      bounding boxes).
    - `fixture` / `furniture`: fixed, with convex-hull colliders per part.
    - `object`: free rigid body with convex decomposition.
    - `no_collision`: no collider.

    Untagged objects larger than `config.furniture_size` default to `furniture`;
    smaller ones default to `object` if supported from below, or `fixture` otherwise.
    """
    usd_file = Path(usd_file)
    out = Path(out) if out else usd_file
    t0 = time.time()  # validate-ignore: test_determinism
    base = open_export(usd_file)
    table = [config.material]
    bodies = assign_roles(read_bodies(base, table), config)
    plans = plan_colliders(bodies, config)
    # in a layer no stage composes: edits under a prototype recompose its instances
    layer = Sdf.Layer.CreateAnonymous(".usdc")
    folder = root_path(base).AppendChild("PhysicsMaterials")
    materials = {i: folder.AppendChild(f"material_{i}") for i in range(len(table))}
    with Sdf.ChangeBlock():
        colliders = author_colliders(layer, bodies, plans, materials, config)
    stage = new_layer(base, usd_file)
    author_materials(stage, materials, colliders.classes, table)
    moved = depenetrate(stage, bodies, colliders.points, config)
    logger.info(
        f"Moved {moved.moved} objects out of fixed colliders; "
        f"fixed {len(moved.wedged)} wedged"
    )
    bodies = [replace(b, role="fixture") if b in moved.wedged else b for b in bodies]
    weighed, meshes = _author_bodies(stage, bodies, config)
    save(stage, layer, usd_file, out)
    logger.info(
        f"Physics of {out}: {_summary(bodies, weighed, meshes)}, {colliders.count} collision "
        f"pieces, {len(colliders.classes)} physical materials, in "
        f"{time.time() - t0:.0f}s"  # validate-ignore: test_determinism
    )
    return out
