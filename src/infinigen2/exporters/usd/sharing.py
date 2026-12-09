# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan, Karhan Kayan, Alexander Raistrick


import hashlib
import itertools
import logging
from dataclasses import astuple
from pathlib import Path

import bpy
import numpy as np

from infinigen2.exporters.usd import bake, physical_materials
from infinigen2.exporters.usd.material_properties import PROTOTYPE_PROP
from infinigen2.exporters.usd.nodetree import depends_on_object
from infinigen2.exporters.usd.scene_copy import WORKING_COPIES

logger = logging.getLogger(__name__)

RAY_TRICK_PRIMVARS = {
    "camera_only": ("doNotCastShadows", "invisibleToSecondaryRays"),
    "shadow_transparent": ("doNotCastShadows",),
}


def separate_ray_tricks(copies: list, instances: dict) -> list[bpy.types.Object]:
    out = []
    for copy in copies:
        parts = bake.separate_ray_trick_faces(copy)
        if copy in instances:
            for part in parts[1:]:
                part.parent = copy
        out.extend(parts)
    return out


def _plain_properties(obj: bpy.types.Object) -> dict:
    values = {key: obj[key] for key in obj.keys()}
    return {k: v.to_list() if hasattr(v, "to_list") else v for k, v in values.items()}


def _instance_placements(instances: dict) -> tuple[list, dict]:
    from infinigen2.exporters.usd.instancing import Placement

    placements, prototypes, counts = [], {}, {}
    for i, (source, placed) in enumerate(instances.items()):
        source[PROTOTYPE_PROP] = str(i)
        prototypes.setdefault(source.data.as_pointer(), str(i))
        for name, matrix, props in placed:
            index = counts[name] = counts.get(name, -1) + 1
            placements.append(
                Placement(str(i), f"{name}_{index}", np.array(matrix).T, props)
            )
    return placements, prototypes


def instance_shared_meshes(copies: list, instances: dict) -> tuple[list, list]:
    from infinigen2.exporters.usd.instancing import Placement

    collection = bpy.data.collections[WORKING_COPIES]
    placements, prototypes = _instance_placements(instances)
    out, groups = [], {}
    for copy in copies:
        if copy in instances or copy.parent is not None:
            out.append(copy)
        else:
            groups.setdefault(copy.data.as_pointer(), []).append(copy)
    replaced, ids = [], itertools.count(len(instances))
    for mesh, group in groups.items():
        key = prototypes.get(mesh)
        if key is None and len(group) < 2:
            out.extend(group)
            continue
        if key is None:
            key = str(next(ids))
            prototype = bpy.data.objects.new(group[0].data.name, group[0].data)
            prototype[PROTOTYPE_PROP] = key
            collection.objects.link(prototype)
            out.append(prototype)
        for copy in group:
            matrix = np.array(copy.matrix_world).T
            # Blender's importer names the object after this property
            properties = {**_plain_properties(copy), "blender:object_name": copy.name}
            placements.append(Placement(key, copy.name, matrix, properties))
            replaced.append(copy)
    bpy.data.batch_remove(replaced)  # removing one by one is quadratic
    return out, placements


def _take_original_names(originals: list, obj: bpy.types.Object, names: dict) -> None:
    slots = obj.material_slots[: len(originals)]
    for mat, slot in zip(originals, slots, strict=True):
        if mat is None or slot.material is mat:
            continue
        # a linked material cannot be renamed
        if mat not in names and mat.library is None:
            names[mat] = mat.name
            mat.name = f"{mat.name}__export_original"
        slot.material.name = names.get(mat, mat.name)


def _set_physical_materials(
    originals: list, obj: bpy.types.Object, physical_material
) -> None:
    slots = obj.material_slots[: len(originals)]
    for mat, slot in zip(originals, slots, strict=True):
        if slot.material is None or slot.material is mat:
            continue
        properties = physical_material(mat)
        if properties is not None:
            slot.material[physical_materials.PROP] = list(astuple(properties))


def _mark_ray_tricks(obj: bpy.types.Object, mode: str | None) -> None:
    for name in RAY_TRICK_PRIMVARS.get(mode, ()):
        attr = obj.data.attributes.new(name, "BOOLEAN", "FACE")
        attr.data.foreach_set("value", [True] * len(obj.data.polygons))


def _mesh_digest(me: bpy.types.Mesh) -> bytes:
    digest = hashlib.sha1()
    for coll, attr, dtype in (
        (me.vertices, "co", np.float32),
        (me.loops, "vertex_index", np.int32),
        (me.polygons, "loop_total", np.int32),
        (me.polygons, "material_index", np.int32),
        (me.polygons, "use_smooth", np.bool_),
    ):
        a = np.empty(len(coll) * (3 if attr == "co" else 1), dtype)
        coll.foreach_get(attr, a)
        digest.update(np.round(a, 5).tobytes() if attr == "co" else a.tobytes())
    for a in me.attributes:
        if not a.name.startswith(".") and a.data_type in (
            "FLOAT2",
            "FLOAT_COLOR",
            "BYTE_COLOR",
            "FLOAT",
        ):
            field = (
                "vector"
                if a.data_type == "FLOAT2"
                else ("color" if "COLOR" in a.data_type else "value")
            )
            n = {"vector": 2, "color": 4, "value": 1}[field]
            v = np.empty(len(a.data) * n, np.float32)
            a.data.foreach_get(field, v)
            digest.update(a.name.encode() + np.round(v, 5).tobytes())
    return digest.digest()


def _share_key(obj, digests, dependent, settings=None):
    materials = tuple(slot.material for slot in obj.material_slots)
    for material in materials:
        if material is not None and material not in dependent:
            dependent[material] = depends_on_object(material)
        if dependent.get(material):
            return None
    mesh = obj.data
    if mesh not in digests:
        digests[mesh] = _mesh_digest(mesh)
    scale = tuple(float(f"{v:.5g}") for v in obj.matrix_world.to_scale())
    res = bake.texture_res(obj, settings) if settings is not None else None
    return (materials, scale, res, digests[mesh])


def bake_all(
    copies,
    textures: Path,
    settings,
    names: dict,
    ray_primvars: bool,
    rtx: bool,
    physical_material=None,
):
    owners, shares, keys, meshes = [], {}, {}, set()
    digests, dependent = {}, {}
    for copy in copies:
        key = _share_key(copy, digests, dependent, settings)
        if key is not None and key in keys:
            shares[copy] = keys[key]
            continue
        if copy.data in meshes:
            copy.data = copy.data.copy()
        meshes.add(copy.data)
        if key is not None:
            keys[key] = copy
        owners.append(copy)
    before = [
        (c, bake.ray_trick_mode(c), [s.material for s in c.material_slots])
        for c in owners
    ]
    bake.bake_objects(owners, textures, settings, rtx=rtx)
    for copy, mode, originals in before:
        if physical_material is not None:
            _set_physical_materials(originals, copy, physical_material)
        _take_original_names(originals, copy, names)
        if ray_primvars:
            _mark_ray_tricks(copy, mode)
    for copy, owner in shares.items():
        copy.data = owner.data
    logger.info(f"Baked {len(owners)} of {len(copies)} objects; the rest share bakes")
