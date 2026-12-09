# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan


"""Densities and friction for Infinigen's materials, recognized by their shader node
groups: pass `physical_material` to export_usd."""

import re

from infinigen2.exporters.usd import PhysicalMaterial

MATERIALS = {
    "wood": PhysicalMaterial(700.0, 0.5, 0.4, 0.018),
    "metal": PhysicalMaterial(7850.0, 0.6, 0.45, 0.0008),
    "plastic": PhysicalMaterial(1050.0, 0.4, 0.3, 0.002),
    "rubber": PhysicalMaterial(1200.0, 1.0, 0.8, 0.003),
    "ceramic": PhysicalMaterial(2400.0, 0.5, 0.4, 0.005),
    "glass": PhysicalMaterial(2500.0, 0.5, 0.4, 0.005),
    "stone": PhysicalMaterial(2700.0, 0.6, 0.5, 0.02),
    "concrete": PhysicalMaterial(2400.0, 0.7, 0.6, 0.05),
    "brick": PhysicalMaterial(1900.0, 0.7, 0.6, 0.1),
    "fabric": PhysicalMaterial(100.0, 0.6, 0.5, 0.006),
    "leather": PhysicalMaterial(130.0, 0.6, 0.5, 0.01),
    "foliage": PhysicalMaterial(700.0, 0.5, 0.4, 0.0005),
    "soil": PhysicalMaterial(1300.0, 0.7, 0.6, 0.02),
    "ice": PhysicalMaterial(917.0, 0.1, 0.05, 0.01),
    "generic": PhysicalMaterial(1000.0, 0.5, 0.4, 0.003),
}
GENERIC = "generic"

GROUP_CLASSES = {
    **dict.fromkeys(("wood_shader", "wood_grain_generator"), "wood"),
    **dict.fromkeys(("metal_brushed", "metal_hammered"), "metal"),
    **dict.fromkeys(
        (
            "_plastic",
            "plastic_opaque",
            "plastic_black_translucent",
            "plastic_translucent_bumps",
            "plastic_white_textured",
            "plastic_tough_packaging",
        ),
        "plastic",
    ),
    "plastic_black_rubberized": "rubber",
    "ceramic": "ceramic",
    **dict.fromkeys(("glass_colored", "lamp_bulb_nonemissive"), "glass"),
    **dict.fromkeys(
        (
            "granite",
            "grain_to_shader",
            "sandstone_color_layer",
            "stone",
            "cobble_stone",
            "sandstone",
            "terrazzo_surface",
        ),
        "stone",
    ),
    **dict.fromkeys(("concrete", "small_gravel"), "concrete"),
    "brick_concrete": "brick",
    **dict.fromkeys(("fabric", "carpet_weaver"), "fabric"),
    "leather_shader": "leather",
    "_leaf_shader": "foliage",
    **dict.fromkeys(("soil", "dirt", "mud", "sand", "cracked_ground"), "soil"),
    "ice": "ice",
}
TRANSMISSIVE, TRANSPARENT, METALLIC = 0.5, 0.5, 0.5


def _group_name(tree) -> str:
    """Strip Blender's duplicate suffix (e.g. .001) from a node group name."""
    return re.sub(r"\.\d{3}$", "", tree.name)


def _constant(node, name: str) -> float | None:
    sock = node.inputs.get(name)
    if sock is None or sock.is_linked:
        return None
    return float(sock.default_value)


def material_class(mat) -> str:
    """Return the MATERIALS key for a Blender material: matches shader node groups via
    GROUP_CLASSES, falls back to "glass" or "metal" from Principled BSDF inputs, and
    finally "generic"."""
    if mat is None:
        return GENERIC
    if not mat.use_nodes or mat.node_tree is None:
        return GENERIC
    nodes = mat.node_tree.nodes
    classes = {
        GROUP_CLASSES[name]
        for node in nodes
        if node.bl_idname == "ShaderNodeGroup"
        and node.node_tree
        and (name := _group_name(node.node_tree)) in GROUP_CLASSES
    }
    if classes:
        return next(cls for cls in MATERIALS if cls in classes)
    principled = [
        node for node in nodes if node.bl_idname == "ShaderNodeBsdfPrincipled"
    ]
    for n in principled:
        transmission = _constant(n, "Transmission Weight") or 0.0
        alpha = _constant(n, "Alpha")
        if transmission >= TRANSMISSIVE or (alpha is not None and alpha <= TRANSPARENT):
            return "glass"
    for n in principled:
        if (_constant(n, "Metallic") or 0.0) >= METALLIC:
            return "metal"
    return GENERIC


def physical_material(mat) -> PhysicalMaterial:
    return MATERIALS[material_class(mat)]
