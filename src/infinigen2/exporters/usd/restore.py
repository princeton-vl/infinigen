# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan, Karhan Kayan


import importlib.util
from pathlib import Path

import bpy

from .bake import EXTENSIONS
from .material_properties import (
    CAMERA_BACKGROUND_PROP,
    CAMERA_BG_RESTORED_PROP,
    PARAMS,
    PORTAL_PROP,
    PROP_PREFIX,
    RAY_MODE_PROP,
    RESTORED_PROP,
    SUN_SCALE_PROP,
)
from .nodetree import follow, surface_output


def _restore_value(mat, nt, uv_node, base_dir: Path, key: str):
    path = mat.get(PROP_PREFIX + key + "_texture")
    if not path:
        return None, mat.get(PROP_PREFIX + key)
    img = bpy.data.images.load(str(Path(base_dir) / path), check_existing=True)
    linear = PARAMS.get(key, ("", ""))[1] == "Linear Rec.709" or key == "transl_color"
    img.colorspace_settings.name = "Linear Rec.709" if linear else "Non-Color"
    n = nt.nodes.new("ShaderNodeTexImage")
    n.image = img
    if uv_node is not None:
        nt.links.new(uv_node.outputs[0], n.inputs[0])
    return n.outputs["Color"], None


def _restore_translucency(nt, p, surface, value):
    t_sock, t_const = value("translucency")
    if t_sock is None and not t_const:
        return surface
    tl = nt.nodes.new("ShaderNodeBsdfTranslucent")
    c_sock, c_const = value("transl_color")
    if c_sock is not None:
        nt.links.new(c_sock, tl.inputs["Color"])
    elif c_const is not None:
        tl.inputs["Color"].default_value = (*c_const, 1.0)
    mix = nt.nodes.new("ShaderNodeMixShader")
    if t_sock is not None:
        nt.links.new(t_sock, mix.inputs[0])
    else:
        mix.inputs[0].default_value = t_const
    nt.links.new(surface, mix.inputs[1])
    nt.links.new(tl.outputs[0], mix.inputs[2])
    surface = mix.outputs[0]
    alpha_src = follow(p.inputs["Alpha"])
    if alpha_src is None and p.inputs["Alpha"].default_value >= 1:
        return surface
    amix = nt.nodes.new("ShaderNodeMixShader")
    if alpha_src is not None:
        nt.links.new(alpha_src, amix.inputs[0])
        for link in list(p.inputs["Alpha"].links):
            nt.links.remove(link)
    else:
        amix.inputs[0].default_value = p.inputs["Alpha"].default_value
    p.inputs["Alpha"].default_value = 1.0
    transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(transparent.outputs[0], amix.inputs[1])
    nt.links.new(surface, amix.inputs[2])
    return amix.outputs[0]


def _restore_ray_trick(nt, surface, mode: str):
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    ray = "Is Shadow Ray" if mode == "shadow_transparent" else "Is Camera Ray"
    nt.links.new(lp.outputs[ray], mix.inputs[0])
    visible, hidden = (2, 1) if mode == "camera_only" else (1, 2)
    transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(surface, mix.inputs[visible])
    nt.links.new(transparent.outputs[0], mix.inputs[hidden])
    return mix.outputs[0]


def restore_imported_scene(base_dir: Path, materials, lights) -> None:
    for mat in materials:
        restore_imported_material(mat, base_dir)
    for light in lights:
        restore_imported_light(light)


def restore_imported_light(light: bpy.types.Light) -> None:
    """Restore light settings USD does not preserve: Cycles portal flags and unscaled
    sun energy."""
    if light.get(PORTAL_PROP) and light.type == "AREA":
        light.cycles.is_portal = True
    scale = light.get(SUN_SCALE_PROP)
    if scale and light.type == "SUN":
        light.energy /= scale
        del light[SUN_SCALE_PROP]


def restore_imported_material(mat: bpy.types.Material, base_dir: Path) -> None:
    """Restore shader features unsupported by UsdPreviewSurface using mat's infinigen_*
    custom properties, resolving texture paths relative to base_dir."""
    if mat.node_tree is None or not any(k.startswith(PROP_PREFIX) for k in mat.keys()):
        return
    nt = mat.node_tree
    p = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    out = surface_output(mat)
    if p is None or out is None or out.get(RESTORED_PROP):
        return
    uv_node = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeUVMap"), None)

    def value(key):
        return _restore_value(mat, nt, uv_node, base_dir, key)

    for key, sock in EXTENSIONS.items():
        s, c = value(key)
        if s is not None:
            nt.links.new(s, p.inputs[sock])
        elif c is not None:
            target = p.inputs[sock]
            if hasattr(c, "__len__"):
                c = (*c, 1.0)[: len(target.default_value)]
            target.default_value = c
    surface = _restore_translucency(nt, p, p.outputs[0], value)
    if mat.get(RAY_MODE_PROP):
        surface = _restore_ray_trick(nt, surface, mat[RAY_MODE_PROP])
    if surface != p.outputs[0]:
        nt.links.new(surface, out.inputs["Surface"])
    out[RESTORED_PROP] = True


def restore_camera_background(usd_file: Path) -> None:
    if importlib.util.find_spec("pxr") is None:
        return
    world = bpy.context.scene.world
    if world is None or not world.use_nodes:
        return
    nt = world.node_tree
    out = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputWorld"), None)
    bg = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeBackground"), None)
    env = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeTexEnvironment"), None)
    if out is None or bg is None or env is None or out.get(CAMERA_BG_RESTORED_PROP):
        return
    from pxr import Usd, UsdLux

    from infinigen2.exporters.usd.instancing import open_from_disk

    stage = Usd.Stage.Open(open_from_disk(usd_file))
    rel = next(
        (
            p.GetAttribute(CAMERA_BACKGROUND_PROP).Get()
            for p in stage.Traverse()
            if p.IsA(UsdLux.DomeLight) and p.GetAttribute(CAMERA_BACKGROUND_PROP)
        ),
        None,
    )
    if not rel:
        return
    env2 = nt.nodes.new("ShaderNodeTexEnvironment")
    env2.image = bpy.data.images.load(str(usd_file.parent / rel), check_existing=True)
    if env.inputs["Vector"].is_linked:
        nt.links.new(env.inputs["Vector"].links[0].from_socket, env2.inputs["Vector"])
    bg2 = nt.nodes.new("ShaderNodeBackground")
    bg2.inputs["Strength"].default_value = bg.inputs["Strength"].default_value
    nt.links.new(env2.outputs["Color"], bg2.inputs["Color"])
    path = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
    nt.links.new(bg.outputs[0], mix.inputs[1])
    nt.links.new(bg2.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    out[CAMERA_BG_RESTORED_PROP] = True
