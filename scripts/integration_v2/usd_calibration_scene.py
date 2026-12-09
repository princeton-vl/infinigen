# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan


import math

import bpy

LIGHTINGS = ("all", "area", "point", "sun", "sky")
CAMERA = "camera_0_0"


def _principled(name, **inputs):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    for k, v in inputs.items():
        p.inputs[k].default_value = v
    return m, p


def _add(op, name, material, **kw):
    op(**kw)
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(material)
    for f in o.data.polygons:
        f.use_smooth = True
    return o


def _mix(tree, first, second):
    mix = tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(first.outputs[0], mix.inputs[1])
    tree.links.new(second.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
    return mix


def _noise(m, scale=6.0):
    n = m.node_tree.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = 6
    return n


def _sphere(name, material, location):
    _add(
        bpy.ops.mesh.primitive_uv_sphere_add,
        name,
        material,
        radius=0.5,
        location=location,
        segments=64,
        ring_count=32,
    )


def empty_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # the USD importer builds a world only into a scene that has one
    bpy.context.scene.world = bpy.data.worlds.new("World")


def _lighting(lighting):
    w = bpy.context.scene.world
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0, 0, 0, 1)
    if lighting in ("all", "sky"):
        sky = w.node_tree.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "NISHITA"
        sky.sun_elevation = math.radians(35)
        sky.sun_rotation = math.radians(120)
        w.node_tree.links.new(sky.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 0.3
    if lighting in ("all", "area"):
        bpy.ops.object.light_add(type="AREA", location=(-1.5, -1.0, 3.0))
        a = bpy.context.active_object
        a.name = "area"
        a.data.energy = 100.0
        a.data.size = 1.0
    if lighting in ("all", "point"):
        bpy.ops.object.light_add(type="POINT", location=(1.5, -0.5, 2.0))
        pl = bpy.context.active_object
        pl.name = "point"
        pl.data.energy = 100.0
        pl.data.shadow_soft_size = 0.05
        pl.data.use_nodes = True
        lt = pl.data.node_tree
        bb = lt.nodes.new("ShaderNodeBlackbody")
        bb.inputs[0].default_value = 3000
        lt.links.new(bb.outputs[0], lt.nodes["Emission"].inputs["Color"])
    if lighting in ("all", "sun"):
        bpy.ops.object.light_add(type="SUN", location=(0, 0, 5))
        su = bpy.context.active_object
        su.name = "sun"
        su.data.energy = 3.0
        su.data.angle = math.radians(2)
        su.rotation_euler = (math.radians(40), 0, math.radians(-30))


def build(lighting: str) -> None:
    empty_scene()
    m, _ = _principled(
        "floor_white", **{"Base Color": (0.8, 0.8, 0.8, 1), "Roughness": 0.8}
    )
    _add(bpy.ops.mesh.primitive_plane_add, "floor", m, size=20)
    spheres = [
        (
            "red",
            "red_plastic",
            -2.4,
            {"Base Color": (0.7, 0.05, 0.05, 1), "Roughness": 0.35},
        ),
        (
            "gold",
            "gold",
            -1.2,
            {"Base Color": (1.0, 0.77, 0.34, 1), "Metallic": 1.0, "Roughness": 0.3},
        ),
        (
            "glass",
            "glass",
            0,
            {
                "Base Color": (1, 1, 1, 1),
                "Transmission Weight": 1.0,
                "Roughness": 0.0,
                "IOR": 1.45,
            },
        ),
        (
            "emissive",
            "emissive",
            1.2,
            {
                "Base Color": (0.1, 0.1, 0.1, 1),
                "Emission Color": (1.0, 0.45, 0.1, 1),
                "Emission Strength": 5.0,
            },
        ),
    ]
    for name, material_name, x, inputs in spheres:
        material, _ = _principled(material_name, **inputs)
        _sphere(name, material, (x, 0, 0.5))

    m, p = _principled("checker_alpha", **{"Base Color": (0.2, 0.6, 0.2, 1)})
    c = m.node_tree.nodes.new("ShaderNodeTexChecker")
    c.inputs["Scale"].default_value = 6
    m.node_tree.links.new(c.outputs["Fac"], p.inputs["Alpha"])
    m.blend_method = "HASHED"
    o = _add(
        bpy.ops.mesh.primitive_plane_add,
        "checker",
        m,
        size=1.2,
        location=(2.6, 0.3, 0.6),
    )
    o.rotation_euler = (math.pi / 2, 0, 0)

    m, p = _principled("procedural")
    n = _noise(m)
    ramp = m.node_tree.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.05, 0.2, 0.6, 1)
    ramp.color_ramp.elements[1].color = (0.9, 0.8, 0.3, 1)
    m.node_tree.links.new(n.outputs["Fac"], ramp.inputs["Fac"])
    m.node_tree.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    m.node_tree.links.new(n.outputs["Fac"], p.inputs["Roughness"])
    b = m.node_tree.nodes.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = 0.6
    m.node_tree.links.new(n.outputs["Fac"], b.inputs["Height"])
    m.node_tree.links.new(b.outputs["Normal"], p.inputs["Normal"])
    _sphere("procedural", m, (-1.8, 1.4, 0.5))
    m, _ = _principled(
        "coat",
        **{
            "Base Color": (0.05, 0.15, 0.5, 1),
            "Roughness": 0.5,
            "Coat Weight": 1.0,
            "Coat Roughness": 0.05,
        },
    )
    _sphere("coat", m, (-0.6, 1.4, 0.5))

    m = bpy.data.materials.new("mixshader")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    d = nt.nodes.new("ShaderNodeBsdfDiffuse")
    d.inputs["Color"].default_value = (0.6, 0.3, 0.1, 1)
    g = nt.nodes.new("ShaderNodeBsdfGlossy")
    g.inputs["Color"].default_value = (0.9, 0.9, 0.9, 1)
    g.inputs["Roughness"].default_value = 0.15
    mix = _mix(nt, d, g)
    n = _noise(m, 3.0)
    nt.links.new(n.outputs["Fac"], mix.inputs["Fac"])
    _add(
        bpy.ops.mesh.primitive_cube_add,
        "mixcube",
        m,
        size=0.9,
        location=(0.6, 1.4, 0.45),
    )

    m = bpy.data.materials.new("leaf")
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (0.1, 0.35, 0.05, 1)
    p.inputs["Roughness"].default_value = 0.5
    t = nt.nodes.new("ShaderNodeBsdfTranslucent")
    t.inputs["Color"].default_value = (0.25, 0.6, 0.05, 1)
    _mix(nt, p, t).inputs["Fac"].default_value = 0.3
    o = _add(
        bpy.ops.mesh.primitive_plane_add, "leaf", m, size=1.0, location=(1.9, 1.6, 0.8)
    )
    o.rotation_euler = (math.radians(70), 0, math.radians(20))

    _lighting(lighting)
    bpy.ops.object.camera_add(location=(0.2, -6.5, 2.6))
    cam = bpy.context.active_object
    cam.name = cam.data.name = CAMERA
    cam.rotation_euler = (math.radians(73), 0, 0)
    cam.data.lens = 24
    bpy.context.scene.camera = cam
