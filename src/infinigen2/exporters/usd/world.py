# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan, Karhan Kayan, Alexander Raistrick


import logging
import math
from pathlib import Path

import bpy

from infinigen2.exporters.usd.render_scene import temp_render_scene

logger = logging.getLogger(__name__)

ENVIRONMENT_SAMPLES = 128


WORLD_LIGHTING_RAY = {
    "Is Camera Ray": 0.0,
    "Is Shadow Ray": 1.0,
    "Is Diffuse Ray": 1.0,
    "Is Glossy Ray": 0.0,
    "Is Singular Ray": 0.0,
    "Is Reflection Ray": 1.0,
    "Is Transmission Ray": 0.0,
    "Is Volume Scatter Ray": 0.0,
}


def _as_lighting_rays_see_it(world: bpy.types.World) -> bpy.types.World:
    if not world.use_nodes or not any(
        n.bl_idname == "ShaderNodeLightPath" for n in world.node_tree.nodes
    ):
        return world
    copy = world.copy()
    nt = copy.node_tree
    for node in [n for n in nt.nodes if n.bl_idname == "ShaderNodeLightPath"]:
        for out in node.outputs:
            if out.name not in WORLD_LIGHTING_RAY or not out.is_linked:
                continue
            value = nt.nodes.new("ShaderNodeValue")
            value.outputs[0].default_value = WORLD_LIGHTING_RAY[out.name]
            for link in list(out.links):
                nt.links.new(value.outputs[0], link.to_socket)
    logger.info(
        f"World {world.name}: Light Path trick, exported as lighting rays see it"
    )
    return copy


def _has_light_path(world: bpy.types.World) -> bool:
    return world.use_nodes and any(
        n.bl_idname == "ShaderNodeLightPath" for n in world.node_tree.nodes
    )


def _bake_world(
    world: bpy.types.World,
    dest: Path,
    res: int,
    samples: int,
    lighting: bool = True,
    name: str = "world.exr",
) -> Path:
    path = dest / name
    dest.mkdir(parents=True, exist_ok=True)
    with temp_render_scene("export_world", samples) as scene:
        scene.world = _as_lighting_rays_see_it(world) if lighting else world
        scene.render.resolution_x, scene.render.resolution_y = res, res // 2
        scene.render.image_settings.file_format = "OPEN_EXR"
        # a sun disc overflows half floats
        scene.render.image_settings.color_depth = "32"
        scene.camera.data.type = "PANO"
        scene.camera.data.panorama_type = "EQUIRECTANGULAR"
        scene.camera.rotation_euler = (math.pi / 2, 0.0, -math.pi / 2)
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True, scene=scene.name)
    return path


def _environment_world(path: Path) -> bpy.types.World:
    world = bpy.data.worlds.new("export_environment")
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(path))
    background = nt.nodes.new("ShaderNodeBackground")
    output = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(env.outputs["Color"], background.inputs["Color"])
    nt.links.new(background.outputs[0], output.inputs["Surface"])
    return world


def bake_environment(
    scene: bpy.types.Scene, world: bpy.types.World, textures: Path, res: int
) -> Path | None:
    """Bake world to an equirectangular EXR in textures and assign it to scene.world.

    If world uses Light Path nodes to show a different background to camera rays,
    also bake and return that camera-background EXR path.
    """
    path = _bake_world(world, textures, res, ENVIRONMENT_SAMPLES)
    camera_background = None
    if _has_light_path(world):
        camera_background = _bake_world(
            world,
            textures,
            res,
            ENVIRONMENT_SAMPLES,
            lighting=False,
            name="world_camera.exr",
        )
    scene.world = _environment_world(path)
    return camera_background
