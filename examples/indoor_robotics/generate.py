#!/usr/bin/env python
# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan

"""Build a pick-and-place scene and export it to USD with physics:
python examples/indoor_robotics/generate.py room --seed 0 --output outputs/pp0"""

import argparse
import logging
import re
from pathlib import Path

import bpy
import numpy as np
import scenes
from physical_materials import physical_material
from procfunc.util.teardown import skip_teardown_on_exit

from infinigen2 import clear_default_scene, generate
from infinigen2.exporters.usd import BakeSettings, export_usd_physics
from infinigen2.exporters.util.blender_render import DisplacementMode

SCENES = {
    name: getattr(scenes, f"pick_place_{name}_rand")
    for name in (
        "tabletop",
        "room",
        "kitchen",
        "diningroom",
        "livingroom",
        "bedroom",
        "bathroom",
    )
}
STATIC = re.compile(
    r"(cutout_spaced_instances|mesh_from_corners|mesh_single_vertex|plain_wall|room_"
    r"|tap_|wall_board_shelf)"
)


def export(objects, output_folder, lights, cameras, bake_settings, environment=None):
    return export_usd_physics(
        objects,
        output_folder,
        lights,
        cameras,
        environment,
        static_objects=[o for o in objects if STATIC.match(o.item().name)],
        no_collision_objects=[
            o for o in objects if o.item().name.startswith("skirting")
        ],
        physical_material=physical_material,
        bake_settings=bake_settings,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=SCENES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", "-r", type=int, nargs=2, default=(960, 540))
    parser.add_argument("--texture_res", type=int, default=None)
    parser.add_argument("--bake_workers", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    clear_default_scene()
    args.output.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = args.resolution
    generate.execute_generators(
        output_folder=args.output,
        generators=[
            (args.scene, "Scene", SCENES[args.scene]),
            ("export", "Exporter", export),
        ],
        rng=np.random.default_rng(args.seed),
        pipeline_parameters=dict(
            output_folder=args.output,
            frame_start=1,
            frame_end=1,
            exporter_frame_start=1,
            exporter_frame_end=1,
            resolution=tuple(args.resolution),
            displacement_mode=DisplacementMode.DISPLACEMENT,
            camera_indices=[0],
            bake_settings=BakeSettings(
                texture_res=args.texture_res, workers=args.bake_workers
            ),
        ),
    )


if __name__ == "__main__":
    with skip_teardown_on_exit():
        main()
