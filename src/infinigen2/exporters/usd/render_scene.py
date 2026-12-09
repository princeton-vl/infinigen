# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan


from collections.abc import Iterator
from contextlib import contextmanager

import bpy


@contextmanager
def temp_render_scene(name: str, samples: int = 1) -> Iterator[bpy.types.Scene]:
    """A disposable Cycles scene with a camera, on the current scene's device and seed."""
    src = bpy.context.scene
    scene = bpy.data.scenes.new(name)
    camera = bpy.data.cameras.new(name)
    camera_object = bpy.data.objects.new(name, camera)
    scene.collection.objects.link(camera_object)
    scene.camera = camera_object
    scene.render.engine = "CYCLES"
    scene.render.resolution_percentage = 100
    scene.cycles.device = src.cycles.device
    scene.cycles.seed = src.cycles.seed
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    try:
        yield scene
    finally:
        bpy.data.objects.remove(camera_object)
        bpy.data.cameras.remove(camera)
        bpy.data.scenes.remove(scene)
