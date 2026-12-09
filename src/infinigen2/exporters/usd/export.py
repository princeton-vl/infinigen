# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan, Karhan Kayan, Alexander Raistrick


import importlib.util
import logging
import math
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import NamedTuple

import bpy
import procfunc as pf

from infinigen2.exporters.usd import bake, restore
from infinigen2.exporters.usd.material_properties import SUN_SCALE_PROP
from infinigen2.exporters.usd.physical_materials import ROLE_PROP, PhysicalMaterial
from infinigen2.exporters.usd.scene_copy import (
    exportable,
    extra_copies,
    instanced_light_copies,
    preserved_scene,
    render_visibility,
    scene_contents,
    working_copies,
)
from infinigen2.exporters.usd.sharing import (
    bake_all,
    instance_shared_meshes,
    separate_ray_tricks,
)
from infinigen2.exporters.usd.targets import TARGETS
from infinigen2.exporters.usd.world import bake_environment
from infinigen2.exporters.util.format import ExportType

logger = logging.getLogger(__name__)

__all__ = [
    "export_fbx",
    "export_obj",
    "export_scene_to_file",
    "export_usd",
    "export_usd_physics",
    "import_usd",
]

FORMATS = {
    "usd": "usd",
    "usda": "usd",
    "usdc": "usd",
    "usdz": "usd",
    "fbx": "fbx",
    "obj": "obj",
}


DEFAULT_OPTIONS = {
    "usd": dict(
        export_textures=False,
        relative_paths=True,
        export_custom_properties=True,
        root_prim_path="/World",
        evaluation_mode="RENDER",
        convert_world_material=True,
    ),
    "fbx": dict(path_mode="COPY", embed_textures=True),
    "obj": dict(path_mode="COPY", export_materials=True, export_pbr_extensions=True),
}


SELECTION_OPTION = {
    "usd": "selected_objects_only",
    "fbx": "use_selection",
    "obj": "export_selected_objects",
}


# Blender writes a sun's strength / 4 as DistantLight intensity; UsdLux reads the
# intensity as the strength; RTX renders it pi times brighter than UsdLux.
SUN_SCALE = {"usd_general": 4.0, "rtx": 4.0 / math.pi}


def _operator(kind: str):
    return {
        "usd": bpy.ops.wm.usd_export,
        "fbx": bpy.ops.export_scene.fbx,
        "obj": bpy.ops.wm.obj_export,
    }[kind]


def _as_evaluated(kind: str, options: dict) -> dict:
    if kind != "usd":
        return options
    return {**options, "evaluation_mode": "VIEWPORT"}


def _exporter_options(kind: str, options: dict) -> dict:
    valid = set(_operator(kind).get_rna_type().properties.keys()) - {"rna_type"}
    unknown = set(options) - valid
    if unknown:
        raise TypeError(
            f"Unknown {kind} export option(s) {sorted(unknown)}; "
            f"see bpy.ops for valid ones: {sorted(valid)}"
        )
    return {**DEFAULT_OPTIONS[kind], **options}


def _item(obj):
    return obj.item() if hasattr(obj, "item") else obj


def _can_instance(export_file: Path, options: dict) -> bool:
    if export_file.suffix.lower() == ".usdz":
        logger.info("No instancing in .usdz: writing a copy of the mesh per instance")
        return False
    if not options["export_custom_properties"]:
        logger.info("Instancing needs export_custom_properties: writing copies")
        return False
    if importlib.util.find_spec("pxr") is None:
        logger.warning(
            "USD instancing needs usd-core (pip install usd-core): writing a copy of "
            "the mesh per instance"
        )
        return False
    return True


def _scale_suns(extras: list, target: str) -> None:
    for light in (o for o in extras if o.type == "LIGHT" and o.data.type == "SUN"):
        light.data.energy *= SUN_SCALE[target]
        light.data[SUN_SCALE_PROP] = SUN_SCALE[target]


def _can_finish(export_file: Path, target: str) -> bool:
    if target not in TARGETS:
        raise ValueError(f"Unknown target {target!r}; choose from {TARGETS}")
    reason = None
    if export_file.suffix.lower() == ".usdz":
        reason = "cannot rewrite a .usdz package"
    elif importlib.util.find_spec("pxr") is None:
        reason = "needs usd-core (pip install usd-core)"
    if reason is None:
        return True
    if target == "rtx":
        raise ValueError(f"target='rtx' {reason}")
    logger.info(f"No camera exposure attributes in {export_file.name}: {reason}")
    return False


def _export_environment(
    scene: bpy.types.Scene, environment, options: dict, textures: Path, res: int
) -> Path | None:
    if environment is None or environment is False:
        world = None
    else:
        world = scene.world if environment is True else _item(environment)
    if world is None or not options["convert_world_material"]:
        options["convert_world_material"] = False
        return None
    return bake_environment(scene, world, textures, res)


def _select_for_export(copies: list, extras: list) -> None:
    for o in list(bpy.context.view_layer.objects.selected):
        if o is not None:
            o.select_set(False)
    for obj in [*copies, *extras]:
        obj.hide_set(False)
        obj.hide_viewport = False
        obj.select_set(True)
    bpy.context.view_layer.objects.active = copies[0]


def export_scene_to_file(
    objects: list,
    export_file: Path,
    lights: list | None = None,
    cameras: list | None = None,
    environment=None,
    bake_settings: bake.BakeSettings | None = None,
    environment_res: int = 2048,
    instancing: bool = True,
    target: str = "rtx",
    physical_material=None,
    **options,
) -> Path:
    """Export meshes (plus optional lights, cameras, and world) to export_file.

    The format (USD, FBX, or OBJ) is inferred from the file suffix. Extra keyword
    arguments are forwarded to the Blender exporter; instancing and target apply to
    USD only.
    """
    export_file = Path(export_file)
    kind = FORMATS.get(export_file.suffix.lstrip(".").lower())
    if kind is None:
        raise ValueError(
            f"Unsupported export format {export_file.suffix!r} for {export_file}; "
            f"choose from {sorted(FORMATS)}"
        )
    finish = kind == "usd" and _can_finish(export_file, target)
    options = _exporter_options(kind, options)
    meshes = [o for o in map(_item, objects) if o is not None and exportable(o)]
    volumes = [o for o in meshes if o.type == "MESH" and bake.is_volume_only(o)]
    if volumes:
        logger.warning(f"Skipping volume-only objects {[o.name for o in volumes]}")
        meshes = [o for o in meshes if o not in volumes]
    if not meshes:
        raise ValueError("No mesh objects to export")
    extras = [_item(o) for o in [*(lights or []), *(cameras or [])]]
    bake_settings = bake_settings or bake.BakeSettings()
    export_file.parent.mkdir(parents=True, exist_ok=True)
    textures = export_file.parent / "textures"
    scene = bpy.context.scene
    instancing = instancing and kind == "usd" and _can_instance(export_file, options)
    placements = []

    with preserved_scene() as names:
        render = options.get("evaluation_mode", "RENDER") == "RENDER"
        with render_visibility(meshes) if render else nullcontext():
            instanced_lights = []
            copies, instances = working_copies(
                meshes,
                names,
                instancing,
                lights_out=instanced_lights if kind != "obj" else None,
            )
        copies = separate_ray_tricks(copies, instances)

        if not copies:
            raise ValueError("No renderable mesh faces to export")
        bake.configure_bake(bake_settings)
        extras = extra_copies(extras, names)
        extras += instanced_light_copies(instanced_lights, names)
        if kind == "usd":
            _scale_suns(extras, target)
        bake_all(
            copies,
            textures,
            bake_settings,
            names,
            ray_primvars=kind == "usd",
            rtx=kind == "usd" and target == "rtx",
            physical_material=physical_material,
        )
        if instancing:
            copies, placements = instance_shared_meshes(copies, instances)

        camera_background = None
        if kind == "usd":
            camera_background = _export_environment(
                scene, environment, options, textures, environment_res
            )
        _select_for_export(copies, extras)
        options = _as_evaluated(kind, options)
        _operator(kind)(
            filepath=str(export_file), **{SELECTION_OPTION[kind]: True}, **options
        )

    if not export_file.exists():
        raise RuntimeError(f"Export failed, expected {export_file}")
    if instancing:
        from infinigen2.exporters.usd.instancing import make_instances

        make_instances(export_file, placements)
    if finish:
        from infinigen2.exporters.usd import targets

        targets.finish(export_file, target, camera_background=camera_background)
    logger.info(f"Exported {len(meshes)} objects to {export_file}")
    return export_file


def _whole_scene_or(objects, lights, cameras) -> tuple:
    if objects is not None:
        return objects, lights, cameras
    objects, scene_lights, scene_cameras = scene_contents()
    return (
        objects,
        scene_lights if lights is None else lights,
        scene_cameras if cameras is None else cameras,
    )


def _export_file(output_folder, export_file, suffix: str) -> Path:
    if export_file is not None:
        return Path(export_file)
    if output_folder is None:
        raise ValueError("Pass export_file or output_folder")
    return Path(output_folder) / f"scene.{suffix}"


@contextmanager
def _roles(**objects: list | None):
    roles = {_item(o): role for role, group in objects.items() for o in group or []}
    before = [o.get(ROLE_PROP) for o in roles]
    for o, role in roles.items():
        o[ROLE_PROP] = role
    try:
        yield
    finally:
        for o, role in zip(roles, before, strict=True):
            if role is None:
                del o[ROLE_PROP]
            else:
                o[ROLE_PROP] = role


@pf.tracer.primitive
def export_usd(
    objects: list[pf.MeshObject] | None = None,
    output_folder: Path | None = None,
    lights: list | None = None,
    cameras: list | None = None,
    environment: pf.World | bool | None = None,
    export_file: Path | None = None,
    environment_res: int = 2048,
    target: str = "rtx",
    instancing: bool = True,
    physics: bool = False,
    static_objects: list[pf.MeshObject] | None = None,
    no_collision_objects: list[pf.MeshObject] | None = None,
    physical_material: Callable[[bpy.types.Material], PhysicalMaterial | None]
    | None = None,
    bake_settings: bake.BakeSettings | None = None,
    **usd_options,
) -> dict[ExportType, list[Path]]:
    """Export objects to USD with their materials baked to textures.

    Writes output_folder/scene.usdc, or export_file (.usd/.usda/.usdc/.usdz). With
    objects=None the whole scene is exported as a render sees it, lights and cameras
    included.

    Args:
        environment: World to export as a DomeLight (defaults to the active scene
            world; pass False to omit).
        target: Target renderer, either "rtx" (NVIDIA RTX / OVRTX / Isaac Sim) or
            "usd_general" (standard UsdLux). import_usd reads either.
        instancing: write objects sharing a mesh as USD instances.
        physics: author colliders, rigid bodies and a physics scene.
        static_objects: objects treated as fixed building geometry.
        no_collision_objects: objects that get no collider.
        physical_material: callback mapping each Blender material to a
            PhysicalMaterial (density, friction, thickness), or None to use
            PhysicsConfig.material.
        bake_settings: texture size, samples and worker processes (BakeSettings).
        usd_options: passed to bpy.ops.wm.usd_export (export_animation=True, ...).
    """
    if environment is None or environment is True:
        environment = bpy.context.scene.world
    objects, lights, cameras = _whole_scene_or(objects, lights, cameras)
    file = _export_file(output_folder, export_file, "usdc")
    if physics and file.suffix.lower() == ".usdz":
        raise ValueError(f"physics=True cannot rewrite a .usdz package ({file})")
    with _roles(static=static_objects, no_collision=no_collision_objects):
        path = export_scene_to_file(
            objects,
            file,
            lights=lights,
            cameras=cameras,
            environment=environment,
            bake_settings=bake_settings,
            environment_res=environment_res,
            instancing=instancing,
            target=target,
            physical_material=physical_material,
            **usd_options,
        )
    if physics:
        from infinigen2.exporters.usd.physics import add_physics

        add_physics(path)
    return {ExportType.MESH: [path]}


@pf.tracer.primitive
def export_usd_physics(
    objects: list[pf.MeshObject] | None = None,
    output_folder: Path | None = None,
    lights: list | None = None,
    cameras: list | None = None,
    environment: pf.World | bool | None = None,
    **kwargs,
) -> dict[ExportType, list[Path]]:
    """export_usd with physics=True, for `infinigen ... export_usd_physics`."""
    return export_usd(
        objects, output_folder, lights, cameras, environment, physics=True, **kwargs
    )


@pf.tracer.primitive
def export_fbx(
    objects: list[pf.MeshObject] | None = None,
    output_folder: Path | None = None,
    lights: list | None = None,
    cameras: list | None = None,
    export_file: Path | None = None,
    bake_settings: bake.BakeSettings | None = None,
    **fbx_options,
) -> dict[ExportType, list[Path]]:
    """Export objects to FBX with baked materials. Extra options are passed to
    bpy.ops.export_scene.fbx."""
    objects, lights, cameras = _whole_scene_or(objects, lights, cameras)
    path = export_scene_to_file(
        objects,
        _export_file(output_folder, export_file, "fbx"),
        lights=lights,
        cameras=cameras,
        bake_settings=bake_settings,
        **fbx_options,
    )
    return {ExportType.MESH: [path]}


@pf.tracer.primitive
def export_obj(
    objects: list[pf.MeshObject] | None = None,
    output_folder: Path | None = None,
    export_file: Path | None = None,
    bake_settings: bake.BakeSettings | None = None,
    **obj_options,
) -> dict[ExportType, list[Path]]:
    """Export meshes to OBJ with baked materials. Extra options are passed to
    bpy.ops.wm.obj_export."""
    if objects is None:
        objects, _, _ = scene_contents()
    path = export_scene_to_file(
        objects,
        _export_file(output_folder, export_file, "obj"),
        bake_settings=bake_settings,
        **obj_options,
    )
    return {ExportType.MESH: [path]}


class UsdImportResult(NamedTuple):
    all_objects: list[pf.MeshObject]
    cameras: list[pf.CameraObject]
    lights: list[pf.LightObject]


def import_usd(usd_file: Path) -> UsdImportResult:
    """Import a USD file created by export_usd into the current scene.

    Restores material and light features unsupported by UsdPreviewSurface from saved
    infinigen_* custom properties and undoes target-specific sun scaling.
    """
    usd_file = Path(usd_file)
    before = set(bpy.data.objects)
    materials, lights = set(bpy.data.materials), set(bpy.data.lights)
    bpy.ops.wm.usd_import(filepath=str(usd_file))
    restore.restore_imported_scene(
        usd_file.parent,
        set(bpy.data.materials) - materials,
        set(bpy.data.lights) - lights,
    )
    restore.restore_camera_background(usd_file)
    new = [o for o in bpy.data.objects if o not in before]
    return UsdImportResult(
        all_objects=[pf.MeshObject(o) for o in new if o.type == "MESH"],
        cameras=[pf.CameraObject(o) for o in new if o.type == "CAMERA"],
        lights=[pf.LightObject(o) for o in new if o.type == "LIGHT"],
    )
