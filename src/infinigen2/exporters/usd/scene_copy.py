# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan, Karhan Kayan, Alexander Raistrick


import logging
from contextlib import contextmanager

import bpy
import numpy as np

from infinigen2.exporters.render_cycles import preserved_cycles_devices
from infinigen2.exporters.usd import physical_materials
from infinigen2.exporters.usd.lights import bake_light_nodes
from infinigen2.exporters.usd.material_properties import PORTAL_PROP
from infinigen2.exporters.usd.nodetree import depends_on_object

logger = logging.getLogger(__name__)

WORKING_COPIES = "export_working_copies"
NON_MESH_GEOMETRY = ("CURVE", "FONT", "SURFACE", "META")


def _object_mode() -> None:
    active = bpy.context.view_layer.objects.active
    if active is None or active.mode == "OBJECT":
        return
    try:
        bpy.ops.object.mode_set(mode="OBJECT")
    except RuntimeError as exc:
        logger.warning(
            "Could not leave %s mode on %s: %s", active.mode, active.name, exc
        )


@contextmanager
def preserved_scene():
    scene = bpy.context.scene
    collections = (
        "objects",
        "meshes",
        "materials",
        "node_groups",
        "images",
        "worlds",
        "scenes",
        "collections",
        "cameras",
        "lights",
    )
    before = {c: set(getattr(bpy.data, c)) for c in collections}
    cycles = scene.cycles
    saved = dict(
        engine=scene.render.engine,
        samples=cycles.samples,
        film_exposure=cycles.film_exposure,
        sample_clamp_direct=cycles.sample_clamp_direct,
        use_denoising=cycles.use_denoising,
        world=scene.world,
        active=bpy.context.view_layer.objects.active,
        selected=list(bpy.context.selected_objects),
        material_override=bpy.context.view_layer.material_override,
    )
    bpy.context.view_layer.material_override = None
    names = {}
    _object_mode()
    try:
        with preserved_cycles_devices():
            yield names
    finally:
        _object_mode()
        for c in reversed(collections):
            data = getattr(bpy.data, c)
            for item in set(data) - before[c]:
                data.remove(item)
        for item, name in names.items():
            item.name = name
        scene.render.engine = saved["engine"]
        cycles.samples = saved["samples"]
        cycles.film_exposure = saved["film_exposure"]
        cycles.sample_clamp_direct = saved["sample_clamp_direct"]
        cycles.use_denoising = saved["use_denoising"]
        scene.world = saved["world"]
        for o in list(bpy.context.view_layer.objects.selected):
            if o is not None:
                o.select_set(False)
        for o in saved["selected"]:
            o.select_set(True)
        bpy.context.view_layer.objects.active = saved["active"]
        bpy.context.view_layer.material_override = saved["material_override"]


def _show_rendered_collections(setattr_saved) -> None:
    for col in bpy.data.collections:
        if col.hide_viewport and not col.hide_render:
            setattr_saved(col, "hide_viewport", False)
    stack = [bpy.context.view_layer.layer_collection]
    while stack:
        layer = stack.pop()
        if layer.hide_viewport and not layer.collection.hide_render:
            setattr_saved(layer, "hide_viewport", False)
        stack.extend(layer.children)


def _show_rendered_objects(objects: list, setattr_saved, hidden: list) -> None:
    for obj in objects:
        if obj.hide_viewport and not obj.hide_render:
            setattr_saved(obj, "hide_viewport", False)
        if obj.name in bpy.context.view_layer.objects and obj.hide_get():
            obj.hide_set(False)
            hidden.append(obj)


def _use_render_modifiers(objects: list, setattr_saved) -> None:
    for obj in objects:
        if obj.library is not None:
            continue
        for mod in obj.modifiers:
            setattr_saved(mod, "show_viewport", mod.show_render)
            if mod.type in ("SUBSURF", "MULTIRES"):
                setattr_saved(mod, "levels", mod.render_levels)


def _force_render_branch_of_is_viewport(switches: list) -> None:
    for tree in bpy.data.node_groups:
        if tree.bl_idname != "GeometryNodeTree" or tree.library is not None:
            continue
        for node in list(tree.nodes):
            if (
                node.bl_idname != "GeometryNodeIsViewport"
                or not node.outputs[0].is_linked
            ):
                continue
            false = tree.nodes.new("FunctionNodeInputBool")
            false.boolean = False
            targets = [link.to_socket for link in node.outputs[0].links]
            for to in targets:
                tree.links.new(false.outputs[0], to)
            switches.append((tree, node, false, targets))


@contextmanager
def render_visibility(objects: list):
    undo, hidden, switches = [], [], []

    def setattr_saved(item, attr, value):
        old = getattr(item, attr)
        setattr(item, attr, value)
        undo.append((item, attr, old))

    try:
        _show_rendered_collections(setattr_saved)
        members = {
            m
            for o in objects
            if _collection_instancer(o)
            for m in o.instance_collection.all_objects
        }
        _show_rendered_objects(objects, setattr_saved, hidden)
        _use_render_modifiers([*objects, *members], setattr_saved)
        _force_render_branch_of_is_viewport(switches)
        yield
    finally:
        for tree, node, false, targets in switches:
            for to in targets:
                tree.links.new(node.outputs[0], to)
            tree.nodes.remove(false)
        for item, attr, value in reversed(undo):
            setattr(item, attr, value)
        for obj in hidden:
            obj.hide_set(True)


def _mesh_copy(evaluated, depsgraph) -> bpy.types.Mesh:
    """evaluated's mesh with only the material slots its faces use: Blender's USD
    exporter binds a mesh that uses one slot to its first slot."""
    mesh = bpy.data.meshes.new_from_object(
        evaluated, preserve_all_data_layers=True, depsgraph=depsgraph
    )
    slots = [
        getattr(s.material, "original", s.material) for s in evaluated.material_slots
    ]
    index = np.zeros(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("material_index", index)
    used = np.unique(index[index < max(len(slots), 1)]) if len(slots) else []
    mesh.materials.clear()  # resets the faces' indices; set below
    for i in used:
        mesh.materials.append(slots[i])
    remap = np.zeros(max(len(slots), 1), np.int32)
    remap[used] = np.arange(len(used))
    mesh.polygons.foreach_set(
        "material_index", remap[np.minimum(index, len(remap) - 1)]
    )
    return mesh


def _instance_mesh_copy(src) -> bpy.types.Mesh:
    """new_from_object returns the parent's whole mesh for a geometry-nodes instance."""
    import bmesh

    mesh = bpy.data.meshes.new(src.original.name)
    bm = bmesh.new()
    bm.from_mesh(src.data)
    bm.to_mesh(mesh)
    bm.free()
    for mat in src.data.materials:
        mesh.materials.append(getattr(mat, "original", mat))
    return mesh


def _hidden_instancer(obj: bpy.types.Object) -> bool:
    instancer = obj.is_instancer or len(obj.particle_systems) > 0
    return instancer and not obj.show_instancer_for_render


def _collection_instancer(obj) -> bool:
    return (
        obj.type == "EMPTY"
        and obj.instance_type == "COLLECTION"
        and obj.instance_collection is not None
    )


def exportable(obj) -> bool:
    return (
        obj.type == "MESH"
        or obj.type in NON_MESH_GEOMETRY
        or _collection_instancer(obj)
    )


def _object_copies(objects: list, names: dict, collection, depsgraph) -> list:
    copies = []
    for obj in objects:
        evaluated = obj.evaluated_get(depsgraph)
        if obj.type != "MESH" and obj.type not in NON_MESH_GEOMETRY:
            continue
        if obj.type == "MESH" and (
            not evaluated.data.polygons or _hidden_instancer(obj)
        ):
            continue
        mesh = _mesh_copy(evaluated, depsgraph)
        if not mesh.polygons:
            bpy.data.meshes.remove(mesh)
            continue
        copy = bpy.data.objects.new(obj.name, mesh)
        copy.matrix_world = evaluated.matrix_world.copy()
        for key in obj.keys():
            copy[key] = obj[key]
        collection.objects.link(copy)
        if obj.library is None:  # a linked object cannot be renamed
            names[obj] = obj.name
            obj.name = f"{obj.name}__export_original"
        copy.name = names.get(obj, obj.name)
        copies.append(copy)
    return copies


def _instance_source(src, mesh, names, collection):
    if any(m is not None and depends_on_object(m) for m in mesh.materials):
        return None
    source = bpy.data.objects.new(names.get(src.original, src.original.name), mesh)
    collection.objects.link(source)
    return source


def _instance_copies(
    objects: list,
    names: dict,
    collection,
    depsgraph,
    instancing: bool,
    lights_out: list | None,
    copies: list,
) -> dict:
    instancers = {o.name_full for o in objects}
    shared, sources, instances = {}, {}, {}
    for inst in depsgraph.object_instances:
        parent = inst.parent.original if inst.is_instance and inst.parent else None
        if parent is None or parent.name_full not in instancers:
            continue
        if parent.type in NON_MESH_GEOMETRY:
            continue
        src = inst.object
        if src.type == "LIGHT" and lights_out is not None:
            lights_out.append((src.original, inst.matrix_world.copy(), parent))
            continue
        if src.type != "MESH" or len(src.data.polygons) == 0:
            continue
        key = (src.original.name_full, src.data.as_pointer())
        if key not in shared:
            own_geometry = src.original == parent
            shared[key] = (
                _instance_mesh_copy(src) if own_geometry else _mesh_copy(src, depsgraph)
            )
            source = (
                _instance_source(src, shared[key], names, collection)
                if instancing
                else None
            )
            if source is not None:
                sources[key] = source
                copies.append(source)
                instances[source] = []
        if _collection_instancer(parent):
            name = f"{names.get(parent, parent.name)}_{src.original.name}"
        else:
            name = f"{names.get(parent, parent.name)}_instance"
        prop = physical_materials.ROLE_PROP
        role = parent.get(prop) if prop in parent else src.original.get(prop)
        props = {} if role is None else {prop: role}
        if key in sources:
            instances[sources[key]].append((name, inst.matrix_world.copy(), props))
            continue
        copy = bpy.data.objects.new(name, shared[key])
        for prop, val in props.items():
            copy[prop] = val
        copy.matrix_world = inst.matrix_world.copy()
        collection.objects.link(copy)
        copies.append(copy)
    return instances


def working_copies(
    objects: list, names: dict, instancing: bool = False, lights_out: list | None = None
) -> tuple[list[bpy.types.Object], dict]:
    scene = bpy.context.scene
    collection = bpy.data.collections.new(WORKING_COPIES)
    scene.collection.children.link(collection)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    copies = _object_copies(objects, names, collection, depsgraph)
    instances = _instance_copies(
        objects, names, collection, depsgraph, instancing, lights_out, copies
    )
    return copies, instances


def instanced_light_copies(lights: list, names: dict) -> list:
    collection = bpy.data.collections[WORKING_COPIES]
    copies = []
    for light, matrix, parent in lights:
        copy = light.copy()
        copy.data = light.data.copy()
        copy.parent = None
        copy.matrix_world = matrix
        collection.objects.link(copy)
        bake_light_nodes(copy.data)
        if copy.data.type == "AREA" and copy.data.cycles.is_portal:
            copy.data[PORTAL_PROP] = True
        copy.name = f"{names.get(parent, parent.name)}_{light.name}"
        copies.append(copy)
    return copies


def extra_copies(objects: list, names: dict) -> list:
    """Call after working_copies, whose evaluation updates the world transforms."""
    collection = bpy.data.collections[WORKING_COPIES]
    copies = []
    for obj in objects:
        copy = obj.copy()
        if obj.data is not None:
            copy.data = obj.data.copy()
        copy.parent = None
        copy.matrix_world = obj.matrix_world.copy()
        collection.objects.link(copy)
        if obj.type == "LIGHT":
            bake_light_nodes(copy.data)
            if copy.data.type == "AREA" and copy.data.cycles.is_portal:
                copy.data[PORTAL_PROP] = True
        if obj.library is None:  # a linked object cannot be renamed
            names[obj] = obj.name
            obj.name = f"{obj.name}__export_original"
        copy.name = names.get(obj, obj.name)
        copies.append(copy)
    return copies


def _rendered_collections(layer: bpy.types.ViewLayer) -> set:
    shown, stack = set(), [layer.layer_collection]
    while stack:
        lc = stack.pop()
        if lc.exclude or lc.collection.hide_render:
            continue
        shown.add(lc.collection)
        stack.extend(lc.children)
    return shown


def scene_contents(scene: bpy.types.Scene | None = None) -> tuple[list, list, list]:
    """Return (meshes, lights, cameras) visible to rendering in scene (defaults to the active scene)."""
    scene = scene or bpy.context.scene
    layer = (
        scene.view_layers[0] if scene != bpy.context.scene else bpy.context.view_layer
    )
    shown = _rendered_collections(layer)

    def renders(o):
        return (
            not o.hide_render
            and o.name in layer.objects
            and any(c in shown for c in o.users_collection)
        )

    objs = [o for o in scene.objects if renders(o)]
    return (
        [o for o in objs if exportable(o)],
        [o for o in objs if o.type == "LIGHT"],
        [o for o in objs if o.type == "CAMERA"],
    )
