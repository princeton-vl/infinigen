# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan


import logging
import math
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import bpy
import numpy as np

from infinigen2.exporters.render_error_check import detect_cycles_errors
from infinigen2.exporters.usd import bake
from infinigen2.exporters.usd.closure import (
    ColorProxies,
    Param,
    closure_of,
    emit,
    names,
)
from infinigen2.exporters.usd.nodetree import (
    NODE_TRAITS,
    Trait,
    follow,
    group_paths,
    iter_trees,
    surface_output,
    traits,
)
from infinigen2.exporters.usd.render_scene import temp_render_scene

logger = logging.getLogger(__name__)

P_OBJECT, P_WORLD = "texel_P_object", "texel_P_world"
N_FACE, GENERATED = "texel_N_face", "texel_generated"
N_WORLD = "texel_N_world"

_COORDS = {
    "ShaderNodeTexCoord": {
        "Generated": (GENERATED, False),
        "Object": (P_OBJECT, False),
        "Normal": "normal_object",
        "UV": None,
    },
    "ShaderNodeNewGeometry": {
        "Position": (P_WORLD, False),
        "Normal": "normal",
        "True Normal": "true_normal",
        "Incoming": "view",
        "Backfacing": "backfacing",
    },
}
_BUILTIN_ATTRIBUTES = (
    "position",
    "normal",
    "orco",
    "generated",
    "pointiness",
    "random_per_island",
)
AOV_COVER = "texel_cover"
MIN_COVER = 1e-4
UNTILED_MAX_RES = 4096


def _aov(i: int) -> str:
    return f"texel_unit_{i}"


def _feeds_only_shader_normals(sock, stack: tuple = (), depth: int = 0) -> bool:
    if depth > 32:
        return False
    for link in sock.links:
        node, to = link.to_node, link.to_socket
        t = node.bl_idname
        if t == "NodeReroute":
            ok = _feeds_only_shader_normals(node.outputs[0], stack, depth + 1)
        elif t == "NodeGroupOutput":
            if not stack:
                return False
            gnode = stack[-1]
            out = next(
                (o for o in gnode.outputs if o.identifier == to.identifier), None
            )
            ok = out is None or _feeds_only_shader_normals(out, stack[:-1], depth + 1)
        elif t == "ShaderNodeGroup":
            if node.node_tree is None:
                return False
            inner = [
                o
                for n in node.node_tree.nodes
                if n.bl_idname == "NodeGroupInput"
                for o in n.outputs
                if o.identifier == to.identifier
            ]
            ok = all(
                _feeds_only_shader_normals(o, (*stack, node), depth + 1) for o in inner
            )
        else:
            shader = any(o.type == "SHADER" for o in node.outputs)
            ok = (
                shader
                and "Normal" in to.name
                or (Trait.SHADING_NORMAL in traits(node) and to.name == "Normal")
            )
        if not ok:
            return False
    return True


def _unsupported_setting(n) -> str | None:
    t = n.bl_idname
    if t == "ShaderNodeAttribute" and (
        n.attribute_type != "GEOMETRY" or n.attribute_name in _BUILTIN_ATTRIBUTES
    ):
        return f"attribute {n.attribute_name}"
    if t == "ShaderNodeTexImage" and n.projection != "FLAT":
        return f"{n.projection} image projection"
    if t == "ShaderNodeVectorTransform" and "CAMERA" in (n.convert_from, n.convert_to):
        return "camera space"
    if t == "ShaderNodeVertexColor" and not n.layer_name:
        return "the default color attribute"
    if t == "ShaderNodeUVMap" and n.from_instancer:
        return "an instancer's UV map"
    return None


def _unsupported_node(n, stack: tuple, bumped: bool) -> str | None:
    t = n.bl_idname
    if Trait.FAST_UNSUPPORTED in traits(n):
        return t
    if t.startswith("ShaderNode") and t not in NODE_TRAITS:
        return f"{t}, which the fast bake does not know"
    if Trait.CHECKED_SETTINGS in traits(n):
        return _unsupported_setting(n)
    if t == "ShaderNodeTexCoord" and n.object is not None:
        return "texture coordinates of another object"
    coords = _COORDS.get(t)
    if coords is not None:
        for o in n.outputs:
            if o.is_linked and o.name not in coords:
                return f"{t} {o.name}"
        if bumped and not _feeds_only_shader_normals(n.outputs["Normal"], stack):
            return f"{t} Normal under bump displacement"
    if Trait.SHADING_NORMAL in traits(n):
        for o in n.outputs:
            if not _feeds_only_shader_normals(o, stack):
                return f"{n.name} feeds more than normals"
    return None


def _unsupported_material(mat: bpy.types.Material) -> str | None:
    out = surface_output(mat)
    bumped = out is not None and follow(out.inputs["Displacement"]) is not None
    for tree, stack in group_paths(mat.node_tree):
        for node in tree.nodes:
            if reason := _unsupported_node(node, stack, bumped):
                return reason
    return None


def unsupported(mats: tuple[bpy.types.Material, ...]) -> dict[str, str]:
    """Return {material_name: reason} for any materials the fast bake cannot handle."""
    reasons = {mat.name: _unsupported_material(mat) for mat in mats}
    return {name: reason for name, reason in reasons.items() if reason is not None}


def triangle_normals(me, tri_loops: np.ndarray) -> np.ndarray:
    loop_vert = np.empty(len(me.loops), np.int64)
    me.loops.foreach_get("vertex_index", loop_vert)
    co = np.empty(len(me.vertices) * 3, np.float64)
    me.vertices.foreach_get("co", co)
    p = co.reshape(-1, 3)[loop_vert[tri_loops]]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


def _corner_data(obj: bpy.types.Object) -> dict:
    me = obj.data
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    loops = np.empty(n * 3, np.int64)
    me.loop_triangles.foreach_get("loops", loops)
    loops = loops.reshape(n, 3)
    mesh_order = loops.copy()
    polys = np.empty(n, np.int64)
    me.loop_triangles.foreach_get("polygon_index", polys)
    uv = np.empty(len(me.loops) * 2, np.float64)
    me.uv_layers[bake.UV_NAME].data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    t = uv[loops]
    e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    m = np.array(obj.matrix_world, np.float64)
    # wound to face the camera: clockwise under a mirror transform (Cycles flips it)
    turn = (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] < 0) ^ (
        np.linalg.det(m[:3, :3]) < 0
    )
    loops[turn] = loops[turn][:, [0, 2, 1]]
    loops = loops.ravel()

    loop_vert = np.empty(len(me.loops), np.int64)
    me.loops.foreach_get("vertex_index", loop_vert)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    nm = np.linalg.inv(m[:3, :3]).T
    p_obj = co[loop_vert[loops]].astype(np.float64)
    # Cycles shades flat faces with each triangle's own normal (not the polygon's)
    tri_n = triangle_normals(me, mesh_order)
    smooth = np.empty(len(me.polygons), bool)
    me.polygons.foreach_get("use_smooth", smooth)
    cn = np.empty(len(me.loops) * 3, np.float32)
    me.corner_normals.foreach_get("vector", cn)
    cn = cn.reshape(-1, 3)
    normals = np.where(
        np.repeat(smooth[polys], 3)[:, None],
        cn[loops],
        np.repeat(tri_n, 3, axis=0),
    )
    n_face = np.repeat(tri_n, 3, axis=0) @ nm.T
    n_face /= np.maximum(np.linalg.norm(n_face, axis=1, keepdims=True), 1e-12)

    # Cycles' Generated: texture space mapped to [0, 1], a zero-size axis to 0.5
    size = np.array(me.texspace_size, np.float64)
    loc = np.array(me.texspace_location, np.float64)
    scale = np.divide(0.5, size, out=np.zeros(3), where=size != 0)
    p_world = p_obj @ m[:3, :3].T + m[:3, 3]
    return {
        "loops": loops,
        "polys": polys,
        "uv": uv[loops],
        N_WORLD: normals @ nm.T,
        P_OBJECT: p_obj,
        P_WORLD: p_world,
        N_FACE: n_face,
        GENERATED: (p_obj - loc) * scale + 0.5,
    }


class DegenerateTransform(ValueError):
    pass


def _flat_copy(obj: bpy.types.Object, mats: list) -> bpy.types.Object:
    me = obj.data
    m = np.array(obj.matrix_world, np.float64)
    if abs(np.linalg.det(m[:3, :3])) < 1e-12:
        raise DegenerateTransform(f"{obj.name} has a degenerate transform")
    d = _corner_data(obj)
    loops, polys = d["loops"], d["polys"]
    n = len(polys)
    world = np.zeros((n * 3, 4))
    world[:, :2], world[:, 3] = d["uv"], 1.0
    local = world @ np.linalg.inv(m).T
    flat = bpy.data.meshes.new(f"{obj.name}_texels")
    flat.vertices.add(n * 3)
    flat.vertices.foreach_set("co", local[:, :3].astype(np.float32).ravel())
    flat.loops.add(n * 3)
    flat.loops.foreach_set("vertex_index", np.arange(n * 3, dtype=np.int32))
    flat.polygons.add(n)
    flat.polygons.foreach_set("loop_start", np.arange(0, n * 3, 3, dtype=np.int32))
    flat.polygons.foreach_set("loop_total", np.full(n, 3, np.int32))
    mat_index = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("material_index", mat_index)
    flat.polygons.foreach_set("material_index", mat_index[polys])
    flat.polygons.foreach_set("use_smooth", np.zeros(n, bool))
    flat.update(calc_edges=True)
    for layer in me.uv_layers:
        uv = np.empty(len(me.loops) * 2, np.float32)
        layer.data.foreach_get("uv", uv)
        corner_uv = uv.reshape(-1, 2)[loops]
        new = flat.uv_layers.new(name=layer.name)
        new.data.foreach_set("uv", corner_uv.ravel())
    for layer in me.uv_layers:
        flat.uv_layers[layer.name].active_render = layer.active_render
    for key in (P_OBJECT, P_WORLD, N_FACE, N_WORLD, GENERATED):
        a = flat.attributes.new(key, "FLOAT_VECTOR", "POINT")
        a.data.foreach_set("vector", d[key].astype(np.float32).ravel())
    _copy_attributes(me, flat, d)
    for mat in mats:
        flat.materials.append(mat)
    copy = bpy.data.objects.new(f"{obj.name}_texels", flat)
    copy.matrix_world = obj.matrix_world.copy()
    for key in obj.keys():
        copy[key] = obj[key]
    return copy


def _copy_attributes(me, flat, d: dict) -> None:
    loops, polys = d["loops"], d["polys"]
    loop_vert = np.empty(len(me.loops), np.int64)
    me.loops.foreach_get("vertex_index", loop_vert)
    for a in me.attributes:
        if a.name.startswith(".") or a.name in flat.attributes or a.domain == "EDGE":
            continue
        if a.name in ("position", "material_index", "sharp_face") or a.name in [
            uv.name for uv in me.uv_layers
        ]:
            continue
        field = {
            "FLOAT": ("value", 1),
            "INT": ("value", 1),
            "BOOLEAN": ("value", 1),
            "FLOAT_VECTOR": ("vector", 3),
            "FLOAT_COLOR": ("color", 4),
            "BYTE_COLOR": ("color", 4),
            "FLOAT2": ("vector", 2),
        }.get(a.data_type)
        if field is None:
            continue
        key, width = field
        dtype = (
            np.int32
            if a.data_type == "INT"
            else bool
            if a.data_type == "BOOLEAN"
            else np.float32
        )
        src = np.empty(len(a.data) * width, dtype)
        a.data.foreach_get(key, src)
        src = src.reshape(len(a.data), width)
        if a.domain == "FACE":
            vals, domain = src[polys], "FACE"
        elif a.domain == "CORNER":
            vals, domain = src[loops], "POINT"
        else:
            vals, domain = src[loop_vert[loops]], "POINT"
        new = flat.attributes.new(a.name, a.data_type, domain)
        new.data.foreach_set(key, vals.ravel())


def _attribute(tree, name: str, normalize: bool, cache: dict):
    key = (name, normalize)
    if key in cache:
        return cache[key]
    if normalize:
        normal = tree.nodes.new("ShaderNodeVectorMath")
        normal.operation = "NORMALIZE"
        tree.links.new(_attribute(tree, name, False, cache), normal.inputs[0])
        socket = normal.outputs["Vector"]
    else:
        attr = tree.nodes.new("ShaderNodeAttribute")
        attr.attribute_type = "GEOMETRY"
        attr.attribute_name = name
        socket = attr.outputs["Vector"]
    cache[key] = socket
    return socket


def shading_side(tree, cache: dict) -> dict:
    if "shading" in cache:
        return cache["shading"]

    def node(kind, op, *ins):
        n = tree.nodes.new(kind)
        n.operation = op
        for i, v in enumerate(ins):
            sock = n.inputs["Scale"] if op == "SCALE" and i else n.inputs[i]
            if isinstance(v, bpy.types.NodeSocket):
                tree.links.new(v, sock)
            else:
                sock.default_value = v
        return n.outputs["Value" if op == "DOT_PRODUCT" else 0]

    vec = "ShaderNodeVectorMath"
    view = _attribute(tree, N_WORLD, True, cache)
    face = _attribute(tree, N_FACE, True, cache)
    back = node(
        "ShaderNodeMath", "LESS_THAN", node(vec, "DOT_PRODUCT", face, view), 0.0
    )
    side = node("ShaderNodeMath", "MULTIPLY_ADD", back, -2.0, 1.0)
    normal = node(vec, "SCALE", view, side)
    to_object = tree.nodes.new("ShaderNodeVectorTransform")
    to_object.vector_type = "NORMAL"
    to_object.convert_from, to_object.convert_to = "WORLD", "OBJECT"
    tree.links.new(normal, to_object.inputs[0])
    out = dict(
        tree=tree,
        view=view,
        normal=normal,
        true_normal=node(vec, "SCALE", face, side),
        backfacing=back,
        normal_object=to_object.outputs[0],
    )
    cache["shading"] = out
    return out


def _rewire_outputs(tree, n, coords: dict, cache: dict) -> None:
    for o in n.outputs:
        spec = coords.get(o.name)
        if spec is None or not o.is_linked:
            continue
        if isinstance(spec, str):
            src = shading_side(tree, cache)[spec]
        else:
            src = _attribute(tree, *spec, cache)
        for link in list(o.links):
            tree.links.new(src, link.to_socket)


def _rewire_coordinates(tree_owner) -> None:
    root = getattr(tree_owner, "node_tree", tree_owner)
    for tree in iter_trees(root):
        cache = {}
        for node in list(tree.nodes):
            _rewire_node(tree, node, cache)


def _rewire_node(tree, node, cache):
    kind = node.bl_idname
    if kind in _COORDS:
        _rewire_outputs(tree, node, _COORDS[kind], cache)
    elif Trait.PROCEDURAL in traits(node):
        vector = node.inputs.get("Vector")
        if vector is not None and not vector.is_linked:
            tree.links.new(_attribute(tree, GENERATED, False, cache), vector)
    elif kind == "ShaderNodeBump":
        normal = node.inputs.get("Normal")
        if normal is not None and normal.enabled and not normal.is_linked:
            tree.links.new(shading_side(tree, cache)["normal"], normal)


def _unit_aovs(mat, units: list) -> None:
    nt = mat.node_tree
    surface, proxies = closure_of(mat), ColorProxies()
    for k, unit in enumerate(units):
        value = emit(surface, unit, proxies)
        aov = nt.nodes.new("ShaderNodeOutputAOV")
        aov.aov_name = _aov(k)
        nt.links.new(value, aov.inputs["Color"])
    aov = nt.nodes.new("ShaderNodeOutputAOV")
    aov.aov_name = AOV_COVER
    aov.inputs["Value"].default_value = 1.0


def _configure(scene: bpy.types.Scene, res: int, aovs: list) -> None:
    c = scene.cycles
    c.film_exposure = 1.0
    c.max_bounces = 0
    c.transparent_max_bounces = 0
    c.pixel_filter_type = "GAUSSIAN"
    c.filter_width = 4 * math.sqrt(1 / 48)
    r = scene.render
    r.resolution_x = r.resolution_y = res
    r.pixel_aspect_x = r.pixel_aspect_y = 1.0
    r.film_transparent = True
    r.use_compositing = r.use_sequencer = False
    r.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    r.image_settings.color_depth = "32"
    r.image_settings.exr_codec = "NONE"
    if res <= UNTILED_MAX_RES:
        c.use_auto_tile = False
    layer = scene.view_layers[0]
    for name, kind in aovs:
        aov = layer.aovs.add()
        aov.name, aov.type = name, kind
    cam = scene.camera.data
    cam.type = "ORTHO"
    cam.ortho_scale = 1.0
    cam.clip_start, cam.clip_end = 0.01, 10.0
    scene.camera.location = (0.5, 0.5, 1.0)


def _read_passes(path: Path, layer: str, n_units: int) -> tuple:
    import OpenEXR

    with OpenEXR.File(str(path)) as exr:
        return _pass_channels(exr.channels(), layer, n_units)


def _pass_channels(ch, layer, n_units):
    def get(name, comps):
        full = f"{layer}.{name}"
        if full in ch:
            px = np.asarray(ch[full].pixels, np.float32)
        else:
            px = np.stack(
                [np.asarray(ch[f"{full}.{c}"].pixels, np.float32) for c in comps], -1
            )
        px = px[::-1]
        return px if px.ndim == 3 else px[..., None]

    cover = _first(get, AOV_COVER)
    return cover, [get(_aov(k), "RGB")[..., :3] for k in range(n_units)]


def _first(get, name: str) -> np.ndarray:
    for comps in ("X", "V", "R", "A"):
        try:
            return get(name, comps)[..., 0]
        except KeyError:
            continue
    raise KeyError(name)


def _baked_texels(cover: np.ndarray, layers: list, margin: int) -> list:
    from scipy import ndimage

    covered = cover > MIN_COVER
    if not covered.any():
        return [np.zeros_like(x) for x in layers]
    dist, (iy, ix) = ndimage.distance_transform_edt(~covered, return_indices=True)
    fill = ~covered & (dist <= margin)
    a = np.where(covered, cover, np.inf)[..., None]
    out = []
    for x in layers:
        x = x / a
        x[fill] = x[iy[fill], ix[fill]]
        out.append(x)
    return out


def _unit_texels(unit: Param, rgb: np.ndarray) -> dict[str, bake.Texels]:
    out = {}
    for i, p in enumerate(names(unit)):
        x = rgb[..., i : i + 1] if isinstance(unit, tuple) else rgb
        out[p] = bake.texels(np.broadcast_to(x, rgb.shape[:2] + (3,)), p)
    return out


def _render_object(
    job: bake.BakeJob,
    flat: bpy.types.Object,
    units: list[Param],
    settings: bake.BakeSettings,
    tmp: Path,
) -> dict[str, bake.Texels]:
    aovs = [(AOV_COVER, "VALUE"), *((_aov(k), "COLOR") for k in range(len(units)))]
    with ExitStack() as cleanup:
        scene = cleanup.enter_context(
            temp_render_scene("texel_render", settings.samples)
        )
        _configure(scene, job.res, aovs)
        for index, source in enumerate(job.mats):
            mat = _copy_for_render(source, cleanup)
            _rewire_material(mat, units)
            flat.data.materials[index] = mat
        scene.collection.objects.link(flat)
        path = tmp / "texels.exr"
        scene.render.filepath = str(path)
        with detect_cycles_errors():
            bpy.ops.render.render(write_still=True, scene=scene.name)
        cover, rgb = _read_passes(path, scene.view_layers[0].name, len(units))
        path.unlink(missing_ok=True)
        baked = {}
        for unit, x in zip(
            units, _baked_texels(cover, rgb, settings.margin), strict=True
        ):
            baked.update(_unit_texels(unit, x))
        return baked


def _rewire_material(mat, units):
    nt = mat.node_tree
    _unit_aovs(mat, units)
    out = surface_output(mat) or nt.nodes.new("ShaderNodeOutputMaterial")
    for link in list(out.inputs["Displacement"].links):
        nt.links.remove(link)
    _rewire_coordinates(mat)
    nt.links.new(nt.nodes.new("ShaderNodeHoldout").outputs[0], out.inputs["Surface"])


def _copy_for_render(source, cleanup):
    mat = bake.deep_copy_material(source, "_texels")
    for group in iter_trees(mat.node_tree):
        if group != mat.node_tree:
            cleanup.callback(bpy.data.node_groups.remove, group)
    cleanup.callback(bpy.data.materials.remove, mat)
    return mat


def render_units(
    job: bake.BakeJob, units: list[Param], settings: bake.BakeSettings
) -> dict[str, bake.Texels]:
    """Every unit's texels from one render of job's object laid flat in UV space."""
    t0 = time.time()  # validate-ignore: test_determinism
    with ExitStack() as cleanup:
        flat = _flat_copy(job.obj, job.mats)
        cleanup.callback(bpy.data.meshes.remove, flat.data)
        cleanup.callback(bpy.data.objects.remove, flat)
        tmp = cleanup.enter_context(tempfile.TemporaryDirectory(prefix="texels_"))
        baked = _render_object(job, flat, units, settings, Path(tmp))
    logger.info(
        f"Rendered {len(units)} bakes of {job.obj.name} at {job.res} px in one "
        f"render, {time.time() - t0:.1f}s"  # validate-ignore: test_determinism
    )
    return baked
