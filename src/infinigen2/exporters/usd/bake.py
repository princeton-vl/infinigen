# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan, Karhan Kayan


import json
import logging
import math
import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import quote

import bpy
import numpy as np

from infinigen2.exporters.render_cycles import (
    configure_cycles_devices,
    cycles_device_type,
)
from infinigen2.exporters.render_error_check import (
    CyclesShaderError,
    detect_cycles_errors,
)

from .closure import (
    Param,
    ShaderProxies,
    Value,
    as_color,
    closure_of,
    emit,
    fold,
    names,
)
from .material_properties import (
    DEFAULTS,
    PARAMS,
    PRINCIPLED_INPUTS,
    PROP_PREFIX,
    RAY_MODE_PROP,
    RTX_SPECULAR_PERCENTILE,
    SPLIT,
    STATS_PROP,
    rtx_specular_ref,
    rtx_weight_path,
    write_rtx_weight,
)
from .nodetree import (
    Trait,
    follow,
    iter_nodes,
    iter_trees,
    surface_output,
    traits,
)
from .render_scene import temp_render_scene

logger = logging.getLogger(__name__)

UV_NAME = "ExportUV"

INTERNAL = (*SPLIT, "weight")
PER_LOBE = tuple(
    p for p in PARAMS if p not in ("base_color", "emission", "alpha", *INTERNAL)
)
UNBOUNDED = ("emission", "subsurface_radius", "subsurface_scale", "ior")
GATED = {
    "subsurface": ("subsurface_radius", "subsurface_scale"),
    "coat": ("coat_roughness",),
    "sheen": ("sheen_roughness", "sheen_tint"),
}


@dataclass(frozen=True)
class BakeSettings:
    texture_res: int | None = None
    texels_per_meter: float = 512.0
    min_res: int = 64
    max_res: int = 4096
    samples: int = 4
    margin: int = 16
    fast: bool = True
    workers: int | None = None

    def __post_init__(self):
        if self.workers is not None and self.workers < 1:
            raise ValueError("workers must be positive")
        if not self.fast and self.workers not in (None, 1):
            raise ValueError("multiprocessing bakes require fast=True")


@dataclass(frozen=True)
class BakeJob:
    obj: bpy.types.Object
    mats: tuple[bpy.types.Material, ...]
    need: tuple[str, ...]
    res: int


@dataclass(frozen=True)
class MaterialPlan:
    mat: bpy.types.Material
    source: str
    ray_mode: str | None
    constants: dict[str, Value | None]
    has_normal: bool


@dataclass(frozen=True)
class ObjectPlan:
    job: BakeJob
    materials: tuple[MaterialPlan, ...]


@dataclass(frozen=True)
class TextureFile:
    path: Path
    colorspace: str
    stats: dict | None = None


@dataclass(frozen=True)
class BakedObject:
    files: dict[str, TextureFile]
    fallbacks: dict[str, str]

    def to_json(self) -> dict:
        files = {
            key: [str(f.path), f.colorspace, f.stats] for key, f in self.files.items()
        }
        return {"files": files, "fallbacks": self.fallbacks}

    @classmethod
    def from_json(cls, data: dict) -> "BakedObject":
        files = {
            key: TextureFile(Path(path), colorspace, stats)
            for key, (path, colorspace, stats) in data["files"].items()
        }
        return cls(files, data["fallbacks"])


@dataclass(frozen=True)
class MaterialRecord:
    textures: dict[str, bpy.types.Image]
    constants: dict[str, Value]
    ray_mode: str | None


def configure_bake(settings: BakeSettings, device_type: str = "BEST_AVAILABLE") -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    configure_cycles_devices(device_type)
    scene.cycles.samples = settings.samples
    scene.cycles.use_denoising = False
    scene.cycles.film_exposure = 1.0
    scene.cycles.sample_clamp_direct = 0.0


def _ray_trick(mat: bpy.types.Material) -> tuple[str | None, list]:
    mode, mixes = None, []
    for tree in iter_trees(mat.node_tree):
        for n in tree.nodes:
            if n.bl_idname != "ShaderNodeMixShader":
                continue
            fac = follow(n.inputs[0])
            if fac is None or fac.node.bl_idname != "ShaderNodeLightPath":
                continue
            a, b = follow(n.inputs[1]), follow(n.inputs[2])
            a_tr = a is not None and a.node.bl_idname == "ShaderNodeBsdfTransparent"
            b_tr = b is not None and b.node.bl_idname == "ShaderNodeBsdfTransparent"
            if fac.name == "Is Camera Ray" and a_tr:
                mode, branch = "camera_only", 2
            elif fac.name == "Is Camera Ray" and b_tr:
                mode, branch = "invisible_camera", 1
            elif fac.name == "Is Shadow Ray" and b_tr:
                mode, branch = "shadow_transparent", 1
            else:
                continue
            mixes.append((tree, n, branch))
    return mode, mixes


def _select_visible_branch(mixes: list) -> None:
    for tree, mix, branch in mixes:
        for link in list(mix.inputs[0].links):
            tree.links.remove(link)
        mix.inputs[0].default_value = 1.0 if branch == 2 else 0.0


def ray_trick_mode(obj: bpy.types.Object) -> str | None:
    modes = {
        _ray_trick(s.material)[0]
        for s in obj.material_slots
        if s.material is not None and s.material.node_tree is not None
    }
    modes.discard(None)
    return modes.pop() if len(modes) == 1 else None


def separate_ray_trick_faces(obj: bpy.types.Object) -> list[bpy.types.Object]:
    mats = [
        s.material for s in obj.material_slots if s.material and s.material.node_tree
    ]
    modes = {_ray_trick(m)[0] for m in mats}
    if len(mats) < 2 or modes == {None} or len(modes) < 2:
        return [obj]
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    before = set(bpy.data.objects)
    _set_active(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="MATERIAL")
    bpy.ops.object.mode_set(mode="OBJECT")
    return [obj] + [o for o in bpy.data.objects if o not in before]


def deep_copy_material(mat: bpy.types.Material, suffix: str) -> bpy.types.Material:
    new = mat.copy()
    new.name = f"{mat.name}{suffix}"
    copies: dict = {}

    def copy_groups(tree):
        for n in tree.nodes:
            if n.bl_idname == "ShaderNodeGroup" and n.node_tree is not None:
                if n.node_tree.name not in copies:
                    copies[n.node_tree.name] = n.node_tree.copy()
                    copy_groups(copies[n.node_tree.name])
                n.node_tree = copies[n.node_tree.name]

    if new.node_tree is not None:
        copy_groups(new.node_tree)
    return new


def _world_area(obj: bpy.types.Object) -> float:
    me = obj.data
    if len(me.polygons) == 0:
        return 0.0
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    m = np.array(obj.matrix_world)
    co = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    me.calc_loop_triangles()
    tris = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
    me.loop_triangles.foreach_get("vertices", tris)
    t = co[tris.reshape(-1, 3)]
    cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return float(0.5 * np.linalg.norm(cross, axis=1).sum())


def texture_res(obj: bpy.types.Object, settings: BakeSettings) -> int:
    if settings.texture_res is not None:
        return settings.texture_res
    side = math.sqrt(max(_world_area(obj), 1e-8)) / 0.65 * settings.texels_per_meter
    res = 2 ** int(round(math.log2(max(side, 1.0))))
    return int(min(max(res, settings.min_res), settings.max_res))


def _set_active(obj: bpy.types.Object) -> None:
    # not select_all(DESELECT): an operator updates the whole view layer first
    layer = bpy.context.view_layer
    for o in list(layer.objects.selected):
        o.select_set(False)
    obj.select_set(True)
    layer.objects.active = obj


_RENDER_SETTINGS = (
    "device",
    "samples",
    "use_denoising",
    "film_exposure",
    "sample_clamp_direct",
    "seed",
    "feature_set",
    "use_adaptive_sampling",
    "max_bounces",
    "diffuse_bounces",
    "glossy_bounces",
    "transmission_bounces",
    "transparent_max_bounces",
    "volume_bounces",
)


def _copy_render_settings(src: bpy.types.Scene, dst: bpy.types.Scene) -> None:
    dst.render.engine = src.render.engine
    for k in _RENDER_SETTINGS:
        setattr(dst.cycles, k, getattr(src.cycles, k))
    for k in ("margin", "margin_type"):
        setattr(dst.render.bake, k, getattr(src.render.bake, k))


@contextmanager
def _alone(obj: bpy.types.Object, render_from: bpy.types.Scene | None = None):
    """obj alone in a temporary scene, so operators' view-layer updates evaluate only
    it. With render_from, the scene bakes with that scene's Cycles settings."""
    with temp_render_scene("export_alone") as scene:
        if render_from is not None:
            _copy_render_settings(render_from, scene)
        scene.collection.objects.link(obj)
        layer = scene.view_layers[0]
        try:
            # with a window, the screen supplies the active and edit objects: override
            with bpy.context.temp_override(
                scene=scene,
                view_layer=layer,
                object=obj,
                active_object=obj,
                edit_object=obj,
                selected_objects=[obj],
                selected_editable_objects=[obj],
            ):
                layer.objects.active = obj
                obj.select_set(True, view_layer=layer)
                yield
        finally:
            scene.collection.objects.unlink(obj)


def _unwrap(obj: bpy.types.Object, res: int) -> bool:
    uv = obj.data.uv_layers.new(name=UV_NAME)
    if uv is None:  # 8 UV maps already
        return False
    obj.data.uv_layers.active = uv
    try:
        with _alone(obj):
            _smart_project(res)
    except RuntimeError as e:
        logger.warning("UV unwrap failed on %s: %s", obj.name, e)
        obj.data.uv_layers.remove(uv)
        return False
    return True


def _smart_project(res: int) -> None:
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(
            angle_limit=math.radians(66), island_margin=2.0 / res, correct_aspect=True
        )
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")


def _setup_bake(obj, mats, param, res: int):
    packed = isinstance(param, tuple)
    kind, colorspace = (
        ("HDR", "Non-Color") if packed else PARAMS.get(param, ("VALUE", "Non-Color"))
    )
    img = bpy.data.images.new(
        f"{obj.name}_{'_'.join(names(param))}",
        res,
        res,
        alpha=False,
        float_buffer=kind == "HDR",
    )
    state = (ShaderProxies(), [], [])
    try:
        img.colorspace_settings.name = colorspace
        _install_bake_nodes(mats, param, img, *state)
    except BaseException:
        _undo_bake(state)
        bpy.data.images.remove(img)
        raise
    return img, state


def _install_bake_nodes(mats, param, img, proxies, rewired, tex_nodes):
    for mat in mats:
        nt = mat.node_tree
        out = surface_output(mat)
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        nt.nodes.active = tex
        tex_nodes.append((nt, tex))
        if param == "normal" or out is None:
            continue
        rewired.append((nt, out, follow(out.inputs["Surface"])))
        proxy = emit(closure_of(mat), param, proxies)
        nt.links.new(proxy, out.inputs["Surface"])


def _undo_bake(state) -> None:
    proxies, rewired, tex_nodes = state
    for nt, out, src in rewired:
        if src is not None:
            nt.links.new(src, out.inputs["Surface"])
    proxies.remove()
    for nt, tex in tex_nodes:
        nt.nodes.remove(tex)


@contextmanager
def _cuda_for_raytrace(mats: list):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    raytrace = any(Trait.RAYTRACED in traits(n) for m in mats for n in iter_nodes(m))
    on_optix = (
        bpy.context.scene.cycles.device == "GPU"
        and prefs.compute_device_type == "OPTIX"
        and any(d.type == "CUDA" for d in prefs.devices)
    )
    if not (raytrace and on_optix):
        yield
        return
    with cycles_device_type("CUDA"):
        yield


def _bake_alone(job: BakeJob, param: Param, settings: BakeSettings) -> dict:
    baked = {}
    try:
        with detect_cycles_errors(), _cuda_for_raytrace(job.mats):
            baked = _bake_param(job, param, settings)
    except BaseException:
        for img in baked.values():
            bpy.data.images.remove(img)
        raise
    return baked


def _bake_param(job: BakeJob, param: Param, settings: BakeSettings) -> dict:
    img, state = _setup_bake(job.obj, job.mats, param, job.res)
    try:
        with _alone(job.obj, render_from=bpy.context.scene):
            if param == "normal":
                bpy.ops.object.bake(
                    type="NORMAL",
                    normal_space="TANGENT",
                    margin=settings.margin,
                    use_clear=True,
                )
            else:
                bpy.ops.object.bake(type="EMIT", margin=settings.margin, use_clear=True)
    except BaseException:
        bpy.data.images.remove(img)
        raise
    finally:
        _undo_bake(state)
    if not isinstance(param, tuple):
        return {param: img}
    try:
        return _unpack_bake(job.obj, param, img)
    finally:
        bpy.data.images.remove(img)


def _unpack_bake(obj: bpy.types.Object, param: tuple, img: bpy.types.Image) -> dict:
    px, unpacked = _pixels(img), {}
    for i, p in enumerate(param):
        kind, colorspace = PARAMS[p]
        out = bpy.data.images.new(
            f"{obj.name}_{p}", *img.size, alpha=False, float_buffer=kind == "HDR"
        )
        unpacked[p] = out
        out.colorspace_settings.name = colorspace
        rgba = np.repeat(px[..., i : i + 1], 4, axis=-1)
        rgba[..., 3] = 1.0
        out.pixels.foreach_set(rgba.ravel())
    return unpacked


PACKABLE = tuple(
    p for p in PARAMS if p != "alpha" and not isinstance(DEFAULTS[p], tuple)
)


def _bakes(need: tuple[str, ...]) -> list[Param]:
    scalars = [p for p in need if p in PACKABLE]
    return [
        *(tuple(scalars[i : i + 3]) for i in range(0, len(scalars), 3)),
        *(p for p in need if p not in PACKABLE),
    ]


def _pixels(img: bpy.types.Image) -> np.ndarray:
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(h, w, 4)


@dataclass
class Texels:
    rgb: np.ndarray
    is_float: bool
    colorspace: str


_BYTE, _HALF = np.float32(255), np.float32(0.5)


def _stored(rgb: np.ndarray, is_float: bool) -> np.ndarray:
    rgb = np.asarray(rgb, np.float32)[..., :3]
    if is_float:
        return rgb
    out = np.clip(rgb, np.float32(0), np.float32(1))
    out *= _BYTE
    out += _HALF
    np.floor(out, out=out)
    out /= _BYTE
    return out


def texels(rgb: np.ndarray, param: str) -> Texels:
    kind, colorspace = PARAMS.get(param, ("VALUE", "Non-Color"))
    return Texels(_stored(rgb, kind == "HDR"), kind == "HDR", colorspace)


def _as_texels(x) -> Texels:
    if isinstance(x, Texels):
        return x
    out = Texels(_pixels(x)[..., :3].copy(), x.is_float, x.colorspace_settings.name)
    bpy.data.images.remove(x)
    return out


def _normalize(texs: dict) -> None:
    divisors = {"weight": PER_LOBE, "alpha": ("base_color", "emission", *SPLIT)}
    for key, params in divisors.items():
        if key not in texs:
            continue
        d = texs[key].rgb[..., :1]
        for param in params:
            if param not in texs:
                continue
            x = texs[param]
            rgb = np.where(d > 0.02, x.rgb / np.maximum(d, 1e-3), 0.0)
            unbounded = param in UNBOUNDED
            rgb = np.maximum(rgb, 0.0) if unbounded else np.clip(rgb, 0, 1)
            x.rgb = _stored(rgb, x.is_float)


def _split_colors(texs: dict) -> dict:
    a, b = texs["refl_color"].rgb, texs["trans_color"].rgb
    t = texs["translucency"].rgb[..., :1]
    return {
        name: Texels(np.clip(val, 0, 1).astype(np.float32), True, "Linear Rec.709")
        for name, val in (
            ("diffuse_color", a / np.maximum(1 - t, 1e-3)),
            ("transl_color", b / np.maximum(t, 1e-3)),
        )
    }


ASYNC_SAVES = False
_writer = None
_pending = []


def _submit(fn, *args) -> None:
    global _writer
    if not ASYNC_SAVES:
        fn(*args)
        return
    if _writer is None:
        from concurrent.futures import ThreadPoolExecutor

        _writer = ThreadPoolExecutor(4)
    _pending.append(_writer.submit(fn, *args))


def take_pending() -> list:
    out = list(_pending)
    _pending.clear()
    return out


def _write_exr(path: Path, rgb: np.ndarray) -> None:
    import OpenEXR

    header = {"type": OpenEXR.scanlineimage, "compression": OpenEXR.ZIP_COMPRESSION}
    OpenEXR.File(header, {"RGB": np.ascontiguousarray(rgb)}).write(str(path))


def _write_png(path: Path, rgb: np.ndarray) -> None:
    from PIL import Image

    Image.fromarray(rgb).save(path, compress_level=1)


def _file_pixels(t: Texels) -> np.ndarray:
    rgb = t.rgb[::-1]  # Blender rows are bottom-up
    if t.is_float:
        if rgb.max() < np.finfo(np.float16).max:
            return rgb.astype(np.float16)
        return np.ascontiguousarray(rgb)
    v = rgb * _BYTE
    v += _HALF
    return np.floor(v, out=v).astype(np.uint8)


RTX_STATS = ("metallic", "specular", "transmission", "ior")


def _rtx_stats(px: np.ndarray, key: str, path: Path) -> dict:
    if px.dtype.kind in "ui":
        x = px.astype(np.float32) / np.iinfo(px.dtype).max
    else:
        x = np.asarray(px, np.float32)
    x = x[..., 0] if x.ndim == 3 else x
    stats = {"mean": float(x.mean())}
    if key == "ior":
        positive = x > 0
        stats["mean_positive"] = float(x[positive].mean()) if positive.any() else None
    if key == "specular":
        stats["p99"] = float(np.percentile(x, RTX_SPECULAR_PERCENTILE))
        weight = x / rtx_specular_ref(stats["p99"])
        _submit(write_rtx_weight, rtx_weight_path(path), weight)
    return stats


def _save(
    t: Texels, dest: Path, obj: bpy.types.Object, key: str, rtx: bool
) -> TextureFile:
    safe = quote(obj.name, safe="")
    px = _file_pixels(t)
    path = dest / f"{safe}_{key}.{'exr' if t.is_float else 'png'}"
    # not Image.save(): it applies the scene's color management to float images
    _submit(_write_exr if t.is_float else _write_png, path, px)
    stats = _rtx_stats(px, key, path) if rtx and key in RTX_STATS else None
    # EXR as Non-Color (USD "raw"): untagged, Blender's importer decodes it as sRGB
    return TextureFile(path, "Non-Color" if t.is_float else t.colorspace, stats)


def load_textures(files: dict[str, TextureFile]) -> dict[str, bpy.types.Image]:
    out = {}
    for key, file in files.items():
        img = bpy.data.images.load(str(file.path), check_existing=False)
        img.colorspace_settings.name = file.colorspace
        if file.stats is not None:
            img[STATS_PROP] = json.dumps(file.stats)
        out[key] = img
    return out


def _material_plan(
    mat: bpy.types.Material, source: str, ray_mode: str | None
) -> MaterialPlan:
    out = surface_output(mat)
    closure = closure_of(mat)
    has_normal = out is not None and follow(out.inputs["Displacement"]) is not None
    has_normal |= any(Trait.PERTURBS_NORMAL in traits(n) for n in iter_nodes(mat))
    constants = {p: fold(closure, p) for p in PARAMS}
    return MaterialPlan(mat, source, ray_mode, constants, has_normal)


def is_volume_only(obj: bpy.types.Object) -> bool:
    mats = [s.material for s in obj.material_slots if s.material is not None]
    if not mats:
        return False
    for mat in mats:
        out = surface_output(mat) if mat.node_tree is not None else None
        if out is None or follow(out.inputs["Surface"]) is not None:
            return False
        if follow(out.inputs["Volume"]) is None:
            return False
    return True


def _default_surface(name: str) -> bpy.types.Material:
    """What Cycles renders where a face has no material: a grey diffuse."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    diffuse = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1.0)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(diffuse.outputs[0], out.inputs["Surface"])
    return mat


def _prepare_materials(obj: bpy.types.Object) -> tuple[MaterialPlan, ...]:
    mats = []
    for slot in obj.material_slots:
        if slot.material is None:  # a bake with an empty slot writes nothing at all
            slot.material = _default_surface(f"{obj.name}_default")
        elif slot.material.node_tree is None:
            slot.material.use_nodes = True
        source = slot.material.name
        if slot.material.name != f"{obj.name}_default":
            slot.material = deep_copy_material(slot.material, "")
        mats.append((slot.material, source))
    if not mats:
        mat = _default_surface(f"{obj.name}_default")
        obj.data.materials.append(mat)
        mats = [(mat, mat.name)]
    plans = []
    for mat, source in mats:
        mat.displacement_method = "BUMP"
        mode, mixes = _ray_trick(mat)
        if mode:
            _select_visible_branch(mixes)
        plans.append(_material_plan(mat, source, mode))
    return tuple(plans)


def _params_to_bake(mats: tuple[MaterialPlan, ...], skip: set[str]) -> list[str]:
    def varies(p):
        return any(m.constants[p] is None for m in mats)

    def partial_alpha(m):
        value = m.constants["alpha"]
        return value is not None and 0 < value < 1

    has_tl = any(m.constants["translucency"] != 0.0 for m in mats)
    need = [
        p for p in PARAMS if (p not in SPLIT or has_tl) and p not in skip and varies(p)
    ]
    if need and "alpha" not in need and any(partial_alpha(m) for m in mats):
        need.append("alpha")
    need = _with_lobe_weight(mats, need, has_tl)
    trio = ("refl_color", "trans_color", "translucency")
    if has_tl and any(p in need for p in trio):
        need = [p for p in PARAMS if p in need or p in trio]
    if any(m.has_normal for m in mats):
        need.append("normal")
    return need


def _with_lobe_weight(
    mats: tuple[MaterialPlan, ...], need: list[str], has_tl: bool
) -> list[str]:
    def unit_weight(m):
        value = m.constants["weight"]
        return value is not None and abs(value - 1.0) < 1e-6

    lobe = [p for p in PER_LOBE if p != "translucency" or has_tl]
    if any(p in need for p in lobe) and not all(unit_weight(m) for m in mats):
        return [*need, "weight"] if "weight" not in need else need
    return [p for p in need if p != "weight"]


def _finish_textures(
    obj: bpy.types.Object, baked: dict, dest: Path, rtx: bool
) -> dict[str, TextureFile]:
    texs = {k: _as_texels(v) for k, v in baked.items()}
    _normalize(texs)
    if all(p in texs for p in ("refl_color", "trans_color", "translucency")):
        texs.update(_split_colors(texs))
    if texs:
        dest.mkdir(parents=True, exist_ok=True)
    return {
        key: _save(t, dest, obj, key, rtx)
        for key, t in texs.items()
        if key not in INTERNAL
    }


def _keep_export_uv(obj, textures: dict) -> None:
    if textures and UV_NAME in obj.data.uv_layers:
        for uv in reversed(list(obj.data.uv_layers)):
            if uv.name != UV_NAME:
                obj.data.uv_layers.remove(uv)
        obj.data.uv_layers[UV_NAME].active_render = True


def _material_record(plan: MaterialPlan, textures: dict) -> MaterialRecord:
    info = plan.constants
    C = {
        p: DEFAULTS[p] if info[p] is None else info[p]
        for p in PARAMS
        if p not in textures
    }
    alpha = info["alpha"]
    weight = C.pop("weight", 1.0)
    if alpha is not None and 0 < alpha < 1:
        for k in ("base_color", "emission", *SPLIT):
            if k in C:
                C[k] = tuple(x / alpha for x in as_color(C[k]))
    if weight > 0:
        for k in PER_LOBE:
            if k in C:
                v = C[k]
                C[k] = (
                    tuple(x / weight for x in v) if isinstance(v, tuple) else v / weight
                )
    T = C.get("translucency", 0.0)
    if "translucency" not in textures and T > 0:
        refl, trans = np.array(C["refl_color"]), np.array(C["trans_color"])
        C["diffuse_color"] = tuple(np.clip(refl / max(1 - T, 1e-3), 0, 1))
        C["transl_color"] = tuple(np.clip(trans / max(T, 1e-3), 0, 1))
    return MaterialRecord(dict(textures), C, plan.ray_mode)


def _plan(obj: bpy.types.Object, settings: BakeSettings) -> ObjectPlan:
    materials = _prepare_materials(obj)

    def off(p):
        return all(m.constants[p] == 0.0 for m in materials)

    unused = {p for gate, params in GATED.items() if off(gate) for p in params}
    need = tuple(_params_to_bake(materials, unused))
    mats = tuple(m.mat for m in materials)
    return ObjectPlan(BakeJob(obj, mats, need, texture_res(obj, settings)), materials)


def _unwrapped(job: BakeJob) -> BakeJob:
    if not job.need or _unwrap(job.obj, job.res):
        return job
    return replace(job, need=())


def _cost(plan: ObjectPlan) -> int:
    return plan.job.res**2 * len(_bakes(plan.job.need))


def _fast_bake(
    job: BakeJob, units: list[Param], settings: BakeSettings
) -> tuple[dict[str, Texels], dict[str, str]]:
    from infinigen2.exporters.usd.fast import texel_render

    fallbacks = texel_render.unsupported(job.mats)
    if fallbacks:
        return {}, fallbacks
    try:
        return texel_render.render_units(job, units, settings), {}
    except (CyclesShaderError, texel_render.DegenerateTransform) as exc:
        return {}, {m.name: str(exc) for m in job.mats}


def bake_textures(
    job: BakeJob, dest: Path, settings: BakeSettings, rtx: bool = False
) -> BakedObject:
    """Bake job's textures into dest. Returned fallbacks maps any material the fast
    bake could not handle to its reason; when non-empty, the job falls back to
    per-parameter baking."""
    units = _bakes(job.need)
    fast = [u for u in units if u != "normal"] if settings.fast else []
    baked, fallbacks = _fast_bake(job, fast, settings) if fast else ({}, {})
    for unit in units:
        if fallbacks or unit not in fast:
            try:
                baked.update(_bake_alone(job, unit, settings))
            except CyclesShaderError as exc:
                logger.warning(f"{job.obj.name}: exported without {unit}: {exc}")
    return BakedObject(_finish_textures(job.obj, baked, dest, rtx), fallbacks)


GPU_MIB_PER_WORKER = 1800


def _gpu_memory_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return min(int(x) for x in out.stdout.split())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def cpus_available() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def _worker_count(settings: BakeSettings, n_objects: int, gpu: int | None) -> int:
    if settings.workers is not None:
        return max(1, min(settings.workers, n_objects))
    if not settings.fast:
        return 1
    n = min(8, cpus_available() // 2, n_objects)
    if gpu is not None:
        n = min(n, gpu // GPU_MIB_PER_WORKER)
    return max(1, n)


def _bake_jobs(
    jobs: Iterator[BakeJob], dest: Path, settings: BakeSettings, workers: int, rtx: bool
) -> dict[str, BakedObject]:
    seen = []

    def recorded():
        for job in jobs:
            seen.append(job)
            yield job

    done = {}
    if workers > 1:
        from infinigen2.exporters.usd.fast import bake_worker

        done = bake_worker.bake_in_workers(recorded(), dest, settings, workers, rtx=rtx)
    for job in [*seen, *jobs]:
        if job.need and job.obj.name not in done:
            done[job.obj.name] = bake_textures(job, dest, settings, rtx)
    return done


def _warn_fallbacks(plan: ObjectPlan, fallbacks: dict[str, str], warned: set) -> None:
    for material in plan.materials:
        why = fallbacks.get(material.mat.name)
        if why is not None and material.source not in warned:
            warned.add(material.source)
            logger.warning(
                "Material %s: baked per parameter instead of by the fast bake: %s",
                material.source,
                why,
            )


def bake_objects(
    objs: list, dest: Path, settings: BakeSettings, *, rtx: bool = False
) -> None:
    """Bake every object's materials into textures in dest and rebuild each material
    as one Principled BSDF reading them."""
    plans = [_plan(obj, settings) for obj in objs]
    todo = sorted((p for p in plans if p.job.need), key=_cost, reverse=True)
    gpu = (
        _gpu_memory_mib()
        if todo and settings.fast and bpy.context.scene.cycles.device == "GPU"
        else None
    )
    workers = _worker_count(settings, len(todo), gpu)
    jobs = (_unwrapped(plan.job) for plan in todo)
    done = _bake_jobs(jobs, dest, settings, workers, rtx)
    warned = set()
    for plan in plans:
        obj = plan.job.obj
        baked = done.get(obj.name, BakedObject({}, {}))
        _warn_fallbacks(plan, baked.fallbacks, warned)
        textures = load_textures(baked.files)
        _keep_export_uv(obj, textures)
        for material in plan.materials:
            record = _material_record(material, textures)
            _rebuild_principled(material.mat, record, dest)


def _rebuild_principled(
    mat: bpy.types.Material, rec: MaterialRecord, dest: Path
) -> None:
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    p = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(p.outputs[0], out.inputs["Surface"])
    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = UV_NAME
    T, C = rec.textures, rec.constants

    def tex(img):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = img
        nt.links.new(uv.outputs[0], n.inputs[0])
        return n.outputs["Color"]

    for param, sock in PRINCIPLED_INPUTS.items():
        key = param
        if param == "base_color" and ("diffuse_color" in T or "diffuse_color" in C):
            key = "diffuse_color"
        if key in T:
            nt.links.new(tex(T[key]), p.inputs[sock])
        else:
            v, target = C[key], p.inputs[sock]
            if isinstance(v, tuple):
                v = (*v, 1.0)[: len(target.default_value)]
            target.default_value = v
    if "emission" in T:
        nt.links.new(tex(T["emission"]), p.inputs["Emission Color"])
        p.inputs["Emission Strength"].default_value = 1.0
    else:
        e = C["emission"]
        s = max(e)
        color = tuple(x / s for x in e) if s > 0 else (0.0, 0.0, 0.0)
        p.inputs["Emission Color"].default_value = (*color, 1.0)
        p.inputs["Emission Strength"].default_value = s
    if "normal" in T:
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.uv_map = UV_NAME
        nt.links.new(tex(T["normal"]), nm.inputs["Color"])
        nt.links.new(nm.outputs[0], p.inputs["Normal"])
    _write_extension_props(mat, rec, dest)


EXTENSIONS = {
    p: PRINCIPLED_INPUTS[p]
    for p in (
        "transmission",
        "subsurface",
        "subsurface_radius",
        "subsurface_scale",
        "sheen",
        "sheen_roughness",
        "sheen_tint",
        "specular",
        "specular_tint",
        "ior",  # UsdPreviewSurface's ior is one constant
    )
}


def _write_extension_props(
    mat: bpy.types.Material, rec: MaterialRecord, dest: Path
) -> None:
    T, C = rec.textures, rec.constants

    def rel(img):
        return Path(img.filepath_raw).relative_to(dest.parent).as_posix()

    for key in (*EXTENSIONS, "translucency"):
        default = DEFAULTS[key]
        if key in T:
            mat[PROP_PREFIX + key + "_texture"] = rel(T[key])
        elif key in C and not np.allclose(as_color(C[key]), as_color(default)):
            v = C[key]
            mat[PROP_PREFIX + key] = (
                [float(x) for x in v] if isinstance(v, tuple) else float(v)
            )
    if "transl_color" in T:
        mat[PROP_PREFIX + "transl_color_texture"] = rel(T["transl_color"])
    elif "transl_color" in C:
        mat[PROP_PREFIX + "transl_color"] = [float(x) for x in C["transl_color"]]
    if rec.ray_mode:
        mat[RAY_MODE_PROP] = rec.ray_mode
    stats = {
        rel(img): json.loads(img[STATS_PROP]) for img in T.values() if STATS_PROP in img
    }
    if stats:
        mat[STATS_PROP] = json.dumps(stats, sort_keys=True)
