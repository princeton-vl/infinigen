# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan


import json
import logging
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from infinigen2.exporters.usd.instancing import open_from_disk
from infinigen2.exporters.usd.material_properties import (
    CAMERA_BACKGROUND_PROP,
    DEFAULTS,
    RTX_SPECULAR_MIN_REF,
    STATS_PROP,
    USD_PROP_PREFIX,
    rtx_specular_ref,
    rtx_weight_path,
)

logger = logging.getLogger(__name__)

TARGETS = ("usd_general", "rtx")
PROP = USD_PROP_PREFIX
CAMERA_EXPOSURE = {  # UsdGeomCamera's fallbacks: unauthored, RTX assumes its own
    "exposure:time": 1.0,
    "exposure:fStop": 1.0,
    "exposure:iso": 100.0,
    "exposure:responsivity": 1.0,
}
# RTX lays a latlong out with its pole on world +Z and its center on -X, not as UsdLux
# says; appended after Blender's own rotation.
RTX_DOME_ROTATE = Gf.Vec3f(0.0, 90.0, 90.0)
RAY_PRIMVARS = ("doNotCastShadows", "invisibleToSecondaryRays")
SCALAR_INPUTS = {
    "metallic": "metalness",
    "roughness": "specular_reflection_roughness",
    "opacity": "geometry_opacity",
    "clearcoat": "coat_weight",
    "clearcoatRoughness": "coat_roughness",
}


def _source(shader: UsdShade.Shader, name: str):
    inp = shader.GetInput(name)
    if not inp:
        return None, None
    if inp.HasConnectedSource():
        src = inp.GetConnectedSource()[0]
        tex = UsdShade.Shader(src.GetPrim())
        f = tex.GetInput("file")
        if f and f.Get() is not None:
            cs = tex.GetInput("sourceColorSpace")
            return f.Get(), cs.Get() if cs else "auto"
        return None, None
    return None, inp.Get()


class _Surface:
    def __init__(self, stage, path: Sdf.Path):
        self.sh = UsdShade.Shader.Define(stage, path)
        self.sh.SetSourceAsset(Sdf.AssetPath("OmniSurface.mdl"), "mdl")
        self.sh.SetSourceAssetSubIdentifier("OmniSurface", "mdl")

    def set(self, name, value, typ=Sdf.ValueTypeNames.Float):
        self.sh.CreateInput(name, typ).Set(value)

    def image(self, name, asset, raw=True, mono=False):
        inp = self.sh.CreateInput(name + "_image", Sdf.ValueTypeNames.Asset)
        inp.Set(asset)
        inp.GetAttr().SetColorSpace("raw" if raw else "sRGB")
        if mono:  # single-channel inputs read the texture's alpha by default; 1 is red
            self.set(name + "_image_alpha_mode", 1, Sdf.ValueTypeNames.Int)

    def color(self, name, src, raw):
        if src[0] is not None:
            self.image(name, src[0], raw=raw)
        elif src[1] is not None:
            self.set(name, Gf.Vec3f(*src[1]), Sdf.ValueTypeNames.Color3f)

    def scalar(self, name, src):
        if src[0] is not None:
            self.image(name, src[0], mono=True)
        elif src[1] is not None:
            self.set(name, float(src[1]))


def _prop(prim: Usd.Prim, key: str):
    tex = prim.GetAttribute(PROP + key + "_texture")
    if tex and tex.Get():
        return Sdf.AssetPath(tex.Get()), None
    val = prim.GetAttribute(PROP + key)
    return None, (val.Get() if val else None)


def _file(prim: Usd.Prim, asset: Sdf.AssetPath) -> str:
    return asset.resolvedPath or prim.GetStage().GetRootLayer().ComputeAbsolutePath(
        asset.path
    )


def _texture_stats(prim: Usd.Prim) -> dict:
    attr = prim.GetAttribute("userProperties:" + STATS_PROP)
    if not attr or not attr.Get():
        return {}
    base = Path(prim.GetStage().GetRootLayer().realPath).parent
    return {
        (base / rel).resolve(): numbers
        for rel, numbers in json.loads(attr.Get()).items()
    }


def _measured(prim: Usd.Prim, asset: Sdf.AssetPath, stats: dict) -> dict:
    return stats.get(Path(_file(prim, asset)).resolve(), {})


def _mean(prim: Usd.Prim, src, stats: dict) -> float:
    if src[0] is not None:
        return _measured(prim, src[0], stats).get("mean", 0.0)
    return float(src[1]) if src[1] is not None else 0.0


def _ior(prim: Usd.Prim, preview: UsdShade.Shader, stats: dict) -> float:
    """OmniSurface takes one IOR: the material's, or its texture's mean."""
    texture, value = _prop(prim, "ior")
    if texture is not None:
        value = _measured(prim, texture, stats).get("mean_positive")
    if value is None:
        file, value = _source(preview, "ior")
        value = value if file is None else None
    return float(value) if value is not None else DEFAULTS["ior"]


def _author_material(stage, mat: UsdShade.Material, stats: dict, weights: set) -> bool:
    preview = mat.ComputeSurfaceSource()[0]
    if not preview or preview.GetIdAttr().Get() != "UsdPreviewSurface":
        return False
    prim = mat.GetPrim()
    s = _Surface(stage, prim.GetPath().AppendChild("OmniSurface"))
    base = _source(preview, "diffuseColor")
    _author_base(s, preview, base)
    _author_specular(s, prim, preview, stats, weights)
    _author_transmission(s, prim, base)
    _author_diffuse_transmission(s, prim, base)
    _author_sheen(s, prim)
    _author_specular_tint(s, prim)
    _author_emission(s, preview)
    _author_normal(s, preview)
    out = s.sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(out)
    return True


def _author_base(s: _Surface, preview: UsdShade.Shader, base) -> None:
    s.set("diffuse_reflection_weight", 1.0)
    s.color("diffuse_reflection_color", base, raw=_raw(base))
    for usd_name, mdl_name in SCALAR_INPUTS.items():
        src = _source(preview, usd_name)
        if usd_name == "opacity":
            if src[0] is None and (src[1] is None or src[1] >= 1.0):
                continue
            s.set("enable_opacity", True, Sdf.ValueTypeNames.Bool)
            s.set("geometry_opacity_threshold", 0.0)
        s.scalar(mdl_name, src)


def _f0(ior: float) -> float:
    return ((ior - 1.0) / (ior + 1.0)) ** 2


def _ior_from_f0(f0: float, like: float) -> float:
    r = min(f0, 0.999) ** 0.5
    ior = (1.0 + r) / (1.0 - r)
    return ior if like >= 1.0 else 1.0 / ior


def _author_specular(
    s: _Surface, prim: Usd.Prim, preview: UsdShade.Shader, stats: dict, weights: set
) -> None:
    ior = _ior(prim, preview, stats)
    texture, level = _prop(prim, "specular")
    metal = _mean(prim, _source(preview, "metallic"), stats)
    glass = _mean(prim, _prop(prim, "transmission"), stats)
    s.set("specular_reflection_ior", ior)
    if (texture is None and level is None) or max(metal, glass) > 0.5:
        s.set("specular_reflection_weight", 1.0)
        return
    peak = _measured(prim, texture, stats).get("p99") if texture is not None else level
    if peak is None:
        s.image("specular_reflection_weight", texture, mono=True)
        return
    ref = rtx_specular_ref(peak)
    if ref > RTX_SPECULAR_MIN_REF:
        s.set("specular_reflection_ior", _ior_from_f0(2 * ref * _f0(ior), ior))
    if texture is None:
        s.set("specular_reflection_weight", min(level / ref, 1.0))
    else:
        weight = _weight_texture(prim, texture, weights)
        s.image("specular_reflection_weight", weight, mono=True)


def _weight_texture(
    prim: Usd.Prim, texture: Sdf.AssetPath, weights: set
) -> Sdf.AssetPath:
    rel = rtx_weight_path(Path(texture.path)).as_posix()
    # ComputeAbsolutePath anchors a search path only to a file that already exists
    path = Path(prim.GetStage().GetRootLayer().realPath).parent / rel
    weights.add(path.resolve())
    return Sdf.AssetPath(rel)


def _author_transmission(s: _Surface, prim: Usd.Prim, base) -> None:
    transmission = _prop(prim, "transmission")
    if transmission != (None, None):
        s.set("enable_specular_transmission", True, Sdf.ValueTypeNames.Bool)
        s.scalar("specular_transmission_weight", transmission)
        s.color("specular_transmission_color", base, raw=_raw(base))


def _author_diffuse_transmission(s: _Surface, prim: Usd.Prim, base) -> None:
    translucency = _prop(prim, "translucency")
    subsurface = _prop(prim, "subsurface")
    if translucency != (None, None):
        s.set("enable_diffuse_transmission", True, Sdf.ValueTypeNames.Bool)
        s.set("thin_walled", True, Sdf.ValueTypeNames.Bool)
        s.scalar("subsurface_weight", translucency)
        color = _prop(prim, "transl_color")
        color = color if color != (None, None) else base
        s.color("subsurface_transmission_color", color, raw=_raw(color))
    elif subsurface != (None, None):
        s.set("enable_diffuse_transmission", True, Sdf.ValueTypeNames.Bool)
        s.scalar("subsurface_weight", subsurface)
        s.color("subsurface_transmission_color", base, raw=_raw(base))
        radius = _prop(prim, "subsurface_radius")
        if radius == (None, None):
            radius = (None, DEFAULTS["subsurface_radius"])
        s.color("subsurface_radius", radius, raw=True)
        scale = _prop(prim, "subsurface_scale")
        default = (None, DEFAULTS["subsurface_scale"])
        s.scalar("subsurface_scale", scale if scale != (None, None) else default)


def _author_sheen(s: _Surface, prim: Usd.Prim) -> None:
    """Principled sheen as OmniSurface's retro-reflection lobe, the closest it has."""
    sheen = _prop(prim, "sheen")
    if sheen != (None, None):
        s.scalar("specular_retro_reflection_weight", sheen)
        tint = _prop(prim, "sheen_tint")
        s.color("specular_retro_reflection_color", tint, raw=_raw(tint))
        roughness = _prop(prim, "sheen_roughness")
        s.scalar(
            "specular_retro_reflection_roughness",
            roughness
            if roughness != (None, None)
            else (None, DEFAULTS["sheen_roughness"]),
        )


def _author_specular_tint(s: _Surface, prim: Usd.Prim) -> None:
    tint = _prop(prim, "specular_tint")
    if tint != (None, None):
        s.color("specular_reflection_color", tint, raw=_raw(tint))


def _author_emission(s: _Surface, preview: UsdShade.Shader) -> None:
    emissive = _source(preview, "emissiveColor")
    if emissive[0] is None and (emissive[1] is None or max(emissive[1]) <= 0):
        return
    s.set("emission_weight", 1.0)
    s.set("emission_mode", 1, Sdf.ValueTypeNames.Int)
    if emissive[0] is not None:
        s.image("emission_color", emissive[0])
        s.set("emission_intensity", 1.0)
    else:
        peak = max(emissive[1])
        s.set(
            "emission_color",
            Gf.Vec3f(*(c / peak for c in emissive[1])),
            Sdf.ValueTypeNames.Color3f,
        )
        s.set("emission_intensity", float(peak))


def _author_normal(s: _Surface, preview: UsdShade.Shader) -> None:
    normal = _source(preview, "normal")
    if normal[0] is not None:
        s.image("geometry_normal", normal[0])
        # Blender bakes OpenGL (+Y) normals, yet RTX matches Cycles only when flipped
        s.set("geometry_normal_image_flip_g_channel", True, Sdf.ValueTypeNames.Bool)


def _raw(src) -> bool:
    asset, colorspace = src
    if asset is None:
        return False
    return colorspace == "raw" or asset.path.lower().endswith(".exr")


def _set_camera_exposure(prim: Usd.Prim) -> None:
    for name, value in CAMERA_EXPOSURE.items():
        attr = prim.GetAttribute(name)
        if not (attr and attr.HasAuthoredValue()):
            prim.CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(value)


def _fix_ray_primvars(prim: Usd.Prim) -> None:
    """RTX reads these as constant bools; Blender writes them per face."""
    api = UsdGeom.PrimvarsAPI(prim)
    for name in RAY_PRIMVARS:
        pv = api.GetPrimvar(name)
        if pv and pv.GetInterpolation() != UsdGeom.Tokens.constant:
            values = pv.Get()
            value = bool(values is not None and len(values) and all(values))
            prim.RemoveProperty(pv.GetName())
            api.CreatePrimvar(
                name, Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant
            ).Set(value)


def _fix_dome(prim: Usd.Prim) -> None:
    xf = UsdGeom.Xformable(prim)
    if not any(
        op.GetOpName() == "xformOp:rotateXYZ:rtx" for op in xf.GetOrderedXformOps()
    ):
        xf.AddRotateXYZOp(opSuffix="rtx").Set(RTX_DOME_ROTATE)


def _finish_material(stage, prim, made: set, bound: set) -> bool:
    stats = _texture_stats(prim)
    made.update(
        rtx_weight_path(f).resolve() for f, data in stats.items() if "p99" in data
    )
    authored = not prim.GetChild("OmniSurface") and _author_material(
        stage, UsdShade.Material(prim), stats, bound
    )
    prim.RemoveProperty("userProperties:" + STATS_PROP)
    return authored


def finish(usd_file: Path, target: str, camera_background: Path | None = None) -> Path:
    """Rewrite usd_file in place for target (TARGETS); idempotent."""
    if target not in TARGETS:
        raise ValueError(f"Unknown target {target!r}; choose from {TARGETS}")
    stage = Usd.Stage.Open(open_from_disk(usd_file))
    n_mat = 0
    made, bound = set(), set()
    bg_rel = (
        camera_background.relative_to(usd_file.parent).as_posix()
        if camera_background is not None
        else None
    )
    for prim in stage.Traverse(Usd.PrimIsActive & Usd.PrimIsDefined & Usd.PrimIsLoaded):
        if prim.IsA(UsdGeom.Camera):
            _set_camera_exposure(prim)
        elif prim.IsA(UsdLux.DomeLight):
            if bg_rel is not None:
                prim.CreateAttribute(
                    CAMERA_BACKGROUND_PROP, Sdf.ValueTypeNames.String
                ).Set(bg_rel)
            if target == "rtx":
                _fix_dome(prim)
        elif target != "rtx":
            continue
        elif prim.IsA(UsdShade.Material):
            n_mat += _finish_material(stage, prim, made, bound)
        elif prim.IsA(UsdGeom.Mesh):
            _fix_ray_primvars(prim)
    stage.GetRootLayer().Save()
    for path in made - bound:
        Path(path).unlink(missing_ok=True)
    logger.info(f"Finished {usd_file} for {target}: {n_mat} OmniSurface materials")
    return Path(usd_file)
