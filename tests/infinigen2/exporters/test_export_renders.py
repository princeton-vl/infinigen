# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan


import json
import os
import sys
from pathlib import Path

import bpy
import numpy as np
import OpenEXR
import pytest

from infinigen2.exporters.render_cycles import configure_cycles_devices
from infinigen2.exporters.usd import export_usd, import_usd
from infinigen2.exporters.usd.bake import is_volume_only

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/integration_v2"))

from usd_calibration_scene import CAMERA, LIGHTINGS, build  # noqa: E402

RES = (320, 180)
CYCLES_SPP = 512
TIMEOUT = 3600
LUM = np.array([0.2126, 0.7152, 0.0722])
CHECK_SCENES = [
    Path(p) for p in os.environ.get("INFINIGEN_RENDER_CHECK_SCENES", "").split(":") if p
]
LIGHT_PATHS = (
    "sample_clamp_direct",
    "sample_clamp_indirect",
    "max_bounces",
    "diffuse_bounces",
    "glossy_bounces",
    "transmission_bounces",
    "volume_bounces",
    "transparent_max_bounces",
    "blur_glossy",
    "caustics_reflective",
    "caustics_refractive",
    "filter_width",
)

DEFAULT_OBJECT = (0.9, 1.1)
ROUNDTRIP_LIMITS = (
    33.0,
    0.02,
    {"mixcube": (0.85, 1.2), "leaf": (0.78, 1.1)},
)


def _cycles(out: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    configure_cycles_devices()
    scene.cycles.samples = CYCLES_SPP
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.render.resolution_x, scene.render.resolution_y = RES
    scene.render.resolution_percentage = 100
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    layer = bpy.context.view_layer
    layer.use_pass_object_index = True
    scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    scene.render.image_settings.color_depth = "32"
    scene.render.filepath = str(out / f"{name}.exr")
    bpy.ops.render.render(write_still=True)

    def channel(channels, pass_name):
        full = f"{layer.name}.{pass_name}"
        if full in channels:
            return np.asarray(channels[full].pixels, np.float32)
        parts = sorted(k for k in channels if k.startswith(full + "."))
        return np.stack([np.asarray(channels[k].pixels, np.float32) for k in parts], -1)

    with OpenEXR.File(scene.render.filepath) as file:
        channels = file.channels()
        rgb = channel(channels, "Combined")[..., :3].copy()
        index = channel(channels, "IndexOB").reshape(*rgb.shape[:2], -1)[..., 0].copy()
    return rgb, np.rint(index).astype(int)


def _import(export: Path, settings: dict) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=False)  # the USD importer needs a world
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    import_usd(export / "scene.usdc")
    scene = bpy.context.scene
    cams = {o.name: o for o in scene.objects if o.type == "CAMERA"}
    scene.camera = cams.get(settings["camera"]) or next(iter(cams.values()))
    scene.cycles.film_exposure = settings["film_exposure"]
    for k, v in settings["light_paths"].items():
        setattr(scene.cycles, k, v)


def _compare(ref, test, index, names, min_px=50) -> dict:
    def tm(x):
        x = np.clip(np.nan_to_num(x.astype(np.float64)), 0, None)
        return x / (1 + x)

    mse = ((tm(test) - tm(ref)) ** 2).mean()
    out = dict(
        psnr=float(10 * np.log10(1 / max(mse, 1e-12))),
        lum=float((test @ LUM).mean() / max((ref @ LUM).mean(), 1e-12)),
        objects={},
    )
    for i, name in names.items():
        m = index == i
        den = (ref[m] @ LUM).mean() if m.sum() >= min_px else 0.0
        if den > 1e-4:
            out["objects"][name] = float((test[m] @ LUM).mean() / den)
    return out


def _check(result: dict, limits: tuple, label: str) -> None:
    print(f"METRICS {label} {json.dumps(result)}", flush=True)
    min_psnr, max_lum_error, bounds = limits
    bad = [
        f"{name} {ratio:.3f} not in {bounds.get(name, DEFAULT_OBJECT)}"
        for name, ratio in result["objects"].items()
        if not bounds.get(name, DEFAULT_OBJECT)[0]
        <= ratio
        <= bounds.get(name, DEFAULT_OBJECT)[1]
    ]
    assert result["psnr"] >= min_psnr, f"{label}: {result['psnr']:.1f} dB"
    assert abs(result["lum"] - 1) <= max_lum_error, f"{label}: {result['lum']:.3f}"
    assert not bad, f"{label}: " + ", ".join(bad)


def _export_targets(out: Path) -> dict[str, Path]:
    folders = {t: out / f"export_{t}" for t in ("usd_general",)}
    for target, folder in folders.items():
        export_usd(output_folder=folder, target=target)
    return folders


@pytest.fixture(scope="module", params=LIGHTINGS)
def calibration(request, tmp_path_factory):
    d = tmp_path_factory.mktemp(f"calibration_{request.param}")
    build(request.param)
    names = {}
    for index, mesh in enumerate(
        (obj for obj in bpy.context.scene.objects if obj.type == "MESH"), 1
    ):
        mesh.pass_index = index
        names[index] = mesh.name
    direct, index = _cycles(d, "direct")
    exports = _export_targets(d)
    settings = dict(
        camera=CAMERA,
        film_exposure=1.0,
        light_paths={k: getattr(bpy.context.scene.cycles, k) for k in LIGHT_PATHS},
    )
    return dict(
        dir=d,
        label=request.param,
        names=names,
        direct=direct,
        index=index,
        settings=settings,
        exports=exports,
    )


@pytest.mark.render_gpu
@pytest.mark.slow
def test_blender_roundtrip_matches_cycles(calibration):
    c = calibration
    _import(c["exports"]["usd_general"], c["settings"])
    roundtrip, _ = _cycles(c["dir"], "roundtrip")
    result = _compare(c["direct"], roundtrip, c["index"], c["names"])
    _check(result, ROUNDTRIP_LIMITS, f"roundtrip {c['label']}")


@pytest.mark.render_gpu
@pytest.mark.slow
@pytest.mark.skipif(not CHECK_SCENES, reason="needs INFINIGEN_RENDER_CHECK_SCENES")
@pytest.mark.parametrize("folder", CHECK_SCENES, ids=lambda p: p.name)
@pytest.mark.timeout(TIMEOUT + 300)
def test_scene_export_renders_match_cycles(folder, tmp_path):
    bpy.ops.wm.open_mainfile(filepath=str(folder / "scene.blend"))
    scene = bpy.context.scene
    if scene.camera is None:
        scene.camera = next(o for o in scene.objects if o.type == "CAMERA")
    for o in scene.objects:
        if o.type == "MESH" and is_volume_only(o):
            o.hide_render = True
    meshes = [o for o in scene.objects if o.type == "MESH" and not o.hide_render]
    names = {}
    for i, o in enumerate(meshes, 1):
        o.pass_index = i
        names[i] = o.name
    for m in bpy.data.materials:
        m.displacement_method = "BUMP"
    settings = dict(
        camera=scene.camera.name,
        film_exposure=scene.cycles.film_exposure,
        light_paths={k: getattr(scene.cycles, k) for k in LIGHT_PATHS},
    )
    direct, index = _cycles(tmp_path, "direct")
    exports = _export_targets(tmp_path)
    _import(exports["usd_general"], settings)
    roundtrip, _ = _cycles(tmp_path, "roundtrip")
    results = {"roundtrip": _compare(direct, roundtrip, index, names, min_px=400)}
    for kind, result in results.items():
        print(f"METRICS {kind} {folder.name} {json.dumps(result)}", flush=True)
        assert result["psnr"] >= 24.0, f"{kind}: {result['psnr']:.1f} dB"
        assert abs(result["lum"] - 1) <= 0.1, f"{kind}: {result['lum']:.3f}"
