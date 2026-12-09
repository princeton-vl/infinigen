# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import warp as wp
from pxr import Gf, Sdf, Usd, UsdGeom
from scipy.spatial.transform import Rotation

DATASTORE_CACHE_ENV = "OVRTX_DATASTORE_CACHE"
RESOLUTION = (640, 368)
EXPOSURE = 4.0
AOV = "HdrColor"
PT_SAMPLES_PER_STEP = 64  # OVRTX: a PathTracing launch with many more renders black
PT_MAX_BOUNCES, PT_MAX_GLOSSY = 12, 4


def _set(spec, name: str, type_name, value, uniform: bool = False) -> None:
    variability = Sdf.VariabilityUniform if uniform else Sdf.VariabilityVarying
    Sdf.AttributeSpec(spec, name, type_name, variability).default = value


def _camera_path(stage: Usd.Stage, name: str) -> Sdf.Path:
    prim = stage.GetDefaultPrim().GetChild(name)
    # Blender exports a camera object as an Xform carrying the object name above the UsdGeom.Camera prim
    cameras = [p for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Camera)] if prim else []
    if len(cameras) != 1:
        raise KeyError(f"no camera {name!r} in {stage.GetRootLayer().identifier}")
    return cameras[0].GetPath()


def _author_product(
    parent,
    name: str,
    camera: Sdf.Path,
    resolution: tuple[int, int],
    mode: str,
    spp: int,
) -> None:
    T = Sdf.ValueTypeNames
    spec = Sdf.PrimSpec(parent, name, Sdf.SpecifierDef, "RenderProduct")
    schemas = ["OmniRtxSettingsCommonAdvancedAPI_1"]
    if mode == "PathTracing":
        schemas += ["OmniRtxSettingsRtAdvancedAPI_1", "OmniRtxSettingsPtAdvancedAPI_1"]
    spec.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=schemas))
    Sdf.RelationshipSpec(spec, "camera", False).targetPathList.explicitItems = [camera]
    _set(spec, "resolution", T.Int2, Gf.Vec2i(*resolution), True)
    _set(spec, "omni:rtx:rendermode", T.Token, mode)
    _set(
        spec,
        "omni:rtx:waitForEvents",
        T.TokenArray,
        ["AllLoadingFinished", "OnlyOnFirstRequest"],
    )
    if mode == "PathTracing":
        per_step = min(spp, PT_SAMPLES_PER_STEP)
        pixels = resolution[0] * resolution[1]
        _set(spec, "omni:rtx:pt:samplesPerPixel", T.UInt, spp)
        _set(spec, "omni:rtx:pt:samplesPerIteration", T.Int, per_step)
        _set(spec, "omni:rtx:pt:maxSamplesPerLaunch", T.UInt, pixels * per_step)
        _set(spec, "omni:rtx:pt:clampSpp", T.Int, spp)
        _set(spec, "omni:rtx:pt:denoising:enabled", T.Bool, False)
        _set(spec, "omni:rtx:pt:fireflyFilter:enabled", T.Bool, False)
        _set(spec, "omni:rtx:pt:lightCache:enabled", T.Bool, False)
        _set(spec, "omni:rtx:pt:limits:maxBounces", T.UInt, PT_MAX_BOUNCES)
        _set(spec, "omni:rtx:pt:limits:maxGlossyBounces", T.UInt, PT_MAX_GLOSSY)
    Sdf.RelationshipSpec(spec, "orderedVars", False).targetPathList.explicitItems = [
        Sdf.Path(f"/Render/Vars/{AOV}")
    ]


def compose(
    export_dir: str | Path,
    cameras: Sequence[str],
    layers: Sequence[str | Path] = (),
    resolution: tuple[int, int] = RESOLUTION,
    mode: str = "RealTimePathTracing",
    spp: int = 256,
) -> tuple[Sdf.Layer, dict[str, str]]:
    scene = Path(export_dir).resolve() / "scene.usdc"
    stage = Usd.Stage.Open(str(scene))
    root = Sdf.Layer.CreateAnonymous(".usda")
    root.subLayerPaths[:] = [*(str(Path(p).resolve()) for p in layers), str(scene)]
    render = Sdf.PrimSpec(root, "Render", Sdf.SpecifierDef, "")
    variables = Sdf.PrimSpec(render, "Vars", Sdf.SpecifierDef, "")
    variable = Sdf.PrimSpec(variables, AOV, Sdf.SpecifierDef, "RenderVar")
    _set(variable, "sourceName", Sdf.ValueTypeNames.String, AOV)
    products = {}
    for name in cameras:
        camera = _camera_path(stage, name)
        _author_product(render, name, camera, tuple(resolution), mode, spp)
        products[name] = f"/Render/{name}"
    return root, products


@wp.func
def _display(radiance: wp.float16, exposure: float):
    x = float(radiance)
    if wp.isnan(x):
        x = 0.0
    v = wp.clamp(x, 0.0, 65504.0) * exposure
    y = wp.clamp((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), 0.0, 1.0)
    if y <= 0.0031308:
        return 12.92 * y
    return 1.055 * wp.pow(y, 1.0 / 2.4) - 0.055


@wp.kernel
def _tonemap(
    hdr: wp.array3d(dtype=wp.float16), exposure: float, out: wp.array3d(dtype=wp.uint8)
):
    i, j, c = wp.tid()
    out[i, j, c] = wp.uint8(_display(hdr[i, j, c], exposure) * 255.0 + 0.5)


def tonemap(hdr: wp.array, exposure: float = EXPOSURE) -> np.ndarray:
    out = wp.empty((*hdr.shape[:2], 3), dtype=wp.uint8, device=hdr.device)
    wp.launch(
        _tonemap,
        dim=out.shape,
        inputs=[hdr, exposure],
        outputs=[out],
        device=hdr.device,
    )
    return out.numpy()


def _usd_matrix(pose: np.ndarray) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix().T
    M[3, :3] = pose[:3]
    return M


class Renderer:
    """Renders a USD export from its cameras via OVRTX, updating moving body poses each frame."""

    def __init__(
        self,
        export_dir: str | Path,
        cameras: Sequence[str],
        moving: Sequence[str] = (),
        layers: Sequence[str | Path] = (),
        resolution: tuple[int, int] = RESOLUTION,
        exposure: float = EXPOSURE,
        mode: str = "RealTimePathTracing",
        spp: int = 256,
        dt: float = 1 / 15,
    ):
        """
        Args:
            cameras: prim names of the export's cameras (`camera_table_0`).
            moving: prim paths posed by `render`.
            layers: USD files composed over the export (a robot's visuals).
            exposure: constant factor on the linear radiance before the tone curve.
            mode: `RealTimePathTracing`, or `PathTracing` with `spp` samples per pixel.
            dt: seconds between frames.
        """
        import ovrtx

        self._ovrtx, self.exposure, self.dt = ovrtx, exposure, dt
        self.moving = list(moving)
        self._steps = (
            math.ceil(spp / PT_SAMPLES_PER_STEP) + 1 if mode == "PathTracing" else 1
        )
        self._files = tempfile.TemporaryDirectory(prefix="indoor_robotics_")
        root, self._products = compose(
            export_dir, cameras, layers, resolution, mode, spp
        )
        root.Export(str(Path(self._files.name) / "root.usda"))
        config = ovrtx.RendererConfig()
        config.log_file_path = str(Path(self._files.name) / "ovrtx.log")
        if os.environ.get(DATASTORE_CACHE_ENV):
            config.datastore_cache = os.environ[DATASTORE_CACHE_ENV]
        self._renderer = ovrtx.Renderer(config=config)
        self._renderer.open_usd(str(Path(self._files.name) / "root.usda"))
        if self.moving:
            self._renderer.write_attribute(
                self.moving, "omni:resetXformStack", np.full(len(self.moving), True)
            )

    def __enter__(self) -> Renderer:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._renderer = None
        self._files.cleanup()

    def render(self, poses: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Render every camera and return {name: (H, W, 3) uint8 sRGB}.

        Args:
            poses: (len(moving), 7) world poses (x, y, z, qw, qx, qy, qz) of the moving
                prims, or None to leave them unchanged.
        """
        if poses is not None:
            self._renderer.write_attribute(
                self.moving,
                "omni:xform",
                np.stack([_usd_matrix(p) for p in poses]),
                semantic=self._ovrtx.Semantic.XFORM_MAT4x4,
            )
        for _ in range(self._steps):
            products = self._renderer.step(
                render_products=set(self._products.values()), delta_time=self.dt
            )
        images = {}
        for name, product in self._products.items():
            variable = products[product].frames[0].render_vars[AOV]
            with variable.map(device=self._ovrtx.Device.CUDA) as mapped:
                hdr = wp.from_dlpack(mapped)
                images[name] = tonemap(hdr, self.exposure)
                mapped.unmap(stream=hdr.device.stream.cuda_stream)
        return images
