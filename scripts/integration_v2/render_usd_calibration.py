# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan

"""The integration run's USD calibration scene: ten objects of different material classes
under one of five lightings, rendered directly or exported to USD. usd_roundtrip.py
renders the export back and scores it against the direct render."""

import argparse
import json
import time
from pathlib import Path

import bpy
from procfunc.util.teardown import skip_teardown_on_exit
from usd_calibration_scene import CAMERA, LIGHTINGS, build

from infinigen2.exporters.render_cycles import configure_cycles_devices
from infinigen2.exporters.render_error_check import detect_cycles_errors
from infinigen2.exporters.usd import export_usd


def parse_args() -> argparse.Namespace:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output", type=Path, required=True)
    common.add_argument("--cpu_threads", type=int, default=8)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    modes = ap.add_subparsers(dest="mode", required=True)
    direct = modes.add_parser("direct", parents=[common])
    direct.add_argument("lighting", choices=LIGHTINGS)
    direct.add_argument("-r", "--resolution", type=int, nargs=2, default=(320, 180))
    direct.add_argument("-s", "--samples", type=int, default=512)
    export = modes.add_parser("export", parents=[common])
    export.add_argument("lighting", choices=LIGHTINGS)
    return ap.parse_args()


def render(output: Path, resolution: tuple[int, int], samples: int, threads: int):
    scene = bpy.context.scene
    # the import names the camera after its USD prim, so it may not be CAMERA
    cameras = [o for o in scene.objects if o.type == "CAMERA"]
    scene.camera = bpy.data.objects.get(CAMERA) or cameras[0]
    scene.render.engine = "CYCLES"
    configure_cycles_devices()
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.seed = 0
    scene.cycles.film_exposure = 1.0
    scene.cycles.max_bounces = 12
    scene.cycles.transmission_bounces = 12
    scene.cycles.sample_clamp_direct = 0.0
    scene.view_settings.view_transform = "AgX"
    scene.render.resolution_x, scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    if threads > 0:
        scene.render.threads_mode = "FIXED"
        scene.render.threads = threads
    image_path = output / "Camera" / "0000.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(image_path)
    start = time.perf_counter()
    with detect_cycles_errors():
        bpy.ops.render.render(write_still=True)
    metadata = {"render_time_sec": round(time.perf_counter() - start, 3)}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    build(args.lighting)
    if args.mode == "export":
        export_usd(output_folder=args.output, target="usd_general")
    else:
        render(args.output, tuple(args.resolution), args.samples, args.cpu_threads)


if __name__ == "__main__":
    with skip_teardown_on_exit():  # bpy segfaults in Python's normal shutdown
        main()
