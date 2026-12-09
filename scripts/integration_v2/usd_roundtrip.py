# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan

"""The integration run's USD round-trip check. `run` plans one round trip per object,
material and scene check of an integration output folder and runs each as `roundtrip`:
export_usd writes the asset to a temporary folder, a fresh scene imports the file and
renders it the way the asset's visual check does, and the render is scored by PSNR
against that check's image. Each round trip writes usd_roundtrip.json beside its render
and exits non-zero only when it has no score; `run` collects them into
usd_roundtrip_<slot>.json, prints the worst and exits non-zero if any has no score.
Scores below the threshold are reported without failing the run."""

import argparse
import json
import logging
import math
import os
import shlex
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, NamedTuple

import bpy
import numpy as np
import procfunc as pf
from PIL import Image
from procfunc.util.teardown import skip_teardown_on_exit
from render_usd_calibration import render as render_calibration
from usd_calibration_scene import LIGHTINGS, empty_scene

from infinigen2 import clear_default_scene, context, generate
from infinigen2.exporters.render_cycles import render_cycles
from infinigen2.exporters.usd import BakeSettings, export_usd, import_usd
from infinigen2.exporters.util.blender_render import DisplacementMode
from infinigen2.exporters.util.format import ExportType
from infinigen2.scenes.demo_object import object_demo

MIN_PSNR = 25.0
SEEDS = range(3)
VOLUME_ONLY = {"atmosphere_light_haze_rand"}
REFERENCE_SCENE = {"object": "demo", "material": "cube", "scene": "demo"}
CALIBRATION = "usd_calibration"
CALIBRATION_SCRIPT = Path(__file__).with_name("render_usd_calibration.py")
RESULT_FILE = "usd_roundtrip.json"
UNFINISHED = {"psnr": None, "passed": False, "problem": "the round trip did not finish"}


class Job(NamedTuple):
    kind: str
    name: str
    variant: str
    args: list[str]

    def folder(self, root: Path, scene: str = "usdexport") -> Path:
        return root / f"{self.kind}-{self.name}-{scene}-cycles-{self.variant}"

    def command(self, root: Path) -> list[str]:
        reference = self.folder(root, REFERENCE_SCENE[self.kind])
        folders = ["--reference", str(reference), "--output", str(self.folder(root))]
        return [__file__, "roundtrip", *self.args, *folders]


def score(rendered: np.ndarray | None, reference: np.ndarray | None) -> dict:
    if rendered is None or reference is None:
        missing = "render-back" if rendered is None else "reference render"
        return {"psnr": None, "passed": False, "problem": f"no {missing} image"}
    if rendered.shape != reference.shape:
        problem = f"render-back is {rendered.shape}, reference {reference.shape}"
        return {"psnr": None, "passed": False, "problem": problem}
    mse = float(np.mean((rendered - reference) ** 2))
    psnr = 100.0 if mse == 0 else round(10 * math.log10(1 / mse), 2)
    return {"psnr": psnr, "passed": psnr >= MIN_PSNR}


def rgb_image(folder: Path) -> np.ndarray | None:
    paths = sorted(
        p
        for p in folder.rglob("*.png")
        if not p.name.startswith("surface-normal")
        and "tmp_" not in p.relative_to(folder).parts
    )
    if not paths:
        return None
    return np.asarray(Image.open(paths[0]).convert("RGB"), dtype=np.float64) / 255.0


def object_jobs(names: list[str]) -> list[Job]:
    args = ["--whole", "--texture_res", "512", "-r", "384", "384"]
    return [
        Job("object", name, str(seed), [name, *args, "--seed", str(seed)])
        for seed in SEEDS
        for name in names
    ]


def material_chains(material_cmds: str) -> dict[str, list[str]]:
    rows = (line.split("\t") for line in material_cmds.splitlines() if line)
    return {name: cmd.removesuffix(" render_cycles").split() for name, cmd in rows}


def material_jobs(names: list[str], chains: dict[str, list[str]]) -> list[Job]:
    jobs = []
    for seed in SEEDS:
        for name in names:
            if name in VOLUME_ONLY:
                continue
            chain = chains.get(name, [name, "material_cube"])
            args = [*chain, "--scene", chain[-1], "--texture_res", "512"]
            args += ["-r", "192", "192", "--seed", str(seed)]
            jobs.append(Job("material", name, str(seed), args))
    return jobs


def scene_rows(scene_cmds: str) -> list[tuple[str, list[str], int]]:
    rows = []
    for line in filter(None, scene_cmds.splitlines()):
        name, cmd, seeds = line.split("\x1f")
        chain = (cmd or f"{name} render_cycles").removesuffix(" render_cycles")
        rows.append((name, chain.split(), int(float(seeds or 9))))
    return rows


def room_job(rows: list, room: str, slot: int, slot_count: int) -> list[Job]:
    first_check = 0
    for name, chain, seeds in rows:
        if name == room and seeds and first_check % slot_count == slot:
            args = [*chain, "--whole", "--as_is", "-r", "384", "384", "-s", "256"]
            return [Job("scene", name, "0", args)]
        first_check += seeds
    return []


def calibration_jobs(slot: int, slot_count: int) -> list[Job]:
    return [
        Job("scene", CALIBRATION, lighting, ["--calibration", lighting, "-s", "512"])
        for index, lighting in enumerate(LIGHTINGS)
        if index % slot_count == slot
    ]


def result(folder: Path) -> dict:
    path = folder / RESULT_FILE
    scored = json.loads(path.read_text()) if path.exists() else UNFINISHED
    return {"asset_dir": folder.name, **scored}


def summary(results: list[dict]) -> str:
    unscored = [r for r in results if r["psnr"] is None]
    scored = sorted(
        (r for r in results if r["psnr"] is not None), key=lambda r: r["psnr"]
    )
    low = sum(not r["passed"] for r in scored)
    lines = [
        f"USD round trips: {len(results)} run, {len(unscored)} without a score, "
        f"{low} below {MIN_PSNR:g} dB PSNR"
    ]
    lines += [f"  {r['asset_dir']}: {r['problem']}" for r in unscored]
    lines += [f"  {r['psnr']:5.1f} dB  {r['asset_dir']}" for r in scored[:10]]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    runner = shlex.split(args.runner)
    root = args.output_path
    slot, slot_count = args.slot
    rows = scene_rows(args.scene_cmds)
    calibrations = calibration_jobs(slot, slot_count) if rows else []
    for job in calibrations:
        direct = ["direct", job.variant, "--output", str(job.folder(root, "demo"))]
        subprocess.run([*runner, str(CALIBRATION_SCRIPT), *direct])
    batches = [
        (object_jobs(args.objects), args.jobs[0]),
        (
            material_jobs(args.materials, material_chains(args.material_cmds)),
            args.jobs[1],
        ),
        (calibrations + room_job(rows, args.room, slot, slot_count), 1),
    ]
    for jobs, parallel in batches:
        commands = [[*runner, *job.command(root)] for job in jobs]
        with ThreadPoolExecutor(parallel) as pool:
            list(pool.map(subprocess.run, commands))
    results = [result(job.folder(root)) for jobs, _ in batches for job in jobs]
    report = root / f"usd_roundtrip_{slot}.json"
    report.write_text(json.dumps(results, indent=2))
    print(summary(results))
    return int(any(r["psnr"] is None for r in results))


def export_command(args: argparse.Namespace, folder: Path) -> list[str]:
    traced = ["-m", "coverage", "run", "--parallel-mode", "--rcfile=pyproject.toml"]
    python = [sys.executable, *(traced if os.environ.get("INFINIGEN_COVERAGE") else [])]
    if args.calibration:
        command = [str(CALIBRATION_SCRIPT), "export", args.calibration]
    else:
        command = [__file__, "export", *args.generators, "--seed", str(args.seed)]
        command += ["--loglevel", args.loglevel]
        command += ["--whole"] if args.whole else []
        command += ["--texture_res", str(args.texture_res)] if args.texture_res else []
    threads = ["--cpu_threads", str(args.cpu_threads)]
    return [*python, *command, *threads, "--output", str(folder)]


def export_main_object(objects: list, output_folder: Path, bake_settings: BakeSettings):
    return export_usd(
        objects=objects[:1],
        output_folder=output_folder,
        environment=False,
        target="usd_general",
        bake_settings=bake_settings,
    )


def in_place_of_main_object(scene_func: Callable, imported: list) -> Callable:
    def scene(rng):
        built = scene_func(rng=rng)
        return built._replace(all_objects=[*imported, *built.all_objects[1:]])

    return scene


def realized_meshes() -> list[pf.MeshObject]:
    instancers = [
        o
        for o in bpy.context.scene.objects
        if o.instance_type == "COLLECTION" and o.instance_collection is not None
    ]
    prototypes = {p for o in instancers for p in o.instance_collection.all_objects}
    if instancers:
        bpy.ops.object.select_all(action="DESELECT")
        for o in instancers:
            o.select_set(True)
        bpy.context.view_layer.objects.active = instancers[0]
        bpy.ops.object.duplicates_make_real()
    return [
        pf.MeshObject(o)
        for o in bpy.context.scene.objects
        if o.type == "MESH" and o not in prototypes
    ]


def imported_scene(objects: list) -> Callable:
    def scene(rng):
        del rng
        found = sorted(bpy.context.scene.objects, key=lambda o: o.name)
        return SimpleNamespace(
            all_objects=objects,
            cameras=[pf.CameraObject(o) for o in found if o.type == "CAMERA"],
            lights=[pf.LightObject(o) for o in found if o.type == "LIGHT"],
            environment=pf.World(bpy.context.scene.world),
        )

    return scene


def execute(args: argparse.Namespace, generators: list, parameters: dict) -> None:
    generate.execute_generators(
        output_folder=args.output,
        generators=generators,
        rng=np.random.default_rng(args.seed),
        pipeline_parameters=dict(
            output_folder=args.output,
            frame_start=0,
            frame_end=0,
            exporter_frame_start=0,
            exporter_frame_end=0,
            displacement_mode=DisplacementMode.DISPLACEMENT,
            camera_indices=[0],
            **parameters,
        ),
    )


def prepare_blender(args: argparse.Namespace) -> None:
    logging.basicConfig(level=args.loglevel)
    if args.cpu_threads > 0:
        bpy.context.scene.render.threads_mode = "FIXED"
        bpy.context.scene.render.threads = args.cpu_threads
    clear_default_scene()
    args.output.mkdir(parents=True, exist_ok=True)


def export(args: argparse.Namespace) -> int:
    prepare_blender(args)
    parameters = dict(bake_settings=BakeSettings(texture_res=args.texture_res))
    exporter = export_main_object
    if args.whole:
        defaults = generate.get_parser().parse_args(["-"])
        scene = bpy.context.scene
        scene.render.resolution_x, scene.render.resolution_y = defaults.resolution
        scene.frame_start, scene.frame_end = defaults.frames
        parameters.update(
            resolution=defaults.resolution,
            focal_length_mm=defaults.focal_length_mm,
            target="usd_general",
        )
        exporter = export_usd
    chain = generate._resolve_all_generators(args.generators)
    execute(args, [*chain, ("export_usd", "Exporter", exporter)], parameters)
    return 0


def imported_scene_step(args: argparse.Namespace, usd_file: Path) -> tuple[tuple, dict]:
    if args.as_is:
        bpy.context.scene.world = bpy.data.worlds.new("World")
    objects = import_usd(usd_file).all_objects
    if args.as_is:
        return ("usd_import", "Scene", imported_scene(realized_meshes())), {}
    if args.scene is None:
        return ("object_demo", "Scene", object_demo), dict(
            all_objects=realized_meshes()
        )
    scene_func, category = generate._resolve_generator(args.scene)
    return (args.scene, category, in_place_of_main_object(scene_func, objects)), {}


def render_back(args: argparse.Namespace, usd_file: Path) -> None:
    resolution = tuple(args.resolution)
    if args.calibration:
        empty_scene()
        import_usd(usd_file)
        render_calibration(args.output, resolution, args.samples, args.cpu_threads)
        return
    prepare_blender(args)
    context.globals.error_mode_material_normal_input = "ignore"
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = resolution
    step, parameters = imported_scene_step(args, usd_file)
    parameters.update(
        resolution=resolution,
        min_samples=32,
        max_samples=args.samples,
        samples_adaptive_threshold=0.02,
        export_passes=["rgb"],
        film_exposure=2.0,
        render_passes=[generate.resolve_pass_argument(ExportType("rgb"))],
        focal_length_mm=15,
    )
    execute(args, [step, ("render_cycles", "Exporter", render_cycles)], parameters)


def roundtrip(args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory() as exported:
        subprocess.run(export_command(args, Path(exported)), check=True)
        render_back(args, Path(exported) / "scene.usdc")
    scored = score(rgb_image(args.output), rgb_image(args.reference))
    (args.output / RESULT_FILE).write_text(json.dumps(scored, indent=2))
    unscored = scored["psnr"] is None
    print(
        f"USD round trip of {args.output.name} against {args.reference.name}:",
        scored,
        file=sys.stderr if unscored else sys.stdout,
    )
    return int(unscored)


def parse_args() -> argparse.Namespace:
    exported = argparse.ArgumentParser(add_help=False)
    exported.add_argument("generators", nargs="*", help="the check's chain")
    exported.add_argument("--output", type=Path, required=True)
    exported.add_argument("--seed", type=int, default=0)
    exported.add_argument("--cpu_threads", type=int, default=8)
    exported.add_argument("--loglevel", default="WARNING")
    exported.add_argument("--texture_res", type=int, help="default: by surface area")
    exported.add_argument(
        "--whole",
        action="store_true",
        help="export the whole scene with generate.py's defaults, as `infinigen CHAIN "
        "export_usd` does (default: the chain's main object alone)",
    )

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    modes = ap.add_subparsers(dest="mode", required=True)

    plan = modes.add_parser("run", help="every round trip of an integration run")
    plan.add_argument("output_path", type=Path)
    plan.add_argument("--runner", default=sys.executable, help="prefix of each command")
    plan.add_argument("--jobs", type=int, nargs=2, default=(1, 1), metavar="N")
    plan.add_argument("--slot", type=int, nargs=2, default=(0, 1), metavar="N")
    plan.add_argument("--objects", nargs="*", default=[])
    plan.add_argument("--materials", nargs="*", default=[])
    plan.add_argument("--material_cmds", default="", help="NAME<tab>CHAIN lines")
    plan.add_argument("--scene_cmds", default="", help="NAME\\x1fCHAIN\\x1fSEEDS lines")
    plan.add_argument("--room", default="room_diningroom_rand")

    one = modes.add_parser("roundtrip", parents=[exported], help="one asset")
    one.add_argument("--reference", type=Path, required=True)
    one.add_argument("-r", "--resolution", type=int, nargs=2, default=(320, 180))
    one.add_argument("-s", "--samples", type=int, default=128)
    how = one.add_mutually_exclusive_group()
    how.add_argument("--scene", help="render in this scene, in place of its object")
    how.add_argument("--as_is", action="store_true", help="render the import alone")
    how.add_argument("--calibration", choices=LIGHTINGS, help="the calibration scene")

    modes.add_parser("export", parents=[exported], help="the export alone")
    return ap.parse_args()


if __name__ == "__main__":
    with skip_teardown_on_exit():
        cli = parse_args()
        raise SystemExit(
            {"run": run, "roundtrip": roundtrip, "export": export}[cli.mode](cli)
        )
