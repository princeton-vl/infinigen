# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan


import dataclasses
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path

import bpy

from infinigen2.exporters.render_error_check import CyclesDeviceError
from infinigen2.exporters.usd import bake

logger = logging.getLogger(__name__)


def _write_blend(jobs: list[bake.BakeJob], path: Path) -> None:
    scene = bpy.data.scenes.new("infinigen_bake")
    scene.cycles.seed = bpy.context.scene.cycles.seed
    try:
        for job in jobs:
            scene.collection.objects.link(job.obj)
        bpy.data.libraries.write(
            str(path), {scene}, path_remap="ABSOLUTE", fake_user=True
        )
    finally:
        bpy.data.scenes.remove(scene)


class Pool:
    def __init__(self, dest: Path, settings, workers: int, tmp: Path, rtx: bool):
        self.queue = Path(tempfile.mkdtemp(prefix="queue_", dir=tmp))
        device = bpy.context.scene.cycles.device
        prefs = bpy.context.preferences.addons["cycles"].preferences
        active = [(d.id, d.type) for d in prefs.devices if d.use]
        gpu_type = prefs.compute_device_type
        if device != "GPU":
            device_type = "CPU"
        elif gpu_type == "NONE" or not active:
            device_type = "BEST_AVAILABLE"
        else:
            device_type = gpu_type
        config = dict(
            dest=str(dest),
            settings=dataclasses.asdict(settings),
            rtx=rtx,
            device_type=device_type,
            devices=active,
        )
        (self.queue / "settings.json").write_text(json.dumps(config))
        self.jobs, self.procs = 0, []
        flags = {"-s": sys.flags.no_user_site, "-P": sys.flags.safe_path}
        cmd = [sys.executable, *(f for f, on in flags.items() if on)]
        try:
            for i in range(workers):
                self._start(i, cmd)
        except BaseException:
            self.abandon()
            raise

    def _start(self, i: int, cmd: list) -> None:
        log = open(self.queue / f"worker_{i}.log", "w")
        try:
            # Cycles caches large bakes' tiles in TMPDIR: the parent removes this one
            (self.queue / f"tmp_{i}").mkdir()
            env = {**os.environ, "TMPDIR": str(self.queue / f"tmp_{i}")}
            args = [str(self.queue), str(self.queue / f"result_{i}.json")]
            proc = subprocess.Popen(
                [*cmd, "-m", __name__, *args], stdout=log, stderr=log, env=env
            )
        except BaseException:
            log.close()
            raise
        self.procs.append((i, proc, log))

    def put(self, job: bake.BakeJob, blend: Path | None = None) -> Path:
        if blend is None:
            blend = self.queue / f"object_{self.jobs:06d}.blend"
            _write_blend([job], blend)
        spec = dict(
            blend=str(blend),
            name=job.obj.name,
            mats=[m.name for m in job.mats],
            need=job.need,
            res=job.res,
        )
        part = self.queue / f"job_{self.jobs:06d}.part"
        part.write_text(json.dumps(spec))
        part.replace(part.with_suffix(".json"))
        self.jobs += 1
        return blend

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.abandon()

    def finish(self) -> dict[str, bake.BakedObject]:
        (self.queue / "closed").write_text("")
        done = {}
        try:
            for worker in self.procs:
                done.update(self._collect(*worker))
        finally:
            self.abandon()
        return done

    def _collect(self, i: int, proc, log) -> dict[str, bake.BakedObject]:
        proc.wait()
        log.close()
        if proc.returncode != 0:
            tail = (self.queue / f"worker_{i}.log").read_text(errors="ignore")
            logger.warning(
                f"Bake worker {i} failed ({proc.returncode}):\n{tail[-1500:]}"
            )
        result = self.queue / f"result_{i}.json"
        if not result.exists():
            return {}
        baked = json.loads(result.read_text())
        return {name: bake.BakedObject.from_json(b) for name, b in baked.items()}

    def abandon(self) -> None:
        for _, proc, log in self.procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            log.close()


def _publish(pool: Pool, jobs: Iterable[bake.BakeJob]) -> list:
    return [(job, pool.put(job)) for job in jobs if job.need]


def _bake_again_alone(
    left: list, dest: Path, settings: bake.BakeSettings, tmp: Path, rtx: bool
) -> dict[str, bake.BakedObject]:
    with Pool(dest, settings, 1, tmp, rtx) as pool:
        for job, blend in left:
            pool.put(job, blend)
        return pool.finish()


def bake_in_workers(
    jobs: Iterable[bake.BakeJob],
    dest: Path,
    settings: bake.BakeSettings,
    workers: int,
    *,
    rtx: bool = False,
) -> dict[str, bake.BakedObject]:
    """Bake jobs in worker processes as the iterable yields them; returns what was
    baked by object name."""
    t0 = time.time()  # validate-ignore: test_determinism
    tmp = Path(tempfile.mkdtemp(prefix="infinigen_bake_"))
    try:
        with Pool(dest, settings, workers, tmp, rtx) as pool:
            published = _publish(pool, jobs)
            done = pool.finish()
        left = [(job, blend) for job, blend in published if job.obj.name not in done]
        if left and workers > 1:
            logger.warning(
                f"{len(left)} objects failed in {workers} bake processes (out of GPU "
                "memory?); baking them again in one"
            )
            done.update(_bake_again_alone(left, dest, settings, tmp, rtx))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    logger.info(
        f"Baked {len(done)} of {len(published)} objects in {workers} processes "
        f"in {time.time() - t0:.0f}s"  # validate-ignore: test_determinism
    )
    return done


def _orphaned(queue: Path, parent: int | None) -> bool:
    return (parent is not None and os.getppid() != parent) or not queue.is_dir()


def _claim(job: Path) -> bool:
    try:
        job.with_suffix(".claim").touch(exist_ok=False)
    except FileExistsError:
        return False
    return True


def _jobs(queue: Path, parent: int):
    index = 0
    while not _orphaned(queue, parent):
        closed = (queue / "closed").exists()
        job = queue / f"job_{index:06d}.json"
        if job.exists():
            index += 1
            if _claim(job):
                yield json.loads(job.read_text())
        elif closed:
            return
        else:
            time.sleep(0.1)


def _open(blend: str, settings, config) -> None:
    bpy.ops.wm.open_mainfile(filepath=blend)
    bake.configure_bake(settings, device_type=config["device_type"])
    if config["device_type"] != "CPU" and config["devices"]:
        active = {tuple(key) for key in config["devices"]}
        for device in bpy.context.preferences.addons["cycles"].preferences.devices:
            device.use = (device.id, device.type) in active


def _bake_job(spec: dict, dest: Path, settings, config) -> tuple | None:
    t0 = time.time()  # validate-ignore: test_determinism
    _open(spec["blend"], settings, config)
    obj = bpy.data.objects[spec["name"]]
    mats = tuple(bpy.data.materials[name] for name in spec["mats"])
    job = bake.BakeJob(obj, mats, tuple(spec["need"]), spec["res"])
    try:
        baked = bake.bake_textures(job, dest, settings, config["rtx"])
    except CyclesDeviceError as e:
        logger.warning(f"{obj.name}: {e}")
        for write in bake.take_pending():
            write.result()
        return None
    logger.info(
        f"Baked {obj.name} at {spec['res']} px in {time.time() - t0:.1f}s"  # validate-ignore: test_determinism
    )
    return obj.name, baked.to_json(), bake.take_pending()


def _written(pending: list, wait: bool) -> tuple[dict, list]:
    done, left = {}, []
    for name, files, writes in pending:
        if not wait and not all(w.done() for w in writes):
            left.append((name, files, writes))
            continue
        for w in writes:
            w.result()
        done[name] = files
    return done, left


def _save_result(result_file: Path, out: dict) -> None:
    part = result_file.with_name(result_file.name + ".part")
    part.write_text(json.dumps(out))
    part.replace(result_file)


def _run(queue: Path, result_file: Path) -> None:
    parent = os.getppid()
    shared = json.loads((queue / "settings.json").read_text())
    settings = bake.BakeSettings(**shared["settings"])
    dest, out, pending = Path(shared["dest"]), {}, []
    bake.ASYNC_SAVES = True
    for spec in _jobs(queue, parent):
        baked = _bake_job(spec, dest, settings, shared)
        if baked is None:
            continue
        done, pending = _written([*pending, baked], wait=False)
        out.update(done)
        _save_result(result_file, out)
    done, _ = _written(pending, wait=True)
    if _orphaned(queue, parent):
        logger.warning("The exporting process or its bake queue is gone: stopping")
        return
    out.update(done)
    _save_result(result_file, out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _run(Path(sys.argv[1]), Path(sys.argv[2]))
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # bpy can crash tearing itself down after the work is done
