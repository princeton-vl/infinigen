# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan

import importlib.util
import logging
import pickle
import subprocess
import sys
import tempfile
import time
from dataclasses import astuple, dataclass
from pathlib import Path

import numpy as np
import trimesh

from . import _worker
from .config import Decomposition, PhysicsConfig
from .shapes import Hull

logger = logging.getLogger(__name__)

BACKENDS = ("cuacd", "coacd")


@dataclass(frozen=True)
class Job:
    mesh: trimesh.Trimesh
    params: Decomposition


def _wait(process: subprocess.Popen, folder: Path, done: int, timeout: float) -> int:
    end = time.monotonic() + timeout  # validate-ignore: test_determinism
    while process.poll() is None:
        time.sleep(0.1)
        if (folder / f"{done}.out").exists():
            done += 1
            end = time.monotonic() + timeout  # validate-ignore: test_determinism
        elif time.monotonic() > end:  # validate-ignore: test_determinism
            break
    while (folder / f"{done}.out").exists():
        done += 1
    return done


def _batch(
    backend: str, folder: Path, jobs: list[Job], start: int, config: PhysicsConfig
) -> int:
    batch = [
        tuple(
            _worker.Job(
                i,
                np.asarray(job.mesh.vertices),
                np.asarray(job.mesh.faces),
                *astuple(job.params),
                config.decompose_faces,
            )
        )
        for i, job in enumerate(jobs)
        if i >= start
    ]
    (folder / "jobs.pkl").write_bytes(pickle.dumps(batch))
    # -P: the script folder must not shadow the modules the worker imports
    command = [sys.executable, "-P", _worker.__file__, backend, str(folder)]
    with subprocess.Popen(command) as process:
        try:
            return _wait(process, folder, start, config.decompose_timeout)
        finally:
            if process.poll() is None:
                process.kill()


def _run(
    backend: str, jobs: list[Job], config: PhysicsConfig
) -> list[list[Hull] | None]:
    out: list[list[Hull] | None] = [None] * len(jobs)
    start = 0
    with tempfile.TemporaryDirectory(prefix=f"{backend}_") as tmp:
        folder = Path(tmp)
        while start < len(jobs):
            done = _batch(backend, folder, jobs, start, config)
            for i in range(start, done):
                pieces = pickle.loads((folder / f"{i}.out").read_bytes())
                out[i] = [Hull(v, f) for v, f in pieces]
            if done < len(jobs) and not (folder / "ready").exists():
                break
            (folder / "ready").unlink(missing_ok=True)
            start = done + 1
    return out


def _installed(backend: str) -> bool:
    # without importing it here: cuacd sets up CUDA, which only its process may do
    return importlib.util.find_spec(backend) is not None


def decompose(jobs: list[Job], config: PhysicsConfig) -> list[list[Hull] | None]:
    out: list[list[Hull] | None] = [None] * len(jobs)
    todo = list(range(len(jobs)))
    for backend in BACKENDS:
        if todo and _installed(backend):
            found = _run(backend, [jobs[i] for i in todo], config)
            for i, hulls in zip(todo, found, strict=True):
                out[i] = hulls
            todo = [i for i in todo if out[i] is None]
        if todo and backend == BACKENDS[0]:
            logger.warning(
                f"cuacd (it needs an NVIDIA GPU) left {len(todo)} of {len(jobs)} "
                "meshes: decomposing them with CoACD"
            )
    if todo:
        logger.warning(
            f"{len(todo)} meshes were not decomposed (pip install cuacd coacd): "
            "they get one hull per part"
        )
    return out
