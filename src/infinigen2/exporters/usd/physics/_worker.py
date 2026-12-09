# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan

import pickle
import sys
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np


class Job(NamedTuple):
    index: int
    vertices: np.ndarray
    faces: np.ndarray
    threshold: float
    max_hulls: int
    grid: int
    max_faces: int


Pieces = list[tuple[np.ndarray, np.ndarray]]


def _decimated(
    vertices: np.ndarray, faces: np.ndarray, max_faces: int
) -> tuple[np.ndarray, np.ndarray]:
    if len(faces) <= max_faces:
        return vertices, faces
    try:
        import fast_simplification
        import trimesh
    except ImportError:
        return vertices, faces
    v, f = fast_simplification.simplify(vertices, faces, 1 - max_faces / len(faces))
    mesh = trimesh.Trimesh(v, f, process=True)
    return np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int32)


def _cuacd(ctx, job: Job) -> Pieces:
    v, t = np.asarray(job.vertices, np.float32), np.asarray(job.faces, np.int32)
    remesh = ctx.check_mesh(v, t)["needs_remesh"]
    if not remesh and len(t) > job.max_faces:
        v, t = _decimated(v, t, job.max_faces)
        remesh = ctx.check_mesh(v, t)["needs_remesh"]
    if remesh:
        v, t = ctx.preprocess(v, t, resolution=job.grid)
    lo, hi = v.min(0), v.max(0)
    center, scale = (lo + hi) / 2, max(float((hi - lo).max()) / 2, 1e-9)
    parts = ctx.lookahead_decompose(
        ((v - center) / scale).astype(np.float32),
        t,
        threshold=job.threshold,
        width=30,
        n_concave_edges=16,
        decompose_components=True,
        merge_hulls=True,
    )
    return [(hv * scale + center, ht) for _, _, hv, ht in parts]


def _coacd(coacd, job: Job) -> Pieces:
    v, t = _decimated(job.vertices, job.faces, job.max_faces)
    parts = coacd.run_coacd(
        coacd.Mesh(v, t),
        threshold=job.threshold,
        max_convex_hull=job.max_hulls,
        preprocess_mode="auto",
        seed=0,
    )
    return [(np.asarray(v), np.asarray(t)) for v, t in parts]


def _serve(folder: Path, jobs: list[Job], run: Callable[[Job], Pieces]) -> None:
    (folder / "ready").touch()
    for job in jobs:
        file = folder / f"{job.index}.part"
        file.write_bytes(pickle.dumps(run(job)))
        file.replace(file.with_suffix(".out"))


def main() -> None:
    backend, folder = sys.argv[1], Path(sys.argv[2])
    jobs = [Job(*job) for job in pickle.loads((folder / "jobs.pkl").read_bytes())]
    if backend == "cuacd":
        import cuacd

        with cuacd.Context() as ctx:
            _serve(folder, jobs, lambda job: _cuacd(ctx, job))
    else:
        import coacd

        coacd.set_log_level("error")
        _serve(folder, jobs, lambda job: _coacd(coacd, job))


if __name__ == "__main__":
    main()
