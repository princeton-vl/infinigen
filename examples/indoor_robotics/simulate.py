# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

"""A scripted pick and place in an exported scene: a Franka Panda at the export's
robot base moves a small object into the widest hollow object within reach."""

from __future__ import annotations

import argparse
import contextlib
import json
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import robot_usd
import warp as wp
from config import SimConfig
from panda import IK, Panda
from pxr import Usd, UsdGeom, UsdPhysics
from rtx_render import Renderer
from world import World, robot_base

CLEAR = 0.006
PRE = 0.12
LIFT = 0.18
RELEASE = 0.03
HOLLOW = 0.02
REACH = 0.8
SETTLE_S = 1.0
CAMERA = "camera_table_0"
UP = np.array([0.0, 0.0, 1.0])

Plan = list[tuple[np.ndarray, float]]


@dataclass
class Grasp:
    p: np.ndarray
    R: np.ndarray


def hand_clear(
    robot: Panda, grasp: Grasp, obstacles: np.ndarray, margin: float = 0.005
) -> bool:
    local = (obstacles - grasp.p) @ grasp.R
    across, along, above = np.abs(local[:, 0]), np.abs(local[:, 1]), -local[:, 2]
    width, depth, gap = robot.hand_box
    fingers = (
        (along < robot.finger_open + 0.015 + margin)
        & (across < 0.012 + margin)
        & (above > -robot.pad_half - margin)
    )
    body = (
        (along < width / 2 + margin)
        & (across < depth / 2 + margin)
        & (above > gap - margin)
    )
    return not (fingers | body).any()


def cavity(pts: np.ndarray) -> float:
    r = np.linalg.norm(pts[:, :2] - pts[:, :2].mean(0), axis=1)
    inner = pts[r < 0.4 * r.max()]
    return float(pts[:, 2].max() - inner[:, 2].max()) if len(inner) >= 3 else 0.0


def grasp_candidates(
    robot: Panda, pts: np.ndarray, obstacles: np.ndarray
) -> list[Grasp]:
    lo, hi = pts.min(0), pts.max(0)
    h, floor = hi[2] - lo[2], lo[2] + robot.pad_half + CLEAR
    zg = max(hi[2] - min(0.03, 0.5 * h), floor)
    if zg > hi[2] - 0.005:
        return []
    band = pts[pts[:, 2] > zg - robot.pad_half]
    band = band if len(band) >= 4 else pts
    c = band[:, :2].mean(0)
    tops = []
    for th in np.linspace(0, np.pi, 12, endpoint=False):
        d = np.array([np.cos(th), np.sin(th)])
        proj = band[:, :2] @ d
        width = proj.max() - proj.min()
        if width < robot.max_width:
            mid = c + d * ((proj.max() + proj.min()) / 2 - c @ d)
            R = robot.hand_rotation(np.array([*d, 0.0]), -UP)
            tops.append((width, Grasp(np.array([*mid, zg]), R)))
    tops.sort(key=lambda t: t[0])
    grasps = [g for _, g in tops]
    r = band[:, :2] - c
    rad = np.linalg.norm(r, axis=1)
    if cavity(pts) > HOLLOW and rad.max() > robot.max_width / 2:
        zr = max(hi[2] - min(0.02, 0.4 * h), floor)
        for ph in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            d = np.array([np.cos(ph), np.sin(ph)])
            rim = r[(r @ d) > 0.9 * rad] @ d
            if len(rim):
                p = np.array([*(c + d * (rim.max() - 0.008)), zr])
                grasps.append(Grasp(p, robot.hand_rotation(np.array([*d, 0.0]), -UP)))
    return [g for g in grasps if hand_clear(robot, g, obstacles)]


class Planner:
    def __init__(self, robot: Panda, control_dt: float):
        self.robot, self.dt, self.ik = robot, control_dt, IK(robot)

    def _steps(self, seconds: float) -> int:
        return max(1, round(seconds / self.dt))

    def _ramp(self, seconds: float) -> np.ndarray:
        t = np.arange(1, self._steps(seconds) + 1) / self._steps(seconds)
        return t * t * (3 - 2 * t)

    def _joint(self, q0, q1, seconds: float, g: float) -> Plan:
        return [(q0 + (q1 - q0) * s, g) for s in self._ramp(seconds)]

    def _line(self, q, p0, p1, R, seconds: float, g: float) -> Plan | None:
        out = []
        for s in self._ramp(seconds):
            q = self.ik.solve(p0 + (p1 - p0) * s, R, q)
            if q is None:
                return None
            out.append((q, g))
        return out

    def _grip(self, q, g0: float, g1: float, hold: float) -> Plan:
        travel = abs(g1 - g0) * self.robot.finger_open
        n = self._steps(travel / self.robot.finger_speed)
        ramp = [(q, g0 + (g1 - g0) * (i + 1) / n) for i in range(n)]
        return ramp + [(q, g1)] * self._steps(hold)

    def pick(self, grasp: Grasp) -> Plan | None:
        p, R, q_start = grasp.p, grasp.R, self.robot.home_q
        q_pre = self.ik.solve(p + PRE * UP, R, q_start)
        if q_pre is None:
            return None
        down = self._line(q_pre, p + PRE * UP, p, R, 1.2, 0.0)
        if down is None:
            return None
        q_grasp = down[-1][0]
        up = self._line(q_grasp, p, p + LIFT * UP, R, 1.5, 1.0)
        if up is None:
            return None
        plan = self._joint(q_start, q_pre, 2.0, 0.0) + down
        plan += self._grip(q_grasp, 0.0, 1.0, 0.4) + up
        return plan + [(up[-1][0], 1.0)] * self._steps(0.5)

    def place(
        self, plan: Plan, grasp: Grasp, target: np.ndarray, bottom_z: float
    ) -> Plan | None:
        p, R = grasp.p, grasp.R
        lifted = p + LIFT * UP
        release = target + (RELEASE + p[2] - bottom_z) * UP
        above = np.array([*target[:2], max(release[2] + 0.08, lifted[2])])
        plan, q = list(plan), plan[-1][0]
        for p0, p1, seconds in ((lifted, above, 2.0), (above, release, 1.0)):
            leg = self._line(q, p0, p1, R, seconds, 1.0)
            if leg is None:
                return None
            plan += leg
            q = leg[-1][0]
        plan += self._grip(q, 1.0, 0.0, 0.2)
        leg = self._line(q, release, release + PRE * UP, R, 1.0, 0.0)
        return None if leg is None else plan + leg

    def pick_place(
        self, grasps: list[Grasp], target: np.ndarray, bottom_z: float
    ) -> Plan | None:
        for grasp in grasps[:24]:
            plan = self.pick(grasp)
            plan = None if plan is None else self.place(plan, grasp, target, bottom_z)
            if plan is not None:
                return plan
        return None


def mount_height(export_dir: Path, base: tuple[float, float, float, float]) -> float:
    stage = Usd.Stage.Open(str(export_dir / "scene.usdc"))
    boxes = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    bottoms = []
    for prim in stage.GetDefaultPrim().GetChildren():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            box = boxes.ComputeWorldBound(prim).ComputeAlignedRange()
            centre = np.array(box.GetMidpoint())
            if np.hypot(*(centre[:2] - base[:2])) < REACH:
                bottoms.append(box.GetMin()[2])
    if not bottoms:
        raise ValueError(f"{export_dir}: no free object within {REACH} m of the robot")
    return float(np.median(bottoms)) - base[2]


def find_plan(world: World, robot: Panda) -> tuple[str, str, Plan] | None:
    points = {name: world.body_points(name) for name in world.free_bodies}
    points = {name: p for name, p in points.items() if len(p)}
    mass = world.model.body_mass.numpy()
    near = {
        name: float(np.hypot(*(p[:, :2].mean(0) - robot.position[:2])))
        for name, p in points.items()
    }
    hollow = [n for n in near if near[n] < REACH and cavity(points[n]) > HOLLOW]
    if not hollow:
        return None
    target = max(hollow, key=lambda n: np.ptp(points[n][:, :2], axis=0).min())
    centre = np.array([*points[target][:, :2].mean(0), points[target][:, 2].max()])
    planner = Planner(robot, world.config.control_dt)
    for name in sorted(near, key=near.get):
        if name == target or mass[world.bodies[name]] > robot.payload:
            continue
        others = np.concatenate([p for n, p in points.items() if n != name])
        grasps = grasp_candidates(robot, points[name], others)
        plan = planner.pick_place(grasps, centre, points[name][:, 2].min())
        if plan is not None:
            return name, target, plan
    return None


def in_container(world: World, name: str, target: str) -> np.ndarray:
    points = world.body_points(target)
    moved = world.body_pose(target)[:, :3] - world.body_pose(target)[0, :3]
    centre = points[:, :2].mean(0)
    radius = np.linalg.norm(points[:, :2] - centre, axis=1).max()
    p = world.body_pose(name)[:, :3] - moved
    over = np.linalg.norm(p[:, :2] - centre, axis=1) < radius
    low, high = points[:, 2].min(), points[:, 2].max() + 0.05
    return over & (low <= p[:, 2]) & (p[:, 2] < high)


@contextlib.contextmanager
def filming(
    world: World, robot: Panda, size: tuple[int, int]
) -> Iterator[Callable[[], np.ndarray]]:
    with tempfile.TemporaryDirectory(prefix="indoor_robotics_") as folder:
        visuals = Path(folder) / "panda.usdc"
        prims = robot_usd.write(robot.model, visuals, robot.pedestal())
        free = {world.labels[world.bodies[n]]: n for n in world.free_bodies}
        moving = [world.bodies[n] for n in (*free.values(), *prims.values())]
        with Renderer(
            world.export_dir,
            [CAMERA],
            moving=[*free, *prims],
            layers=[visuals],
            resolution=size,
            dt=world.config.control_dt,
        ) as renderer:
            yield lambda: renderer.render(world.body_poses()[0, moving])[CAMERA]


def write_video(path: Path, frames: list[np.ndarray], fps: int) -> None:
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=fps, macro_block_size=1, quality=8) as writer:
        for frame in frames:
            writer.append_data(frame)


def execute(
    world: World, robot: Panda, plan: Plan, shoot: Callable[[], np.ndarray] | None
) -> tuple[list[np.ndarray], float]:
    frames, sim_s = [], 0.0
    for q, g in plan:
        t0 = time.perf_counter()
        world.set_control(robot.ctrl(q, g))
        world.step()
        wp.synchronize()
        sim_s += time.perf_counter() - t0
        if shoot is not None:
            frames.append(shoot())
    return frames, sim_s


def run(
    export_dir: str | Path,
    config: SimConfig = SimConfig(),
    nworld: int = 1,
    video: str | Path | None = None,
    size: tuple[int, int] = (960, 540),
) -> dict:
    export_dir = Path(export_dir)
    base = robot_base(export_dir)
    robot = Panda(base, mount_height(export_dir, base))
    t0 = time.perf_counter()
    world = World(export_dir, config, robot, nworld)
    result = dict(export=str(export_dir), nworld=nworld, cpu=config.cpu)
    result["build_s"] = round(time.perf_counter() - t0, 2)
    world.set_control(robot.ctrl(robot.home_q, 0.0))
    settle = round(SETTLE_S / config.control_dt)
    world.step(settle)
    found = find_plan(world, robot)
    result.update(planned=found is not None, success=False)
    if found is None:
        return result
    name, target, plan = found
    plan += [plan[-1]] * settle
    with contextlib.ExitStack() as stack:
        shoot = stack.enter_context(filming(world, robot, size)) if video else None
        t0 = time.perf_counter()
        frames, sim_s = execute(world, robot, plan, shoot)
        total_s = time.perf_counter() - t0
    done = in_container(world, name, target)
    steps = len(plan) * nworld
    result.update(
        pick=name,
        place=target,
        success=bool(done.all()),
        success_rate=float(done.mean()),
        physics_sps=round(steps * config.substeps / sim_s, 1),
        realtime_factor=round(steps * config.control_dt / sim_s, 2),
    )
    if video:
        write_video(Path(video), frames, fps=round(1 / config.control_dt))
        result.update(video=str(video), frame_s=round((total_s - sim_s) / len(plan), 3))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("export_dir", type=Path)
    ap.add_argument("--cpu", action="store_true", help="MuJoCo on the CPU")
    ap.add_argument("--nworld", type=int, default=1, help="parallel worlds (GPU)")
    ap.add_argument("--video", type=Path, help="render with OVRTX to this file")
    ap.add_argument("--size", type=int, nargs=2, default=(960, 540))
    args = ap.parse_args()
    config = SimConfig(cpu=args.cpu)
    result = run(args.export_dir, config, args.nworld, args.video, tuple(args.size))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
