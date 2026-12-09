# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

from __future__ import annotations

import math
from pathlib import Path
from typing import Protocol

import newton
import numpy as np
import warp as wp
from config import SimConfig
from pxr import Usd, UsdPhysics, Work
from scipy.spatial.transform import Rotation

ROBOT_BASE = "userProperties:infinigen_robot_base"
CONTACTS_PER_BODY = 16
_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


class Robot(Protocol):
    def add_to(self, builder: newton.ModelBuilder) -> None: ...


def robot_base(export_dir: str | Path) -> tuple[float, float, float, float]:
    """Read the export's robot base pose (x, y, z, yaw) in world coordinates (meters,
    radians), with z on the floor and yaw facing the work surface."""
    stage = Usd.Stage.Open(str(Path(export_dir) / "scene.usdc"))
    for prim in stage.Traverse():
        if prim.HasAttribute(ROBOT_BASE):
            x, y, z, yaw = (float(v) for v in prim.GetAttribute(ROBOT_BASE).Get())
            return x, y, z, yaw
    raise ValueError(
        f"{export_dir}: no prim has {ROBOT_BASE}; export an indoor_robotics scene"
    )


def _static_friction(stage: Usd.Stage, prim_path: str, cache: dict) -> float | None:
    prim = stage.GetPrimAtPath(prim_path)
    rel = prim.GetRelationship("material:binding:physics") if prim else None
    targets = rel.GetTargets() if rel else []
    if not targets:
        return None
    if targets[0] not in cache:
        material = UsdPhysics.MaterialAPI(stage.GetPrimAtPath(targets[0]))
        cache[targets[0]] = material.GetStaticFrictionAttr().Get() if material else None
    return cache[targets[0]]


def _builder(config: SimConfig) -> newton.ModelBuilder:
    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    shape = builder.default_shape_cfg
    shape.mu, shape.mu_torsional, shape.mu_rolling = config.friction
    shape.margin, shape.gap = config.margin, config.gap
    return builder


def _add_scene(builder: newton.ModelBuilder, export_dir: Path) -> None:
    if Usd.GetVersion() < (0, 26, 5) and Work.GetConcurrencyLimit() > 1:
        raise RuntimeError(
            "OpenUSD before 26.05 crashes parsing a rigid body's colliders on several "
            "threads: set PXR_WORK_THREAD_LIMIT=1 before Python starts "
            "or install usd-core >= 26.5"
        )
    stage = Usd.Stage.Open(str(export_dir / "scene.usdc"))
    builder.add_usd(
        stage,
        load_visual_shapes=False,
        load_static_visual_shapes=False,
        enable_self_collisions=False,
    )
    cache: dict = {}
    for shape in range(builder.shape_count):
        mu = _static_friction(stage, str(builder.shape_label[shape]), cache)
        if mu is not None:
            builder.shape_material_mu[shape] = float(mu)


def _fill(array: wp.array, rows: np.ndarray, value) -> None:
    values = array.numpy()
    values[rows] = value
    array.assign(values)


def _set_contact(model: newton.Model, shapes: np.ndarray, solref, solimp) -> None:
    # the solver derives solref from ke / kd unless the shape has one: set both
    timeconst, dampratio = solref
    _fill(model.shape_material_ke, shapes, 1.0 / (timeconst * dampratio) ** 2)
    _fill(model.shape_material_kd, shapes, 2.0 / timeconst)
    _fill(model.mujoco.solref, shapes, solref)
    _fill(model.mujoco.geom_solimp, shapes, solimp)


def _solver(model: newton.Model, config: SimConfig, free_bodies: int):
    grow = max(1.0, CONTACTS_PER_BODY * free_bodies / config.nconmax)
    return newton.solvers.SolverMuJoCo(
        model,
        use_mujoco_cpu=config.cpu,
        use_mujoco_contacts=True,
        enable_multiccd=config.multiccd,
        enable_sleeping=config.sleeping and not config.cpu,
        integrator=config.integrator,
        cone=config.cone,
        impratio=config.impratio,
        iterations=config.iterations,
        ls_iterations=config.ls_iterations,
        tolerance=config.tolerance,
        ls_tolerance=config.ls_tolerance,
        nconmax=math.ceil(grow * config.nconmax),
        njmax=math.ceil(grow * config.njmax),
    )


class World:
    """An export in Newton, stepped by its MuJoCo solver.

    Bodies are named by the last component of their prim path (the robot's by
    their MJCF name). `bodies` maps a name to its index along the body axis of
    `body_poses`, `labels` lists the full paths in that order, and `free_bodies`
    names the export's free bodies. Poses are (x, y, z, qw, qx, qy, qz). Every
    world holds the same scene; `model`, `solver`, `state`, and `control` are
    Newton's.
    """

    def __init__(
        self,
        export_dir: str | Path,
        config: SimConfig = SimConfig(),
        robot: Robot | None = None,
        nworld: int = 1,
    ):
        """Load the export, and optionally a robot, into Newton.

        Args:
            robot: anything with `add_to(builder)` that adds itself to the Newton
                ModelBuilder holding the scene.
            nworld: parallel copies (GPU only).
        """
        if config.cpu and nworld != 1:
            raise ValueError("MuJoCo on the CPU steps one world: use nworld=1")
        self.export_dir, self.config, self.nworld = Path(export_dir), config, nworld
        scene = _builder(config)
        _add_scene(scene, self.export_dir)
        scene_bodies, scene_shapes = scene.body_count, scene.shape_count
        if robot is not None:
            robot.add_to(scene)
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.replicate(scene, nworld)
        self.model = model = builder.finalize(device="cpu" if config.cpu else None)

        self._nbody = model.body_count // nworld
        self.labels = [str(label) for label in model.body_label[: self._nbody]]
        self.bodies = {lab.rsplit("/", 1)[-1]: i for i, lab in enumerate(self.labels)}
        self._free = self._free_joints(scene_bodies)
        self.free_bodies = list(self._free)
        self._shapes = tuple(
            a.numpy()
            for a in (
                model.shape_body,
                model.shape_type,
                model.shape_scale,
                model.shape_transform,
                model.shape_flags,
            )
        )
        per_world = np.arange(model.shape_count) % (model.shape_count // nworld)
        in_scene = per_world < scene_shapes
        _fill(model.mujoco.condim, in_scene, config.condim)
        _set_contact(model, in_scene, config.solref, config.solimp)
        _set_contact(model, ~in_scene, config.gripper.solref, config.gripper.solimp)
        _fill(model.mujoco.geom_priority, ~in_scene, config.gripper.priority)

        self.solver = _solver(model, config, len(self._free))
        self.state, self._next = model.state(), model.state()
        self.control = model.control()
        newton.eval_fk(model, self.state.joint_q, self.state.joint_qd, self.state)
        self._next.assign(self.state)
        self._graph = None
        if model.device.is_cuda:
            self._capture()

    def _free_joints(self, scene_bodies: int) -> dict[str, tuple[int, int]]:
        m = self.model
        kind, child = m.joint_type.numpy(), m.joint_child.numpy()
        q, qd = m.joint_q_start.numpy(), m.joint_qd_start.numpy()
        return {
            self.labels[child[j]].rsplit("/", 1)[-1]: (int(q[j]), int(qd[j]))
            for j in range(m.joint_count // self.nworld)
            if kind[j] == newton.JointType.FREE and child[j] < scene_bodies
        }

    def _substeps(self) -> None:
        for _ in range(self.config.substeps):
            # MuJoCo detects the contacts itself: none are passed in
            self.solver.step(
                self.state, self._next, self.control, None, self.config.timestep
            )
            self.state, self._next = self._next, self.state
            self.state.clear_forces()
        if self.config.substeps % 2:
            # a captured graph replays these arrays: end on the pair it started on
            self._next.assign(self.state)
            self.state, self._next = self._next, self.state

    def _capture(self) -> None:
        q, qd = self.state.joint_q.numpy(), self.state.joint_qd.numpy()
        self._substeps()  # kernels must compile outside the capture
        with wp.ScopedCapture() as capture:
            self._substeps()
        self._graph = capture.graph
        self._set_joints(q, qd)

    def _set_joints(self, q: np.ndarray, qd: np.ndarray) -> None:
        self.state.joint_q.assign(q.ravel())
        self.state.joint_qd.assign(qd.ravel())
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)
        self._next.assign(self.state)
        if self.solver.enable_sleeping:
            self.solver.reset(self.state, flags=newton.StateFlags.NONE)

    def step(self, n: int = 1) -> None:
        """Advance every world by n control steps (`config.control_dt` each)."""
        for _ in range(n):
            if self._graph is not None:
                wp.capture_launch(self._graph)
            else:
                self._substeps()

    def set_control(self, ctrl: np.ndarray) -> None:
        """Set MuJoCo's actuator controls: (nu,) for all worlds or (nworld, nu)."""
        target = self.control.mujoco.ctrl
        shape = (self.nworld, target.shape[0] // self.nworld)
        target.assign(np.broadcast_to(ctrl, shape).astype(np.float32).ravel())

    def body_poses(self) -> np.ndarray:
        """(nworld, body, 7) poses of all bodies."""
        q = self.state.body_q.numpy().astype(np.float64)
        return q[:, [0, 1, 2, 6, 3, 4, 5]].reshape(self.nworld, self._nbody, 7)

    def body_pose(self, name: str) -> np.ndarray:
        """(nworld, 7) pose of one body."""
        return self.body_poses()[:, self.bodies[name]]

    def set_body_pose(self, name: str, pose: np.ndarray) -> None:
        """Move a free body to `pose`, (7,) for all worlds or (nworld, 7), at rest."""
        start, dof = self._free[name]
        q = self.state.joint_q.numpy().reshape(self.nworld, -1)
        qd = self.state.joint_qd.numpy().reshape(self.nworld, -1)
        pose = np.broadcast_to(pose, (self.nworld, 7))
        q[:, start : start + 7] = pose[:, [0, 1, 2, 4, 5, 6, 3]]
        qd[:, dof : dof + 6] = 0.0
        self._set_joints(q, qd)

    def body_points(self, name: str, world: int = 0) -> np.ndarray:
        """(N, 3) world-frame vertices of a body's box and mesh colliders."""
        body = world * self._nbody + self.bodies[name]
        shape_body, kind, scale, local, flags = self._shapes
        pose = self.state.body_q.numpy()[body].astype(np.float64)
        to_world = Rotation.from_quat(pose[3:7])
        points = [np.zeros((0, 3))]
        collides = flags & int(newton.ShapeFlags.COLLIDE_SHAPES) != 0
        for s in np.nonzero((shape_body == body) & collides)[0]:
            if kind[s] == newton.GeoType.BOX:
                vertices = _CORNERS * scale[s]
            elif kind[s] in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH):
                vertices = np.asarray(self.model.shape_source[s].vertices) * scale[s]
            else:
                continue
            in_body = Rotation.from_quat(local[s][3:7]).apply(vertices) + local[s][:3]
            points.append(to_world.apply(in_body) + pose[:3])
        return np.concatenate(points)
