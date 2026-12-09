# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import newton
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

MENAGERIE_ENV = "INFINIGEN_SIM_MENAGERIE"
PEDESTAL_HALF = 0.12
GRIP_FORCE = 40.0
GRIP_KP, GRIP_KV = 10000.0, 100.0
GRIPPER_CTRL = 255.0


def menagerie_dir() -> Path:
    path = os.environ.get(MENAGERIE_ENV)
    if not path or not Path(path).is_dir():
        raise FileNotFoundError(
            "MuJoCo Menagerie not found. Clone it and point to it:\n"
            "  git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie\n"
            f"  export {MENAGERIE_ENV}=/path/to/mujoco_menagerie"
        )
    return Path(path)


class Panda:
    home_q = np.array([0.0, -0.7853, 0.0, -2.35619, 0.0, 1.57079, 0.7853])
    tcp_offset = np.array([0.0, 0.0, 0.1034])
    finger_open = 0.04
    finger_speed = 0.05
    max_width = 0.064
    hand_box = (0.21, 0.07, 0.035)
    pad_half = 0.009
    payload = 1.0

    def __init__(self, base: tuple[float, float, float, float], height: float):
        x, y, z, yaw = base
        self.height = height
        self.position = np.array([x, y, z + height])
        self.rotation = Rotation.from_euler("z", yaw)
        xml = menagerie_dir() / "franka_emika_panda" / "panda.xml"
        spec = mujoco.MjSpec.from_file(str(xml))
        spec.meshdir = str(xml.parent / spec.meshdir)
        for key in list(spec.keys):
            spec.delete(key)
        for body in spec.bodies[1:]:
            body.gravcomp = 1.0
        grip = spec.actuator("actuator8")
        gain = GRIP_KP * self.finger_open / GRIPPER_CTRL
        grip.gainprm[0], grip.biasprm[:3] = gain, (0.0, -GRIP_KP, -GRIP_KV)
        grip.forcerange = [-GRIP_FORCE, GRIP_FORCE]
        self.model = spec.compile()
        self.xml = spec.to_xml()

    def pedestal(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        half = np.array([PEDESTAL_HALF, PEDESTAL_HALF, self.height / 2])
        centre = self.position - (0.0, 0.0, self.height / 2)
        return centre, self.rotation.as_quat(scalar_first=True), half

    def add_to(self, builder: newton.ModelBuilder) -> None:
        first_body, first_q = builder.body_count, builder.joint_coord_count
        turn = wp.quat(*self.rotation.as_quat())
        centre, _, half = self.pedestal()
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(centre, turn),
            hx=half[0],
            hy=half[1],
            hz=half[2],
        )
        scene_shapes = builder.default_shape_cfg
        builder.default_shape_cfg = scene_shapes.copy()
        # geoms without explicit friction should get MuJoCo's default (1.0), not the scene's
        builder.default_shape_cfg.mu = 1.0
        builder.add_mjcf(
            self.xml,
            xform=wp.transform(self.position, turn),
            floating=False,
            ctrl_direct=True,
            parse_visuals=False,
            visual_classes=(r".*visual",),
            collider_classes=(r".*collision",),
            enable_self_collisions=False,
        )
        builder.default_shape_cfg = scene_shapes
        meshes = [
            s
            for s in range(builder.shape_count)
            if builder.shape_body[s] >= first_body
            and builder.shape_type[s] == newton.GeoType.MESH
            and builder.shape_flags[s] & int(newton.ShapeFlags.COLLIDE_SHAPES)
        ]
        builder.approximate_meshes(
            "convex_hull", shape_indices=meshes, raise_on_failure=True
        )
        start = [*self.home_q, self.finger_open, self.finger_open]
        builder.joint_q[first_q : first_q + len(start)] = start

    def ctrl(self, arm_q: np.ndarray, gripper: float) -> np.ndarray:
        # ctrl_direct keeps the MJCF's actuators, in the MJCF's order
        return np.append(arm_q, GRIPPER_CTRL * (1.0 - np.clip(gripper, 0.0, 1.0)))

    def hand_rotation(self, close_dir: np.ndarray, approach: np.ndarray) -> np.ndarray:
        z = approach / np.linalg.norm(approach)
        c = close_dir - z * (close_dir @ z)
        c /= np.linalg.norm(c)
        return np.stack([np.cross(c, z), c, z], 1)


class IK:
    def __init__(self, robot: Panda):
        self.robot, self.m = robot, robot.model
        self.d = mujoco.MjData(self.m)
        self.body = self.m.body("hand").id
        joints = [self.m.joint(f"joint{i}").id for i in range(1, 8)]
        self.qadr, self.dadr = self.m.jnt_qposadr[joints], self.m.jnt_dofadr[joints]
        self.lo = self.m.jnt_range[joints, 0] + 0.02
        self.hi = self.m.jnt_range[joints, 1] - 0.02

    def _fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.xpos[self.body].copy(), self.d.xmat[self.body].reshape(3, 3)

    def solve(
        self, p_tcp: np.ndarray, R: np.ndarray, q0: np.ndarray, restarts: int = 4
    ):
        to_base = self.robot.rotation.inv()
        p = to_base.apply(p_tcp - R @ self.robot.tcp_offset - self.robot.position)
        R = to_base.as_matrix() @ R
        rng = np.random.default_rng(0)
        for k in range(restarts + 1):
            seed = q0 if k == 0 else q0 + rng.normal(0, 0.4, len(q0))
            q = self._descend(p, R, np.clip(seed, self.lo, self.hi))
            if q is not None:
                return q
        return None

    def _descend(self, p, R, q, iters: int = 150, tol=(1e-3, 1e-2)):
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(iters):
            x, Rx = self._fk(q)
            ep = p - x
            er = Rotation.from_matrix(R @ Rx.T).as_rotvec()
            if np.linalg.norm(ep) < tol[0] and np.linalg.norm(er) < tol[1]:
                return q
            mujoco.mj_jacBody(self.m, self.d, jp, jr, self.body)
            J = np.vstack([jp[:, self.dadr], jr[:, self.dadr]])
            e = np.concatenate([ep, 0.5 * er])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        return None
