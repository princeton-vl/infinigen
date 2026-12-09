# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class GripperContact:
    """Contact parameters of the robot's collision shapes (MuJoCo's solref, solimp
    and priority)."""

    solref: tuple[float, float] = (0.004, 1.0)
    solimp: tuple[float, float, float, float, float] = (0.95, 0.99, 0.001, 0.5, 2.0)
    # priority keeps the held object's softer contact from being mixed in
    priority: int = 1


@dataclass(frozen=True)
class SimConfig:
    """MuJoCo simulation settings for a World.

    One `World.step` advances `substeps` steps of `timestep` seconds. `friction` is
    (sliding, torsional, rolling); a collider bound to a physics material in the
    export slides with that material's static friction instead. `sleeping` needs
    the GPU and is ignored with `cpu`. `nconmax` and `njmax` are the contact and
    constraint capacities per world; a World raises them for scenes with many free
    bodies. `cpu` steps one world with MuJoCo's C implementation instead of MuJoCo
    Warp.
    """

    timestep: float = 0.002
    substeps: int = 25
    integrator: Literal["euler", "rk4", "implicit", "implicitfast"] = "implicitfast"
    cone: Literal["pyramidal", "elliptic"] = "elliptic"
    impratio: float = 100.0
    iterations: int = 50
    ls_iterations: int = 50
    tolerance: float = 1e-8
    ls_tolerance: float = 0.01
    multiccd: bool = True
    sleeping: bool = True
    friction: tuple[float, float, float] = (0.5, 0.005, 0.0001)
    condim: int = 4
    solref: tuple[float, float] = (0.01, 1.0)
    solimp: tuple[float, float, float, float, float] = (0.95, 0.99, 0.001, 0.5, 2.0)
    margin: float = 0.0
    gap: float = 0.0
    nconmax: int = 512
    njmax: int = 2048
    gripper: GripperContact = GripperContact()
    cpu: bool = False

    @property
    def control_dt(self) -> float:
        """Seconds simulated by one `World.step`."""
        return self.timestep * self.substeps
