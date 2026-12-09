# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan


from dataclasses import dataclass

PROP = "infinigen_physical_material"
ROLE_PROP = "infinigen_physics_role"


@dataclass(frozen=True)
class PhysicalMaterial:
    """Density (kg/m3), friction coefficients, and shell wall thickness (m) used to
    compute mass for non-watertight meshes."""

    density: float
    static_friction: float
    dynamic_friction: float
    thickness: float
