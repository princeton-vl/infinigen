# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan

from dataclasses import dataclass

from infinigen2.exporters.usd.physical_materials import PhysicalMaterial


@dataclass(frozen=True)
class Decomposition:
    threshold: float
    max_hulls: int
    grid: int


@dataclass(frozen=True)
class PhysicsConfig:
    """Parameters for add_physics (in meters, kilograms, and seconds).

    Attributes:
        furniture_size: untagged objects larger than this are fixed furniture; smaller
            ones are free objects.
        wall_thickness: depth of the slab behind a building face.
        min_thickness: thinnest collider (MuJoCo refuses flat ones).
        hull_vertices: maximum vertices of a convex piece.
        mount_gap: how far below a free object its support may be.
        depenetrate_max: the furthest a free object is moved out of fixed colliders;
            past this it is fixed instead.
        concave_fill: a furniture part is decomposed when its volume over its hull's
            volume is below this.
        convex_fill: an object is a single hull when its volume over its hull's volume
            is above this.
        object_decomposition: convex decomposition settings for objects.
        furniture_decomposition: convex decomposition settings for furniture parts.
        decompose_faces: meshes are decimated to this many faces before decomposition.
        decompose_timeout: time allowed per mesh.
        min_mass: lightest body.
        min_inertia: smallest principal moment, as a fraction of the largest.
        material: material of a mesh when export_usd was given no physical_material
            for it.
    """

    furniture_size: float = 0.5
    wall_thickness: float = 0.1
    min_thickness: float = 0.003
    hull_vertices: int = 64
    mount_gap: float = 0.02
    depenetrate_max: float = 0.05
    concave_fill: float = 0.5
    convex_fill: float = 0.9
    object_decomposition: Decomposition = Decomposition(0.08, 32, 64)
    furniture_decomposition: Decomposition = Decomposition(0.03, 64, 128)
    decompose_faces: int = 20000
    decompose_timeout: float = 300.0
    min_mass: float = 0.001
    min_inertia: float = 1e-3
    material: PhysicalMaterial = PhysicalMaterial(1000.0, 0.5, 0.4, 0.003)
