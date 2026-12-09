# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan


from __future__ import annotations

import contextlib
import logging
import math
import re
import warnings
from typing import NamedTuple

import bpy
import numpy as np
import procfunc as pf
import trimesh
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from infinigen2.objects import boulder, bowl, plant_pot, random_primitives, table, vase
from infinigen2.scenes.placement import collision as ccol
from infinigen2.scenes.room.room import (
    RoomResult,
    room_bathroom_rand,
    room_bedroom_rand,
    room_diningroom_rand,
    room_kitchen_rand,
    room_livingroom_rand,
    room_unfurnished_rand,
)
from infinigen2.scenes.setup_utils import BareMeshResult, MeshResult, retry_place

logger = logging.getLogger(__name__)

__all__ = [
    "pick_place_bathroom_rand",
    "pick_place_bedroom_rand",
    "pick_place_diningroom_rand",
    "pick_place_kitchen_rand",
    "pick_place_livingroom_rand",
    "pick_place_room_rand",
    "pick_place_tabletop_rand",
]

TABLE_CLEARANCE = 0.75
EDGE_MARGIN = 0.03
GRASP_WIDTH = 0.06
REST_TIP = math.radians(15)
_UNGRASPABLE = ("circle_rand", "grid_rand", "plane_rand", "wireframe", "screw_spiral")

STATION_SIDE = 0.6
_STATION_RADIUS = STATION_SIDE / math.sqrt(2)
STATION_HEIGHT = 1.5
STATION_FLOOR_CLEAR = 0.04
REACH = 0.78
SURFACE_HEIGHT = (0.3, 1.0)
SURFACE_AREA = 0.12
HEADROOM = 0.6
SPOT = 0.04
HAND_MARGIN = 0.04
SEAT = 0.002
OBJECT_SPOTS = 20
ROBOT_BASE_PROP = "infinigen_robot_base"
_NOT_A_WORKTOP = re.compile(r"(mattress|bathtub|toilet|sofa|cushion|tv_)")
_SEAT = re.compile(r"(chair|stool|ottoman|bench)")


def _room_dimensions_rand(rng: pf.RNG) -> pf.Vector:
    return pf.Vector(
        (
            pf.random.uniform(rng, 3.4, 5.2),
            pf.random.uniform(rng, 3.4, 5.2),
            pf.random.uniform(rng, 2.4, 3.0),
        )
    )


def _table_rectangular_rand(rng: pf.RNG) -> table.TableResult:
    rng_dims, rng_table = rng.spawn(2)
    dimensions = (
        pf.random.uniform(rng_dims, 0.7, 1.0),
        pf.random.uniform(rng_dims, 1.0, 1.8),
        pf.random.uniform(rng_dims, 0.68, 0.78),
    )
    return table.table_dining_rand(rng_table, dimensions=dimensions)


def _table_circular_rand(rng: pf.RNG) -> table.TableResult:
    rng_diameter, rng_table = rng.spawn(2)
    diameter = pf.random.uniform(rng_diameter, 0.9, 1.3)
    return table.table_dining_circular_rand(rng_table, diameter=diameter)


_TABLES = [
    (_table_rectangular_rand, 3.0),
    (_table_circular_rand, 1.5),
    (table.table_side_rand, 1.0),
    (table.table_coffee_rand, 1.0),
]


_DISC = np.array(
    [[0.0, 0.0]] + [[math.cos(a), math.sin(a)] for a in np.arange(8) * math.pi / 4]
)


def _in_triangles(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    inside = np.ones((len(points), len(triangles)), dtype=bool)
    for i in range(3):
        a, b = triangles[:, i], triangles[:, (i + 1) % 3]
        edge = b - a
        length = np.maximum(np.linalg.norm(edge, axis=1), 1e-12)
        to_point = points[:, None] - a[None]
        side = (edge[:, 0] * to_point[..., 1] - edge[:, 1] * to_point[..., 0]) / length
        inside &= side >= -1e-4
    return inside.any(axis=1)


class _Top(NamedTuple):
    polygon: np.ndarray
    normals: np.ndarray
    height: float
    triangles: np.ndarray | None = None

    @property
    def area(self) -> float:
        if self.triangles is not None:
            u = self.triangles[:, 1] - self.triangles[:, 0]
            v = self.triangles[:, 2] - self.triangles[:, 0]
            return 0.5 * float(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum())
        x, y = self.polygon.T
        return 0.5 * abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1)))

    def inset(self, xy: np.ndarray) -> float:
        return float(np.min(np.sum((xy - self.polygon) * self.normals, axis=1)))

    def carries(self, xy: np.ndarray, radius: float) -> bool:
        if self.inset(xy) < radius:
            return False
        if self.triangles is None:
            return True
        return bool(_in_triangles(xy + radius * _DISC, self.triangles).all())


def _outline(
    points: np.ndarray, height: float, triangles: np.ndarray | None = None
) -> _Top:
    polygon = points[ConvexHull(points).vertices]
    edges = np.roll(polygon, -1, axis=0) - polygon
    normals = np.stack([-edges[:, 1], edges[:, 0]], axis=1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return _Top(polygon, normals, height, triangles)


def _table_top(obj: pf.MeshObject) -> _Top:
    verts, _ = _surface(obj, rendered=True)
    world = np.array(obj.item().matrix_world)
    verts = verts @ world[:3, :3].T + world[:3, 3]
    height = float(verts[:, 2].max())
    return _outline(verts[verts[:, 2] > height - 0.005, :2], height)


def _yaw_and_seat(obj: pf.MeshObject, yaw: float, max_width: float = math.inf) -> None:
    lo, hi = pf.ops.attr.bbox_min_max(obj, global_coords=False)
    scale = min(1.0, max_width / max(float(min(hi[:2] - lo[:2])), 1e-6))
    pf.ops.object.set_transform(
        obj, rotation_euler=(0.0, 0.0, yaw), scale=(scale, scale, scale)
    )
    pf.ops.mesh.transform_apply(obj)
    lo, hi = pf.ops.attr.bbox_min_max(obj, global_coords=False)
    pf.ops.object.set_transform(
        obj, location=(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])
    )
    pf.ops.mesh.transform_apply(obj)


def _tip_angle(points: np.ndarray, centre: np.ndarray, normal: np.ndarray) -> float:
    height = points @ normal
    support = points[height > height.max() - 0.001]
    u = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    basis = np.stack([u, np.cross(normal, u)], axis=1)
    flat = (support - centre) @ basis
    if len(flat) < 3 or np.linalg.matrix_rank(flat - flat[0], tol=1e-5) < 2:
        return -math.pi / 2
    polygon = flat[ConvexHull(flat).vertices]
    edges = np.roll(polygon, -1, axis=0) - polygon
    inward = np.stack([-edges[:, 1], edges[:, 0]], axis=1)
    inward /= np.linalg.norm(inward, axis=1, keepdims=True)
    margin = float(np.min(np.sum(-polygon * inward, axis=1)))
    return math.atan2(margin, float(height.max() - centre @ normal))


@contextlib.contextmanager
def _rendered_modifiers(obj: pf.Object):
    """Show the modifiers in the viewport as they render (procfunc hides the unapplied
    ones), so that the evaluated mesh is the exported one."""
    mods = list(obj.item().modifiers)
    shown = [m.show_viewport for m in mods]
    for m in mods:
        m.show_viewport = m.show_render
    try:
        yield
    finally:
        for m, s in zip(mods, shown, strict=True):
            m.show_viewport = s


def _surface(
    obj: pf.MeshObject, rendered: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    with _rendered_modifiers(obj) if rendered else contextlib.nullcontext():
        evaluated = obj.item().evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = evaluated.to_mesh()
        points = np.zeros(3 * len(mesh.vertices))
        mesh.vertices.foreach_get("co", points)
        mesh.calc_loop_triangles()
        triangles = np.zeros(3 * len(mesh.loop_triangles), dtype=np.int64)
        mesh.loop_triangles.foreach_get("vertices", triangles)
        evaluated.to_mesh_clear()
    return points.reshape(-1, 3), triangles.reshape(-1, 3)


def _rest(obj: pf.MeshObject, min_tip: float = REST_TIP) -> None:
    pf.ops.mesh.transform_apply(obj)
    verts, triangles = _surface(obj)
    try:
        hull = ConvexHull(verts)
    except QhullError:
        return
    points = verts[hull.vertices]
    origin = verts.mean(axis=0)
    mesh = trimesh.Trimesh(verts - origin, triangles, process=False)
    centre = (
        mesh.center_mass if mesh.is_watertight and mesh.volume != 0 else mesh.centroid
    )
    centre = centre + origin
    down = np.array([0.0, 0.0, -1.0])
    facets = hull.equations[:, :3]
    normals = np.unique(np.round(facets, 2), axis=0)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.concatenate([down[None], normals])
    tips = np.array([_tip_angle(points, centre, n) for n in normals])
    if tips[0] >= min_tip:
        return
    turns = np.arccos(np.clip(normals @ down, -1.0, 1.0))
    steady = tips >= min_tip
    best = (
        np.argmin(np.where(steady, turns, np.inf)) if steady.any() else np.argmax(tips)
    )
    face = facets[np.argmax(facets @ normals[best])]
    rotation, _ = Rotation.align_vectors(down[None], face[None])
    with warnings.catch_warnings():
        # scipy warns at gimbal lock, where any of the equivalent triples will do
        warnings.simplefilter("ignore", UserWarning)
        euler = rotation.as_euler("xyz")
    pf.ops.object.set_transform(obj, rotation_euler=tuple(euler))
    pf.ops.mesh.transform_apply(obj)


def _place_on_floor(
    rng: pf.RNG, child: MeshResult, dimensions: pf.Vector, clearance: float
) -> None:
    lo, hi = pf.ops.attr.bbox_min_max(child.mesh, global_coords=False)
    half = (hi - lo) / 2
    xy = []
    for i in range(2):
        slack = max(dimensions[i] / 2 - clearance - half[i], 0.0)
        xy.append(dimensions[i] / 2 + pf.random.uniform(rng, -slack, slack))
    child.mesh.item().location = (xy[0], xy[1], 0.001)


def _table_rand(
    rng: pf.RNG, room: RoomResult, tables: list | None = None
) -> tuple[pf.MeshObject | None, ccol.CollisionSet]:
    rng_choice, rng_table, rng_yaw, rng_place = rng.spawn(4)
    result = pf.control.choice(rng_choice, tables or _TABLES)(rng_table)
    _yaw_and_seat(result.mesh, pf.random.uniform(rng_yaw, 0.0, 2 * math.pi))
    result.mesh.item().name = "table"

    def clears(mesh: pf.MeshObject) -> bool:
        lo, hi = (np.array(b) for b in pf.ops.attr.bbox_min_max(mesh))
        transform = np.eye(4)
        transform[:3, 3] = (lo + hi) / 2
        extent = hi - lo
        extent[:2] += 2 * TABLE_CLEARANCE
        return not ccol.box_intersection_test(room.colliders, transform, list(extent))

    placed = None
    for clearance, accept in ((TABLE_CLEARANCE, clears), (0.3, None)):
        placed = retry_place(
            rng_place,
            result,
            room.colliders,
            _place_on_floor,
            attempts=32,
            accept_fn=accept,
            dimensions=room.dimensions,
            clearance=clearance,
        )
        if placed is not None:
            break
        result.mesh.item().name = "table"
    if placed is None:
        result.mesh.item().hide_render = True
        return None, room.colliders
    colliders = ccol.collision_set(
        room.colliders.objs + [result.mesh], cache=room.colliders
    )
    return result.mesh, colliders


def _primitive_rand(rng: pf.RNG) -> MeshResult:
    result = None
    for rng_try in rng.spawn(8):
        rng_size, rng_mesh = rng_try.spawn(2)
        if result is not None:
            result.mesh.item().hide_render = True
            result.mesh.item().name = "rejected_primitive"
        result = random_primitives.primitive_with_effect_rand(
            rng_mesh,
            target_size=pf.random.uniform(rng_size, 0.05, 0.11),
            max_subsurf_levels=1,
        )
        if not any(word in result.mesh.item().name for word in _UNGRASPABLE):
            break
    return result


def _named(func, label: str):
    def generate(rng: pf.RNG) -> MeshResult:
        result = func(rng)
        if label:
            result.mesh.item().name = label
        return result

    return generate


_BOWL = (_named(bowl.bowl_rand, "bowl"), 0.26, True)
_OBJECTS = [
    ((_primitive_rand, GRASP_WIDTH, False), 4.0),
    ((_named(vase.cup_rand, "cup"), GRASP_WIDTH, True), 2.0),
    ((_named(boulder.rock_rand, "rock"), GRASP_WIDTH, False), 1.0),
    ((_named(vase.vase_rand, "vase"), GRASP_WIDTH, True), 0.5),
    ((_named(plant_pot.plant_pot_small_rand, "plant_pot"), 0.2, True), 0.5),
]


def _footprint(mesh: pf.MeshObject) -> float:
    verts = pf.ops.attr.vertex_positions(mesh)
    return float(np.linalg.norm(verts[:, :2], axis=1).max()) + EDGE_MARGIN


def _hand_free(mesh: pf.MeshObject, top: _Top, colliders: ccol.CollisionSet) -> bool:
    item = mesh.item()
    turn = Rotation.from_euler("z", item.rotation_euler.z).as_matrix()
    verts = pf.ops.attr.vertex_positions(mesh) @ turn.T + np.array(item.location)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    low, high = hi[2] + 0.01, top.height + HEADROOM
    transform = np.eye(4)
    transform[:3, 3] = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (low + high) / 2)
    size = [*(hi[:2] - lo[:2] + 2 * HAND_MARGIN), high - low]
    return not ccol.box_intersection_test(colliders, transform, size)


def _place_on_top(
    rng: pf.RNG, child: MeshResult, top: _Top, spots: np.ndarray | None = None
) -> None:
    rng_yaw, rng_xy = rng.spawn(2)
    radius = _footprint(child.mesh)
    if spots is None:
        lo, hi = top.polygon.min(axis=0), top.polygon.max(axis=0)
        xy = (lo + hi) / 2
    else:
        xy = spots[0]
    for _ in range(64):
        if spots is None:
            candidate = np.array(
                [pf.random.uniform(rng_xy, lo[i], hi[i]) for i in range(2)]
            )
        else:
            spot = spots[int(pf.random.randint(rng_xy, 0, len(spots)))]
            jitter = [pf.random.uniform(rng_xy, -SPOT / 2, SPOT / 2) for _ in range(2)]
            candidate = spot + np.array(jitter)
        if top.carries(candidate, radius):
            xy = candidate
            break
    pf.ops.object.set_transform(
        child.mesh,
        location=(xy[0], xy[1], top.height + SEAT),
        rotation_euler=(0.0, 0.0, pf.random.uniform(rng_yaw, 0.0, 2 * math.pi)),
    )


def _objects_on_top_rand(
    rng: pf.RNG,
    top: _Top,
    colliders: ccol.CollisionSet,
    spots: np.ndarray | None = None,
    bowl: tuple[float, np.ndarray] | None = None,
) -> tuple[list[pf.MeshObject], ccol.CollisionSet]:
    rng_counts, rng_objects = rng.spawn(2)
    area, density = (top.area, 7) if spots is None else (len(spots) * SPOT**2, 40)
    n_bowls = 1 if area < 0.5 else int(pf.random.randint(rng_counts, 1, 3))
    n_objects = int(pf.random.randint(rng_counts, 5, 11))
    n_objects = min(n_objects, max(3, round(density * area)))
    bowl_width, bowl_spots = bowl or (_BOWL[1], spots)
    a_bowl = (_BOWL[0], bowl_width, _BOWL[2])
    kinds = [a_bowl] * n_bowls + [None] * n_objects

    placed: list[pf.MeshObject] = []

    def in_the_open(mesh: pf.MeshObject) -> bool:
        centre = np.array(mesh.item().location)[:2]
        if not top.carries(centre, _footprint(mesh)):
            return False
        if spots is None:
            return True
        if not _hand_free(mesh, top, colliders):
            return False
        alone = ccol.collision_set([mesh])
        return all(_hand_free(other, top, alone) for other in placed)

    for i, (kind, r) in enumerate(
        zip(kinds, rng_objects.spawn(len(kinds)), strict=True)
    ):
        rng_choice, rng_asset, rng_place = r.spawn(3)
        generate, max_width, upright = kind or pf.control.choice(rng_choice, _OBJECTS)
        mesh = generate(rng_asset).mesh
        if not upright:
            _rest(mesh)
        _yaw_and_seat(mesh, 0.0, max_width)
        mesh.item().name = f"{mesh.item().name.split('.')[0]}_{i:02d}"
        mesh.item().data.name = mesh.item().name
        ok = retry_place(
            rng_place,
            BareMeshResult(mesh),
            colliders,
            _place_on_top,
            attempts=24,
            accept_fn=in_the_open,
            top=top,
            spots=bowl_spots if kind is a_bowl else spots,
        )
        if ok is None:
            mesh.item().hide_render = True
            continue
        placed.append(mesh)
        colliders = ccol.collision_set(colliders.objs + [mesh], cache=colliders)
    return placed, colliders


def _direction(azimuth: float, elevation: float) -> np.ndarray:
    return np.array(
        [
            math.cos(azimuth) * math.cos(elevation),
            math.sin(azimuth) * math.cos(elevation),
            math.sin(elevation),
        ]
    )


def _framing_distance(span: float, focal: float) -> float:
    return span / 0.8 * focal / 36.0 + span / 2


def _within_room(
    look_at: np.ndarray, direction: np.ndarray, distance: float, dimensions: pf.Vector
) -> float:
    for axis in range(3):
        if direction[axis] > 1e-6:
            limit = (dimensions[axis] - 0.2 - look_at[axis]) / direction[axis]
        elif direction[axis] < -1e-6:
            limit = (0.2 - look_at[axis]) / direction[axis]
        else:
            continue
        distance = min(distance, max(limit, 0.3))
    return distance


def _camera(
    name: str, look_at: np.ndarray, direction: np.ndarray, distance: float, focal: float
) -> pf.CameraObject:
    location = pf.Vector(look_at + direction * distance)
    rotation = pf.Vector(-direction).to_track_quat("-Z", "Y").to_euler()
    camera = pf.ops.primitives.perspective_camera(
        focal_length_mm=focal, clip_start=0.05
    )
    pf.ops.object.set_transform(camera, location=location, rotation_euler=rotation)
    camera.item().name = name
    return camera


def _cameras_rand(
    rng: pf.RNG, target: pf.MeshObject, dimensions: pf.Vector, count: int
) -> list[pf.CameraObject]:
    lo, hi = (np.array(b) for b in pf.ops.attr.bbox_min_max(target))
    look_at = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2] + 0.05])
    span = float(np.hypot(*(hi - lo)[:2]))
    start = pf.random.uniform(rng, 0.0, 2 * math.pi)
    cameras = []
    for i, r in enumerate(rng.spawn(count)):
        azimuth = start + (i + pf.random.uniform(r, -0.3, 0.3)) * 2 * math.pi / count
        elevation = math.radians(pf.random.uniform(r, 18.0, 55.0))
        focal = pf.random.uniform(r, 20.0, 35.0)
        direction = _direction(azimuth, elevation)
        distance = _framing_distance(span, focal) * pf.random.uniform(r, 0.9, 1.3)
        distance = _within_room(look_at, direction, distance, dimensions)
        cameras.append(
            _camera(f"camera_table_{i}", look_at, direction, distance, focal)
        )
    return cameras


@pf.tracer.grammar
def pick_place_tabletop_rand(
    rng: pf.RNG,
    dimensions: pf.Vector | None = None,
    frame_start: int = 1,
    frame_end: int = 1,
    n_cameras: int = 3,
) -> RoomResult:
    """A room with one table carrying a few graspable objects and one or two bowls.

    The table is the last of the result's supports, and its n_cameras cameras come
    first.
    """
    rng_dims, rng_room, rng_table, rng_objects, rng_cameras = rng.spawn(5)
    if dimensions is None:
        dimensions = _room_dimensions_rand(rng_dims)
    room = room_unfurnished_rand(
        rng_room, dimensions, frame_start=frame_start, frame_end=frame_end
    )
    table_mesh, colliders = _table_rand(rng_table, room)
    if table_mesh is None:
        return room
    objects, colliders = _objects_on_top_rand(
        rng_objects, _table_top(table_mesh), colliders
    )
    cameras = _cameras_rand(rng_cameras, table_mesh, room.dimensions, n_cameras)
    return room._replace(
        all_objects=room.all_objects + [table_mesh] + objects,
        cameras=cameras + room.cameras,
        colliders=colliders,
        supports=room.supports + [table_mesh],
    )


class _Station(NamedTuple):
    xy: np.ndarray
    yaw: float
    spots: np.ndarray


class _Workspace(NamedTuple):
    surface: pf.MeshObject
    top: _Top
    station: _Station
    bowl: tuple[float, np.ndarray]
    cleared: list[pf.MeshObject]


def _record_station(
    surface: pf.MeshObject, station: _Station, floor: pf.MeshObject
) -> None:
    height = float(pf.ops.attr.bbox_min_max(floor)[1][2])
    x, y = (float(v) for v in station.xy)
    surface.item()[ROBOT_BASE_PROP] = [x, y, height, float(station.yaw)]


def _support_top(obj: pf.MeshObject) -> _Top | None:
    verts, triangles = _surface(obj, rendered=True)
    world = np.array(obj.item().matrix_world)
    verts = verts @ world[:3, :3].T + world[:3, 3]
    corners = verts[triangles]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    doubled_area = np.linalg.norm(normal, axis=1)
    height = float(verts[:, 2].max())
    flat = (
        (doubled_area > 1e-8)
        & (normal[:, 2] > 0.98 * doubled_area)
        & (corners[:, :, 2].min(axis=1) > height - 0.005)
    )
    if not flat.any():
        return None
    surface = corners[flat][:, :, :2]
    return _outline(surface.reshape(-1, 2), height, surface)


def _box_free(
    colliders: ccol.CollisionSet,
    xy: np.ndarray,
    yaw: float,
    side: float,
    bottom: float,
    top: float,
) -> bool:
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    transform[:3, 3] = (xy[0], xy[1], (bottom + top) / 2)
    size = [side, side, top - bottom]
    return not ccol.box_intersection_test(colliders, transform, size)


def _spots(top: _Top, colliders: ccol.CollisionSet) -> np.ndarray:
    lo, hi = top.polygon.min(axis=0), top.polygon.max(axis=0)
    xs, ys = (np.arange(lo[i] + SPOT / 2, hi[i], SPOT) for i in range(2))
    radius = GRASP_WIDTH / 2 + EDGE_MARGIN
    side = GRASP_WIDTH + SPOT + 2 * HAND_MARGIN
    low, high = top.height + SEAT / 2, top.height + HEADROOM
    spots = [
        xy
        for xy in np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
        if top.carries(xy, radius) and _box_free(colliders, xy, 0.0, side, low, high)
    ]
    return np.array(spots).reshape(-1, 2)


def _station_rand(
    rng: pf.RNG,
    spots: np.ndarray,
    colliders: ccol.CollisionSet,
    dimensions: pf.Vector,
    tries: int = 160,
) -> _Station | None:
    best = None
    room = np.array(dimensions[:2])
    for r in rng.spawn(tries):
        toward = spots[int(pf.random.randint(r, 0, len(spots)))]
        angle = pf.random.uniform(r, 0.0, 2 * math.pi)
        distance = pf.random.uniform(r, _STATION_RADIUS, REACH)
        xy = toward + distance * np.array([math.cos(angle), math.sin(angle)])
        away = np.linalg.norm(spots - xy, axis=1)
        within = spots[(away >= _STATION_RADIUS) & (away <= REACH)]
        if len(within) <= (0 if best is None else len(best.spots)):
            continue
        if away.min() < STATION_SIDE / 2:
            continue
        if np.any(xy < STATION_SIDE / 2) or np.any(xy > room - STATION_SIDE / 2):
            continue
        yaw = math.atan2(*(within.mean(axis=0) - xy)[::-1])
        if _box_free(
            colliders, xy, yaw, STATION_SIDE, STATION_FLOOR_CLEAR, STATION_HEIGHT
        ):
            best = _Station(xy, yaw, within)
    return best


def _bowl_spots(
    top: _Top, spots: np.ndarray, colliders: ccol.CollisionSet
) -> tuple[float, np.ndarray] | None:
    low, high = top.height + SEAT / 2, top.height + HEADROOM
    for width in (_BOWL[1], 0.22, 0.18, 0.15):
        keep_out = width / 2 + HAND_MARGIN + GRASP_WIDTH / math.sqrt(2) + SPOT
        fits = [
            xy
            for xy in spots
            if top.carries(xy, width / 2 + EDGE_MARGIN + SPOT / math.sqrt(2))
            and np.count_nonzero(np.abs(spots - xy).max(axis=1) > keep_out)
            >= OBJECT_SPOTS
            and _box_free(colliders, xy, 0.0, width + SPOT + 2 * HAND_MARGIN, low, high)
        ]
        if fits:
            return width, np.array(fits)
    return None


def _resting_on(
    supports: list[pf.MeshObject], objects: list[pf.MeshObject], gap: float = 0.03
) -> list[pf.MeshObject]:
    if not objects:
        return []
    bases = []
    for obj in objects:
        lo, hi = (np.array(b) for b in pf.ops.attr.bbox_min_max(obj))
        bases.append([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2] + 0.005])
    bases = np.array(bases)
    down = np.tile([0.0, 0.0, -1.0], (len(bases), 1))
    hits, rays, _ = ccol.raycast(ccol.collision_set(supports), bases, down)
    if not len(rays):
        return []
    near = set(rays[bases[rays, 2] - hits[:, 2] <= gap].tolist())
    return [obj for i, obj in enumerate(objects) if i in near]


def _in_station(obj: pf.MeshObject, station: _Station, margin: float = 0.1) -> bool:
    lo, hi = (np.array(b) for b in pf.ops.attr.bbox_min_max(obj))
    half = _STATION_RADIUS + margin
    return bool(
        np.all(lo[:2] <= station.xy + half)
        and np.all(hi[:2] >= station.xy - half)
        and lo[2] < STATION_HEIGHT
    )


def _workspace_rand(
    rng: pf.RNG,
    surface: pf.MeshObject,
    top: _Top,
    colliders: ccol.CollisionSet,
    dimensions: pf.Vector,
    min_spots: int = 30,
) -> _Workspace | None:
    name = surface.item().name
    spots = _spots(top, colliders)
    if len(spots) < min_spots:
        logger.debug(f"{name}: {len(spots)} free spots on its top")
        return None
    seats = [o for o in colliders.objs if _SEAT.search(o.item().name)]
    blockers = [(colliders, [])]
    if seats:
        rest = [o for o in colliders.objs if not _SEAT.search(o.item().name)]
        blockers.append((ccol.collision_set(rest, cache=colliders), seats))
    for (blocking, movable), r in zip(blockers, rng.spawn(2), strict=False):
        station = _station_rand(r, spots, blocking, dimensions)
        if station is None or len(station.spots) < min_spots:
            reached = 0 if station is None else len(station.spots)
            logger.debug(f"{name}: best station reaches {reached} of {len(spots)}")
            continue
        bowl = _bowl_spots(top, station.spots, colliders)
        if bowl is None:
            logger.debug(f"{name}: no room for a bowl within reach")
            continue
        cleared = [seat for seat in movable if _in_station(seat, station)]
        logger.debug(
            f"{name}: station at {np.round(station.xy, 2)}, {len(station.spots)} of "
            f"{len(spots)} spots in reach, {len(cleared)} seats cleared"
        )
        return _Workspace(surface, top, station, bowl, cleared)
    return None


def _cameras_station_rand(
    rng: pf.RNG,
    look_at: np.ndarray,
    span: float,
    station: _Station,
    colliders: ccol.CollisionSet,
    dimensions: pf.Vector,
    count: int,
    draws: int = 8,
) -> list[pf.CameraObject]:
    toward = math.atan2(*(station.xy - look_at[:2])[::-1])
    first = 1 if pf.random.uniform(rng, 0.0, 1.0) < 0.5 else -1
    views = []
    for i, r in enumerate(rng.spawn(count)):
        side = first if i % 2 == 0 else -first
        for _ in range(draws):
            azimuth = toward + side * math.radians(pf.random.uniform(r, 25.0, 85.0))
            elevation = math.radians(pf.random.uniform(r, 20.0, 50.0))
            focal = pf.random.uniform(r, 18.0, 30.0)
            direction = _direction(azimuth, elevation)
            distance = _framing_distance(span, focal) * pf.random.uniform(r, 1.0, 1.5)
            distance = _within_room(look_at, direction, distance, dimensions)
            views.append((direction, distance, focal))
    start = 0.15
    directions = np.array([view[0] for view in views])
    hits, rays, _ = ccol.raycast(colliders, look_at + start * directions, directions)
    free = np.full(len(views), np.inf)
    if len(rays):
        reach = start + np.linalg.norm(
            hits - look_at - start * directions[rays], axis=1
        )
        np.minimum.at(free, rays, reach - 0.15)

    cameras = []
    for i in range(count):
        mine = range(i * draws, (i + 1) * draws)
        clear = [k for k in mine if free[k] >= views[k][1]]
        k = clear[0] if clear else max(mine, key=lambda k: free[k])
        direction, distance, focal = views[k]
        distance = max(min(distance, free[k]), 0.3)
        cameras.append(
            _camera(f"camera_table_{i}", look_at, direction, distance, focal)
        )
    return cameras


_SMALL_TABLES = [(table.table_side_rand, 1.0), (table.table_coffee_rand, 1.0)]


def _work_surface_rand(
    rng: pf.RNG, room: RoomResult, table_tries: int = 4
) -> tuple[_Workspace | None, list[pf.MeshObject], ccol.CollisionSet]:
    rng_order, rng_work, rng_table = rng.spawn(3)
    surfaces: list[tuple[pf.MeshObject, _Top]] = []
    for support in room.supports:
        name = support.item().name
        if _NOT_A_WORKTOP.search(name) or any(
            support.item() == s.item() for s, _ in surfaces
        ):
            continue
        top = _support_top(support)
        if (
            top is not None
            and top.area >= SURFACE_AREA
            and SURFACE_HEIGHT[0] <= top.height <= SURFACE_HEIGHT[1]
        ):
            surfaces.append((support, top))
        elif top is not None:
            logger.debug(f"{name}: top of {top.area:.2f} m2 at {top.height:.2f} m")
    keys = [
        pf.random.uniform(rng_order, 0.0, 1.0) ** (1.0 / top.area)
        for _, top in surfaces
    ]
    order = [surfaces[i] for i in np.argsort(keys)[::-1]]
    for (surface, top), r in zip(order, rng_work.spawn(len(order)), strict=True):
        work = _workspace_rand(r, surface, top, room.colliders, room.dimensions)
        if work is not None:
            return work, [], room.colliders
    for r in rng_table.spawn(table_tries):
        rng_place, rng_station = r.spawn(2)
        table_mesh, colliders = _table_rand(rng_place, room, _SMALL_TABLES)
        if table_mesh is None:
            continue
        top = _support_top(table_mesh)
        work = top and _workspace_rand(
            rng_station, table_mesh, top, colliders, room.dimensions
        )
        if work:
            return work, [table_mesh], colliders
        table_mesh.item().hide_render = True
        table_mesh.item().name = "table_UNUSED"
    return None, [], room.colliders


def _pick_place_in_room(rng: pf.RNG, room: RoomResult, n_cameras: int) -> RoomResult:
    rng_surface, rng_objects, rng_cameras = rng.spawn(3)
    work, added, colliders = _work_surface_rand(rng_surface, room)
    if work is None:
        warnings.warn(
            "pick_place: no surface of the room has free floor for a robot beside it",
            stacklevel=2,
        )
        return room
    cleared = {seat.item() for seat in work.cleared}
    if cleared:
        others = [o for o in room.all_objects if o.item() not in cleared]
        cleared |= {o.item() for o in _resting_on(work.cleared, others)}
    for seat in cleared:
        seat.hide_render = seat.hide_viewport = True
    if cleared:
        rest = [o for o in colliders.objs if o.item() not in cleared]
        colliders = ccol.collision_set(rest, cache=colliders)

    objects, with_objects = _objects_on_top_rand(
        rng_objects,
        work.top,
        colliders,
        spots=work.station.spots,
        bowl=work.bowl,
    )
    bowls = sum(obj.item().name.startswith("bowl") for obj in objects)
    if bowls in (0, len(objects)):
        warnings.warn(
            "pick_place: the surface took no bowl or no object to put in one",
            stacklevel=2,
        )
    if objects:
        centres = np.array([obj.item().location for obj in objects])[:, :2]
    else:
        centres = work.station.spots
    lo, hi = centres.min(axis=0), centres.max(axis=0)
    look_at = np.array([*(lo + hi) / 2, work.top.height + 0.05])
    span = max(float(np.hypot(*(hi - lo))) + 0.2, 0.6)
    cameras = _cameras_station_rand(
        rng_cameras, look_at, span, work.station, colliders, room.dimensions, n_cameras
    )
    _record_station(work.surface, work.station, room.floor)
    surface = work.surface.item()
    return room._replace(
        all_objects=[o for o in room.all_objects if o.item() not in cleared]
        + added
        + objects,
        cameras=cameras + room.cameras,
        colliders=with_objects,
        supports=[
            s for s in room.supports if s.item() not in cleared and s.item() != surface
        ]
        + [work.surface],
        storages=[s for s in room.storages if s.item() not in cleared],
        storage_containers=[
            s for s in room.storage_containers if s.item() not in cleared
        ],
    )


_ROOMS = [
    (room_kitchen_rand, 2.0),
    (room_diningroom_rand, 2.0),
    (room_livingroom_rand, 2.0),
    (room_bedroom_rand, 1.5),
    (room_bathroom_rand, 1.0),
]


def _pick_place_room(
    room_rand,
    rng: pf.RNG,
    dimensions: pf.Vector | None,
    frame_start: int,
    frame_end: int,
    n_cameras: int,
) -> RoomResult:
    rng_room, rng_work = rng.spawn(2)
    room = room_rand(rng_room, dimensions, frame_start=frame_start, frame_end=frame_end)
    return _pick_place_in_room(rng_work, room, n_cameras)


@pf.tracer.grammar
def pick_place_room_rand(
    rng: pf.RNG,
    dimensions: pf.Vector | None = None,
    frame_start: int = 1,
    frame_end: int = 1,
    n_cameras: int = 3,
) -> RoomResult:
    """A furnished room of a random kind with graspable objects and one or two bowls
    on a surface that has free floor beside it for a robot arm.

    The surface is the last of the result's supports, and its n_cameras cameras come
    first.
    Its `infinigen_robot_base` property is [x, y, z, yaw] of that place on the floor,
    facing the objects. A room with no such surface is returned unchanged, with a
    warning.
    """
    rng_kind, rng_scene = rng.spawn(2)
    room_rand = pf.control.choice(rng_kind, _ROOMS)
    return _pick_place_room(
        room_rand, rng_scene, dimensions, frame_start, frame_end, n_cameras
    )


@pf.tracer.grammar
def pick_place_kitchen_rand(
    rng: pf.RNG,
    dimensions: pf.Vector | None = None,
    frame_start: int = 1,
    frame_end: int = 1,
    n_cameras: int = 3,
) -> RoomResult:
    return _pick_place_room(
        room_kitchen_rand, rng, dimensions, frame_start, frame_end, n_cameras
    )


@pf.tracer.grammar
def pick_place_diningroom_rand(
    rng: pf.RNG,
    dimensions: pf.Vector | None = None,
    frame_start: int = 1,
    frame_end: int = 1,
    n_cameras: int = 3,
) -> RoomResult:
    return _pick_place_room(
        room_diningroom_rand, rng, dimensions, frame_start, frame_end, n_cameras
    )


@pf.tracer.grammar
def pick_place_livingroom_rand(
    rng: pf.RNG,
    dimensions: pf.Vector | None = None,
    frame_start: int = 1,
    frame_end: int = 1,
    n_cameras: int = 3,
) -> RoomResult:
    return _pick_place_room(
        room_livingroom_rand, rng, dimensions, frame_start, frame_end, n_cameras
    )


@pf.tracer.grammar
def pick_place_bedroom_rand(
    rng: pf.RNG,
    dimensions: pf.Vector | None = None,
    frame_start: int = 1,
    frame_end: int = 1,
    n_cameras: int = 3,
) -> RoomResult:
    return _pick_place_room(
        room_bedroom_rand, rng, dimensions, frame_start, frame_end, n_cameras
    )


@pf.tracer.grammar
def pick_place_bathroom_rand(
    rng: pf.RNG,
    dimensions: pf.Vector | None = None,
    frame_start: int = 1,
    frame_end: int = 1,
    n_cameras: int = 3,
) -> RoomResult:
    return _pick_place_room(
        room_bathroom_rand, rng, dimensions, frame_start, frame_end, n_cameras
    )
