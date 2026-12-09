# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan

import math
import re
import sys
from pathlib import Path

import numpy as np
import procfunc as pf
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "examples/indoor_robotics"))

import scenes as pick_place  # noqa: E402


@pytest.mark.parametrize(
    ("generator", "seed"),
    [
        (pick_place.pick_place_kitchen_rand, 1),
        (pick_place.pick_place_diningroom_rand, 0),
    ],
)
def test_objects_stand_on_a_surface_beside_a_free_robot_base(generator, seed: int):
    result = generator(np.random.default_rng(seed))
    names = [obj.item().name for obj in result.all_objects]
    assert len(set(names)) == len(names)
    assert not any(obj.item().hide_render for obj in result.all_objects)

    surface = result.supports[-1]
    top = float(pf.ops.attr.bbox_min_max(surface)[1][2])
    placed = [
        obj
        for obj in result.all_objects
        if re.fullmatch(r".*_\d\d", obj.item().name)
        and abs(obj.item().location[2] - top) < 0.01
    ]
    bowls = [obj for obj in placed if obj.item().name.startswith("bowl")]
    assert 1 <= len(bowls) <= 2
    assert len(placed) - len(bowls) >= 2
    for obj in placed:
        verts = pf.ops.attr.vertex_positions(obj)
        assert verts[:, 2].min() == pytest.approx(0.0, abs=1e-5), obj.item().name

    x, y, z, yaw = surface.item()[pick_place.ROBOT_BASE_PROP]
    floor = float(pf.ops.attr.bbox_min_max(result.floor)[1][2])
    assert z == pytest.approx(floor, abs=1e-6)
    assert 0 < x < result.dimensions[0] and 0 < y < result.dimensions[1]
    centres = np.array([obj.item().location for obj in placed])[:, :2]
    away = np.linalg.norm(centres - (x, y), axis=1)
    assert np.count_nonzero(away <= pick_place.REACH + 0.05) >= 2
    ahead = (centres - (x, y)) @ (math.cos(yaw), math.sin(yaw))
    assert ahead[away <= pick_place.REACH + 0.05].mean() > 0

    table_cameras = [c for c in result.cameras if "camera_table" in c.item().name]
    assert len(table_cameras) == 3 and len(result.cameras) > 3
    for camera in table_cameras:
        location = np.array(camera.item().location)
        assert np.all(location > 0) and np.all(location < np.array(result.dimensions))
        assert location[2] > top
