# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
import warp as wp
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

sys.path.insert(0, str(Path(__file__).parents[2] / "examples/indoor_robotics"))

import rtx_render  # noqa: E402
from config import SimConfig  # noqa: E402
from mjcf import export_mjcf  # noqa: E402
from world import World, robot_base  # noqa: E402

BASE = (0.5, -0.25, 0.0, 1.5)


def _box(stage, name, size, z, mass=None):
    body = UsdGeom.Xform.Define(stage, f"/World/{name}")
    body.AddTranslateOp().Set(Gf.Vec3d(0, 0, z))
    if mass is not None:
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        api = UsdPhysics.MassAPI.Apply(body.GetPrim())
        api.CreateMassAttr(mass)
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(mass * size[0] ** 2 / 6))
    collider = UsdGeom.Cube.Define(stage, f"/World/{name}/collision")
    collider.CreateSizeAttr(1.0)
    collider.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
    return body.GetPrim()


def _visual(stage, path):
    red = UsdShade.Material.Define(stage, "/World/_materials/red")
    surface = UsdShade.Shader.Define(stage, "/World/_materials/red/surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((1, 0, 0))
    red.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    mesh = UsdGeom.Mesh.Define(stage, path)
    corners = [(0, 0, 0), (0.05, 0, 0), (0, 0.05, 0), (0, 0, 0.05)]
    mesh.CreatePointsAttr([Gf.Vec3f(*c) for c in corners])
    mesh.CreateFaceVertexCountsAttr([3, 3, 3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(red)


@pytest.fixture(scope="module")
def export(tmp_path_factory):
    folder = tmp_path_factory.mktemp("export")
    stage = Usd.Stage.CreateNew(str(folder / "scene.usdc"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    floor = _box(stage, "floor", (2, 2, 0.1), -0.05)
    floor.CreateAttribute(
        "userProperties:infinigen_robot_base", Sdf.ValueTypeNames.DoubleArray
    ).Set(list(BASE))
    _box(stage, "box", (0.1, 0.1, 0.1), 0.2, mass=0.5)
    _visual(stage, "/World/box/mesh")
    UsdGeom.Xform.Define(stage, "/World/camera_table_0")
    UsdGeom.Camera.Define(stage, "/World/camera_table_0/Camera")
    stage.GetRootLayer().Save()
    return folder


def test_box_comes_to_rest_and_can_be_moved(export):
    world = World(export, SimConfig(cpu=True))
    assert world.free_bodies == ["box"]
    world.step(20)
    assert world.body_pose("box")[0] == pytest.approx(
        [0, 0, 0.05, 1, 0, 0, 0], abs=2e-3
    )
    assert world.body_points("box")[:, 2].max() == pytest.approx(0.1, abs=2e-3)
    world.set_body_pose("box", [0.3, 0, 0.3, 1, 0, 0, 0])
    assert world.body_pose("box")[0, :3] == pytest.approx([0.3, 0, 0.3])
    world.step(20)
    assert world.body_pose("box")[0, :3] == pytest.approx([0.3, 0, 0.05], abs=2e-3)


def test_config_reaches_the_solver(export):
    config = SimConfig(
        cpu=True,
        timestep=0.004,
        substeps=5,
        cone="pyramidal",
        impratio=20.0,
        iterations=30,
        friction=(0.8, 0.02, 0.003),
        condim=6,
        solref=(0.02, 0.9),
        solimp=(0.9, 0.95, 0.002, 0.5, 2.0),
    )
    world = World(export, config)
    model = world.solver.mj_model
    assert config.control_dt == pytest.approx(0.02)
    assert model.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
    assert model.opt.impratio == pytest.approx(20.0)
    assert model.opt.iterations == 30
    for geom in range(model.ngeom):
        assert model.geom_friction[geom] == pytest.approx(config.friction)
        assert model.geom_condim[geom] == 6
        assert model.geom_solref[geom] == pytest.approx(config.solref)
        assert model.geom_solimp[geom] == pytest.approx(config.solimp)
    world.step()
    assert model.opt.timestep == pytest.approx(0.004)
    assert world.solver.mj_data.time == pytest.approx(0.02)


def test_parallel_worlds_need_the_gpu(export):
    with pytest.raises(ValueError, match="one world"):
        World(export, SimConfig(cpu=True), nworld=2)


def test_robot_base_is_read_from_the_export(export, tmp_path):
    assert robot_base(export) == pytest.approx(BASE)
    Sdf.Layer.CreateNew(str(tmp_path / "scene.usdc")).Save()
    with pytest.raises(ValueError, match="infinigen_robot_base"):
        robot_base(tmp_path)


def test_mjcf_loads_in_mujoco(export, tmp_path):
    xml = export_mjcf(export, tmp_path)
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    assert [model.body(b).name for b in range(1, model.nbody)] == ["floor", "box"]
    box = model.body("box")
    assert box.mass[0] == pytest.approx(0.5)
    assert model.jnt_type[box.jntadr[0]] == mujoco.mjtJoint.mjJNT_FREE
    assert model.opt.timestep == SimConfig().timestep
    visual = model.geom_group == 2
    assert visual.sum() == 1 and not model.geom_contype[visual].any()
    assert model.mat_rgba[model.geom_matid[visual][0]] == pytest.approx([1, 0, 0, 1])
    for _ in range(500):
        mujoco.mj_step(model, data)
    assert data.body("box").xpos[2] == pytest.approx(0.05, abs=2e-3)


def test_render_layer_composes_the_export_with_a_product_per_camera(export, tmp_path):
    extra = tmp_path / "robot.usda"
    robot = Usd.Stage.CreateNew(str(extra))
    UsdGeom.Xform.Define(robot, "/Robot/hand")
    robot.GetRootLayer().Save()
    layer, products = rtx_render.compose(
        export, ["camera_table_0"], layers=[extra], resolution=(64, 48)
    )
    layer.Export(str(tmp_path / "root.usda"))
    stage = Usd.Stage.Open(str(tmp_path / "root.usda"))
    assert stage.GetPrimAtPath("/World/box") and stage.GetPrimAtPath("/Robot/hand")
    product = stage.GetPrimAtPath(products["camera_table_0"])
    assert product.GetTypeName() == "RenderProduct"
    assert product.GetRelationship("camera").GetTargets() == [
        Sdf.Path("/World/camera_table_0/Camera")
    ]
    assert tuple(product.GetAttribute("resolution").Get()) == (64, 48)
    with pytest.raises(KeyError, match="camera_table"):
        rtx_render.compose(export, ["camera_table"])


def test_tonemap_uses_a_fixed_exposure():
    hdr = np.zeros((2, 3, 4), np.float16)
    hdr[0, 0], hdr[0, 1], hdr[0, 2, 0] = 0.18, 0.36, np.nan
    dim = rtx_render.tonemap(wp.array(hdr, dtype=wp.float16, device="cpu"), 1.0)
    bright = rtx_render.tonemap(wp.array(hdr, dtype=wp.float16, device="cpu"), 2.0)
    assert dim.shape == (2, 3, 3) and dim.dtype == np.uint8
    assert (dim[1] == 0).all() and (dim[0, 2] == 0).all()
    assert 0 < dim[0, 0, 0] < dim[0, 1, 0] < 255
    assert (bright[0, 0] == dim[0, 1]).all()
