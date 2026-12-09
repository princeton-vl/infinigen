# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan

import shutil
from dataclasses import astuple, dataclass
from pathlib import Path

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

from infinigen2.exporters.usd import physics
from infinigen2.exporters.usd.physical_materials import PROP, PhysicalMaterial

_MATERIAL_PROP = "userProperties:" + PROP
MATERIALS = {
    "generic": physics.PhysicsConfig().material,
    "wood": PhysicalMaterial(700.0, 0.5, 0.25, 0.018),
    "metal": PhysicalMaterial(7850.0, 0.625, 0.5, 0.001),
    "plastic": PhysicalMaterial(1050.0, 0.375, 0.25, 0.002),
    "rubber": PhysicalMaterial(1200.0, 1.0, 0.75, 0.003),
    "ceramic": PhysicalMaterial(2400.0, 0.5, 0.375, 0.005),
}
_NAMES = {m.density: name for name, m in MATERIALS.items()}
_SIGNS = [(i, j, k) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
_FACES = [
    [0, 1, 3, 2],
    [4, 6, 7, 5],
    [0, 4, 5, 1],
    [2, 3, 7, 6],
    [0, 2, 6, 4],
    [1, 5, 7, 3],
]


@dataclass(frozen=True)
class Copy:
    at: tuple[float, float, float]
    role: str | None = None
    material: str | None = None


@dataclass(frozen=True)
class Box:
    size: tuple[float, float, float]
    at: tuple[float, float, float] = (0.0, 0.0, 0.0)
    role: str | None = None
    made_of: str | None = None
    material: str | None = None
    faces: int = 6
    scale: tuple[float, float, float] | None = None


def _mesh(stage: Usd.Stage, path: str, points, faces) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in points])
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
    return mesh


def _tag(prim: Usd.Prim, role: str | None, material: str | None) -> None:
    if role is not None:
        prim.CreateAttribute(physics.ROLE_PROP, Sdf.ValueTypeNames.String).Set(role)
    if material is not None:
        values = Vt.DoubleArray(astuple(MATERIALS[material]))
        prim.CreateAttribute(_MATERIAL_PROP, Sdf.ValueTypeNames.DoubleArray).Set(values)


def _stage(
    path: Path,
    boxes: dict[str, Box],
    instances: dict[str, list[Copy]] | None = None,
    floor: float = 4.0,
) -> Usd.Stage:
    """Create a stage with a static floor and the given boxes; any box also listed in
    instances is placed as a prototype and instanced at each Copy instead."""
    instances = instances or {}
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    h = floor / 2
    _mesh(
        stage,
        "/World/floor/mesh",
        [(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)],
        [range(4)],
    )
    _tag(stage.GetPrimAtPath("/World/floor"), "static", None)
    if instances:
        stage.CreateClassPrim("/World/_prototypes")
    for name, box in boxes.items():
        root = f"/World/_prototypes/{name}" if name in instances else f"/World/{name}"
        xf = UsdGeom.Xform.Define(stage, root)
        points = np.array(_SIGNS) * np.array(box.size) / 2
        mesh = _mesh(stage, f"{root}/mesh", points, _FACES[: box.faces])
        if box.made_of is not None:
            material = UsdShade.Material.Define(
                stage, f"/World/_materials/{box.made_of}"
            )
            _tag(material.GetPrim(), None, box.made_of)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        if name in instances:
            continue
        xf.AddTranslateOp().Set(Gf.Vec3d(*box.at))
        if box.scale is not None:
            xf.AddScaleOp().Set(Gf.Vec3f(*box.scale))
        _tag(xf.GetPrim(), box.role, box.material)
    for name, copies in instances.items():
        for i, copy in enumerate(copies):
            xf = UsdGeom.Xform.Define(stage, f"/World/{name}_{i}")
            xf.AddTranslateOp().Set(Gf.Vec3d(*copy.at))
            xf.GetPrim().GetReferences().AddInternalReference(
                f"/World/_prototypes/{name}"
            )
            xf.GetPrim().SetInstanceable(True)
            _tag(xf.GetPrim(), copy.role, copy.material)
    stage.GetRootLayer().Save()
    return stage


def _colliders(stage: Usd.Stage, name: str) -> list[Usd.Prim]:
    prim = stage.GetPrimAtPath(f"/World/{name}")
    return [p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.CollisionAPI)]


def _is_body(stage: Usd.Stage, name: str) -> bool:
    return stage.GetPrimAtPath(f"/World/{name}").HasAPI(UsdPhysics.RigidBodyAPI)


def _world_points(collider: Usd.Prim) -> np.ndarray:
    if collider.IsA(UsdGeom.Cube):
        points = np.array(_SIGNS) / 2
    else:
        points = np.asarray(UsdGeom.Mesh(collider).GetPointsAttr().Get(), float)
    world = np.array(UsdGeom.Xformable(collider).ComputeLocalToWorldTransform(0))
    return points @ world[:3, :3] + world[3, :3]


def _bounds(stage: Usd.Stage, name: str) -> np.ndarray:
    points = np.concatenate([_world_points(c) for c in _colliders(stage, name)])
    return np.stack([points.min(0), points.max(0)])


def _physics_material(collider: Usd.Prim) -> str:
    material, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial("physics")
    return _NAMES[UsdPhysics.MaterialAPI(material.GetPrim()).GetDensityAttr().Get()]


_SCENE = {
    "table": Box((1, 0.6, 0.05), (0, 0, 0.75)),
    "cup": Box((0.08, 0.08, 0.08), (0, 0, 0.815)),
}


def _scene_with_extras(path: Path) -> None:
    stage = _stage(path, _SCENE)
    texture = stage.GetPrimAtPath("/World/cup/mesh").CreateAttribute(
        "texture", Sdf.ValueTypeNames.Asset
    )
    texture.Set(Sdf.AssetPath("./textures/cup.png"))
    spin = stage.GetPrimAtPath("/World/table").CreateAttribute(
        "spin", Sdf.ValueTypeNames.Float
    )
    spin.Set(0.0, 1)
    spin.Set(90.0, 30)
    stage.SetTimeCodesPerSecond(30)
    stage.GetRootLayer().Save()


def test_physics_goes_into_the_export_which_keeps_the_rest(tmp_path):
    folder = tmp_path / "export"
    folder.mkdir()
    _scene_with_extras(folder / "scene.usda")
    assert physics.add_physics(folder / "scene.usda") == folder / "scene.usda"
    assert [p.name for p in folder.iterdir()] == ["scene.usda"]
    shutil.move(folder, tmp_path / "moved")
    scene = tmp_path / "moved/scene.usda"
    stage = Usd.Stage.Open(str(scene))
    assert _is_body(stage, "cup") and not _is_body(stage, "table")
    kinds = {
        n: {c.GetTypeName() for c in _colliders(stage, n)} for n in (*_SCENE, "floor")
    }
    assert kinds == {"cup": {"Mesh"}, "table": {"Mesh"}, "floor": {"Cube"}}
    assert not stage.GetRootLayer().subLayerPaths
    assert stage.GetTimeCodesPerSecond() == 30
    spin = stage.GetPrimAtPath("/World/table").GetAttribute("spin")
    assert spin.GetTimeSamples() == [1, 30]
    texture = stage.GetPrimAtPath("/World/cup/mesh").GetAttribute("texture")
    assert texture.Get().path == "./textures/cup.png"
    with pytest.raises(ValueError, match="has physics already"):
        physics.add_physics(scene)

    _scene_with_extras(tmp_path / "scene.usda")
    physics.add_physics(tmp_path / "scene.usda", tmp_path / "sim/scene.usda")
    assert not _is_body(Usd.Stage.Open(str(tmp_path / "scene.usda")), "cup")
    layer = Sdf.Layer.FindOrOpen(str(tmp_path / "sim/scene.usda"))
    texture = layer.GetAttributeAtPath("/World/cup/mesh.texture")
    assert texture.default.path == "../textures/cup.png"


def test_failed_save_leaves_the_export_and_no_temporary_file(tmp_path, monkeypatch):
    folder = tmp_path / "export"
    folder.mkdir()
    _stage(folder / "scene.usda", _SCENE)
    replace = Path.replace

    def fail_on_the_export(src, dst):
        if Path(dst) == folder / "scene.usda":
            raise OSError("cannot rename over the export")
        return replace(src, dst)

    monkeypatch.setattr(Path, "replace", fail_on_the_export)
    with pytest.raises(OSError, match="cannot rename over the export"):
        physics.add_physics(folder / "scene.usda")
    assert [p.name for p in folder.iterdir()] == ["scene.usda"]
    assert not _is_body(Usd.Stage.Open(str(folder / "scene.usda")), "cup")


def test_roles_come_from_tags_and_else_from_size(tmp_path):
    boxes = {
        "table": Box((1, 0.6, 0.05), (0, 0, 0.75)),
        "cup": Box((0.08, 0.08, 0.08), (0, 0, 0.815)),
        "tap": Box((0.08, 0.08, 0.08), (0.3, 0, 0.815), role="fixture"),
        "crate": Box((0.8, 0.8, 0.8), (1.2, 1.2, 0.4), role="object"),
        "counter": Box((0.8, 0.8, 0.8), (-1.2, -1.2, 0.4)),
        "skirting": Box((3.9, 3.9, 0.1), (0, 0, 0.05), role="no_collision"),
    }
    scene = tmp_path / "scene.usda"
    _stage(scene, boxes)
    physics.add_physics(scene)
    stage = Usd.Stage.Open(str(scene))
    assert {n for n in boxes if _is_body(stage, n)} == {"cup", "crate"}
    assert not _colliders(stage, "skirting")
    assert all(_colliders(stage, n) for n in boxes if n != "skirting")

    loose = tmp_path / "loose.usda"
    _stage(loose, boxes)
    physics.add_physics(loose, config=physics.PhysicsConfig(furniture_size=2.0))
    assert _is_body(Usd.Stage.Open(str(loose)), "counter")


def test_building_parts_get_boxes_behind_flat_faces_or_one_bounding_box(tmp_path):
    scene = tmp_path / "scene.usda"
    stage = _stage(
        scene,
        {
            "sill": Box((1.0, 0.3, 0.04), (0, 1, 1), role="static"),
            "wall": Box((4, 0.2, 2), (0, 2.1, 1), role="static", faces=1),
        },
    )
    a = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    ring = np.stack([0.5 * np.cos(a), np.zeros(80), 1 + 0.3 * np.sin(a)], 1)
    points = np.concatenate([ring + (0, -2.0, 0), ring + (0, -1.9, 0)])
    sides = [(i, (i + 1) % 80, 80 + (i + 1) % 80, 80 + i) for i in range(80)]
    _mesh(stage, "/World/window/mesh", points, sides)
    _tag(stage.GetPrimAtPath("/World/window"), "static", None)
    stage.GetRootLayer().Save()
    physics.add_physics(scene)
    stage = Usd.Stage.Open(str(scene))

    for name in ("floor", "sill", "wall", "window"):
        assert {c.GetTypeName() for c in _colliders(stage, name)} == {"Cube"}, name
    assert _bounds(stage, "floor") == pytest.approx(
        np.array([(-2, -2, -0.1), (2, 2, 0)]), abs=1e-6
    )
    assert _bounds(stage, "sill") == pytest.approx(
        np.array([(-0.5, 0.85, 0.98), (0.5, 1.15, 1.02)]), abs=1e-6
    )
    assert _bounds(stage, "wall") == pytest.approx(
        np.array([(-2, 2.0, 0), (-1.9, 2.2, 2)]), abs=1e-6
    )
    assert len(_colliders(stage, "window")) == 1
    assert _bounds(stage, "window") == pytest.approx(
        np.array([(-0.5, -2.0, 0.7), (0.5, -1.9, 1.3)]), abs=0.02
    )


def _mass(stage: Usd.Stage, name: str) -> tuple[float, np.ndarray, np.ndarray]:
    api = UsdPhysics.MassAPI(stage.GetPrimAtPath(f"/World/{name}"))
    q = api.GetPrincipalAxesAttr().Get()
    w, (x, y, z) = q.GetReal(), q.GetImaginary()
    R = Rotation.from_quat([x, y, z, w]).as_matrix()
    inertia = R @ np.diag(api.GetDiagonalInertiaAttr().Get()) @ R.T
    return api.GetMassAttr().Get(), np.array(api.GetCenterOfMassAttr().Get()), inertia


def test_masses_and_friction_come_from_what_objects_are_made_of(tmp_path):
    scene = tmp_path / "scene.usda"
    stage = _stage(
        scene,
        {
            "cup": Box((0.08, 0.08, 0.08), (0, 0, 0.04), made_of="ceramic"),
            "tray": Box((0.1, 0.1, 0.1), (0.5, 0, 0.05), made_of="metal", faces=5),
            "block": Box(
                (1, 1, 1), (-0.5, 0, 0.025), made_of="plastic", scale=(0.1, 0.2, 0.05)
            ),
            "tagged": Box(
                (0.05, 0.05, 0.05), (0, 0.5, 0.025), made_of="wood", material="rubber"
            ),
            "mixed": Box((0.05, 0.05, 0.05), (0, -0.5, 0.025), made_of="ceramic"),
            "table": Box((1, 0.6, 0.05), (1.5, 1.5, 0.75), made_of="wood"),
            "shelf": Box((1, 0.3, 0.05), (1.5, -1.5, 1), made_of="wood", role="static"),
        },
    )
    rubber = UsdShade.Material.Define(stage, "/World/_materials/rubber")
    _tag(rubber.GetPrim(), None, "rubber")
    bottom = UsdGeom.Subset.CreateGeomSubset(
        UsdGeom.Mesh(stage.GetPrimAtPath("/World/mixed/mesh")),
        "bottom",
        UsdGeom.Tokens.face,
        Vt.IntArray([4]),
        "materialBind",
    )
    UsdShade.MaterialBindingAPI.Apply(bottom.GetPrim()).Bind(rubber)
    stage.GetRootLayer().Save()
    physics.add_physics(scene)
    stage = Usd.Stage.Open(str(scene))

    m, com, inertia = _mass(stage, "cup")
    assert m == pytest.approx(MATERIALS["ceramic"].density * 0.08**3, rel=1e-5)
    assert com == pytest.approx([0, 0, 0], abs=1e-6)
    assert inertia == pytest.approx(np.eye(3) * m * 0.08**2 / 6, rel=1e-4, abs=1e-12)
    m, com, _ = _mass(stage, "tray")
    metal = MATERIALS["metal"]
    assert m == pytest.approx(metal.density * metal.thickness * 5 * 0.01, rel=1e-5)
    assert com == pytest.approx([0, 0, -0.01], abs=1e-6)
    m, com, inertia = _mass(stage, "block")
    a, b, c = 0.1, 0.2, 0.05
    assert m == pytest.approx(MATERIALS["plastic"].density * a * b * c, rel=1e-5)
    expected = m / 12 * np.diag([b**2 + c**2, a**2 + c**2, a**2 + b**2])
    assert inertia == pytest.approx(expected, rel=1e-4, abs=1e-12)
    m, _, _ = _mass(stage, "tagged")
    assert m == pytest.approx(MATERIALS["rubber"].density * 0.05**3, rel=1e-5)
    m, _, _ = _mass(stage, "mixed")
    assert m == pytest.approx(MATERIALS["ceramic"].density * 0.05**3, rel=1e-5)
    assert not stage.GetPrimAtPath("/World/table").HasAPI(UsdPhysics.MassAPI)

    bound = {
        name: {_physics_material(c) for c in _colliders(stage, name)}
        for name in ("cup", "tagged", "table", "shelf", "floor")
    }
    assert bound == {
        "cup": {"ceramic"},
        "tagged": {"rubber"},
        "table": {"wood"},
        "shelf": {"wood"},
        "floor": {"generic"},
    }
    materials = {
        _NAMES[api.GetDensityAttr().Get()]: api
        for p in stage.GetPrimAtPath("/World/PhysicsMaterials").GetChildren()
        for api in [UsdPhysics.MaterialAPI(p)]
    }
    assert set(materials) == set(MATERIALS)
    friction = materials["wood"].GetDynamicFrictionAttr().Get()
    assert friction == pytest.approx(MATERIALS["wood"].dynamic_friction)


def test_an_object_sunk_into_a_fixed_collider_is_moved_out(tmp_path):
    scene = tmp_path / "scene.usda"
    _stage(
        scene,
        {
            "table": Box((1, 0.6, 0.05), (0, 0, 0.75)),
            "cup": Box((0.08, 0.08, 0.08), (0, 0, 0.805)),
        },
    )
    physics.add_physics(scene)
    stage = Usd.Stage.Open(str(scene))
    assert _is_body(stage, "cup")
    assert _bounds(stage, "cup")[0, 2] == pytest.approx(0.775, abs=2e-3)


def test_instances_with_different_roles_get_their_own_colliders(tmp_path):
    scene = tmp_path / "scene.usda"
    panel = Box((0.4, 0.4, 0.05))
    copies = [Copy((0, 0, 0.5), "static"), Copy((0, 0, 1.0), "object")]
    _stage(scene, {"panel": panel}, {"panel": copies})
    physics.add_physics(scene)
    stage = Usd.Stage.Open(str(scene))
    assert not _is_body(stage, "panel_0") and _is_body(stage, "panel_1")
    assert {c.GetTypeName() for c in _colliders(stage, "panel_0")} == {"Cube"}
    assert {c.GetTypeName() for c in _colliders(stage, "panel_1")} == {"Mesh"}


def test_instances_with_the_same_role_keep_their_own_materials(tmp_path):
    scene = tmp_path / "scene.usda"
    block = Box((0.1, 0.1, 0.1))
    copies = [
        Copy((-0.5, 0, 0.05), "object", "wood"),
        Copy((0.5, 0, 0.05), "object", "rubber"),
    ]
    _stage(scene, {"block": block}, {"block": copies})
    physics.add_physics(scene)
    stage = Usd.Stage.Open(str(scene))
    for name, expected in (("block_0", "wood"), ("block_1", "rubber")):
        pieces = _colliders(stage, name)
        assert pieces
        assert {_physics_material(piece) for piece in pieces} == {expected}
