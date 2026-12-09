# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: Karhan Kayan, David Yan

import math
import re
from pathlib import Path

import bpy
import numpy as np
import procfunc as pf
import pytest
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from infinigen2 import generate
from infinigen2.exporters.usd import export_usd_physics, import_usd
from infinigen2.exporters.usd.bake import PROP_PREFIX, BakeSettings
from infinigen2.exporters.usd.export import (
    export_scene_to_file,
    export_usd,
)
from infinigen2.exporters.usd.physical_materials import (
    PROP,
    ROLE_PROP,
    PhysicalMaterial,
)
from infinigen2.exporters.util.format import ExportType

from .test_exporters import configure_cube_scene

ROUNDTRIP_MIN_PSNR = 32.0
ROUNDTRIP_MAX_LUM_ERROR = 0.03


@pytest.mark.slow
def test_export_blender_file_and_mesh(
    tmp_path,
):
    objects, camera = configure_cube_scene()

    blend_path = tmp_path / "scene.blend"
    pf.ops.file.save_blend(output_path=blend_path)
    assert blend_path.exists()

    mesh_path = tmp_path / "mesh.ply"
    pf.ops.file.save_mesh(output_path=mesh_path, objects=list(objects))
    assert mesh_path.exists()

    mesh = trimesh.load_mesh(mesh_path, process=False)

    # Basic sanity checks on mesh integrity
    assert mesh.vertices.shape[0] > 0
    assert mesh.faces.shape[0] > 0

    extents = mesh.bounds[1] - mesh.bounds[0]
    # Cube is roughly 4 units in each dimension
    assert np.all(extents > 3.9), f"Mesh extents too small: {extents}"
    assert np.all(extents < 4.1), f"Mesh extents too large: {extents}"


def _material_sphere(tmp_path: Path, material: str, seed: int = 0) -> pf.MeshObject:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    chain = []
    for name in (material, "material_sphere"):
        func, category = generate._resolve_generator(name)
        chain.append((name, category, func))
    rng = np.random.default_rng(seed)
    sphere = generate.execute_generators(tmp_path, chain, rng, {})["objects"][0]
    for obj in list(bpy.data.objects):
        if obj != sphere.item():
            bpy.data.objects.remove(obj)
    bpy.context.scene.world = None
    return sphere


def _render(tmp_path: Path, name: str) -> np.ndarray:
    from PIL import Image

    scene = bpy.context.scene
    cam = bpy.data.objects.new("test_camera", bpy.data.cameras.new("test_camera"))
    cam.location = (2.6, -2.6, 2.4)
    cam.rotation_euler = np.deg2rad((60, 0, 45))
    sun = bpy.data.objects.new("test_sun", bpy.data.lights.new("test_sun", "SUN"))
    sun.data.energy = 3.0
    sun.rotation_euler = np.deg2rad((40, 0, -30))
    for obj in (cam, sun):
        scene.collection.objects.link(obj)
    scene.camera = cam
    world = bpy.data.worlds.new("test_world")
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (0.4, 0.45, 0.5, 1)
    scene.world = world
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 128
    scene.cycles.use_denoising = True
    scene.render.resolution_x = scene.render.resolution_y = 128
    scene.render.filepath = str(tmp_path / f"{name}.png")
    bpy.ops.render.render(write_still=True)
    image = Image.open(scene.render.filepath).convert("RGB")
    return np.asarray(image, float) / 255


def _import_usd(path: Path) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    import_usd(path)


def _scene_snapshot() -> dict:
    return {
        "objects": sorted(o.name for o in bpy.data.objects),
        "materials": sorted(
            (m.name, len(m.node_tree.nodes)) for m in bpy.data.materials if m.node_tree
        ),
        "images": sorted(i.name for i in bpy.data.images),
        "film_exposure": bpy.context.scene.cycles.film_exposure,
        "sample_clamp_direct": bpy.context.scene.cycles.sample_clamp_direct,
        "engine": bpy.context.scene.render.engine,
    }


@pytest.mark.render_gpu
@pytest.mark.slow
@pytest.mark.parametrize("format", ["usdc", "usda", "fbx", "obj"])
def test_export_formats(tmp_path, format):
    sphere = _material_sphere(tmp_path, "bricks_rand")
    path = export_scene_to_file([sphere], tmp_path / f"scene.{format}")
    assert path.exists() and path.stat().st_size > 0
    assert any((tmp_path / "textures").iterdir())


@pytest.mark.slow
def test_export_evaluates_modifiers_like_a_render(tmp_path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_cube_add()
    cube = bpy.context.object
    subsurf = cube.modifiers.new("subsurf", "SUBSURF")
    subsurf.levels, subsurf.render_levels = 0, 2
    subsurf.show_viewport = False
    export_usd(objects=[cube], export_file=tmp_path / "scene.usda")
    assert (subsurf.show_viewport, subsurf.levels) == (False, 0)
    _import_usd(tmp_path / "scene.usda")
    (mesh,) = [o.data for o in bpy.data.objects if o.type == "MESH"]
    assert len(mesh.polygons) == 6 * 4**2


@pytest.mark.slow
@pytest.mark.parametrize(
    "indices,expected",
    [
        ([1, 1, 1, 2, 2, 2], ["blue"] * 3 + ["red"] * 3),
        ([2] * 6, ["blue"] * 6),
    ],
)
def test_faces_keep_their_materials(tmp_path, indices, expected):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_cube_add()
    cube = bpy.context.object
    cube.data.materials.append(None)
    for name, color in (("red", (1, 0, 0, 1)), ("blue", (0, 0, 1, 1))):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        mat.node_tree.nodes["Principled BSDF"].inputs[0].default_value = color
        cube.data.materials.append(mat)
    cube.data.polygons.foreach_set("material_index", indices)
    export_usd(objects=[cube], export_file=tmp_path / "scene.usda")
    _import_usd(tmp_path / "scene.usda")
    (obj,) = [o for o in bpy.data.objects if o.type == "MESH"]
    names = [obj.material_slots[p.material_index].name for p in obj.data.polygons]
    assert sorted(names) == expected


@pytest.mark.slow
def test_export_without_objects_takes_the_rendered_scene(tmp_path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_cube_add()
    bpy.ops.mesh.primitive_uv_sphere_add()
    bpy.context.object.hide_render = True
    bpy.ops.object.light_add(type="POINT")
    bpy.ops.object.camera_add()
    export_usd(export_file=tmp_path / "scene.usda", environment=False)
    text = (tmp_path / "scene.usda").read_text()
    assert 'def Mesh "Cube' in text and '"Sphere' not in text
    assert "SphereLight" in text and 'def Camera "Camera' in text


def test_export_skips_collections_hidden_through_a_parent(tmp_path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_cube_add()
    parent = bpy.data.collections.new("placeholders")
    child = bpy.data.collections.new("placeholders:rocks")
    bpy.context.scene.collection.children.link(parent)
    parent.children.link(child)
    parent.hide_render = True
    sphere = bpy.data.objects.new("Sphere", bpy.data.meshes.new("Sphere"))
    sphere.data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    child.objects.link(sphere)
    bpy.context.view_layer.update()
    export_usd(export_file=tmp_path / "scene.usda", environment=False)
    text = (tmp_path / "scene.usda").read_text()
    assert 'def Mesh "Cube' in text and '"Sphere' not in text


def _hidden_emitter_of_five_leaves() -> bpy.types.Object:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_ico_sphere_add(radius=0.1, location=(5, 0, 0))
    leaf = bpy.context.object
    leaf.name = "Leaf"
    bpy.ops.mesh.primitive_plane_add(size=2)
    emitter = bpy.context.object
    emitter.name = "Emitter"
    emitter.modifiers.new("leaves", "PARTICLE_SYSTEM")
    settings = emitter.particle_systems[0].settings
    settings.type = "HAIR"
    settings.count = 5
    settings.render_type = "OBJECT"
    settings.instance_object = leaf
    emitter.show_instancer_for_render = False
    return leaf


def test_hidden_emitter_keeps_its_particles(tmp_path):
    _hidden_emitter_of_five_leaves()
    export_usd(export_file=tmp_path / "scene.usda", environment=False)
    text = (tmp_path / "scene.usda").read_text()
    assert 'def Xform "Emitter"' not in text
    assert text.count('def Xform "Emitter_instance') == 5


def _cube(material: bpy.types.Material, x: float = 0.0) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(location=(x, 0, 0))
    bpy.context.object.data.materials.append(material)
    return bpy.context.object


def _principled(name: str, **inputs) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    for socket, value in inputs.items():
        mat.node_tree.nodes["Principled BSDF"].inputs[socket].default_value = value
    return mat


@pytest.mark.render_gpu
@pytest.mark.slow
def test_rtx_target_authors_omnisurface_from_the_baked_scene(tmp_path):
    from PIL import Image

    bpy.ops.wm.read_factory_settings(use_empty=True)
    level, metallic, glass = "Specular IOR Level", "Metallic", "Transmission Weight"
    materials = {
        "low": {level: 0.25},
        "high": {level: 1.0},
        "glass": {level: 1.0, glass: 1.0},
        "metal": {level: 0.25, metallic: 1.0},
        "unset": {},
        "textured": {},
    }
    cubes = [
        _cube(_principled(name, **inputs), 3.0 * i)
        for i, (name, inputs) in enumerate(materials.items())
    ]
    nt = bpy.data.materials["textured"].node_tree
    checker = nt.nodes.new("ShaderNodeTexChecker")
    scaled = nt.nodes.new("ShaderNodeMath")
    scaled.operation = "MULTIPLY_ADD"
    scaled.inputs[1].default_value, scaled.inputs[2].default_value = 0.75, 0.25
    nt.links.new(checker.outputs["Fac"], scaled.inputs[0])
    nt.links.new(scaled.outputs[0], nt.nodes["Principled BSDF"].inputs[level])
    nt.links.new(checker.outputs["Color"], nt.nodes["Principled BSDF"].inputs[0])
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    bpy.context.scene.collection.objects.link(camera)
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    export_usd(
        cubes,
        cameras=[camera],
        environment=world,
        export_file=tmp_path / "scene.usda",
        environment_res=16,
        bake_settings=BakeSettings(texture_res=32, workers=1),
        target="rtx",
    )

    stage = Usd.Stage.Open(str(tmp_path / "scene.usda"))
    prims = list(stage.Traverse())
    surfaces = {
        p.GetParent().GetName(): UsdShade.Shader(p)
        for p in prims
        if p.GetName() == "OmniSurface"
    }

    def specular(name):
        ior = surfaces[name].GetInput("specular_reflection_ior").Get()
        return pytest.approx(ior, abs=1e-3), surfaces[name].GetInput(
            "specular_reflection_weight"
        ).Get()

    # the IOR of F0(1.5) = 0.04 doubled: (1 + 0.08**0.5) / (1 - 0.08**0.5)
    higher = 1.7888
    assert specular("low") == (1.5, 0.5)
    assert specular("high") == (higher, 1.0)
    assert specular("glass") == (1.5, 1.0)
    assert specular("metal") == (1.5, 1.0)
    assert specular("unset") == (1.5, 1.0)
    assert specular("textured") == (higher, None)
    assert surfaces["glass"].GetInput("enable_specular_transmission").Get() is True
    weight = surfaces["textured"].GetInput("specular_reflection_weight_image")
    assert weight.Get().path.endswith("_specular_rtx_weight.png")
    with Image.open(tmp_path / weight.Get().path) as image:
        assert {64, 255} <= set(np.unique(image))
    base = surfaces["textured"].GetInput("diffuse_reflection_color_image")
    assert base.GetAttr().GetColorSpace() == "raw"

    (camera_prim,) = [p for p in prims if p.IsA(UsdGeom.Camera)]
    names = ("exposure:time", "exposure:fStop", "exposure:iso", "exposure:responsivity")
    exposure = [camera_prim.GetAttribute(n).Get() for n in names]
    assert exposure == [1.0, 1.0, 100.0, 1.0]
    (dome,) = [p for p in prims if p.GetTypeName() == "DomeLight"]
    ops = UsdGeom.Xformable(dome).GetOrderedXformOps()
    assert ops[-1].GetOpName() == "xformOp:rotateXYZ:rtx"


@pytest.mark.render_gpu
@pytest.mark.slow
def test_bakes_only_the_parameters_that_vary(tmp_path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mat = _principled("holes", Roughness=0.35)
    nt = mat.node_tree
    first = nt.nodes["Principled BSDF"]
    checker = nt.nodes.new("ShaderNodeTexChecker")
    nt.links.new(checker.outputs["Fac"], first.inputs["Alpha"])
    cube = _cube(mat)
    settings = BakeSettings(texture_res=32, workers=1)
    export_usd([cube], tmp_path / "alone", bake_settings=settings)
    baked = sorted(p.name for p in (tmp_path / "alone" / "textures").iterdir())
    assert baked == ["Cube_alpha.png"]

    second = nt.nodes.new("ShaderNodeBsdfPrincipled")
    second.inputs["Base Color"].default_value = (0, 1, 0, 1)
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(first.outputs[0], mix.inputs[1])
    nt.links.new(second.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    export_usd([cube], tmp_path / "mixed", bake_settings=settings)
    baked = {p.name for p in (tmp_path / "mixed" / "textures").iterdir()}
    assert {"Cube_alpha.png", "Cube_base_color.exr"} <= baked


@pytest.mark.render_gpu
@pytest.mark.slow
def test_camera_background_survives_the_round_trip(tmp_path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    world = bpy.data.worlds.new("sky")
    world.use_nodes = True
    nt = world.node_tree
    seen = nt.nodes.new("ShaderNodeBackground")
    seen.inputs["Color"].default_value = (1, 0, 0, 1)
    ray = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(ray.outputs["Is Camera Ray"], mix.inputs[0])
    nt.links.new(nt.nodes["Background"].outputs[0], mix.inputs[1])
    nt.links.new(seen.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], nt.nodes["World Output"].inputs["Surface"])
    export_usd(
        [_cube(_principled("grey"))],
        tmp_path,
        environment=world,
        environment_res=16,
        target="usd_general",
    )
    # Blender's USD import only converts the DomeLight when the scene has a world
    bpy.ops.wm.read_factory_settings(use_empty=False)
    import_usd(tmp_path / "scene.usdc")
    nodes = bpy.context.scene.world.node_tree.nodes
    images = {n.image.name for n in nodes if n.bl_idname == "ShaderNodeTexEnvironment"}
    assert images == {"world.exr", "world_camera.exr"}
    assert sum(n.bl_idname == "ShaderNodeMixShader" for n in nodes) == 1


@pytest.mark.render_gpu
@pytest.mark.slow
@pytest.mark.parametrize("fast", [False, True])
def test_export_leaves_scene_unchanged(tmp_path, fast):
    sphere = _material_sphere(tmp_path, "metal_splats_rand")
    bpy.context.scene.cycles.film_exposure = 2.0
    bpy.context.scene.cycles.sample_clamp_direct = 10.0
    before = _scene_snapshot()
    results = export_usd(
        objects=[sphere],
        output_folder=tmp_path,
        bake_settings=BakeSettings(texture_res=128, fast=fast),
    )
    assert results[ExportType.MESH] == [tmp_path / "scene.usdc"]
    assert _scene_snapshot() == before


def _texture_pixels(folder: Path) -> dict:
    import OpenEXR
    from PIL import Image

    out = {}
    for path in sorted(folder.iterdir()):
        if path.suffix == ".exr":
            with OpenEXR.File(str(path)) as image:
                out[path.name] = image.channels()["RGB"].pixels.copy()
        else:
            with Image.open(path) as image:
                out[path.name] = np.array(image, np.float32) / 255
    return out


@pytest.mark.render_gpu
@pytest.mark.slow
def test_fast_bake_workers_match_baking_in_process(tmp_path):
    sphere = _material_sphere(tmp_path, "metal_splats_rand").item()
    other = sphere.copy()
    other.data = sphere.data.copy()
    other.data.materials[0] = sphere.data.materials[0].copy()
    other.location.x += 3
    bpy.context.scene.collection.objects.link(other)
    spheres = [sphere, other]
    two = BakeSettings(texture_res=128, workers=2)
    export_usd(spheres, tmp_path / "workers", bake_settings=two)
    one = BakeSettings(texture_res=128, workers=1)
    export_usd(spheres, tmp_path / "alone", bake_settings=one)

    workers = _texture_pixels(tmp_path / "workers" / "textures")
    alone = _texture_pixels(tmp_path / "alone" / "textures")
    assert workers.keys() == alone.keys() and len(alone) > 4
    for name in alone:
        np.testing.assert_allclose(workers[name], alone[name], atol=1e-3, err_msg=name)


@pytest.mark.render_gpu
@pytest.mark.slow
def test_fast_bake_falls_back_once_per_material_with_a_warning(tmp_path, caplog):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mat = bpy.data.materials.new("rim")
    mat.use_nodes = True
    nt = mat.node_tree
    fresnel = nt.nodes.new("ShaderNodeFresnel")
    nt.links.new(fresnel.outputs[0], nt.nodes["Principled BSDF"].inputs["Roughness"])
    cubes = []
    for x in (0, 3):
        bpy.ops.mesh.primitive_cube_add(size=1 + x, location=(x, 0, 0))
        bpy.context.object.data.materials.append(mat)
        cubes.append(bpy.context.object)
    settings = BakeSettings(texture_res=32, workers=1)
    with caplog.at_level("WARNING", logger="infinigen2.exporters.usd"):
        export_usd(cubes, tmp_path, bake_settings=settings)
    warnings = [r.getMessage() for r in caplog.records if "rim" in r.getMessage()]
    assert len(warnings) == 1 and "ShaderNodeFresnel" in warnings[0]
    assert len(list((tmp_path / "textures").glob("*_roughness.png"))) == 2


def test_every_shader_node_is_classified():
    from infinigen2.exporters.usd.nodetree import NODE_TRAITS

    nodes = {
        name
        for name in dir(bpy.types)
        if name.startswith("ShaderNode")
        and name != "ShaderNode"
        and issubclass(getattr(bpy.types, name), bpy.types.ShaderNode)
    }
    assert len(nodes) > 80
    assert nodes <= set(NODE_TRAITS)


@pytest.mark.render_gpu
@pytest.mark.slow
@pytest.mark.parametrize("material", ["metal_splats_rand", "fabric_rand"])
def test_fast_bake_matches_the_reference_bake(tmp_path, material):
    from scipy import ndimage

    sphere = _material_sphere(tmp_path, material)
    out = {}
    for fast in (True, False):
        folder = tmp_path / ("fast" if fast else "reference")
        settings = BakeSettings(
            texture_res=256, samples=16, workers=1, margin=0, fast=fast
        )
        export_usd([sphere], folder, bake_settings=settings)
        out[fast] = _texture_pixels(folder / "textures")
    assert out[True].keys() == out[False].keys() and len(out[True]) > 3
    # a normal bake clears to the neutral normal, the others to black
    lit = [
        np.any(np.atleast_3d(t) > 0, axis=-1)
        for name, t in out[False].items()
        if "normal" not in name
    ]
    covered = np.any(lit, axis=0)
    inside = ndimage.binary_erosion(covered, iterations=2)
    assert 0.2 < inside.mean() < 0.95
    for name, reference in out[False].items():
        a, b = (
            np.asarray(reference, np.float64),
            np.asarray(out[True][name], np.float64),
        )
        a, b = a[inside], b[inside]
        scale = max(np.abs(a).max(), 1.0)
        psnr = 10 * np.log10(1 / max(np.mean(((a - b) / scale) ** 2), 1e-12))
        assert psnr > 27, f"{name}: {psnr:.1f} dB"


@pytest.mark.render_gpu
@pytest.mark.slow
@pytest.mark.parametrize(
    "material",
    [
        "metal_splats_rand",
        "metal_hammered_rand",
        "glass_colored_rand",
        "glass_no_refraction_rand",
        "fabric_rand",
        "leaf_rand",
        "plastic_translucent_rand",
        "wood_grain_rand",
        "bricks_rand",
    ],
)
def test_usd_roundtrip_matches_cycles(tmp_path, material):
    sphere = _material_sphere(tmp_path, material)
    export_usd(
        objects=[sphere],
        output_folder=tmp_path / "export",
        bake_settings=BakeSettings(texture_res=512),
    )
    direct = _render(tmp_path, "direct")
    _import_usd(tmp_path / "export" / "scene.usdc")
    roundtrip = _render(tmp_path, "roundtrip")

    psnr = 10 * np.log10(1 / max(((direct - roundtrip) ** 2).mean(), 1e-12))
    lum = np.array([0.2126, 0.7152, 0.0722])
    lum_error = abs((roundtrip @ lum).mean() / (direct @ lum).mean() - 1)
    assert psnr >= ROUNDTRIP_MIN_PSNR, f"{material}: {psnr:.1f} dB"
    assert lum_error <= ROUNDTRIP_MAX_LUM_ERROR, f"{material}: {lum_error:.2f}"


@pytest.mark.render_gpu
@pytest.mark.slow
def test_importing_twice_preserves_existing_materials_and_ray_tricks(tmp_path):
    from infinigen2.shaders.base_materials.emissive_nonblocking import (
        lamp_bulb_nonemissive,
    )

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bulb = pf.ops.primitives.mesh_uv_sphere(radius=0.1)
    pf.ops.object.set_material(bulb, material=lamp_bulb_nonemissive())
    export_usd(
        objects=[bulb],
        export_file=tmp_path / "scene.usda",
        bake_settings=BakeSettings(texture_res=64),
    )

    text = (tmp_path / "scene.usda").read_text()
    for flag in ("doNotCastShadows", "invisibleToSecondaryRays"):
        constant = rf'bool primvars:{flag} = 1 \(\s*interpolation = "constant"'
        assert re.search(constant, text), flag
    _import_usd(tmp_path / "scene.usda")
    mat = next(m for m in bpy.data.materials if m.get(PROP_PREFIX + "ray_mode"))
    assert mat[PROP_PREFIX + "ray_mode"] == "camera_only"
    assert any(n.bl_idname == "ShaderNodeLightPath" for n in mat.node_tree.nodes)
    nodes = set(mat.node_tree.nodes)
    existing = bpy.data.materials.new("unrelated")
    existing.use_nodes = True
    existing[PROP_PREFIX + "ray_mode"] = "camera_only"
    initial = set(existing.node_tree.nodes)
    second = import_usd(tmp_path / "scene.usda")
    assert second.all_objects
    assert set(mat.node_tree.nodes) == nodes
    assert set(existing.node_tree.nodes) == initial


def _direction_world() -> bpy.types.World:
    world = bpy.data.worlds.new("direction_world")
    world.use_nodes = True
    nt = world.node_tree
    coord = nt.nodes.new("ShaderNodeTexCoord")
    remap = nt.nodes.new("ShaderNodeVectorMath")
    remap.operation = "MULTIPLY_ADD"
    remap.inputs[1].default_value = remap.inputs[2].default_value = (0.5, 0.5, 0.5)
    nt.links.new(coord.outputs["Generated"], remap.inputs[0])
    nt.links.new(remap.outputs[0], nt.nodes["Background"].inputs["Color"])
    return world


def _render_panorama(tmp_path: Path, name: str) -> np.ndarray:
    import OpenEXR

    scene = bpy.context.scene
    cam = bpy.data.objects.new("pano_camera", bpy.data.cameras.new("pano_camera"))
    cam.data.type = "PANO"
    cam.data.panorama_type = "EQUIRECTANGULAR"
    cam.rotation_euler = np.deg2rad((90, 0, 30))
    scene.collection.objects.link(cam)
    scene.camera = cam
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
    scene.render.resolution_x, scene.render.resolution_y = 64, 32
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.filepath = str(tmp_path / f"{name}.exr")
    bpy.ops.render.render(write_still=True)
    with OpenEXR.File(scene.render.filepath) as image:
        return image.channels()["RGBA"].pixels[..., :3].copy()


@pytest.mark.render_gpu
@pytest.mark.slow
def test_environment_keeps_its_orientation(tmp_path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ball = pf.ops.primitives.mesh_uv_sphere(radius=0.1)
    world = bpy.context.scene.world = _direction_world()
    direct = _render_panorama(tmp_path, "direct")
    export_usd(
        objects=[ball],
        output_folder=tmp_path / "export",
        environment=world,
        bake_settings=BakeSettings(texture_res=16),
        environment_res=256,
        target="usd_general",
    )
    # Blender's USD import only converts the DomeLight when the scene has a world
    bpy.ops.wm.read_factory_settings(use_empty=False)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.wm.usd_import(filepath=str(tmp_path / "export" / "scene.usdc"))
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    roundtrip = _render_panorama(tmp_path, "roundtrip")
    assert np.abs(roundtrip - direct).mean() < 0.02


@pytest.mark.render_gpu
@pytest.mark.slow
@pytest.mark.parametrize(
    "target, intensity", [("usd_general", 3.0), ("rtx", 3.0 / math.pi)]
)
def test_target_scales_the_sun_and_import_usd_restores_it(tmp_path, target, intensity):
    sphere = _material_sphere(tmp_path, "glass_colored_rand")
    sun = bpy.data.objects.new("test_sun", bpy.data.lights.new("test_sun", "SUN"))
    sun.data.energy = 3.0
    cam = bpy.data.objects.new("test_cam", bpy.data.cameras.new("test_cam"))
    for obj in (sun, cam):
        bpy.context.scene.collection.objects.link(obj)
    export_usd(
        objects=[sphere],
        lights=[sun],
        cameras=[cam],
        export_file=tmp_path / "scene.usda",
        bake_settings=BakeSettings(texture_res=64),
        environment=False,
        target=target,
    )
    text = (tmp_path / "scene.usda").read_text()
    found = re.findall(r"float inputs:intensity = ([-+.\de]+)", text)
    assert [round(float(v), 5) for v in found] == [round(intensity, 5)]
    assert sun.data.energy == 3.0
    assert "float exposure:time = 1" in text
    assert "float exposure:responsivity = 1" in text
    bpy.ops.wm.read_factory_settings(use_empty=True)
    (imported,) = import_usd(tmp_path / "scene.usda").lights
    assert imported.item().data.energy == pytest.approx(3.0, rel=1e-5)


@pytest.mark.render_gpu
@pytest.mark.slow
def test_particles_are_instances_of_one_baked_mesh(tmp_path):
    leaf = _hidden_emitter_of_five_leaves()
    leaf["tag"] = "leafy"
    mat = bpy.data.materials.new("leaf")
    mat.use_nodes = True
    nt = mat.node_tree
    noise = nt.nodes.new("ShaderNodeTexNoise")
    nt.links.new(noise.outputs["Color"], nt.nodes["Principled BSDF"].inputs[0])
    leaf.data.materials.append(mat)
    export_usd(
        export_file=tmp_path / "scene.usda",
        environment=False,
        bake_settings=BakeSettings(texture_res=32),
    )
    text = (tmp_path / "scene.usda").read_text()
    assert text.count("instanceable = true") == 6
    assert text.count("def Mesh") == 1 and "__export_original" not in text
    assert 'def Xform "Leaf"' in text and 'userProperties:tag = "leafy"' in text
    _import_usd(tmp_path / "scene.usda")
    depsgraph = bpy.context.evaluated_depsgraph_get()
    meshes = [i.object for i in depsgraph.object_instances if i.object.type == "MESH"]
    assert len(meshes) == 6 and len(bpy.data.meshes) == 1


def _read_physics(layer: Path) -> dict:
    stage = Usd.Stage.Open(str(layer))
    out = {"scene": any(p.IsA(UsdPhysics.Scene) for p in stage.Traverse())}
    xforms = UsdGeom.XformCache(0)
    box = UsdGeom.BBoxCache(0, ["default", "guide"], useExtentsHint=False)
    for prim in stage.GetDefaultPrim().GetChildren():
        shapes = [
            p.GetTypeName()
            for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
            if p.HasAPI(UsdPhysics.CollisionAPI)
        ]
        z = xforms.GetLocalToWorldTransform(prim).ExtractTranslation()[2]
        r = box.ComputeWorldBound(prim).ComputeAlignedRange()
        out[prim.GetName()] = [
            prim.HasAPI(UsdPhysics.RigidBodyAPI),
            sorted(set(shapes)),
            z,
            [list(r.GetMin()), list(r.GetMax())],
        ]
    return out


@pytest.mark.slow
def test_physics_gives_objects_bodies_and_everything_colliders(tmp_path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    building = []
    for i, x in enumerate((0, 4)):
        bpy.ops.mesh.primitive_plane_add(size=4, location=(x, 0, 0))
        bpy.context.object.name = f"floor_0{i}"
        building.append(bpy.context.object)
    bpy.ops.mesh.primitive_plane_add(
        size=2.5, location=(1.99, 0, 1.25), rotation=(0, -np.pi / 2, 0)
    )
    bpy.context.object.name = "wall"
    building.append(bpy.context.object)
    bpy.ops.mesh.primitive_cube_add(location=(0, 0, 0.75))
    table = bpy.context.object
    table.name, table.scale = "table", (0.5, 0.3, 0.025)
    bpy.ops.mesh.primitive_torus_add(major_radius=1.5, minor_radius=0.03)
    trim = bpy.context.object
    trim.name = "trim"
    for name, size, location in (
        ("cup", 0.08, (0, 0, 0.815)),
        ("towel_hook", 0.05, (1.5, 0, 1.5)),
        ("floater", 0.05, (-1.5, 0, 2.0)),
        ("sunk", 0.06, (0.3, 0, 0.795)),
    ):
        bpy.ops.mesh.primitive_cube_add(size=size, location=location)
        bpy.context.object.name = name
    results = export_usd(
        export_file=tmp_path / "scene.usda",
        environment=False,
        physics=True,
        static_objects=building,
        no_collision_objects=[trim],
        bake_settings=BakeSettings(texture_res=16),
    )
    assert not any(ROLE_PROP in obj for obj in [*building, trim])
    scene = tmp_path / "scene.usda"
    assert results[ExportType.MESH] == [scene]
    assert sorted(tmp_path.glob("*.usd*")) == [scene]
    bodies = _read_physics(scene)
    assert bodies.pop("scene")
    assert bodies["cup"][:2] == [True, ["Mesh"]]
    assert bodies["cup"][2] == pytest.approx(0.815, abs=1e-4)
    assert bodies["sunk"][2] == pytest.approx(0.806, abs=2e-3)
    floor, wall = bodies["floor_00"], bodies["wall"]
    assert floor[:2] == [False, ["Cube"]] and wall[:2] == [False, ["Cube"]]
    assert floor[3][1][2] == pytest.approx(0, abs=1e-4)
    assert floor[3][0][2] == pytest.approx(-0.1, abs=1e-4)
    assert wall[3][0][0] == pytest.approx(1.99, abs=1e-4)
    assert wall[3][1][0] == pytest.approx(2.09, abs=1e-4)
    assert bodies["trim"][:2] == [False, []]
    for name in ("table", "towel_hook", "floater"):
        assert bodies[name][0] is False and bodies[name][1], name


@pytest.mark.slow
def test_physics_weighs_objects_by_the_physical_material_given(tmp_path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_plane_add(size=4)
    floor = bpy.context.object
    mats = {}
    for name, x in (("metal", 0.0), ("plain", 0.5)):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bpy.ops.mesh.primitive_cube_add(size=0.1, location=(x, 0, 0.05))
        bpy.context.object.name = name
        bpy.context.object.data.materials.append(mat)
        mats[name] = mat
    metal = PhysicalMaterial(7850.0, 0.625, 0.5, 0.001)
    export_usd_physics(
        export_file=tmp_path / "scene.usda",
        environment=False,
        static_objects=[floor],
        physical_material=lambda mat: metal if mat.name == "metal" else None,
        bake_settings=BakeSettings(texture_res=16),
    )
    assert PROP not in mats["metal"]
    stage = Usd.Stage.Open(str(tmp_path / "scene.usda"))
    for name, density in (("metal", metal.density), ("plain", 1000.0)):
        mass = UsdPhysics.MassAPI(stage.GetPrimAtPath(f"/World/{name}")).GetMassAttr()
        assert mass.Get() == pytest.approx(density * 0.1**3, rel=1e-3)


@pytest.mark.parametrize("instancing", [True, False])
def test_collection_instances_keep_per_placement_roles(tmp_path, instancing):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    parts = bpy.data.collections.new("parts")
    mesh = bpy.data.meshes.new("panel")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    template = bpy.data.objects.new("panel", mesh)
    template[ROLE_PROP] = "fixture"
    parts.objects.link(template)
    placed = []
    for index, role in enumerate(("static", "object")):
        instance = bpy.data.objects.new(f"assembly_{index}", None)
        bpy.context.scene.collection.objects.link(instance)
        instance.instance_type = "COLLECTION"
        instance.instance_collection = parts
        instance.location.x = index * 2
        instance[ROLE_PROP] = role
        placed.append(instance)
    bpy.context.view_layer.update()
    file = tmp_path / "placed.usda"
    export_usd(placed, export_file=file, instancing=instancing, target="usd_general")
    stage = Usd.Stage.Open(str(file))
    roles = {
        p.GetAttribute("userProperties:" + ROLE_PROP).Get()
        for p in stage.GetDefaultPrim().GetChildren()
        if p.GetAttribute("userProperties:" + ROLE_PROP)
    }
    assert roles == {"static", "object"}


@pytest.mark.render_gpu
@pytest.mark.parametrize("environment,domes", [(None, 1), (False, 0)])
def test_an_object_selection_carries_the_scene_world_unless_declined(
    tmp_path, environment, domes
):
    bpy.context.scene.world = _direction_world()
    export_usd(
        [pf.MeshObject(_cube(_principled("plain")))],
        environment=environment,
        export_file=tmp_path / "scene.usda",
        environment_res=16,
        bake_settings=BakeSettings(texture_res=32, workers=1),
    )

    stage = Usd.Stage.Open(str(tmp_path / "scene.usda"))
    assert sum(p.GetTypeName() == "DomeLight" for p in stage.Traverse()) == domes
