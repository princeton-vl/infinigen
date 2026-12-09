# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan

import sys
from dataclasses import astuple
from pathlib import Path

import bpy
import numpy as np
import pytest

from infinigen2 import generate
from infinigen2.exporters.usd.physical_materials import PROP

sys.path.insert(0, str(Path(__file__).parents[2] / "examples/indoor_robotics"))

from physical_materials import (  # noqa: E402
    MATERIALS,
    material_class,
    physical_material,
)


def _material_sphere(name: str, tmp_path: Path, seed: int = 0) -> bpy.types.Object:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    chain = []
    for n in (name, "material_sphere"):
        func, category = generate._resolve_generator(n)
        chain.append((n, category, func))
    rng = np.random.default_rng(seed)
    obj = generate.execute_generators(tmp_path, chain, rng, {})["objects"][0]
    return obj.item()


@pytest.mark.parametrize(
    ("name", "cls"),
    [
        ("wood_grain_rand", "wood"),
        ("metal_brushed_linear_rand", "metal"),
        ("plastic_rand", "plastic"),
        ("ceramic_rand", "ceramic"),
        ("glass_colored_rand", "glass"),
        ("granite_rand", "stone"),
        ("concrete_rand", "concrete"),
        ("bricks_rand", "brick"),
        ("fabric_rand", "fabric"),
        ("leather_rand", "leather"),
        ("leaf_rand", "foliage"),
        ("soil_rand", "soil"),
        ("ice_rand", "ice"),
        ("paint_rand", "generic"),
    ],
)
def test_a_material_of_each_class(tmp_path, name, cls):
    (mat,) = _material_sphere(name, tmp_path).data.materials
    assert material_class(mat) == cls


def test_plain_materials_fall_back_to_principled_values():
    bpy.ops.wm.read_factory_settings(use_empty=True)

    def principled(**inputs):
        mat = bpy.data.materials.new("plain")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes["Principled BSDF"]
        for k, v in inputs.items():
            bsdf.inputs[k].default_value = v
        return mat

    assert material_class(principled()) == "generic"
    assert material_class(principled(Metallic=0.8)) == "metal"
    assert material_class(principled(**{"Transmission Weight": 1.0})) == "glass"
    assert material_class(principled(Alpha=0.1)) == "glass"
    assert material_class(None) == "generic"


def test_nested_helpers_do_not_supply_a_physical_class():
    mat = bpy.data.materials.new("wood_with_layered_noise")
    mat.use_nodes = True
    layer = bpy.data.node_groups.new("color_offset", "ShaderNodeTree")
    helper = bpy.data.node_groups.new("concrete", "ShaderNodeTree")
    layer.nodes.new("ShaderNodeGroup").node_tree = helper
    mat.node_tree.nodes.new("ShaderNodeGroup").node_tree = layer
    assert material_class(mat) == "generic"
    wood = bpy.data.node_groups.new("wood_shader", "ShaderNodeTree")
    mat.node_tree.nodes.new("ShaderNodeGroup").node_tree = wood
    assert material_class(mat) == "wood"


def test_terrazzo_keeps_stone_through_set_material_and_tiles():
    import procfunc as pf

    from infinigen2.shaders.base_materials.terrazzo import terrazzo_rand
    from infinigen2.shaders.composites.tiles import tile_rand

    bpy.ops.wm.read_factory_settings(use_empty=True)
    vec = pf.nodes.shader.coord().uv
    mat = terrazzo_rand(np.random.default_rng(0), vec)
    assert material_class(mat.item()) == "stone"

    bpy.ops.mesh.primitive_cube_add()
    cube = pf.MeshObject(bpy.context.object)
    pf.ops.object.set_material(cube, surface=mat.surface, displacement=mat.displacement)
    assert material_class(cube.item().data.materials[0]) == "stone"

    tiled = tile_rand(np.random.default_rng(1), vector=vec, tile=mat)
    assert material_class(tiled.item()) == "stone"


@pytest.mark.render_gpu
@pytest.mark.parametrize("fast", [False, True])
def test_export_carries_each_material_s_properties(tmp_path, fast):
    from pxr import Usd, UsdShade

    from infinigen2.exporters.usd import BakeSettings, export_usd
    from infinigen2.exporters.usd.instancing import open_from_disk

    obj = _material_sphere("terrazzo_rand", tmp_path)
    assert material_class(obj.data.materials[0]) == "stone"
    path = tmp_path / "terrazzo.usda"
    export_usd(
        objects=[obj],
        export_file=path,
        target="usd_general",
        physical_material=physical_material,
        bake_settings=BakeSettings(fast=fast, texture_res=16, samples=1),
    )
    stage = Usd.Stage.Open(open_from_disk(path))
    materials = [p for p in stage.Traverse() if p.IsA(UsdShade.Material)]
    assert materials
    stone = pytest.approx(astuple(MATERIALS["stone"]))
    assert all(
        list(p.GetAttribute("userProperties:" + PROP).Get()) == stone for p in materials
    )
