# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

import bpy
import numpy as np
import pytest

from infinigen2.exporters.usd import bake, lights


def test_slow_bake_rejects_workers():
    assert bake.BakeSettings(fast=False, workers=1).fast is False
    with pytest.raises(ValueError, match="fast=True"):
        bake.BakeSettings(fast=False, workers=4)


@pytest.mark.parametrize(
    ("kelvin", "expected"),
    [
        (700, (5.41329, 0, 0)),
        (3000, (1.77038, 0.84471, 0.27213)),
        (12000, (0.82630, 0.99451, 1.56631)),
    ],
)
def test_light_blackbody_matches_cycles(kelvin, expected):
    np.testing.assert_allclose(lights.blackbody_rgb(kelvin), expected, atol=0.006)


@pytest.mark.parametrize(
    ("fac", "expected"), [(0.0, (1.0, 0.0, 0.0)), (1.0, (0.0, 1.0, 0.0))]
)
def test_light_mix_short_circuits_zero_and_one(fac, expected):
    light = bpy.data.lights.new("mix-short-circuit", "POINT")
    try:
        light.use_nodes = True
        nt = light.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputLight")
        emit = nt.nodes.new("ShaderNodeEmission")
        color_mix = nt.nodes.new("ShaderNodeMix")
        color_mix.data_type = "RGBA"
        ins = [i for i in color_mix.inputs if i.enabled]
        ins[0].default_value = fac
        noise = nt.nodes.new("ShaderNodeTexNoise")
        if fac == 0.0:
            ins[1].default_value = (*expected, 1.0)
            nt.links.new(noise.outputs["Color"], ins[2])
        else:
            nt.links.new(noise.outputs["Color"], ins[1])
            ins[2].default_value = (*expected, 1.0)
        nt.links.new(color_mix.outputs["Result"], emit.inputs["Color"])
        shader_mix = nt.nodes.new("ShaderNodeMixShader")
        shader_mix.inputs[0].default_value = fac
        unsupported = nt.nodes.new("ShaderNodeBsdfDiffuse")
        if fac == 0.0:
            nt.links.new(emit.outputs[0], shader_mix.inputs[1])
            nt.links.new(unsupported.outputs[0], shader_mix.inputs[2])
        else:
            nt.links.new(unsupported.outputs[0], shader_mix.inputs[1])
            nt.links.new(emit.outputs[0], shader_mix.inputs[2])
        nt.links.new(shader_mix.outputs[0], out.inputs["Surface"])

        lights.bake_light_nodes(light)
        assert not light.use_nodes
        np.testing.assert_allclose(tuple(light.color), expected, atol=1e-6)
    finally:
        bpy.data.lights.remove(light)


@pytest.mark.parametrize("bumped", [False, True])
def test_fast_bake_declines_colour_from_bumped_normal(bumped):
    from infinigen2.exporters.usd.fast import texel_render

    mat = bpy.data.materials.new("normal_driven")
    try:
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        geometry = nt.nodes.new("ShaderNodeNewGeometry")
        nt.links.new(geometry.outputs["Normal"], bsdf.inputs["Base Color"])
        if bumped:
            displacement = nt.nodes.new("ShaderNodeDisplacement")
            noise = nt.nodes.new("ShaderNodeTexNoise")
            nt.links.new(noise.outputs["Fac"], displacement.inputs["Height"])
            out = nt.nodes["Material Output"]
            nt.links.new(displacement.outputs[0], out.inputs["Displacement"])
        assert bool(texel_render.unsupported((mat,))) is bumped
    finally:
        bpy.data.materials.remove(mat)
