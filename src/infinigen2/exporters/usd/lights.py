# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan, Karhan Kayan


import logging
import math

import bpy
import numpy as np

from .nodetree import Trait, source_through_groups, traits

logger = logging.getLogger(__name__)


# Samples of Blender 4.2's scene-linear Cycles blackbody curve, interpolated in mired.
_BLACKBODY_SAMPLES = np.array(
    [
        (83.333333, 0.826983, 0.994074, 1.566848),
        (122.774708, 0.940275, 0.992049, 1.253777),
        (157.158573, 1.055437, 0.981651, 1.012808),
        (177.619893, 1.128385, 0.973459, 0.886897),
        (196.889151, 1.201088, 0.962729, 0.778675),
        (216.543958, 1.278150, 0.949599, 0.679309),
        (236.798484, 1.359865, 0.934336, 0.587855),
        (279.876854, 1.539127, 0.897760, 0.424840),
        (301.659125, 1.631801, 0.877736, 0.355867),
        (323.939099, 1.729501, 0.854184, 0.295642),
        (373.552484, 1.949268, 0.799918, 0.185626),
        (428.082192, 2.194005, 0.735876, 0.098153),
        (474.383302, 2.403604, 0.679030, 0.044210),
        (525.762355, 2.637558, 0.614063, 0.000000),
        (670.690812, 3.281931, 0.428909, 0.000000),
        (765.696784, 3.687956, 0.309876, 0.000000),
        (844.594595, 4.010946, 0.214446, 0.000000),
        (903.342367, 4.241709, 0.146005, 0.000000),
        (967.117988, 4.481683, 0.074669, 0.000000),
        (1036.269430, 4.730582, 0.000537, 0.000000),
        (1140.250855, 5.078296, 0.000000, 0.000000),
        (1250.000000, 5.413859, 0.000000, 0.000000),
    ]
)


def blackbody_rgb(kelvin: float) -> tuple:
    mired = 1e6 / max(800.0, kelvin)
    temperatures, *channels = _BLACKBODY_SAMPLES.T
    return tuple(float(np.interp(mired, temperatures, channel)) for channel in channels)


_CONST_MATH = {
    "ADD": lambda a, b: a + b,
    "SUBTRACT": lambda a, b: a - b,
    "MULTIPLY": lambda a, b: a * b,
    "DIVIDE": lambda a, b: a / b if b else 0.0,
    "POWER": lambda a, b: a**b if a > 0 else 0.0,
    "MINIMUM": min,
    "MAXIMUM": max,
}


def _constant_scalar(sock, stack, light_name: str):
    src, st = source_through_groups(sock, stack)
    if src is None:
        return float(sock.default_value)
    node = src.node
    if node.bl_idname == "ShaderNodeGroup":
        return float(src.default_value)
    if node.bl_idname == "ShaderNodeValue":
        return float(node.outputs[0].default_value)
    if node.bl_idname == "ShaderNodeLightFalloff":
        # Quadratic with no smoothing is the light's own inverse-square falloff
        s = _constant_scalar(node.inputs["Strength"], st, light_name)
        smooth = _constant_scalar(node.inputs["Smooth"], st, light_name) or 0.0
        if src.name != "Quadratic" or smooth > 0:
            logger.warning(
                f"Light {light_name}: Light Falloff {src.name} (smooth {smooth}) "
                "exported as inverse-square"
            )
        return s
    if node.bl_idname == "ShaderNodeTexIES":
        logger.warning(f"Light {light_name}: IES profile dropped, light energy kept")
        return None
    if node.bl_idname == "ShaderNodeLightPath":
        return LIGHT_LIGHTING_RAY.get(src.name)
    if node.bl_idname == "ShaderNodeMapRange":
        return _map_range(node, st, light_name)
    if node.bl_idname == "ShaderNodeClamp":
        v, lo, hi = (_constant_scalar(i, st, light_name) for i in node.inputs[:3])
        return None if None in (v, lo, hi) else min(max(v, lo), hi)
    if node.bl_idname == "ShaderNodeMath" and node.operation in _CONST_MATH:
        a = _constant_scalar(node.inputs[0], st, light_name)
        b = _constant_scalar(node.inputs[1], st, light_name)
        if node.operation == "DIVIDE" and b == 0.0:
            return 0.0  # Cycles' safe division, whatever a is
        if node.operation == "MULTIPLY" and 0.0 in (a, b):
            return 0.0
        if a is None or b is None:
            return None
        v = _CONST_MATH[node.operation](a, b)
        return min(max(v, 0.0), 1.0) if node.use_clamp else v
    if node.bl_idname == "ShaderNodeMath" and node.operation == "ABSOLUTE":
        a = _constant_scalar(node.inputs[0], st, light_name)
        return None if a is None else abs(a)
    return None


LIGHT_LIGHTING_RAY = {
    "Is Camera Ray": 0.0,
    "Is Shadow Ray": 1.0,
    "Is Diffuse Ray": 1.0,
    "Is Glossy Ray": 0.0,
    "Is Singular Ray": 0.0,
    "Is Reflection Ray": 1.0,
    "Is Transmission Ray": 0.0,
    "Is Volume Scatter Ray": 0.0,
    "Ray Depth": 0.0,
    "Diffuse Depth": 0.0,
    "Glossy Depth": 0.0,
    "Transparent Depth": 0.0,
    "Transmission Depth": 0.0,
}


def _map_range(node, stack, name):
    if getattr(node, "data_type", "FLOAT") != "FLOAT":
        return None

    def get(key):
        return _constant_scalar(node.inputs[key], stack, name)

    v, a, b, c, d = (
        get(k) for k in ("Value", "From Min", "From Max", "To Min", "To Max")
    )
    if None in (v, a, b, c, d) or a == b:
        return None
    t = (v - a) / (b - a)
    interp = node.interpolation_type
    if interp == "STEPPED":
        steps = get("Steps")
        if not steps:
            return None
        t = math.floor(t * (steps + 1)) / steps
    elif interp in ("SMOOTHSTEP", "SMOOTHERSTEP"):
        t = min(max(t, 0.0), 1.0)
        t = (
            t * t * (3 - 2 * t)
            if interp == "SMOOTHSTEP"
            else t**3 * (t * (6 * t - 15) + 10)
        )
    elif interp != "LINEAR":
        return None
    if node.clamp and interp in ("LINEAR", "STEPPED"):
        t = min(max(t, 0.0), 1.0)
    return c + t * (d - c)


def _constant_color(sock, stack, name: str):
    src, st = source_through_groups(sock, stack)
    if src is None:
        v = sock.default_value
        return np.array(v[:3] if hasattr(v, "__len__") else (v, v, v), dtype=float)
    node = src.node
    if node.bl_idname == "ShaderNodeGroup":
        v = src.default_value
        return np.array(v[:3] if hasattr(v, "__len__") else (v, v, v), dtype=float)
    if node.bl_idname == "ShaderNodeBlackbody":
        k = _constant_scalar(node.inputs[0], st, name)
        return None if k is None else np.array(blackbody_rgb(k), dtype=float)
    if node.bl_idname == "ShaderNodeRGB":
        return np.array(node.outputs[0].default_value[:3], dtype=float)
    mix_rgb = node.bl_idname == "ShaderNodeMixRGB" or (
        node.bl_idname == "ShaderNodeMix" and node.data_type == "RGBA"
    )
    if mix_rgb and node.blend_type == "MIX":
        ins = [i for i in node.inputs if i.enabled]
        f = _constant_scalar(ins[0], st, name)
        if f is None:
            return None
        f = min(max(f, 0.0), 1.0)
        if f <= 0.0:
            return _constant_color(ins[1], st, name)
        if f >= 1.0:
            return _constant_color(ins[2], st, name)
        a = _constant_color(ins[1], st, name)
        b = _constant_color(ins[2], st, name)
        return None if a is None or b is None else a + f * (b - a)
    v = _constant_scalar(sock, stack, name)
    return None if v is None else np.array((v, v, v), dtype=float)


def _constant_emission(sock, stack, name: str):
    src, st = source_through_groups(sock, stack)
    if src is None:
        return np.zeros(3)
    node = src.node
    t = node.bl_idname
    if t == "ShaderNodeEmission":
        c = _constant_color(node.inputs["Color"], st, name)
        k = _constant_scalar(node.inputs["Strength"], st, name)
        if c is None or k is None:
            logger.warning("Light %s: computed emission input ignored", name)
        return (np.ones(3) if c is None else c) * (1.0 if k is None else k)
    if Trait.NO_SURFACE in traits(node):
        return np.zeros(3)
    if t == "ShaderNodeMixShader":
        f = _constant_scalar(node.inputs[0], st, name)
        if f is not None:
            f = min(max(f, 0.0), 1.0)
            if f <= 0.0:
                return _constant_emission(node.inputs[1], st, name)
            if f >= 1.0:
                return _constant_emission(node.inputs[2], st, name)
        a = _constant_emission(node.inputs[1], st, name)
        b = _constant_emission(node.inputs[2], st, name)
        if a is None or b is None:
            return None
        if f is None:
            logger.warning(f"Light {name}: varying shader mix factor: color only")
            c = a if a.max() >= b.max() else b
            return c / c.max() if c.max() > 0 else c
        return a + f * (b - a)
    if t == "ShaderNodeAddShader":
        a = _constant_emission(node.inputs[0], st, name)
        b = _constant_emission(node.inputs[1], st, name)
        return None if a is None or b is None else a + b
    return None


def bake_light_nodes(light: bpy.types.Light) -> None:
    """Fold a light's node tree into its color and energy, which is all exporters write.

    light must be a disposable copy.
    """
    if not light.use_nodes or light.node_tree is None:
        return
    outs = [n for n in light.node_tree.nodes if n.bl_idname == "ShaderNodeOutputLight"]
    out = next((n for n in outs if n.is_active_output), outs[0] if outs else None)
    rad = (
        _constant_emission(out.inputs["Surface"], (), light.name)
        if out is not None
        else None
    )
    if rad is None:
        logger.warning(
            "Light %s: exporting color and energy of unsupported node tree", light.name
        )
        light.use_nodes = False
        return
    color = np.array(light.color[:3], dtype=float) * rad
    peak = float(color.max())
    if peak > 0:
        light.color = tuple(color / peak)
        light.energy *= peak
    else:
        light.energy = 0.0
    light.use_nodes = False
