# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan, Karhan Kayan


from collections.abc import Iterator
from enum import Flag, auto

import bpy


class Trait(Flag):
    NONE = 0
    FAST_UNSUPPORTED = auto()
    COORDINATE = auto()
    PROCEDURAL = auto()
    SHADING_NORMAL = auto()
    PERTURBS_NORMAL = auto()
    CHECKED_SETTINGS = auto()
    RAYTRACED = auto()
    NO_SURFACE = auto()
    PER_OBJECT = auto()


_SURFACE_INDEPENDENT = (
    "ShaderNodeAddShader",
    "ShaderNodeBackground",
    "ShaderNodeBlackbody",
    "ShaderNodeBrightContrast",
    "ShaderNodeBsdfAnisotropic",
    "ShaderNodeBsdfDiffuse",
    "ShaderNodeBsdfGlass",
    "ShaderNodeBsdfHair",
    "ShaderNodeBsdfHairPrincipled",
    "ShaderNodeBsdfPrincipled",
    "ShaderNodeBsdfRayPortal",
    "ShaderNodeBsdfRefraction",
    "ShaderNodeBsdfSheen",
    "ShaderNodeBsdfToon",
    "ShaderNodeBsdfTranslucent",
    "ShaderNodeClamp",
    "ShaderNodeCombineColor",
    "ShaderNodeCombineHSV",
    "ShaderNodeCombineRGB",
    "ShaderNodeCombineXYZ",
    "ShaderNodeEmission",
    "ShaderNodeFloatCurve",
    "ShaderNodeGamma",
    "ShaderNodeHueSaturation",
    "ShaderNodeInvert",
    "ShaderNodeLightPath",
    "ShaderNodeMapRange",
    "ShaderNodeMapping",
    "ShaderNodeMath",
    "ShaderNodeMix",
    "ShaderNodeMixRGB",
    "ShaderNodeMixShader",
    "ShaderNodeNormal",
    "ShaderNodeOutputAOV",
    "ShaderNodeOutputLight",
    "ShaderNodeOutputLineStyle",
    "ShaderNodeOutputMaterial",
    "ShaderNodeOutputWorld",
    "ShaderNodeRGB",
    "ShaderNodeRGBCurve",
    "ShaderNodeRGBToBW",
    "ShaderNodeSeparateColor",
    "ShaderNodeSeparateHSV",
    "ShaderNodeSeparateRGB",
    "ShaderNodeSeparateXYZ",
    "ShaderNodeSqueeze",
    "ShaderNodeSubsurfaceScattering",
    "ShaderNodeValToRGB",
    "ShaderNodeValue",
    "ShaderNodeVectorCurve",
    "ShaderNodeVectorMath",
    "ShaderNodeVectorRotate",
    "ShaderNodeVolumeAbsorption",
    "ShaderNodeVolumePrincipled",
    "ShaderNodeVolumeScatter",
    "ShaderNodeWavelength",
)
_PROCEDURAL = (
    "ShaderNodeTexNoise",
    "ShaderNodeTexVoronoi",
    "ShaderNodeTexWave",
    "ShaderNodeTexMagic",
    "ShaderNodeTexGradient",
    "ShaderNodeTexChecker",
    "ShaderNodeTexBrick",
    "ShaderNodeTexWhiteNoise",
    "ShaderNodeTexMusgrave",
    "ShaderNodeTexGabor",
)
_CHECKED_SETTINGS = (
    "ShaderNodeAttribute",
    "ShaderNodeTexImage",
    "ShaderNodeVectorTransform",
    "ShaderNodeVertexColor",
    "ShaderNodeUVMap",
    "ShaderNodeGroup",
)
_FAST_UNSUPPORTED = (
    "ShaderNodeWireframe",
    "ShaderNodePointInfo",
    "ShaderNodeHairInfo",
    "ShaderNodeScript",
    "ShaderNodeTexPointDensity",
    "ShaderNodeTangent",
    "ShaderNodeUVAlongStroke",
    "ShaderNodeFresnel",
    "ShaderNodeLayerWeight",
    "ShaderNodeLightFalloff",
    "ShaderNodeCameraData",
    "ShaderNodeVolumeInfo",
    "ShaderNodeShaderToRGB",
    "ShaderNodeEeveeSpecular",
    "ShaderNodeCustomGroup",
    "ShaderNodeTexEnvironment",
    "ShaderNodeTexSky",
    "ShaderNodeTexIES",
)
_NORMALS = Trait.SHADING_NORMAL | Trait.PERTURBS_NORMAL
# RAYTRACED: Cycles traces rays for them; OptiX compiles a slow pipeline on first use
NODE_TRAITS: dict[str, Trait] = {
    **dict.fromkeys(_SURFACE_INDEPENDENT, Trait.NONE),
    **dict.fromkeys(_PROCEDURAL, Trait.PROCEDURAL),
    **dict.fromkeys(_CHECKED_SETTINGS, Trait.CHECKED_SETTINGS),
    **dict.fromkeys(_FAST_UNSUPPORTED, Trait.FAST_UNSUPPORTED),
    "ShaderNodeTexCoord": Trait.COORDINATE,
    "ShaderNodeNewGeometry": Trait.COORDINATE,
    "ShaderNodeBump": _NORMALS,
    "ShaderNodeNormalMap": _NORMALS,
    "ShaderNodeVectorDisplacement": Trait.SHADING_NORMAL,
    "ShaderNodeDisplacement": Trait.PERTURBS_NORMAL,
    "ShaderNodeBsdfTransparent": Trait.NO_SURFACE,
    "ShaderNodeHoldout": Trait.NO_SURFACE,
    "ShaderNodeAmbientOcclusion": Trait.FAST_UNSUPPORTED | Trait.RAYTRACED,
    "ShaderNodeBevel": Trait.FAST_UNSUPPORTED | Trait.RAYTRACED,
    "ShaderNodeObjectInfo": Trait.FAST_UNSUPPORTED | Trait.PER_OBJECT,
    "ShaderNodeParticleInfo": Trait.FAST_UNSUPPORTED | Trait.PER_OBJECT,
}


def traits(node: bpy.types.Node) -> Trait:
    return NODE_TRAITS.get(node.bl_idname, Trait.NONE)


def follow(sock: bpy.types.NodeSocket) -> bpy.types.NodeSocket | None:
    while sock.is_linked:
        link = sock.links[0]
        if not link.is_valid or link.is_muted:
            return None
        src = link.from_socket
        if src.node.type != "REROUTE":
            return src
        sock = src.node.inputs[0]
    return None


def group_output_input(
    group: bpy.types.NodeTree | None, out_sock: bpy.types.NodeSocket
) -> tuple[bpy.types.Node | None, bpy.types.NodeSocket | None]:
    if group is None:
        return None, None
    outs = [n for n in group.nodes if n.bl_idname == "NodeGroupOutput"]
    if not outs:
        return None, None
    gout = next((n for n in outs if n.is_active_output), outs[0])
    sock = next(
        (i for i in gout.inputs if i.identifier == out_sock.identifier),
        gout.inputs.get(out_sock.name),
    )
    return gout, sock


def group_node_input(
    gnode: bpy.types.Node, inner_out: bpy.types.NodeSocket
) -> bpy.types.NodeSocket | None:
    return next(
        (i for i in gnode.inputs if i.identifier == inner_out.identifier),
        gnode.inputs.get(inner_out.name),
    )


def source_through_groups(
    sock: bpy.types.NodeSocket, stack: tuple = ()
) -> tuple[bpy.types.NodeSocket | None, tuple]:
    src = follow(sock)
    while src is not None:
        node = src.node
        if node.bl_idname == "ShaderNodeGroup" and node.node_tree is not None:
            _, inner = group_output_input(node.node_tree, src)
            stack = (*stack, node)
            src = follow(inner) if inner is not None else None
        elif node.bl_idname == "NodeGroupInput" and stack:
            outer = group_node_input(stack[-1], src)
            stack = stack[:-1]
            if outer is None or not outer.is_linked:
                return outer, stack
            src = follow(outer)
        else:
            return src, stack
    return None, stack


def surface_output(mat: bpy.types.Material) -> bpy.types.Node | None:
    outs = [n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
    active = [n for n in outs if n.is_active_output and n.target in ("ALL", "CYCLES")]
    return (active or outs or [None])[0]


def iter_trees(
    tree: bpy.types.NodeTree, seen: set | None = None
) -> Iterator[bpy.types.NodeTree]:
    seen = set() if seen is None else seen
    yield tree
    for n in tree.nodes:
        group = (
            getattr(n, "node_tree", None) if n.bl_idname == "ShaderNodeGroup" else None
        )
        if group is not None and group.name not in seen:
            seen.add(group.name)
            yield from iter_trees(group, seen)


def iter_nodes(mat: bpy.types.Material) -> Iterator[bpy.types.Node]:
    for tree in iter_trees(mat.node_tree):
        yield from tree.nodes


def group_paths(
    tree: bpy.types.NodeTree, stack: tuple = ()
) -> Iterator[tuple[bpy.types.NodeTree, tuple]]:
    yield tree, stack
    for n in tree.nodes:
        if n.bl_idname == "ShaderNodeGroup" and n.node_tree is not None:
            if len(stack) < 16 and n not in stack:
                yield from group_paths(n.node_tree, (*stack, n))


_PLACEMENT_OUTPUTS = {
    "ShaderNodeNewGeometry": (
        "Position",
        "Normal",
        "True Normal",
        "Tangent",
        "Incoming",
    ),
    "ShaderNodeTexCoord": ("Camera", "Window", "Reflection"),
}


def _placement_dependent(n: bpy.types.Node) -> bool:
    t = n.bl_idname
    if Trait.PER_OBJECT in traits(n):
        return True
    if t == "ShaderNodeTexCoord" and n.object is not None:
        return True
    if t == "ShaderNodeAttribute" and n.attribute_type != "GEOMETRY":
        return True
    if t == "ShaderNodeVectorTransform" and "WORLD" in (n.convert_from, n.convert_to):
        return True
    outs = _PLACEMENT_OUTPUTS.get(t, ())
    return any(o.is_linked for o in n.outputs if o.name in outs)


def depends_on_object(mat: bpy.types.Material) -> bool:
    """Whether mat can shade two copies of one mesh differently (no shared bake)."""
    if mat.node_tree is None:
        return False
    return any(_placement_dependent(n) for n in iter_nodes(mat))
