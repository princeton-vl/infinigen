# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan, Karhan Kayan


from dataclasses import dataclass, field

import bpy

from .material_properties import DEFAULTS, PRINCIPLED_INPUTS, SPLIT
from .nodetree import (
    Trait,
    follow,
    group_node_input,
    group_output_input,
    surface_output,
    traits,
)

Value = float | tuple[float, ...]
Param = str | tuple[str, ...]
MAX_DEPTH = 64


@dataclass(frozen=True)
class Missing:
    tree: bpy.types.NodeTree
    nothing: bool = False


@dataclass(frozen=True)
class TooDeep:
    pass


@dataclass(frozen=True)
class Leaf:
    tree: bpy.types.NodeTree
    node: bpy.types.Node
    mixed: bool


@dataclass(frozen=True)
class Mix:
    tree: bpy.types.NodeTree
    node: bpy.types.Node
    a: "Closure"
    b: "Closure"


@dataclass(frozen=True)
class Add:
    tree: bpy.types.NodeTree
    a: "Closure"
    b: "Closure"


@dataclass(frozen=True)
class Group:
    node: bpy.types.Node
    out: str
    output: bpy.types.Node
    child: "Closure"


@dataclass(frozen=True)
class GroupInput:
    tree: bpy.types.NodeTree
    node: bpy.types.Node
    out: str
    group_node: bpy.types.Node
    outer: bpy.types.NodeTree
    child: "Closure"


Closure = Leaf | Mix | Add | Group | GroupInput | Missing | TooDeep


def closure_of(mat: bpy.types.Material) -> Closure:
    """Build the closure tree of shaders feeding mat's surface output."""
    out = surface_output(mat)
    src = follow(out.inputs["Surface"]) if out is not None else None
    if src is None:
        return Missing(mat.node_tree)
    return _walk(src, mat.node_tree, (), 0, False)


def _walk(
    out_sock: bpy.types.NodeSocket,
    tree: bpy.types.NodeTree,
    stack: tuple,
    depth: int,
    mixed: bool,
) -> Closure:
    def visit(socket, subtree=tree, path=stack, nothing=False, is_mixed=mixed):
        src = follow(socket) if socket is not None else None
        if src is None:
            return Missing(subtree, nothing)
        return _walk(src, subtree, path, depth + 1, is_mixed)

    if depth > MAX_DEPTH:
        return TooDeep()
    node = out_sock.node
    kind = node.bl_idname
    if kind == "ShaderNodeMixShader":
        return _walk_mix(node, tree, visit)
    if kind == "ShaderNodeAddShader":
        a, b = (visit(s, nothing=True, is_mixed=True) for s in node.inputs[:2])
        return Add(tree, a, b)
    if kind == "ShaderNodeGroup":
        output, socket = group_output_input(node.node_tree, out_sock)
        if socket is None:
            return Missing(tree)
        child = visit(socket, node.node_tree, (*stack, (node, tree)))
        return Group(node, out_sock.identifier, output, child)
    if kind == "NodeGroupInput":
        if not stack:
            return Missing(tree)
        group_node, outer = stack[-1]
        child = visit(group_node_input(group_node, out_sock), outer, stack[:-1])
        return GroupInput(tree, node, out_sock.identifier, group_node, outer, child)
    return Leaf(tree, node, mixed)


def _walk_mix(node: bpy.types.Node, tree: bpy.types.NodeTree, visit) -> Closure:
    if follow(node.inputs[0]) is None:
        fac = node.inputs[0].default_value
        if fac <= 0.0:
            return visit(node.inputs[1])
        if fac >= 1.0:
            return visit(node.inputs[2])
    a, b = (visit(s, is_mixed=True) for s in node.inputs[1:3])
    return Mix(tree, node, a, b)


def names(param: Param) -> tuple[str, ...]:
    return param if isinstance(param, tuple) else (param,)


def as_color(v: Value) -> tuple:
    return tuple(v) if isinstance(v, tuple) else (v, v, v)


def _lerp(a: Value, b: Value, f: float) -> Value:
    if isinstance(a, tuple) or isinstance(b, tuple):
        return tuple(
            x + (y - x) * f for x, y in zip(as_color(a), as_color(b), strict=True)
        )
    return a + (b - a) * f


def _sum(a: Value, b: Value) -> Value:
    if isinstance(a, tuple) or isinstance(b, tuple):
        return tuple(x + y for x, y in zip(as_color(a), as_color(b), strict=True))
    return a + b


def _socket_value(sock: bpy.types.NodeSocket) -> Value:
    v = sock.default_value
    try:
        return tuple(v)[:3]
    except TypeError:
        return float(v)


def _no_closure(param: Param) -> Value:
    if isinstance(param, tuple):
        return (*(float(_no_closure(p)) for p in param), 0.0, 0.0)[:3]
    if param in ("base_color", "emission") or param in SPLIT:
        return (0.0, 0.0, 0.0)
    default = DEFAULTS.get(param)
    return tuple(0.0 for _ in default) if isinstance(default, tuple) else 0.0


def _missing(param: Param) -> Value:
    """Value of a parameter for an unconnected Mix input (Cycles: black and opaque)."""
    if isinstance(param, tuple):
        return (*(float(_missing(p)) for p in param), 0.0, 0.0)[:3]
    return 1.0 if param == "alpha" else _no_closure(param)


_DIFFUSE = dict(base_color="Color", roughness=1.0, specular=0.0)
_GLOSSY = dict(
    base_color="Color", roughness="Roughness", metallic=1.0, specular_tint="Color"
)
_GLASS = dict(base_color="Color", roughness="Roughness", transmission=1.0, ior="IOR")
_BSDF_PARAMETERS = {
    "ShaderNodeBsdfDiffuse": _DIFFUSE,
    "ShaderNodeBsdfGlossy": _GLOSSY,
    "ShaderNodeBsdfAnisotropic": _GLOSSY,
    "ShaderNodeBsdfGlass": _GLASS,
    "ShaderNodeBsdfRefraction": _GLASS,
    "ShaderNodeBsdfTranslucent": {**_DIFFUSE, "translucency": 1.0},
    "ShaderNodeBsdfSheen": {**_DIFFUSE, "sheen": 1.0},
    "ShaderNodeSubsurfaceScattering": dict(
        base_color="Color",
        subsurface=1.0,
        subsurface_radius="Radius",
        subsurface_scale="Scale",
    ),
}


@dataclass(frozen=True)
class LeafInput:
    source: bpy.types.NodeSocket | Value
    strength: bpy.types.NodeSocket | None = None


def _bsdf_input(node: bpy.types.Node, param: str) -> LeafInput:
    params = _BSDF_PARAMETERS.get(node.bl_idname)
    if params is None:
        if param == "base_color":
            color = node.inputs.get("Color")
            return LeafInput(color if color is not None else (0.5, 0.5, 0.5))
        return LeafInput(0.0 if param == "specular" else DEFAULTS[param])
    value = params.get(param, DEFAULTS[param])
    return LeafInput(node.inputs.get(value) if isinstance(value, str) else value)


def _leaf_input(node: bpy.types.Node, param: str) -> LeafInput:
    t = node.bl_idname
    ins = node.inputs
    emits = t in ("ShaderNodeEmission", "ShaderNodeBackground")
    no_surface = Trait.NO_SURFACE in traits(node) or t.startswith("ShaderNodeVolume")
    if param == "weight":
        return LeafInput(0.0 if emits or no_surface else 1.0)
    if no_surface:
        return LeafInput(_no_closure(param))
    if param in SPLIT:
        if emits or (t == "ShaderNodeBsdfTranslucent") != (param == "trans_color"):
            return LeafInput((0.0, 0.0, 0.0))
        return _leaf_input(node, "base_color")
    if t == "ShaderNodeBsdfPrincipled":
        if param == "emission":
            return LeafInput(ins["Emission Color"], ins["Emission Strength"])
        if param == "translucency":
            return LeafInput(0.0)
        return LeafInput(ins[PRINCIPLED_INPUTS[param]])
    if emits:
        if param == "emission":
            return LeafInput(ins["Color"], ins["Strength"])
        return LeafInput(1.0 if param == "alpha" else _no_closure(param))
    if param == "emission":
        return LeafInput((0.0, 0.0, 0.0))
    return _bsdf_input(node, param)


def _principled_alpha(
    node: bpy.types.Node, param: Param
) -> bpy.types.NodeSocket | None:
    if node.bl_idname != "ShaderNodeBsdfPrincipled" or "alpha" in names(param):
        return None
    a = node.inputs["Alpha"]
    return a if follow(a) is not None or a.default_value < 1.0 else None


def _constant(x: bpy.types.NodeSocket | Value) -> Value | None:
    if not isinstance(x, bpy.types.NodeSocket):
        return x
    return None if follow(x) is not None else _socket_value(x)


def _fold_input(leaf_input: LeafInput) -> Value | None:
    value = _constant(leaf_input.source)
    if value is None or leaf_input.strength is None:
        return value
    k = _constant(leaf_input.strength)
    return None if k is None else tuple(x * k for x in as_color(value))


def _fold_leaf(leaf: Leaf, param: str) -> Value | None:
    value = _fold_input(_leaf_input(leaf.node, param))
    alpha = _principled_alpha(leaf.node, param)
    if alpha is None or value is None or value == _no_closure(param):
        return value
    if follow(alpha) is not None:
        return None if (leaf.mixed or param == "weight") else value
    return _lerp(_no_closure(param), value, alpha.default_value)


def _fold_mix(mix: Mix, param: str) -> Value | None:
    a, b = fold(mix.a, param), fold(mix.b, param)
    if a is None or b is None:
        return None
    factor = mix.node.inputs[0]
    if follow(factor) is not None:
        return a if a == b else None
    return _lerp(a, b, factor.default_value)


def _fold_add(add: Add, param: str) -> Value | None:
    a, b = fold(add.a, param), fold(add.b, param)
    if a is None or b is None:
        return None
    return min(_sum(a, b), 1.0) if param == "alpha" else _sum(a, b)


def fold(closure: Closure, param: str) -> Value | None:
    """param's value over the whole surface, or None where it varies."""
    match closure:
        case Missing(nothing=nothing):
            return _no_closure(param) if nothing else _missing(param)
        case TooDeep():
            return None
        case Group(child=child) | GroupInput(child=child):
            return fold(child, param)
        case Mix():
            return _fold_mix(closure, param)
        case Add():
            return _fold_add(closure, param)
        case Leaf():
            return _fold_leaf(closure, param)


def _feed(
    tree: bpy.types.NodeTree,
    src: bpy.types.NodeSocket | Value,
    dst: bpy.types.NodeSocket,
) -> None:
    if isinstance(src, bpy.types.NodeSocket):
        feeding = src if src.is_output else follow(src)
        if feeding is not None:
            tree.links.new(feeding, dst)
            return
        src = _socket_value(src)
    try:
        size = len(dst.default_value)
    except TypeError:
        dst.default_value = float(as_color(src)[0])
        return
    dst.default_value = (*as_color(src), 1.0)[:size]


@dataclass
class Proxies:
    made: list = field(default_factory=list)

    def node(self, tree: bpy.types.NodeTree, kind: str, **props) -> bpy.types.Node:
        node = tree.nodes.new(kind)
        for k, v in props.items():
            setattr(node, k, v)
        self.made.append((tree, node))
        return node

    def socket(self, group: bpy.types.NodeTree, name: str, in_out: str) -> None:
        if group.interface.items_tree.get(name) is None:
            group.interface.new_socket(
                name=name, in_out=in_out, socket_type=self.socket_type
            )
            self.made.append((group, name))

    def remove(self) -> None:
        for tree, item in reversed(self.made):
            if isinstance(item, str):
                sock = tree.interface.items_tree.get(item)
                if sock is not None:
                    tree.interface.remove(sock)
            else:
                tree.nodes.remove(item)
        self.made.clear()


class ShaderProxies(Proxies):
    """Each parameter as an emission shader, for an EMIT bake."""

    socket_type = "NodeSocketShader"

    def constant(self, tree, color, strength=1.0) -> bpy.types.NodeSocket:
        e = self.node(tree, "ShaderNodeEmission")
        _feed(tree, color, e.inputs["Color"])
        _feed(tree, strength, e.inputs["Strength"])
        return e.outputs[0]

    def mix(self, tree, factor, a, b) -> bpy.types.NodeSocket:
        m = self.node(tree, "ShaderNodeMixShader")
        _feed(tree, factor, m.inputs[0])
        tree.links.new(a, m.inputs[1])
        tree.links.new(b, m.inputs[2])
        return m.outputs[0]

    def add(self, tree, a, b) -> bpy.types.NodeSocket:
        m = self.node(tree, "ShaderNodeAddShader")
        tree.links.new(a, m.inputs[0])
        tree.links.new(b, m.inputs[1])
        return m.outputs[0]


class ColorProxies(Proxies):
    """Each parameter as a color, for an AOV output."""

    socket_type = "NodeSocketColor"

    def constant(self, tree, color, strength=1.0) -> bpy.types.NodeSocket:
        n = self.node(tree, "ShaderNodeVectorMath", operation="SCALE")
        _feed(tree, color, n.inputs[0])
        _feed(tree, strength, n.inputs["Scale"])
        return n.outputs["Vector"]

    def mix(self, tree, factor, a, b) -> bpy.types.NodeSocket:
        m = self.node(tree, "ShaderNodeMix", data_type="RGBA", clamp_factor=True)
        ins = {i.identifier: i for i in m.inputs}
        _feed(tree, factor, ins["Factor_Float"])
        tree.links.new(a, ins["A_Color"])
        tree.links.new(b, ins["B_Color"])
        return next(o for o in m.outputs if o.identifier == "Result_Color")

    def add(self, tree, a, b) -> bpy.types.NodeSocket:
        m = self.node(tree, "ShaderNodeVectorMath")  # adds by default
        tree.links.new(a, m.inputs[0])
        tree.links.new(b, m.inputs[1])
        return m.outputs[0]


def _emit_leaf(leaf: Leaf, param: Param, proxies: Proxies) -> bpy.types.NodeSocket:
    tree, node = leaf.tree, leaf.node
    if isinstance(param, tuple):
        combine = proxies.node(tree, "ShaderNodeCombineColor")
        for i, p in enumerate((*param, None, None)[:3]):
            source = _leaf_input(node, p).source if p is not None else 0.0
            _feed(tree, source, combine.inputs[i])
        proxy = proxies.constant(tree, combine.outputs[0])
    else:
        leaf_input = _leaf_input(node, param)
        strength = 1.0 if leaf_input.strength is None else leaf_input.strength
        proxy = proxies.constant(tree, leaf_input.source, strength)
    alpha = _principled_alpha(node, param)
    if alpha is None:
        return proxy
    nothing = proxies.constant(tree, _no_closure(param))
    return proxies.mix(tree, alpha, nothing, proxy)


def _emit_group(group: Group, param: Param, proxies: Proxies) -> bpy.types.NodeSocket:
    result = emit(group.child, param, proxies)
    name = f"export_{'_'.join(names(param))}_{group.out}"
    inner = group.node.node_tree
    proxies.socket(inner, name, "OUTPUT")
    inner.links.new(result, group.output.inputs[name])
    return group.node.outputs[name]


def _emit_group_input(
    passed: GroupInput, param: Param, proxies: Proxies
) -> bpy.types.NodeSocket:
    result = emit(passed.child, param, proxies)
    name = f"export_in_{'_'.join(names(param))}_{passed.out}"
    proxies.socket(passed.tree, name, "INPUT")
    passed.outer.links.new(result, passed.group_node.inputs[name])
    return passed.node.outputs[name]


def emit(closure: Closure, param: Param, proxies: Proxies) -> bpy.types.NodeSocket:
    """Build nodes computing param (or up to three scalar params packed as RGB) over
    the surface and return their output socket."""
    match closure:
        case Missing(tree=tree, nothing=nothing):
            value = _no_closure(param) if nothing else _missing(param)
            return proxies.constant(tree, value)
        case TooDeep():
            raise ValueError(f"Shader closure exceeds {MAX_DEPTH} nested nodes")
        case Mix(tree=tree, node=node, a=a, b=b):
            first, second = emit(a, param, proxies), emit(b, param, proxies)
            return proxies.mix(tree, node.inputs[0], first, second)
        case Add(tree=tree, a=a, b=b):
            return proxies.add(tree, emit(a, param, proxies), emit(b, param, proxies))
        case Group():
            return _emit_group(closure, param, proxies)
        case GroupInput():
            return _emit_group_input(closure, param, proxies)
        case Leaf():
            return _emit_leaf(closure, param, proxies)
