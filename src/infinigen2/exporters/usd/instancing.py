# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan


import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Tf

from .material_properties import PROTOTYPE_PROP

logger = logging.getLogger(__name__)

USER_PROPERTIES = "userProperties:"
PROTOTYPE = USER_PROPERTIES + PROTOTYPE_PROP
CONTAINER = "_prototypes"
PROPERTY_TYPES = {bool: "Bool", int: "Int", float: "Double", str: "String"}


@dataclass(frozen=True)
class Placement:
    """One instance: prototype id, prim name, 4x4 world matrix in USD's row-vector
    layout, and the custom properties to write on it."""

    prototype: str
    name: str
    matrix: np.ndarray
    properties: dict = field(default_factory=dict)


def _prototypes(layer: Sdf.Layer) -> dict[str, Sdf.Path]:
    prototypes = {}

    def visit(path):
        if path.IsPropertyPath() and path.name == PROTOTYPE:
            prototypes[layer.GetAttributeAtPath(path).default] = path.GetPrimPath()

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return prototypes


def _parent_spec(layer: Sdf.Layer, parent: Sdf.Path):
    return layer if parent == Sdf.Path.absoluteRootPath else layer.GetPrimAtPath(parent)


def _children(layer: Sdf.Layer, parent: Sdf.Path) -> set:
    spec = layer.pseudoRoot if parent == Sdf.Path.absoluteRootPath else None
    return set((spec or layer.GetPrimAtPath(parent)).nameChildren.keys())


def _container(layer: Sdf.Layer, parent: Sdf.Path) -> Sdf.PrimSpec:
    taken = _children(layer, parent)
    name, i = CONTAINER, 1
    while name in taken:
        name, i = f"{CONTAINER}_{i}", i + 1
    return Sdf.PrimSpec(_parent_spec(layer, parent), name, Sdf.SpecifierClass)


def _remove(spec: Sdf.PrimSpec, name: str) -> None:
    if name in spec.properties:
        spec.RemoveProperty(spec.properties[name])


def _unique_name(base: str, taken: set, counts: dict) -> str:
    index = counts.get(base, 0)
    while f"{base}_{index}" in taken:
        index += 1
    counts[base] = index + 1
    name = f"{base}_{index}"
    taken.add(name)
    return name


def _author_properties(spec: Sdf.PrimSpec, properties: dict) -> None:
    for key, value in properties.items():
        items = value if isinstance(value, list) else [value]
        kind = PROPERTY_TYPES.get(type(items[0])) if items else None
        if kind is None:
            continue
        kind += "Array" if isinstance(value, list) else ""
        name = USER_PROPERTIES + ":".join(map(Tf.MakeValidIdentifier, key.split(":")))
        attr = Sdf.AttributeSpec(spec, name, getattr(Sdf.ValueTypeNames, kind))
        attr.custom = True
        attr.default = value


def _place_one(
    owner, placement: Placement, prototype: Sdf.Path, taken: set, counts: dict
) -> None:
    name = Tf.MakeValidIdentifier(placement.name)
    if name in taken:
        name = _unique_name(name, taken, counts)
    taken.add(name)
    names = Sdf.ValueTypeNames
    spec = Sdf.PrimSpec(owner, name, Sdf.SpecifierDef, "Xform")
    spec.referenceList.Prepend(Sdf.Reference(primPath=prototype))
    spec.instanceable = True
    xf = Sdf.AttributeSpec(spec, "xformOp:transform", names.Matrix4d)
    xf.default = Gf.Matrix4d(placement.matrix.tolist())
    ops = Sdf.AttributeSpec(
        spec, "xformOpOrder", names.TokenArray, Sdf.VariabilityUniform
    )
    ops.default = ["xformOp:transform"]
    _author_properties(spec, placement.properties)


def _place(
    layer: Sdf.Layer, parent: Sdf.Path, moved: dict, placements: list[Placement]
) -> int:
    owner, taken, counts = _parent_spec(layer, parent), _children(layer, parent), {}
    count = 0
    with Sdf.ChangeBlock():
        for placement in placements:
            prototype = moved.get(placement.prototype)
            if prototype is None:
                logger.warning(
                    "Skipping instance %s with missing prototype %r",
                    placement.name,
                    placement.prototype,
                )
                continue
            _place_one(owner, placement, prototype, taken, counts)
            count += 1
    return count


def open_from_disk(usd_file: Path) -> Sdf.Layer:
    """Open usd_file from disk, force-reloading if this process already has a cached layer."""
    layer = Sdf.Layer.Find(str(usd_file))
    if layer is not None:
        layer.Reload(force=True)
        return layer
    return Sdf.Layer.FindOrOpen(str(usd_file))


def make_instances(usd_file: Path, placements: list[Placement]) -> int:
    """Rewrite usd_file in place: move the tagged prototypes aside and write each
    placement as an instance of its prototype. Returns the number of instances."""
    layer = open_from_disk(usd_file)
    prototypes = _prototypes(layer)
    if not prototypes:
        return 0
    parent = next(iter(prototypes.values())).GetParentPath()
    container = _container(layer, parent)
    moved, edit = {}, Sdf.BatchNamespaceEdit()
    taken, counts = _children(layer, container.path), {}
    for key, path in prototypes.items():
        name = path.name
        if name in taken:
            name = _unique_name(name, taken, counts)
        taken.add(name)
        moved[key] = container.path.AppendChild(name)
        edit.Add(path, moved[key])
    if not layer.Apply(edit):
        raise RuntimeError(f"Could not move the prototypes of {usd_file}")
    for path in moved.values():
        spec = layer.GetPrimAtPath(path)
        _remove(spec, PROTOTYPE)
        for name in list(spec.properties.keys()):
            if name.startswith("xformOp"):
                _remove(spec, name)
    count = _place(layer, parent, moved, placements)
    layer.Save()
    logger.info(f"{usd_file}: {count} instances of {len(moved)} prototypes")
    return count
