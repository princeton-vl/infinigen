# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: David Yan, Karhan Kayan


from pathlib import Path

import numpy as np

PROP_PREFIX = "infinigen_"
USD_PROP_PREFIX = "userProperties:" + PROP_PREFIX
STATS_PROP = PROP_PREFIX + "texture_stats"
PROTOTYPE_PROP = PROP_PREFIX + "prototype"
PORTAL_PROP = PROP_PREFIX + "portal"
SUN_SCALE_PROP = PROP_PREFIX + "sun_scale"
RAY_MODE_PROP = PROP_PREFIX + "ray_mode"
RESTORED_PROP = PROP_PREFIX + "restored"
CAMERA_BACKGROUND_PROP = USD_PROP_PREFIX + "camera_background"
CAMERA_BG_RESTORED_PROP = PROP_PREFIX + "camera_bg_restored"

_COLOR = ("HDR", "Linear Rec.709")
_FLOAT_HDR = ("HDR", "Non-Color")
_VALUE = ("VALUE", "Non-Color")

# Key order determines which scalar channels share a packed bake texture.
_CHANNELS = {
    "base_color": ((0.8, 0.8, 0.8), _COLOR, "Base Color"),
    "metallic": (0.0, _VALUE, "Metallic"),
    "roughness": (0.5, _VALUE, "Roughness"),
    "specular": (0.5, _VALUE, "Specular IOR Level"),
    "specular_tint": ((1.0, 1.0, 1.0), _COLOR, "Specular Tint"),
    "transmission": (0.0, _VALUE, "Transmission Weight"),
    "alpha": (1.0, _VALUE, "Alpha"),
    "subsurface": (0.0, _VALUE, "Subsurface Weight"),
    "translucency": (0.0, _VALUE, None),
    "coat": (0.0, _VALUE, "Coat Weight"),
    "coat_roughness": (0.03, _VALUE, "Coat Roughness"),
    "sheen": (0.0, _VALUE, "Sheen Weight"),
    "sheen_roughness": (0.5, _VALUE, "Sheen Roughness"),
    "sheen_tint": ((1.0, 1.0, 1.0), _COLOR, "Sheen Tint"),
    "subsurface_radius": ((1.0, 0.2, 0.1), _COLOR, "Subsurface Radius"),
    "subsurface_scale": (0.05, _FLOAT_HDR, "Subsurface Scale"),
    "ior": (1.5, _FLOAT_HDR, "IOR"),
    "emission": ((0.0, 0.0, 0.0), _COLOR, None),
    "refl_color": ((0.0, 0.0, 0.0), _COLOR, None),
    "trans_color": ((0.0, 0.0, 0.0), _COLOR, None),
    "weight": (1.0, _FLOAT_HDR, None),
}
DEFAULTS = {k: default for k, (default, _, _) in _CHANNELS.items()}
PARAMS = {k: encoding for k, (_, encoding, _) in _CHANNELS.items()}
PRINCIPLED_INPUTS = {k: sock for k, (_, _, sock) in _CHANNELS.items() if sock}
SPLIT = ("refl_color", "trans_color")


RTX_SPECULAR_PERCENTILE = 99
RTX_SPECULAR_MIN_REF = 0.5


def rtx_specular_ref(level: float) -> float:
    return max(level, RTX_SPECULAR_MIN_REF)


def rtx_weight_path(texture: Path) -> Path:
    return texture.with_name(texture.stem + "_rtx_weight.png")


def write_rtx_weight(path: Path, weight: np.ndarray) -> None:
    from PIL import Image

    Image.fromarray(np.rint(np.clip(weight, 0, 1) * 255).astype(np.uint8)).save(path)
