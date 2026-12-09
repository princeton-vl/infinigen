# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: Jack Nugent

"""Display module: collect integration render data from render_index events and
transform it into template-ready structures."""

import json
import math
import os
import re
import shlex
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Callable, NamedTuple

import manifest_aliases
import numpy as np
from PIL import Image

try:
    from infinigen2.list import preset_parents as load_preset_parents
except ModuleNotFoundError:
    load_preset_parents = None


class ImageInfo(NamedTuple):
    path: str
    variant_key: str
    renderer: str
    variant_type: str
    category: str
    pass_type: str
    filename: str
    label: str
    command_text: str
    stderr_text: str


class RenderStat(NamedTuple):
    variant_key: str
    base_tris: int | None
    subdiv_tris: int | None
    cpu_time_sec: float | None
    gpu_time_sec: float | None


class AssetData(NamedTuple):
    asset_name: str
    asset_type: str
    version_name: str
    images: list[ImageInfo]
    stats: list[RenderStat]


class CollectionResult(NamedTuple):
    version_name: str
    version_path: Path
    assets: dict[str, AssetData]
    matched_assets: int
    no_output_events: int


def classify_image(variant_key: str, filename: str) -> dict[str, str]:
    variant_match = re.match(r"(\w+)-(\w+)-(.*)", variant_key)
    if variant_match:
        renderer = variant_match.group(2)
        variant_type = variant_match.group(3)
    else:
        renderer = "unknown"
        variant_type = variant_key

    # DISPLACEMENT_AND_BUMP under cycles is the default look, so it stays a distribution render.
    if renderer == "eevee" or variant_type in {"BUMP", "DISPLACEMENT", "REALIZE_MESH"}:
        category = "exports"
    else:
        category = "distribution"
    if variant_key.startswith("usdexport-"):
        category = "usdexport"

    if filename.startswith("image_") or filename == "Image" or filename == "image":
        pass_type = "image"
    elif filename.startswith("surface-normal_") or filename == "surface-normal":
        pass_type = "surface-normal"
    elif filename == "error":
        pass_type = "error"
    elif filename.startswith("backfacing_"):
        pass_type = "backfacing"
    else:
        pass_type = "other"

    return {
        "renderer": renderer,
        "variant_type": variant_type,
        "category": category,
        "pass_type": pass_type,
    }


def _normalize_stem(path_str: str) -> str:
    rel = Path(path_str)
    stem = rel.stem
    if stem.isdigit() and rel.parts and rel.parts[-2].lower().startswith("camera"):
        return f"image_{rel.parts[-2]}_{stem}"
    return stem


ASSET_TYPE_RANK = {
    "scene": 0,
    "object": 1,
    "material": 2,
    "mask": 3,
    "environment": 4,
    "camera": 5,
    "preset": 6,
    "landing": 7,
}


def _asset_type_rank(asset_type: str) -> tuple:
    return (ASSET_TYPE_RANK.get(asset_type, len(ASSET_TYPE_RANK)), asset_type)


def _merge_asset(assets: dict[str, AssetData], new_asset: AssetData):
    if new_asset.asset_name not in assets:
        assets[new_asset.asset_name] = new_asset
        return

    # Event files are uuid-named, so pick the type by rank, not read order
    existing = assets[new_asset.asset_name]
    asset_type = min(existing.asset_type, new_asset.asset_type, key=_asset_type_rank)
    assets[new_asset.asset_name] = AssetData(
        asset_name=existing.asset_name,
        asset_type=asset_type,
        version_name=existing.version_name,
        images=existing.images + new_asset.images,
        stats=existing.stats + new_asset.stats,
    )


_COVERAGE_VALUE_OPTS = {"--rcfile", "--data-file", "--source", "--include", "--omit"}


def _strip_coverage(cmd: list[str]) -> list[str]:
    # CI records argv verbatim; show the rerunnable infinigen2 command, not its wrapper.
    if "coverage" not in cmd:
        return cmd
    rest = cmd[cmd.index("coverage") + 1 :]
    if not rest or rest[0] != "run":
        return cmd
    rest = rest[1:]
    while rest and rest[0].startswith("-"):
        rest = rest[2:] if rest[0] in _COVERAGE_VALUE_OPTS else rest[1:]
    return rest or cmd


def _command_text(cmd_field) -> str:
    if isinstance(cmd_field, list):
        return shlex.join(_strip_coverage(cmd_field))
    return str(cmd_field or "")


def collect_images_structured(
    version_path: Path,
    version_name: str,
    material_files=None,
    manifest_file=None,
) -> CollectionResult:
    del material_files, manifest_file

    events_dir = version_path / "render_index" / "events"
    if not events_dir.is_dir():
        raise FileNotFoundError(
            f"Missing index directory: {events_dir}. This viewer now requires render_index events."
        )

    assets: dict[str, AssetData] = {}
    no_output_events = 0

    for event_file in sorted(events_dir.glob("*.json")):
        event = json.loads(event_file.read_text())
        asset_name = event.get("generator", "unknown")
        asset_type = event.get("asset_type", "unknown")
        variant_key = event.get("variant_key", "unknown")
        status = event.get("status", "no_outputs")
        cmd_text = _command_text(event.get("cmd"))

        images: list[ImageInfo] = []

        for image_path in event.get("images", []):
            stem = _normalize_stem(image_path)
            meta = classify_image(variant_key, stem)
            images.append(
                ImageInfo(
                    path=f"{version_name}/{image_path}",
                    variant_key=f"{variant_key}/{stem}",
                    renderer=meta["renderer"],
                    variant_type=meta["variant_type"],
                    category=meta["category"],
                    pass_type=meta["pass_type"],
                    filename=image_path,
                    label=f"{meta['renderer']} / {meta['variant_type']} / {meta['pass_type']}",
                    command_text=cmd_text,
                    stderr_text="",
                )
            )

        if status in ("no_outputs", "failed"):
            no_output_events += 1
            stderr_text = ""
            stderr_path = event.get("stderr_path", "")
            if stderr_path:
                stderr_file = version_path / stderr_path
                if stderr_file.exists():
                    stderr_text = stderr_file.read_text()

            meta = classify_image(variant_key, "error")
            images.append(
                ImageInfo(
                    path="",
                    variant_key=f"{variant_key}/error",
                    renderer=meta["renderer"],
                    variant_type=meta["variant_type"],
                    category=meta["category"],
                    pass_type="error",
                    filename="",
                    label=f"{meta['renderer']} / {meta['variant_type']} / error",
                    command_text=cmd_text,
                    stderr_text=stderr_text,
                )
            )

        stat = RenderStat(
            variant_key=variant_key,
            base_tris=event.get("base_tris"),
            # Events predating the base/subdiv split only carry the evaluated count.
            subdiv_tris=event.get("subdiv_tris", event.get("tris")),
            cpu_time_sec=event.get("cpu_time_sec"),
            gpu_time_sec=event.get("gpu_time_sec"),
        )

        _merge_asset(
            assets,
            AssetData(
                asset_name=asset_name,
                asset_type=asset_type,
                version_name=version_name,
                images=images,
                stats=[stat],
            ),
        )

    return CollectionResult(
        version_name=version_name,
        version_path=version_path,
        assets=assets,
        matched_assets=len(assets),
        no_output_events=no_output_events,
    )


def print_collection_summary(results: list[CollectionResult]):
    print("\n=== Collection Summary ===")
    for result in results:
        print(
            f"{result.version_name}: assets {result.matched_assets}; no_outputs {result.no_output_events}"
        )
    print()


VIDEO_SUFFIXES = (".mp4", ".webm", ".mov", ".mkv")


def _is_video(filename: str) -> bool:
    return filename.lower().endswith(VIDEO_SUFFIXES)


# uint8, not float32: this is a long-lived server and the float cache grew past 4GB
@lru_cache(maxsize=512)
def _load_image_array(path_str: str):
    with Image.open(path_str) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _get_field(image_info, key: str, default=""):
    if isinstance(image_info, dict):
        return image_info.get(key, default)
    return getattr(image_info, key, default)


def _alignment_key(variant_key: str) -> str:
    # Align logical passes, so errors pair with RGB image slots.
    # Examples:
    #   cycles-0/error -> cycles-0/image
    #   cycles-0/image_camera-0_0000 -> cycles-0/image
    #   cycles-0/surface-normal_camera-0_0000 -> cycles-0/surface-normal
    if "/" not in variant_key:
        return variant_key

    variant_part, suffix = variant_key.rsplit("/", 1)
    if (
        suffix == "error"
        or suffix == "image"
        or suffix == "Image"
        or suffix.startswith("image_")
    ):
        return f"{variant_part}/image"
    if suffix.startswith("surface-normal_") or suffix == "surface-normal":
        return f"{variant_part}/surface-normal"
    return variant_key


def _pairwise_mse(img_a, img_b, root_a: Path, root_b: Path) -> float:
    pass_a = _get_field(img_a, "pass_type")
    pass_b = _get_field(img_b, "pass_type")
    if pass_a == "error" and pass_b == "error":
        return math.inf

    file_a = _get_field(img_a, "filename")
    file_b = _get_field(img_b, "filename")
    has_a = bool(file_a)
    has_b = bool(file_b)

    # Trajectory videos aren't pixel-comparable; skip (still shown via <video> tag).
    if _is_video(file_a) or _is_video(file_b):
        return None

    if has_a != has_b:
        return math.inf
    if not has_a and not has_b:
        return 0.0

    # Videos aren't pixel-diffable; skip MSE so the diff never opens one as an image.
    video_exts = (".mp4", ".webm", ".mov")
    if file_a.lower().endswith(video_exts) or file_b.lower().endswith(video_exts):
        return 0.0

    path_a = root_a / file_a
    path_b = root_b / file_b
    if not path_a.exists() or not path_b.exists():
        return math.inf

    arr_a = _load_image_array(str(path_a.resolve()))
    arr_b = _load_image_array(str(path_b.resolve()))
    if arr_a.shape != arr_b.shape:
        return math.inf
    diff = arr_a.astype(np.float32) - arr_b.astype(np.float32)
    return float(np.mean(diff**2))


def _format_mse_value(mse: float) -> str:
    if math.isinf(mse):
        return "inf"
    return f"{mse:.2f}"


# AFTER-version red/green threshold; matches the perf gate in baseline_diff.py.
PERF_THRESHOLD = 0.05


def _fmt_tris(n: int | None) -> str | None:
    if n is None:
        return None
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(int(n))


def _fmt_time(s: float | None) -> str | None:
    if s is None:
        return None
    if s >= 60:
        return f"{s / 60:.1f}m"
    return f"{s:.1f}s"


def _values(stats: list[dict], field: str) -> list:
    return [s[field] for s in stats if s.get(field) is not None]


def _reduce_stats(stats: list[dict], tris_reduce: Callable) -> dict:
    base = _values(stats, "base_tris")
    subdiv = _values(stats, "subdiv_tris")
    cpu = _values(stats, "cpu_time_sec")
    gpu = _values(stats, "gpu_time_sec")
    return {
        "base_tris": tris_reduce(base) if base else None,
        "subdiv_tris": tris_reduce(subdiv) if subdiv else None,
        "cpu": sum(cpu) if cpu else None,
        "gpu": sum(gpu) if gpu else None,
    }


def _aggregate_stats(stats: list[dict]) -> dict:
    return _reduce_stats(stats, max)


def _sum_stats(stats: list[dict]) -> dict:
    return _reduce_stats(stats, sum)


def _category_aggregates(stats: list[dict]) -> dict[str, dict]:
    groups: dict[str, list[dict]] = {}
    for s in stats:
        groups.setdefault(s.get("category", "distribution"), []).append(s)
    return {cat: _aggregate_stats(items) for cat, items in groups.items()}


def _delta_class(before: float | None, after: float | None) -> str:
    if before is None or after is None or before == 0:
        return "same"
    ratio = after / before
    if ratio > 1 + PERF_THRESHOLD:
        return "worse"
    if ratio < 1 - PERF_THRESHOLD:
        return "better"
    return "same"


def _format_metrics(agg: dict, before: dict | None) -> dict:
    out = {}
    for key, formatter in (
        ("base_tris", _fmt_tris),
        ("subdiv_tris", _fmt_tris),
        ("cpu", _fmt_time),
        ("gpu", _fmt_time),
    ):
        out[key] = formatter(agg[key])
        base = before[key] if before is not None else None
        out[f"{key}_cls"] = _delta_class(base, agg[key])
    return out


def _to_image_dict(image_info):
    if isinstance(image_info, dict):
        return dict(image_info)
    return image_info._asdict()


def _has_image_path(image_info) -> bool:
    return bool(_get_field(image_info, "path"))


def _compute_pairwise_mse_map(
    variant_keys: list[str],
    version_images_by_key: dict,
    version_a: str,
    version_b: str,
    root_a: Path,
    root_b: Path,
) -> dict[str, float]:
    if not variant_keys:
        return {}

    def compute_one(key: str):
        mse = _pairwise_mse(
            version_images_by_key[version_a].get(key),
            version_images_by_key[version_b].get(key),
            root_a,
            root_b,
        )
        return key, mse

    # Default to CPU parallelism; allow override with COMPARE_MSE_WORKERS.
    default_workers = min(32, os.cpu_count() or 1)
    workers = int(os.environ.get("COMPARE_MSE_WORKERS", default_workers))
    if workers <= 1 or len(variant_keys) < 8:
        pairs = [compute_one(key) for key in variant_keys]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pairs = list(pool.map(compute_one, variant_keys))

    return {key: mse for key, mse in pairs if mse is not None}


def _stat_dict(st) -> dict:
    return {
        "variant_key": st.variant_key,
        "base_tris": st.base_tris,
        "subdiv_tris": st.subdiv_tris,
        "cpu_time_sec": st.cpu_time_sec,
        "gpu_time_sec": st.gpu_time_sec,
        "category": classify_image(st.variant_key, "")["category"],
    }


def _collect_asset_stats(result, source_asset_name: str | None) -> list[dict]:
    if source_asset_name is None:
        return []
    return [_stat_dict(st) for st in result.assets[source_asset_name].stats]


def render_row(
    asset_name: str,
    asset_type: str,
    collection_results: list,
    version_names: list[str],
    source_assets: dict[str, dict[str, str]],
    aliases: dict[str, str],
) -> dict:
    all_variant_keys = set()
    version_images_by_key = {}

    for result in collection_results:
        version_name = result.version_name
        version_images_by_key[version_name] = {}
        source_asset_name = source_assets[version_name].get(asset_name)

        if source_asset_name is not None:
            for img_info in result.assets[source_asset_name].images:
                variant_key = manifest_aliases.canonical_variant(
                    img_info.variant_key, aliases
                )
                key = _alignment_key(variant_key)
                all_variant_keys.add(key)
                existing = version_images_by_key[version_name].get(key)
                if existing is None:
                    version_images_by_key[version_name][key] = img_info
                elif (not _has_image_path(existing)) and _has_image_path(img_info):
                    # Prefer a real render image over a no-output error marker.
                    version_images_by_key[version_name][key] = img_info

    sorted_variant_keys = sorted(all_variant_keys)
    mse_by_variant_key = {}
    avg_mse = None
    if len(version_names) == 2:
        root_by_version = {
            result.version_name: result.version_path for result in collection_results
        }
        version_a, version_b = version_names
        root_a = root_by_version[version_a]
        root_b = root_by_version[version_b]
        mse_by_variant_key = _compute_pairwise_mse_map(
            list(all_variant_keys),
            version_images_by_key,
            version_a,
            version_b,
            root_a,
            root_b,
        )
        if mse_by_variant_key:
            avg_mse = sum(mse_by_variant_key.values()) / len(mse_by_variant_key)

    objects = []
    for result in collection_results:
        version_name = result.version_name
        source_asset_name = source_assets[version_name].get(asset_name)
        aligned_images = []

        for variant_key in sorted_variant_keys:
            if variant_key in version_images_by_key[version_name]:
                image_data = _to_image_dict(
                    version_images_by_key[version_name][variant_key]
                )
            else:
                if "/" in variant_key:
                    variant_part, suffix = variant_key.rsplit("/", 1)
                else:
                    variant_part, suffix = variant_key, ""
                info = classify_image(variant_part, suffix)
                info["variant_type"] = "missing"
                info["label"] = (
                    f"{info['renderer']} / {info['variant_type']} / {info['pass_type']}"
                )
                image_data = {
                    "variant_key": variant_key,
                    "path": "",
                    "command_text": "",
                    "stderr_text": "",
                    **info,
                }

            aligned_images.append(image_data)

        asset_stats = _collect_asset_stats(result, source_asset_name)
        objects.append(
            {
                "version": version_name,
                "source_asset": source_asset_name,
                "images": aligned_images,
                "stats": asset_stats,
            }
        )

    ran_versions = [
        result.version_name
        for result in collection_results
        if asset_name in source_assets[result.version_name]
    ]
    missing_versions = [v for v in version_names if v not in ran_versions]

    after_version = version_names[-1] if version_names else None
    # Rendered on the after/pr side but absent earlier: a new asset, never fold it.
    is_new = after_version in ran_versions and len(missing_versions) > 0
    # Not rendered on the after/pr side, so nothing new to review there.
    not_run = after_version not in ran_versions and len(ran_versions) > 0

    if not_run or is_new:
        asset_label = asset_name
    elif avg_mse is not None:
        asset_label = f"{asset_name} avg. MSE {_format_mse_value(avg_mse)}"
    else:
        asset_label = asset_name

    available_versions = [
        obj["version"]
        for obj in objects
        if any(
            image.get("path") or image.get("command_text") or image.get("stderr_text")
            for image in obj["images"]
        )
    ]

    return {
        "asset": asset_name,
        "asset_label": asset_label,
        "asset_type": asset_type,
        "available_versions": available_versions,
        "avg_mse": avg_mse,
        "not_run": not_run,
        "is_new": is_new,
        "missing_versions": missing_versions,
        "objects": objects,
    }


def _archive_preset_parents(collection_results: list) -> dict | None:
    # Union across versions: a branch knows presets its baseline predates.
    merged = {}
    found = False
    for result in collection_results:
        path = result.version_path / "preset_parents.json"
        if not path.exists():
            continue
        found = True
        try:
            merged.update(json.loads(path.read_text()))
        except (OSError, ValueError):
            continue
    return merged if found else None


def _preset_parents(collection_results: list) -> dict:
    """Preset -> parent-generator map. Prefer the `preset_parents.json` written into
    a render archive at launch time (the web server runs a minimal env without
    infinigen2); fall back to importing infinigen2 when running against a checkout,
    then to no grouping."""
    archived = _archive_preset_parents(collection_results)
    if archived is not None:
        return archived
    if load_preset_parents is None:
        return {}
    return load_preset_parents()


def _append_preset_images(target: dict, source: dict, label: str) -> None:
    # Presets are not matched across versions; each column lists the presets it rendered.
    for target_obj, preset_obj in zip(target["objects"], source["objects"]):
        target_obj["images"].extend(
            {**img, "is_preset": True, "label": label}
            for img in preset_obj["images"]
            if img["variant_type"] != "missing"
        )
        target_obj["stats"].extend(
            {**stat, "category": "preset"} for stat in preset_obj.get("stats", [])
        )


def _fold_presets(
    rows: list[dict], parents: dict, aliases: dict[str, str]
) -> list[dict]:
    """Fold each `*_preset` asset row into its parent generator row as `is_preset`
    images, so presets render on one line beneath their _rand instead of as their
    own rows. Presets whose parent isn't present stay as standalone rows."""
    by_name = {row["asset"]: row for row in rows}
    folded = set()
    for row in rows:
        if row["asset_type"] != "preset":
            continue
        parent = parents.get(row["asset"])
        target = by_name.get(aliases.get(parent, parent))
        if target is None:
            continue
        _append_preset_images(target, row, row["asset"].removesuffix("_preset"))
        folded.add(row["asset"])
    return [row for row in rows if row["asset"] not in folded]


# key, title, stats category, folded-by-default, scroll group.
SECTION_SPECS = [
    ("backfacing", "Backfacing normals", None, False, "visuals"),
    ("seeds", "Random seeds", "distribution", False, "visuals"),
    ("normals", "Normals", None, True, "visuals"),
    ("presets", "Presets", "preset", False, "presets"),
    ("exports", "Exports", "exports", True, "exports"),
    ("usdexport", "USD export", None, True, "usdexport"),
]


# Export variants keep their normals beside their rgb; only default-setting normals split out.
def _image_section(img: dict) -> str:
    if img.get("is_preset"):
        return "presets"
    if img.get("category") == "exports":
        return "exports"
    if img.get("category") == "usdexport":
        return "usdexport"
    if img.get("pass_type") == "surface-normal":
        return "normals"
    if img.get("pass_type") == "backfacing":
        return "backfacing"
    return "seeds"


def _group_images_by_section(images: list[dict]) -> dict[str, list[dict]]:
    by_key: dict[str, list[dict]] = {}
    for img in images:
        by_key.setdefault(_image_section(img), []).append(img)
    return by_key


def _make_section(spec: tuple, images: list[dict], section_metrics: dict) -> dict:
    key, title, stat_cat, folded, scroll_group = spec
    metrics = section_metrics.get(stat_cat) if stat_cat else None
    return {
        "key": key,
        "title": title,
        "images": images,
        "metrics": metrics,
        "folded": folded,
        "scroll_group": scroll_group,
    }


def _build_sections(obj: dict) -> list[dict]:
    by_key = _group_images_by_section(obj["images"])
    return [
        _make_section(spec, by_key[spec[0]], obj["section_metrics"])
        for spec in SECTION_SPECS
        if spec[0] in by_key
    ]


def _present_section_keys(rows: list[dict]) -> set[str]:
    keys: set[str] = set()
    for row in rows:
        for obj in row["objects"]:
            keys.update(section["key"] for section in obj["sections"])
    return keys


def build_section_controls(rows: list[dict]) -> list[dict]:
    """Top-bar fold buttons: one per section type present, plus not-rendered rows
    (which fold whole rows rather than a section)."""
    present = _present_section_keys(rows)
    controls = [
        {"key": key, "title": title, "folded": folded}
        for key, title, _cat, folded, _scroll_group in SECTION_SPECS
        if key in present
    ]

    not_run = sum(1 for row in rows if row["not_run"])
    if not_run:
        title = f"{not_run} not-rendered"
        controls.append({"key": "not-run", "title": title, "folded": True})
    return controls


def _attach_obj_metrics(
    obj: dict, before_overall: dict, before_cats: dict, is_after: bool
) -> None:
    stats = obj.get("stats", [])
    overall_base = before_overall if is_after else None
    obj["metrics"] = _format_metrics(_aggregate_stats(stats), overall_base)
    obj["section_metrics"] = {}
    for cat, agg in _category_aggregates(stats).items():
        cat_base = before_cats.get(cat) if is_after else None
        obj["section_metrics"][cat] = _format_metrics(agg, cat_base)
    obj["sections"] = _build_sections(obj)


def _attach_metrics(rows: list[dict], version_names: list[str]) -> None:
    """Aggregate each version's render stats onto its object cell (overall +
    per-section), and flag the AFTER version's values worse/better vs BEFORE."""
    if not version_names:
        return
    before_ver = version_names[0]
    after_ver = version_names[-1]
    for row in rows:
        by_ver = {obj["version"]: obj for obj in row["objects"]}
        before_stats = by_ver.get(before_ver, {}).get("stats", [])
        before_overall = _aggregate_stats(before_stats)
        before_cats = _category_aggregates(before_stats)
        for obj in row["objects"]:
            is_after = obj["version"] == after_ver and after_ver != before_ver
            _attach_obj_metrics(obj, before_overall, before_cats, is_after)


def _row_mse_sort_key(row: dict) -> tuple:
    not_run_rank = 1 if row["not_run"] else 0
    mse = row["avg_mse"]
    mse_rank = math.inf if mse is None else -mse
    return (not_run_rank, mse_rank, row["asset"])


def _row_type_sort_key(row: dict) -> tuple:
    type_rank = _asset_type_rank(row["asset_type"])
    new_rank = 0 if row["is_new"] else 1
    not_run_rank = 1 if row["not_run"] else 0
    mse = row["avg_mse"]
    mse_rank = math.inf if mse is None else -mse
    return (type_rank, new_rank, not_run_rank, mse_rank, row["asset"])


ROW_SORT_KEYS = {"type": _row_type_sort_key}


def _sort_rows(
    rows: list[dict], version_names: list[str], sort_order: str | None
) -> None:
    if sort_order is not None:
        rows.sort(key=ROW_SORT_KEYS[sort_order])
    elif len(version_names) == 2:
        rows.sort(key=_row_mse_sort_key)


def build_version_totals(rows: list[dict], version_names: list[str]) -> dict[str, dict]:
    """Page-level Base/Subdiv tris and Build/Export totals per version, with the
    AFTER version flagged worse/better vs BEFORE. Only assets that ran on every
    version count: a gated PR renders a subset, and summing that against a full
    baseline would always read as a large spurious improvement."""
    if not version_names:
        return {}
    before_ver = version_names[0]
    after_ver = version_names[-1]
    per_version: dict[str, list[dict]] = {v: [] for v in version_names}
    for row in rows:
        if row["not_run"] or row["is_new"]:
            continue
        for obj in row["objects"]:
            per_version.setdefault(obj["version"], []).extend(obj.get("stats", []))
    before_total = _sum_stats(per_version.get(before_ver, []))
    totals = {}
    for version in version_names:
        is_after = version == after_ver and after_ver != before_ver
        totals[version] = _format_metrics(
            _sum_stats(per_version[version]), before_total if is_after else None
        )
    return totals


def build_comparison_data(
    collection_results: list,
    version_names: list[str],
    sort_order: str | None = None,
) -> list[dict]:
    aliases = {}
    if collection_results:
        manifest_path = collection_results[-1].version_path / "manifest.json"
        aliases = manifest_aliases.load_ci_compare_aliases(manifest_path)

    all_assets: dict[str, str] = {}
    source_assets: dict[str, dict[str, str]] = {}
    for result in collection_results:
        version_sources: dict[str, str] = {}
        applied = manifest_aliases.archive_aliases(aliases, result.assets)
        for asset_name, asset_data in result.assets.items():
            canonical_name = applied.get(asset_name, asset_name)
            previous_type = all_assets.get(canonical_name)
            if previous_type is not None and previous_type != asset_data.asset_type:
                raise ValueError(
                    f"{canonical_name} has asset types {previous_type} and {asset_data.asset_type}"
                )
            version_sources[canonical_name] = asset_name
            all_assets[canonical_name] = asset_data.asset_type
        source_assets[result.version_name] = version_sources

    rows = []
    for asset_name in sorted(all_assets.keys()):
        asset_type = all_assets[asset_name]
        rows.append(
            render_row(
                asset_name,
                asset_type,
                collection_results,
                version_names,
                source_assets,
                aliases,
            )
        )

    rows = _fold_presets(rows, _preset_parents(collection_results), aliases)
    _attach_metrics(rows, version_names)

    _sort_rows(rows, version_names, sort_order)

    return rows
