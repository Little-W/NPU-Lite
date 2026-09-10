#!/usr/bin/env python3
"""Repack Qwen2.5 AWQ segment constants into executable GADDR windows.

The v7 composition stores weights and MQR1/bias records in two model-sized
files.  Command AREFs carry only a 24-bit byte offset, while
``SET_WEIGHT_WINDOW`` selects one of sixteen 16 MiB windows for the weight
root.  This tool packs every segment's weight and parameter records together
inside one address window.  The first sixteen windows use the dynamic weight
root; a seventeenth window uses the static work root.  Consequently a full
position program only switches windows between segments and never copies an
activation into the shared image.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO

from compiler.tvm_backend.qwen25_awq_compositor import (
    FORMAT as COMPOSITION_FORMAT,
)
from compiler.tvm_backend.qwen25_awq_compositor import (
    verify_composition_hash,
)

FORMAT = "transformer_npu.qwen25_weight_window_repack.v1"
FORMAT_VERSION = 1
TOOL_VERSION = "1.0.0"
IMAGE_NAME = "shared_weight_constants.bin"
MANIFEST_NAME = "window_repack.json"
ADDRESS_WINDOW_BYTES = 1 << 24
ADDRESS_OFFSET_MAX = ADDRESS_WINDOW_BYTES - 1
ALIGNMENT = 64
DYNAMIC_WEIGHT_WINDOWS = 16
EXPECTED_LINEAR_COUNT = 169

# Selector 2 is affected by SET_WEIGHT_WINDOW.  Selector 3 supplies the one
# overflow window required by v7 without consuming the tokenizer or KV roots.
DEFAULT_ROOTS = (
    {
        "name": "dynamic_weight",
        "base_select": "weight",
        "base_select_id": 2,
        "logical_window_first": 0,
        "logical_window_count": DYNAMIC_WEIGHT_WINDOWS,
        "dynamic_weight_window": True,
    },
    {
        "name": "static_work_overflow",
        "base_select": "work",
        "base_select_id": 3,
        "logical_window_first": DYNAMIC_WEIGHT_WINDOWS,
        "logical_window_count": 1,
        "dynamic_weight_window": False,
    },
)


class Qwen25WeightWindowRepackError(ValueError):
    """The composition cannot be represented by the windowed shared image."""


def _canonical_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_range(path: Path, offset: int, size: int) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        stream.seek(offset)
        remaining = size
        while remaining:
            chunk = stream.read(min(1024 * 1024, remaining))
            if not chunk:
                raise Qwen25WeightWindowRepackError(f"source range exceeds {path.name}")
            digest.update(chunk)
            remaining -= len(chunk)
    return digest.hexdigest()


def _copy_range(source: Path, offset: int, size: int, destination: BinaryIO) -> str:
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        stream.seek(offset)
        remaining = size
        while remaining:
            chunk = stream.read(min(1024 * 1024, remaining))
            if not chunk:
                raise Qwen25WeightWindowRepackError(
                    f"source range exceeds {source.name}"
                )
            destination.write(chunk)
            digest.update(chunk)
            remaining -= len(chunk)
    return digest.hexdigest()


def _integer(value: Any, location: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise Qwen25WeightWindowRepackError(f"{location} is invalid")
    return value


def _mapping(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise Qwen25WeightWindowRepackError(f"{location} is invalid")
    return value


def _inside(directory: Path, filename: Any, location: str) -> Path:
    if not isinstance(filename, str) or not filename:
        raise Qwen25WeightWindowRepackError(f"{location}.file is invalid")
    path = (directory / filename).resolve()
    try:
        path.relative_to(directory)
    except ValueError as error:
        raise Qwen25WeightWindowRepackError(
            f"{location}.file escapes the composition directory"
        ) from error
    if not path.is_file():
        raise Qwen25WeightWindowRepackError(f"{location}.file is missing")
    return path


def _artifact(directory: Path, descriptor: Any, location: str) -> tuple[Path, int, str]:
    item = _mapping(descriptor, location)
    path = _inside(directory, item.get("file"), location)
    size = _integer(item.get("size_bytes"), f"{location}.size_bytes", minimum=1)
    digest = item.get("sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise Qwen25WeightWindowRepackError(f"{location}.sha256 is invalid")
    if path.stat().st_size != size or _sha256_file(path) != digest:
        raise Qwen25WeightWindowRepackError(f"{location} bytes or SHA-256 mismatch")
    return path, size, digest


def _validate_source_ranges(
    segments: Sequence[Any], key: str, artifact_size: int
) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for index, raw in enumerate(segments):
        segment = _mapping(raw, f"segments[{index}]")
        descriptor = _mapping(segment.get(key), f"segments[{index}].{key}")
        offset = _integer(descriptor.get("offset"), f"segments[{index}].{key}.offset")
        size = _integer(
            descriptor.get("size_bytes"),
            f"segments[{index}].{key}.size_bytes",
            minimum=1,
        )
        if offset % ALIGNMENT or size % ALIGNMENT or offset + size > artifact_size:
            raise Qwen25WeightWindowRepackError(
                f"segments[{index}].{key} is outside the aligned source image"
            )
        ranges.append((offset, offset + size))
    ordered = sorted(ranges)
    cursor = 0
    for start, stop in ordered:
        if start != cursor:
            relation = "overlaps" if start < cursor else "leaves a gap in"
            raise Qwen25WeightWindowRepackError(
                f"{key} {relation} the authenticated source image"
            )
        cursor = stop
    if cursor != artifact_size:
        raise Qwen25WeightWindowRepackError(
            f"{key} does not cover every authenticated source byte"
        )
    return ranges


def _root_for_window(
    logical_window: int, roots: Sequence[Mapping[str, Any]]
) -> Mapping[str, Any]:
    for root in roots:
        first = int(root["logical_window_first"])
        count = int(root["logical_window_count"])
        if first <= logical_window < first + count:
            return root
    raise Qwen25WeightWindowRepackError(
        f"logical window {logical_window} has no GADDR root"
    )


def _address_mapping(
    absolute: int,
    size: int,
    roots: Sequence[Mapping[str, Any]],
    *,
    window_bytes: int,
) -> dict[str, Any]:
    logical_window = absolute // window_bytes
    if (absolute + size - 1) // window_bytes != logical_window:
        raise Qwen25WeightWindowRepackError("packed range crosses an address window")
    root = _root_for_window(logical_window, roots)
    dynamic = bool(root["dynamic_weight_window"])
    byte_offset = absolute % window_bytes
    if byte_offset + size > window_bytes or byte_offset > ADDRESS_OFFSET_MAX:
        raise Qwen25WeightWindowRepackError(
            "packed range is not representable by a 24-bit AREF offset"
        )
    return {
        "image_offset": absolute,
        "logical_window": logical_window,
        "root": str(root["name"]),
        "base_select": str(root["base_select"]),
        "base_select_id": int(root["base_select_id"]),
        "weight_window": logical_window if dynamic else None,
        "byte_offset": byte_offset,
        "size_bytes": size,
    }


def plan_repack(
    composition_dir: str | Path,
    *,
    address_window_bytes: int = ADDRESS_WINDOW_BYTES,
    roots: Sequence[Mapping[str, Any]] = DEFAULT_ROOTS,
    expected_linear_count: int = EXPECTED_LINEAR_COUNT,
    expected_segment_count: int | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    """Authenticate and place all v7 segment constants without writing output."""

    directory = Path(composition_dir).resolve()
    try:
        composition = json.loads(
            (directory / "composition.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise Qwen25WeightWindowRepackError(
            f"cannot read composition.json: {error}"
        ) from error
    if (
        not isinstance(composition, dict)
        or composition.get("format") != COMPOSITION_FORMAT
    ):
        raise Qwen25WeightWindowRepackError("unsupported composition format")
    if not verify_composition_hash(composition):
        raise Qwen25WeightWindowRepackError("composition SHA-256 is invalid")
    linears = composition.get("linears")
    segments = composition.get("segments")
    if not isinstance(linears, list) or len(linears) != expected_linear_count:
        raise Qwen25WeightWindowRepackError(
            f"composition must contain {expected_linear_count} Linears"
        )
    if not isinstance(segments, list) or not segments:
        raise Qwen25WeightWindowRepackError("composition has no segments")
    if (
        expected_segment_count is not None
        and len(segments) != expected_segment_count
    ):
        raise Qwen25WeightWindowRepackError(
            f"composition must contain {expected_segment_count} segments"
        )
    if address_window_bytes <= 0 or address_window_bytes > ADDRESS_WINDOW_BYTES:
        raise Qwen25WeightWindowRepackError("address window exceeds the 24-bit AREF")
    artifacts = _mapping(composition.get("artifacts"), "artifacts")
    weight_path, weight_bytes, weight_sha = _artifact(
        directory, artifacts.get("weights"), "artifacts.weights"
    )
    parameter_path, parameter_bytes, parameter_sha = _artifact(
        directory, artifacts.get("parameters"), "artifacts.parameters"
    )
    _validate_source_ranges(segments, "weight_image", weight_bytes)
    _validate_source_ranges(segments, "parameter_image", parameter_bytes)

    used = [0]
    placements: list[dict[str, Any]] = []
    for index, raw in enumerate(segments):
        segment = _mapping(raw, f"segments[{index}]")
        linear_index = _integer(
            segment.get("linear_index"), f"segments[{index}].linear_index"
        )
        if linear_index >= len(linears):
            raise Qwen25WeightWindowRepackError(
                f"segments[{index}].linear_index is outside linears"
            )
        bindings = _mapping(
            segment.get("base_bindings"), f"segments[{index}].base_bindings"
        )
        source_items: dict[str, dict[str, Any]] = {}
        pair_bytes = 0
        for label, image_key, binding_key, path, artifact_size in (
            ("weight", "weight_image", "weight", weight_path, weight_bytes),
            ("parameter", "parameter_image", "work", parameter_path, parameter_bytes),
        ):
            descriptor = _mapping(
                segment.get(image_key), f"segments[{index}].{image_key}"
            )
            offset = _integer(
                descriptor.get("offset"), f"segments[{index}].{image_key}.offset"
            )
            size = _integer(
                descriptor.get("size_bytes"),
                f"segments[{index}].{image_key}.size_bytes",
                minimum=1,
            )
            binding = _mapping(
                bindings.get(binding_key),
                f"segments[{index}].base_bindings.{binding_key}",
            )
            if binding.get("file") != path.name or binding.get("byte_offset") != offset:
                raise Qwen25WeightWindowRepackError(
                    f"segments[{index}] {label} base binding disagrees with its image"
                )
            if offset + size > artifact_size:
                raise Qwen25WeightWindowRepackError(
                    f"segments[{index}] {label} exceeds its source image"
                )
            source_items[label] = {
                "file": path.name,
                "offset": offset,
                "size_bytes": size,
            }
            pair_bytes += size
        if pair_bytes > address_window_bytes:
            raise Qwen25WeightWindowRepackError(
                f"segments[{index}] weight/parameter pair exceeds one address window"
            )

        selected = -1
        for window, cursor in enumerate(used):
            aligned = (cursor + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
            if aligned + pair_bytes <= address_window_bytes:
                selected = window
                break
        if selected < 0:
            selected = len(used)
            _root_for_window(selected, roots)
            used.append(0)
            aligned = 0
        absolute = selected * address_window_bytes + aligned
        weight_mapping = _address_mapping(
            absolute,
            source_items["weight"]["size_bytes"],
            roots,
            window_bytes=address_window_bytes,
        )
        parameter_absolute = absolute + source_items["weight"]["size_bytes"]
        parameter_mapping = _address_mapping(
            parameter_absolute,
            source_items["parameter"]["size_bytes"],
            roots,
            window_bytes=address_window_bytes,
        )
        if weight_mapping["root"] != parameter_mapping["root"]:
            raise Qwen25WeightWindowRepackError(
                f"segments[{index}] pair was split across GADDR roots"
            )
        used[selected] = aligned + pair_bytes
        placements.append(
            {
                "segment_index": index,
                "linear_index": linear_index,
                "name": segment.get("name"),
                "activation": {
                    "copied_to_shared_image": False,
                    "source_binding_preserved": True,
                },
                "source": source_items,
                "weight": weight_mapping,
                "parameter": parameter_mapping,
            }
        )

    current_window = 0
    switches: list[dict[str, Any]] = []
    for placement in placements:
        window = placement["weight"]["weight_window"]
        if window is not None and window != current_window:
            switches.append(
                {
                    "before_segment_index": placement["segment_index"],
                    "opcode": "SET_WEIGHT_WINDOW",
                    "weight_window": window,
                }
            )
            current_window = window
    natural_final = current_window
    if current_window != 0:
        switches.append(
            {
                "after_segment_index": len(placements) - 1,
                "opcode": "SET_WEIGHT_WINDOW",
                "weight_window": 0,
                "restore": True,
            }
        )
        current_window = 0

    highest = max(
        placement["parameter"]["image_offset"] + placement["parameter"]["size_bytes"]
        for placement in placements
    )
    root_records = []
    for root in roots:
        first = int(root["logical_window_first"])
        count = int(root["logical_window_count"])
        start = first * address_window_bytes
        stop = min(highest, (first + count) * address_window_bytes)
        if stop <= start:
            continue
        root_records.append(
            dict(root)
            | {
                "image_offset": start,
                "image_span_bytes": stop - start,
                # The driver validates each programmed GADDR root as one
                # 24-bit region.  SET_WEIGHT_WINDOW extends selector 2 in
                # hardware; it does not enlarge this declared root region.
                "gaddr_region_bytes": min(address_window_bytes, stop - start),
            }
        )
    plan = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "tool_version": TOOL_VERSION,
        "composition_sha256": composition["composition_sha256"],
        "source": {
            "composition": "composition.json",
            "weights": {
                "file": weight_path.name,
                "size_bytes": weight_bytes,
                "sha256": weight_sha,
            },
            "parameters": {
                "file": parameter_path.name,
                "size_bytes": parameter_bytes,
                "sha256": parameter_sha,
            },
            "all_artifact_bytes_covered_once": True,
        },
        "addressing": {
            "aref_offset_bits": 24,
            "window_bytes": address_window_bytes,
            "roots": root_records,
            "initial_weight_window": 0,
            "natural_final_weight_window": natural_final,
            "effective_final_weight_window": current_window,
            "window_switches": switches,
        },
        "shared_image": {
            "file": IMAGE_NAME,
            "size_bytes": highest,
            "window_count": len(used),
            "sha256": None,
        },
        "coverage": {
            "linear_count": len(linears),
            "segment_count": len(segments),
            "activation_bytes_copied": 0,
            "source_weight_bytes": weight_bytes,
            "source_parameter_bytes": parameter_bytes,
            "packed_payload_bytes": weight_bytes + parameter_bytes,
            "packed_padding_bytes": highest - weight_bytes - parameter_bytes,
        },
        "segments": placements,
    }
    return plan, weight_path, parameter_path


def _materialize(
    plan: dict[str, Any], weight_path: Path, parameter_path: Path, path: Path
) -> str:
    source_paths = {"weight": weight_path, "parameter": parameter_path}
    with path.open("wb") as destination:
        destination.truncate(int(plan["shared_image"]["size_bytes"]))
        for placement in plan["segments"]:
            for label in ("weight", "parameter"):
                source = placement["source"][label]
                packed = placement[label]
                destination.seek(int(packed["image_offset"]))
                digest = _copy_range(
                    source_paths[label],
                    int(source["offset"]),
                    int(source["size_bytes"]),
                    destination,
                )
                source["sha256"] = digest
                packed["sha256"] = digest
    return _sha256_file(path)


def verify_repack(
    composition_dir: str | Path, output_dir: str | Path
) -> dict[str, Any]:
    """Verify hashes, addressability, non-overlap, and every reversible range."""

    directory = Path(composition_dir).resolve()
    output = Path(output_dir).resolve()
    try:
        manifest = json.loads((output / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise Qwen25WeightWindowRepackError(
            f"cannot read repack manifest: {error}"
        ) from error
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise Qwen25WeightWindowRepackError("unsupported repack manifest")
    manifest_digest = manifest.get("manifest_sha256")
    unhashed = dict(manifest)
    unhashed.pop("manifest_sha256", None)
    if (
        not isinstance(manifest_digest, str)
        or hashlib.sha256(_canonical_bytes(unhashed)).hexdigest() != manifest_digest
    ):
        raise Qwen25WeightWindowRepackError("repack manifest SHA-256 is invalid")
    try:
        composition = json.loads(
            (directory / "composition.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise Qwen25WeightWindowRepackError(
            f"cannot read source composition: {error}"
        ) from error
    if (
        not isinstance(composition, dict)
        or not verify_composition_hash(composition)
        or composition.get("composition_sha256") != manifest.get("composition_sha256")
    ):
        raise Qwen25WeightWindowRepackError("source composition identity mismatch")
    image = _inside(
        output,
        _mapping(manifest.get("shared_image"), "shared_image").get("file"),
        "shared_image",
    )
    expected_size = _integer(
        manifest["shared_image"].get("size_bytes"), "shared_image.size_bytes", minimum=1
    )
    expected_sha = manifest["shared_image"].get("sha256")
    if image.stat().st_size != expected_size or _sha256_file(image) != expected_sha:
        raise Qwen25WeightWindowRepackError("shared image bytes or SHA-256 mismatch")
    roots = _mapping(manifest.get("addressing"), "addressing").get("roots")
    if not isinstance(roots, list):
        raise Qwen25WeightWindowRepackError("addressing.roots is invalid")
    window_bytes = _integer(
        manifest["addressing"].get("window_bytes"),
        "addressing.window_bytes",
        minimum=1,
    )
    source_paths = {
        label: _inside(directory, manifest["source"][label]["file"], f"source.{label}")
        for label in ("weights", "parameters")
    }
    for label, path in source_paths.items():
        source = _mapping(manifest["source"].get(label), f"source.{label}")
        if path.stat().st_size != source.get("size_bytes") or _sha256_file(
            path
        ) != source.get("sha256"):
            raise Qwen25WeightWindowRepackError(
                f"source.{label} bytes or SHA-256 mismatch"
            )
    roots_by_name = {
        str(_mapping(root, "addressing.roots[]").get("name")): root for root in roots
    }
    packed_ranges: list[tuple[int, int]] = []
    recovered = {"weight": hashlib.sha256(), "parameter": hashlib.sha256()}
    by_source = {"weight": [], "parameter": []}
    placements = manifest.get("segments")
    composition_segments = composition.get("segments")
    if (
        not isinstance(placements, list)
        or not isinstance(composition_segments, list)
        or len(placements) != len(composition_segments)
    ):
        raise Qwen25WeightWindowRepackError(
            "repack manifest does not map every composition segment"
        )
    with image.open("rb") as packed_stream:
        for index, raw_placement in enumerate(placements):
            placement = _mapping(raw_placement, f"segments[{index}]")
            if (
                placement.get("segment_index") != index
                or placement.get("name") != composition_segments[index].get("name")
                or placement.get("linear_index")
                != composition_segments[index].get("linear_index")
                or placement.get("activation", {}).get("copied_to_shared_image")
                is not False
            ):
                raise Qwen25WeightWindowRepackError(
                    "repack manifest segment identity or activation contract changed"
                )
            for label, source_label in (
                ("weight", "weights"),
                ("parameter", "parameters"),
            ):
                source = _mapping(
                    placement.get("source", {}).get(label),
                    f"segments[{index}].source.{label}",
                )
                target = _mapping(placement.get(label), f"segments[{index}].{label}")
                size = _integer(
                    source.get("size_bytes"),
                    f"segments[{index}].source.{label}.size_bytes",
                    minimum=1,
                )
                absolute = _integer(
                    target.get("image_offset"),
                    f"segments[{index}].{label}.image_offset",
                )
                byte_offset = _integer(
                    target.get("byte_offset"), f"segments[{index}].{label}.byte_offset"
                )
                if (
                    byte_offset + size > window_bytes
                    or byte_offset > ADDRESS_OFFSET_MAX
                ):
                    raise Qwen25WeightWindowRepackError(
                        "repacked AREF exceeds 24-bit window"
                    )
                root_name = target.get("root")
                root = roots_by_name.get(str(root_name))
                if root is None:
                    raise Qwen25WeightWindowRepackError(
                        "segment references an unknown root"
                    )
                if bool(root.get("dynamic_weight_window")):
                    selected_window = _integer(
                        target.get("weight_window"),
                        f"segments[{index}].{label}.weight_window",
                    )
                    reconstructed = (
                        int(root["image_offset"])
                        + (selected_window - int(root["logical_window_first"]))
                        * window_bytes
                        + byte_offset
                    )
                else:
                    if target.get("weight_window") is not None:
                        raise Qwen25WeightWindowRepackError(
                            "static root must not request SET_WEIGHT_WINDOW"
                        )
                    reconstructed = int(root["image_offset"]) + byte_offset
                if reconstructed != absolute:
                    raise Qwen25WeightWindowRepackError(
                        "segment GADDR mapping is not reversible"
                    )
                packed_stream.seek(absolute)
                packed_bytes = packed_stream.read(size)
                if len(packed_bytes) != size or hashlib.sha256(
                    packed_bytes
                ).hexdigest() != source.get("sha256"):
                    raise Qwen25WeightWindowRepackError(
                        "repacked segment SHA-256 mismatch"
                    )
                source_path = source_paths[source_label]
                source_offset = _integer(
                    source.get("offset"), f"segments[{index}].source.{label}.offset"
                )
                if _sha256_range(source_path, source_offset, size) != source.get(
                    "sha256"
                ):
                    raise Qwen25WeightWindowRepackError(
                        "source segment SHA-256 mismatch"
                    )
                packed_ranges.append((absolute, absolute + size))
                by_source[label].append((source_offset, packed_bytes))
    ordered = sorted(packed_ranges)
    if any(
        start < ordered[index - 1][1]
        for index, (start, _stop) in enumerate(ordered[1:], 1)
    ):
        raise Qwen25WeightWindowRepackError("repacked segment ranges overlap")
    for label in ("weight", "parameter"):
        for _offset, value in sorted(by_source[label]):
            recovered[label].update(value)
        expected = manifest["source"]["weights" if label == "weight" else "parameters"][
            "sha256"
        ]
        if recovered[label].hexdigest() != expected:
            raise Qwen25WeightWindowRepackError(
                f"{label} source image is not reversibly covered"
            )
    return manifest


def repack(
    composition_dir: str | Path,
    output_dir: str | Path,
    *,
    address_window_bytes: int = ADDRESS_WINDOW_BYTES,
    roots: Sequence[Mapping[str, Any]] = DEFAULT_ROOTS,
    expected_linear_count: int = EXPECTED_LINEAR_COUNT,
    expected_segment_count: int | None = None,
) -> dict[str, Any]:
    """Write an authenticated shared image and its complete relocation map."""

    output = Path(output_dir).resolve()
    if output.exists():
        raise Qwen25WeightWindowRepackError(
            f"output directory already exists: {output}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    plan, weight_path, parameter_path = plan_repack(
        composition_dir,
        address_window_bytes=address_window_bytes,
        roots=roots,
        expected_linear_count=expected_linear_count,
        expected_segment_count=expected_segment_count,
    )
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        plan["shared_image"]["sha256"] = _materialize(
            plan, weight_path, parameter_path, staging / IMAGE_NAME
        )
        manifest_without_sha = dict(plan)
        manifest_without_sha.pop("manifest_sha256", None)
        plan["manifest_sha256"] = hashlib.sha256(
            _canonical_bytes(manifest_without_sha)
        ).hexdigest()
        (staging / MANIFEST_NAME).write_text(
            json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(staging, output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return verify_repack(composition_dir, output)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--composition", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    arguments = _arguments()
    result = (
        verify_repack(arguments.composition, arguments.output)
        if arguments.verify_only
        else repack(arguments.composition, arguments.output)
    )
    print(
        json.dumps(
            {
                "format": result["format"],
                "segments": result["coverage"]["segment_count"],
                "windows": result["shared_image"]["window_count"],
                "bytes": result["shared_image"]["size_bytes"],
                "sha256": result["shared_image"]["sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "FORMAT",
    "Qwen25WeightWindowRepackError",
    "plan_repack",
    "repack",
    "verify_repack",
]
