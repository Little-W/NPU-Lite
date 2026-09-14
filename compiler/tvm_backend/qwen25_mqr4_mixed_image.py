#!/usr/bin/env python3
"""Pack Qwen2.5 decoder MQR4 weights and the MQR3 LM head together."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any, BinaryIO

from compiler.tvm_backend.awq_w4a8_lowering import (
    reorder_mqr4_v2_weight_panels,
)
from compiler.tvm_backend import qwen25_weight_window_repacker as legacy_repack


FORMAT = "transformer_npu.qwen25_mqr4_mixed_weight_image.v2"
IMAGE_NAME = legacy_repack.IMAGE_NAME
PARAMETER_IMAGE_NAME = "lm_head_mqr3_parameters.bin"
MANIFEST_NAME = legacy_repack.MANIFEST_NAME
WINDOW_BYTES = 1 << 24
WINDOW_COUNT = 16
ALIGNMENT = 64
DECODER_LINEAR_COUNT = 24 * 7
LM_HEAD_LINEAR_INDEX = DECODER_LINEAR_COUNT


class Qwen25Mqr4MixedImageError(ValueError):
    """The mixed decoder/LM-head image violates its address contract."""


def _canonical_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_range(path: Path, offset: int, size: int) -> bytes:
    with path.open("rb") as stream:
        stream.seek(offset)
        payload = stream.read(size)
    if len(payload) != size:
        raise Qwen25Mqr4MixedImageError(f"source range exceeds {path.name}")
    return payload


def _copy_range(
    source: Path, offset: int, size: int, destination: BinaryIO
) -> str:
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        stream.seek(offset)
        remaining = size
        while remaining:
            block = stream.read(min(8 * 1024 * 1024, remaining))
            if not block:
                raise Qwen25Mqr4MixedImageError(
                    f"source range exceeds {source.name}"
                )
            destination.write(block)
            digest.update(block)
            remaining -= len(block)
    return digest.hexdigest()


def _mapping(offset: int, size: int) -> dict[str, Any]:
    if offset < 0 or size <= 0:
        raise Qwen25Mqr4MixedImageError("packed item has an invalid extent")
    window = offset // WINDOW_BYTES
    if window >= WINDOW_COUNT or (offset + size - 1) // WINDOW_BYTES != window:
        raise Qwen25Mqr4MixedImageError("packed item crosses the weight-window ABI")
    return {
        "image_offset": offset,
        "logical_window": window,
        "base_select": "weight",
        "base_select_id": 2,
        "weight_window": window,
        "byte_offset": offset % WINDOW_BYTES,
        "size_bytes": size,
    }


def _parameter_mapping(offset: int, size: int, payload_base: int) -> dict[str, Any]:
    if offset < 0 or size <= 0 or payload_base < 0 or offset < payload_base:
        raise Qwen25Mqr4MixedImageError("packed parameter has an invalid extent")
    window = offset // WINDOW_BYTES
    if (offset + size - 1) // WINDOW_BYTES != window:
        raise Qwen25Mqr4MixedImageError(
            "packed parameter crosses the parameter-window ABI"
        )
    return {
        "image_offset": offset,
        "payload_offset": offset - payload_base,
        "logical_window": window,
        "base_select": "kv",
        "base_select_id": 5,
        "kv_window": window,
        "byte_offset": offset % WINDOW_BYTES,
        "size_bytes": size,
    }


def plan(
    composition_dir: str | Path,
    *,
    parameter_base_offset: int = 0,
) -> tuple[dict[str, Any], Path, Path]:
    """Authenticate v7 and pack constants in decoder execution order.

    Weight-window changes are ordered hardware barriers.  A size-sorted bin
    packing minimizes image padding but makes the runtime jump repeatedly
    between windows.  The shared image has enough capacity for a monotonic
    layout, so preserve decoder Linear and LM-head segment execution order and
    advance to the next window only when the current item no longer fits.
    """

    directory = Path(composition_dir).resolve()
    legacy, weight_path, parameter_path = legacy_repack.plan_repack(directory)
    composition = json.loads((directory / "composition.json").read_text())
    linears = composition["linears"]
    segments = composition["segments"]
    if len(linears) != DECODER_LINEAR_COUNT + 1:
        raise Qwen25Mqr4MixedImageError("composition must contain 169 Linears")

    items: list[dict[str, Any]] = []
    for linear_index, linear in enumerate(linears[:DECODER_LINEAR_COUNT]):
        source = linear.get("artifact_ranges", {}).get("weights")
        if not isinstance(source, Mapping):
            raise Qwen25Mqr4MixedImageError(
                f"decoder Linear {linear_index} has no W4 range"
            )
        size = int(source["size_bytes"])
        if size != int(linear["k"]) * int(linear["n"]) // 2:
            raise Qwen25Mqr4MixedImageError(
                f"decoder Linear {linear_index} has an invalid W4 size"
            )
        items.append({
            "kind": "decoder_mqr4",
            "sort_index": linear_index,
            "linear_index": linear_index,
            "name": linear["name"],
            "group_count": int(linear["group_count"]),
            "n": int(linear["n"]),
            "source": {
                "file": weight_path.name,
                "offset": int(source["offset"]),
                "size_bytes": size,
            },
            "packed_bytes": size,
        })
    lm_segments = [
        (index, segment) for index, segment in enumerate(segments)
        if int(segment.get("linear_index", -1)) == LM_HEAD_LINEAR_INDEX
    ]
    if not lm_segments:
        raise Qwen25Mqr4MixedImageError("composition has no LM-head segments")
    for segment_index, segment in lm_segments:
        weight = segment["weight_image"]
        parameter = segment["parameter_image"]
        items.append({
            "kind": "lm_head_mqr3",
            "sort_index": segment_index,
            "segment_index": segment_index,
            "linear_index": LM_HEAD_LINEAR_INDEX,
            "name": segment["name"],
            "source": {
                "weight": {
                    "file": weight_path.name,
                    "offset": int(weight["offset"]),
                    "size_bytes": int(weight["size_bytes"]),
                },
                "parameter": {
                    "file": parameter_path.name,
                    "offset": int(parameter["offset"]),
                    "size_bytes": int(parameter["size_bytes"]),
                },
            },
            "packed_bytes": int(weight["size_bytes"]),
        })

    used = [0] * WINDOW_COUNT
    cursor = 0
    ordered_items = sorted(
        items,
        key=lambda value: (
            0 if value["kind"] == "decoder_mqr4" else 1,
            int(value["sort_index"]),
        ),
    )
    for item in ordered_items:
        size = int(item["packed_bytes"])
        aligned = (cursor + ALIGNMENT - 1) & ~(ALIGNMENT - 1)
        window = aligned // WINDOW_BYTES
        if aligned % WINDOW_BYTES + size > WINDOW_BYTES:
            window += 1
            aligned = window * WINDOW_BYTES
        if window >= WINDOW_COUNT:
            raise Qwen25Mqr4MixedImageError(
                "decoder and LM-head constants do not fit sixteen windows"
            )
        absolute = aligned
        used[window] = absolute % WINDOW_BYTES + size
        cursor = absolute + size
        if item["kind"] == "decoder_mqr4":
            item["weight"] = _mapping(absolute, size)
        else:
            weight_bytes = int(item["source"]["weight"]["size_bytes"])
            item["weight"] = _mapping(absolute, weight_bytes)

    if parameter_base_offset < 0:
        raise Qwen25Mqr4MixedImageError("parameter base offset must be non-negative")
    parameter_base = (parameter_base_offset + ALIGNMENT - 1) & ~(ALIGNMENT - 1)
    parameter_cursor = parameter_base
    for item in ordered_items:
        if item["kind"] != "lm_head_mqr3":
            continue
        size = int(item["source"]["parameter"]["size_bytes"])
        aligned = (parameter_cursor + ALIGNMENT - 1) & ~(ALIGNMENT - 1)
        if aligned % WINDOW_BYTES + size > WINDOW_BYTES:
            aligned = ((aligned // WINDOW_BYTES) + 1) * WINDOW_BYTES
        item["parameter"] = _parameter_mapping(aligned, size, parameter_base)
        parameter_cursor = aligned + size

    decoder = sorted(
        (item for item in items if item["kind"] == "decoder_mqr4"),
        key=lambda value: int(value["linear_index"]),
    )
    lm_head = sorted(
        (item for item in items if item["kind"] == "lm_head_mqr3"),
        key=lambda value: int(value["segment_index"]),
    )
    highest = max(
        int(item["weight"]["image_offset"]) + int(item["weight"]["size_bytes"])
        for item in items
    )
    payload_bytes = sum(int(item["packed_bytes"]) for item in items)
    parameter_payload_bytes = sum(
        int(item["source"]["parameter"]["size_bytes"]) for item in lm_head
    )
    plan = {
        "format": FORMAT,
        "composition_sha256": composition["composition_sha256"],
        "source": legacy["source"],
        "addressing": {
            "aref_offset_bits": 24,
            "window_bytes": WINDOW_BYTES,
            "window_limit": WINDOW_COUNT,
            "placement_policy": "execution_order_monotonic",
            "initial_weight_window": 0,
            "effective_final_weight_window": 0,
            "window_occupancy_bytes": used,
        },
        "shared_image": {
            "file": IMAGE_NAME,
            "size_bytes": highest,
            "window_count": max(item["weight"]["weight_window"] for item in items) + 1,
            "sha256": None,
        },
        "shared_parameter_image": {
            "file": PARAMETER_IMAGE_NAME,
            "base_offset": parameter_base,
            "end_offset": parameter_cursor,
            "size_bytes": parameter_cursor - parameter_base,
            "sha256": None,
        },
        "coverage": {
            "decoder_linear_count": len(decoder),
            "lm_head_segment_count": len(lm_head),
            "source_decoder_w4_bytes": sum(
                int(item["packed_bytes"]) for item in decoder
            ),
            "source_lm_head_pair_bytes": sum(
                int(item["packed_bytes"])
                + int(item["source"]["parameter"]["size_bytes"])
                for item in lm_head
            ),
            "packed_payload_bytes": payload_bytes,
            "packed_padding_bytes": highest - payload_bytes,
            "packed_parameter_payload_bytes": parameter_payload_bytes,
            "packed_parameter_padding_bytes": (
                parameter_cursor - parameter_base - parameter_payload_bytes
            ),
            "dropped_decoder_mqr3_parameter_bytes": (
                int(legacy["source"]["parameters"]["size_bytes"])
                - sum(int(item["source"]["parameter"]["size_bytes"])
                      for item in lm_head)
            ),
        },
        "decoder_linears": decoder,
        # Preserve the old relocation schema for the LM-head MQR3 documents.
        "segments": lm_head,
    }
    return plan, weight_path, parameter_path


def _materialize(
    image_plan: dict[str, Any], weight_path: Path, parameter_path: Path,
    image_path: Path, parameter_image_path: Path,
) -> None:
    with image_path.open("wb") as output:
        output.truncate(int(image_plan["shared_image"]["size_bytes"]))
        for record in image_plan["decoder_linears"]:
            source = record["source"]
            group_major = _read_range(
                weight_path, int(source["offset"]), int(source["size_bytes"])
            )
            tile_major = reorder_mqr4_v2_weight_panels(
                group_major,
                group_count=int(record["group_count"]),
                n=int(record["n"]),
            )
            output.seek(int(record["weight"]["image_offset"]))
            output.write(tile_major)
            source["sha256"] = _sha256(group_major)
            record["weight"]["sha256"] = _sha256(tile_major)
            record["weight_code_transform"] = "panel_order_only_no_requantization"
            record["weight_code_roundtrip_exact"] = True
        for record in image_plan["segments"]:
            source = record["source"]["weight"]
            output.seek(int(record["weight"]["image_offset"]))
            digest = _copy_range(
                weight_path, int(source["offset"]), int(source["size_bytes"]), output
            )
            source["sha256"] = digest
            record["weight"]["sha256"] = digest
    with parameter_image_path.open("wb") as output:
        output.truncate(int(image_plan["shared_parameter_image"]["size_bytes"]))
        for record in image_plan["segments"]:
            source = record["source"]["parameter"]
            output.seek(int(record["parameter"]["payload_offset"]))
            digest = _copy_range(
                parameter_path, int(source["offset"]), int(source["size_bytes"]), output
            )
            source["sha256"] = digest
            record["parameter"]["sha256"] = digest


def verify(composition_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Verify source identity, every packed range, W4 roundtrip and SHA."""

    directory = Path(composition_dir).resolve()
    output = Path(output_dir).resolve()
    manifest = json.loads((output / MANIFEST_NAME).read_text())
    if manifest.get("format") != FORMAT:
        raise Qwen25Mqr4MixedImageError("unsupported mixed-image manifest")
    manifest_sha = manifest.get("manifest_sha256")
    unhashed = dict(manifest)
    unhashed.pop("manifest_sha256", None)
    if _sha256(_canonical_bytes(unhashed)) != manifest_sha:
        raise Qwen25Mqr4MixedImageError("mixed-image manifest SHA-256 mismatch")
    parameter_image_manifest = manifest.get("shared_parameter_image")
    if not isinstance(parameter_image_manifest, Mapping):
        raise Qwen25Mqr4MixedImageError("mixed image has no LM-head parameter image")
    planned, weight_path, parameter_path = plan(
        directory,
        parameter_base_offset=int(parameter_image_manifest["base_offset"]),
    )
    if planned["composition_sha256"] != manifest.get("composition_sha256"):
        raise Qwen25Mqr4MixedImageError("mixed-image composition identity mismatch")
    if manifest.get("coverage") != planned["coverage"]:
        raise Qwen25Mqr4MixedImageError("mixed-image coverage does not match composition")
    if manifest.get("addressing") != planned["addressing"]:
        raise Qwen25Mqr4MixedImageError("mixed-image addressing plan was modified")
    image = output / str(manifest["shared_image"]["file"])
    if (
        not image.is_file()
        or image.stat().st_size != int(manifest["shared_image"]["size_bytes"])
        or _sha256_file(image) != manifest["shared_image"]["sha256"]
    ):
        raise Qwen25Mqr4MixedImageError("mixed weight image size/SHA mismatch")
    parameter_image = output / str(parameter_image_manifest["file"])
    if (
        not parameter_image.is_file()
        or parameter_image.stat().st_size != int(parameter_image_manifest["size_bytes"])
        or _sha256_file(parameter_image) != parameter_image_manifest["sha256"]
    ):
        raise Qwen25Mqr4MixedImageError("LM-head parameter image size/SHA mismatch")
    occupied: list[tuple[int, int]] = []
    with image.open("rb") as packed:
        decoder_records = manifest.get("decoder_linears")
        segment_records = manifest.get("segments")
        if (
            not isinstance(decoder_records, list)
            or len(decoder_records) != len(planned["decoder_linears"])
            or not isinstance(segment_records, list)
            or len(segment_records) != len(planned["segments"])
        ):
            raise Qwen25Mqr4MixedImageError("mixed-image placement count mismatch")
        for record, expected_record in zip(
            decoder_records, planned["decoder_linears"], strict=True
        ):
            for key in ("linear_index", "name", "group_count", "n", "packed_bytes"):
                if record.get(key) != expected_record.get(key):
                    raise Qwen25Mqr4MixedImageError("decoder placement identity mismatch")
            if record.get("source", {}) | {"sha256": None} != (
                expected_record["source"] | {"sha256": None}
            ):
                raise Qwen25Mqr4MixedImageError("decoder source placement mismatch")
            for key in ("image_offset", "logical_window", "base_select",
                        "base_select_id", "weight_window", "byte_offset",
                        "size_bytes"):
                if record.get("weight", {}).get(key) != expected_record["weight"].get(key):
                    raise Qwen25Mqr4MixedImageError("decoder target placement mismatch")
            source = record["source"]
            group_major = _read_range(
                weight_path, int(source["offset"]), int(source["size_bytes"])
            )
            expected = reorder_mqr4_v2_weight_panels(
                group_major,
                group_count=int(record["group_count"]), n=int(record["n"]),
            )
            target = record["weight"]
            packed.seek(int(target["image_offset"]))
            actual = packed.read(int(target["size_bytes"]))
            if (
                actual != expected
                or source["sha256"] != _sha256(group_major)
                or target["sha256"] != _sha256(actual)
            ):
                raise Qwen25Mqr4MixedImageError("decoder W4 roundtrip/hash mismatch")
            occupied.append((int(target["image_offset"]),
                             int(target["image_offset"]) + len(actual)))
        parameter_occupied: list[tuple[int, int]] = []
        for record, expected_record in zip(
            segment_records, planned["segments"], strict=True
        ):
            for key in ("segment_index", "linear_index", "name", "packed_bytes"):
                if record.get(key) != expected_record.get(key):
                    raise Qwen25Mqr4MixedImageError("LM-head placement identity mismatch")
            for label, path in (("weight", weight_path), ("parameter", parameter_path)):
                mapping_keys = (
                    ("image_offset", "logical_window", "base_select", "base_select_id",
                     "weight_window", "byte_offset", "size_bytes")
                    if label == "weight" else
                    ("image_offset", "payload_offset", "logical_window", "base_select",
                     "base_select_id", "kv_window", "byte_offset", "size_bytes")
                )
                for key in mapping_keys:
                    if record.get(label, {}).get(key) != expected_record[label].get(key):
                        raise Qwen25Mqr4MixedImageError("LM-head target placement mismatch")
                source = record["source"][label]
                expected_source = expected_record["source"][label]
                if any(source.get(key) != expected_source.get(key)
                       for key in ("file", "offset", "size_bytes")):
                    raise Qwen25Mqr4MixedImageError("LM-head source placement mismatch")
                expected = _read_range(path, int(source["offset"]),
                                       int(source["size_bytes"]))
                target = record[label]
                if label == "weight":
                    packed.seek(int(target["image_offset"]))
                    actual = packed.read(int(target["size_bytes"]))
                else:
                    with parameter_image.open("rb") as parameter_stream:
                        parameter_stream.seek(int(target["payload_offset"]))
                        actual = parameter_stream.read(int(target["size_bytes"]))
                if actual != expected or target["sha256"] != _sha256(actual):
                    raise Qwen25Mqr4MixedImageError("LM-head range/hash mismatch")
                target_range = (int(target["image_offset"]),
                                int(target["image_offset"]) + len(actual))
                (occupied if label == "weight" else parameter_occupied).append(target_range)
    ordered = sorted(occupied)
    if any(start < ordered[index - 1][1]
           for index, (start, _stop) in enumerate(ordered) if index):
        raise Qwen25Mqr4MixedImageError("mixed-image ranges overlap")
    if max(stop for _start, stop in ordered) >= (1 << 40):
        raise Qwen25Mqr4MixedImageError("mixed-image offset exceeds 40-bit AXI")
    parameter_ordered = sorted(parameter_occupied)
    if any(start < parameter_ordered[index - 1][1]
           for index, (start, _stop) in enumerate(parameter_ordered) if index):
        raise Qwen25Mqr4MixedImageError("LM-head parameter ranges overlap")
    return manifest


def repack(
    composition_dir: str | Path,
    output_dir: str | Path,
    *,
    parameter_base_offset: int = 0,
) -> dict[str, Any]:
    """Materialize and authenticate the mixed image atomically."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    image_plan, weight_path, parameter_path = plan(
        composition_dir, parameter_base_offset=parameter_base_offset
    )
    with tempfile.NamedTemporaryFile(dir=output, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    with tempfile.NamedTemporaryFile(dir=output, delete=False) as temporary:
        parameter_temporary_path = Path(temporary.name)
    try:
        _materialize(
            image_plan, weight_path, parameter_path,
            temporary_path, parameter_temporary_path,
        )
        os.replace(temporary_path, output / IMAGE_NAME)
        os.replace(parameter_temporary_path, output / PARAMETER_IMAGE_NAME)
    finally:
        temporary_path.unlink(missing_ok=True)
        parameter_temporary_path.unlink(missing_ok=True)
    image_plan["shared_image"]["sha256"] = _sha256_file(output / IMAGE_NAME)
    image_plan["shared_parameter_image"]["sha256"] = _sha256_file(
        output / PARAMETER_IMAGE_NAME
    )
    image_plan["manifest_sha256"] = _sha256(_canonical_bytes(image_plan))
    (output / MANIFEST_NAME).write_text(
        json.dumps(image_plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    return verify(composition_dir, output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--composition", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(repack(args.composition, args.output), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
