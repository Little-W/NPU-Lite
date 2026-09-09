#!/usr/bin/env python3
"""Build a sparse-DPI map for one compiler-emitted LFM2 static decode image.

The compiler's development layout intentionally keeps command, embedding,
weight, KV/RoPE, tokenizer and one-time state-init files separate.  The
deployment packager can also publish one contiguous DDR image.  This tool
keeps the segmented form available for simulation efficiency: each immutable
artifact is mmap-backed independently and no second 400 MiB host copy is
needed merely to run a bounded SoC smoke.

This tool validates the compiler layout and writes a small tab-separated map
consumed by ``tb_npu_rv64_soc_lfm2_static.cpp``.  With a packager
``--image-manifest`` (or a direct ``--package`` fallback), the same map syntax
points at the contiguous image produced for deployment.  The segmented form
remains useful for simulation because it mmaps source artifacts without an
additional host-side copy; a contiguous image keeps its deployed zero-filled
work/output holes and writes are overlaid by the DPI memory model.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


CMD128_BYTES = 16
STATE_INIT_OPCODE_FIELD_FILL = 7
MAP_FORMAT = "lfm2_soc_ddr_map_v1"
IMAGE_MANIFEST_FORMAT = "lfm2_static_decode_ddr_image_v1"


class LFM2DdrMapError(ValueError):
    """Raised when a deployment layout cannot be loaded safely by DPI."""


@dataclass(frozen=True)
class Segment:
    """A physical DDR byte span backed by one immutable artifact file."""

    name: str
    address: int
    bytes: int
    path: Path


@dataclass(frozen=True)
class ZeroRegion:
    """A sparse writable region that deliberately has no input file."""

    name: str
    address: int
    bytes: int


@dataclass(frozen=True)
class DdrMap:
    """Validated physical map exported to the SoC simulation DPI."""

    base: int
    limit: int
    token_command_count: int
    state_init_command_count: int
    state_init_dma_fill_commands: int
    segments: tuple[Segment, ...]
    zero_regions: tuple[ZeroRegion, ...]


def _mapping(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise LFM2DdrMapError(f"{location} must be an object")
    return value


def _integer(value: Any, location: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise LFM2DdrMapError(f"{location} must be an integer >= {minimum}")
    return value


def _string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value:
        raise LFM2DdrMapError(f"{location} must be a non-empty string")
    if "\t" in value or "\n" in value or "\r" in value:
        raise LFM2DdrMapError(f"{location} cannot contain a tab or newline")
    return value


def _boolean(value: Any, location: str) -> bool:
    if not isinstance(value, bool):
        raise LFM2DdrMapError(f"{location} must be a boolean")
    return value


def _span_end(address: int, bytes_: int, location: str) -> int:
    if address < 0 or bytes_ <= 0:
        raise LFM2DdrMapError(f"{location} must be a non-empty non-negative span")
    end = address + bytes_
    if end <= address:
        raise LFM2DdrMapError(f"{location} overflows")
    return end


def _inside_aperture(
    address: int, bytes_: int, base: int, limit: int, location: str
) -> None:
    end = _span_end(address, bytes_, location)
    # The generated driver treats ``limit`` as an inclusive physical byte
    # address.  ``end`` is exclusive, hence a span ending at limit + 1 is
    # still legal.
    if address < base or end - 1 > limit:
        raise LFM2DdrMapError(f"{location} is outside m_axi aperture")


def _load_file_segment(
    name: str,
    record: Mapping[str, Any],
    layout_root: Path,
    base: int,
    limit: int,
) -> Segment:
    address = _integer(record.get("address"), f"{name}.address")
    bytes_ = _integer(record.get("bytes"), f"{name}.bytes", minimum=1)
    if address & 7:
        raise LFM2DdrMapError(f"{name}.address must be 8-byte aligned")
    _inside_aperture(address, bytes_, base, limit, name)
    source = layout_root / _string(record.get("file"), f"{name}.file")
    try:
        file_size = source.stat().st_size
    except FileNotFoundError as error:
        raise LFM2DdrMapError(f"{name}.file does not exist: {source}") from error
    if file_size != bytes_:
        raise LFM2DdrMapError(
            f"{name}.file bytes {file_size} do not match layout {bytes_}"
        )
    return Segment(name=name, address=address, bytes=bytes_, path=source.resolve())


def _load_region(
    name: str,
    record: Mapping[str, Any],
    layout_root: Path,
    base: int,
    limit: int,
) -> Segment | ZeroRegion:
    address = _integer(record.get("address"), f"regions.{name}.address")
    bytes_ = _integer(record.get("bytes"), f"regions.{name}.bytes", minimum=1)
    if address & 7:
        raise LFM2DdrMapError(f"regions.{name}.address must be 8-byte aligned")
    _inside_aperture(address, bytes_, base, limit, f"regions.{name}")
    file_name = record.get("file")
    if file_name is None:
        return ZeroRegion(name=name, address=address, bytes=bytes_)
    segment_record = dict(record)
    segment_record["file"] = file_name
    return _load_file_segment(f"regions.{name}", segment_record, layout_root, base, limit)


def _validate_nonoverlapping(
    spans: Sequence[Segment | ZeroRegion],
) -> None:
    previous_end = -1
    previous_name = ""
    for span in sorted(spans, key=lambda item: item.address):
        end = _span_end(span.address, span.bytes, span.name)
        if span.address < previous_end:
            raise LFM2DdrMapError(
                f"{span.name} overlaps {previous_name} in the DDR layout"
            )
        previous_end = end
        previous_name = span.name


def _load_state_init(
    record: Mapping[str, Any], layout_root: Path, base: int, limit: int
) -> tuple[Segment, int, int]:
    command_count = _integer(
        record.get("command_count"),
        "l1_state_init_program.command_count",
        minimum=1,
    )
    bytes_ = _integer(
        record.get("bytes"), "l1_state_init_program.bytes", minimum=CMD128_BYTES
    )
    if bytes_ != command_count * CMD128_BYTES:
        raise LFM2DdrMapError(
            "l1_state_init_program.bytes must equal command_count * 16"
        )
    segment = _load_file_segment(
        "l1_state_init_program", record, layout_root, base, limit
    )
    source = segment.path.read_bytes()
    fill_commands = 0
    for index in range(command_count):
        # Command images are written as little-endian low/high uint64 words.
        _, high = struct.unpack_from("<QQ", source, index * CMD128_BYTES)
        if (high >> 58) != STATE_INIT_OPCODE_FIELD_FILL:
            raise LFM2DdrMapError(
                f"l1_state_init_program command {index} is not DMA FILL"
            )
        fill_commands += 1
    return segment, command_count, fill_commands


def build_ddr_map(layout_path: Path) -> DdrMap:
    """Load and validate a compiler-generated LFM2 SoC DDR layout."""

    try:
        document = json.loads(layout_path.read_text(encoding="utf-8"))
    except OSError as error:
        raise LFM2DdrMapError(f"cannot read layout {layout_path}") from error
    except json.JSONDecodeError as error:
        raise LFM2DdrMapError(f"layout {layout_path} is not valid JSON") from error
    document = _mapping(document, "layout")
    if document.get("format") != "lfm2_soc_ddr_layout_v1":
        raise LFM2DdrMapError("layout.format must be lfm2_soc_ddr_layout_v1")
    if not _boolean(document.get("fixed_position"), "layout.fixed_position"):
        raise LFM2DdrMapError("static smoke requires a fixed-position artifact")
    if _integer(document.get("maximum_new_tokens"), "layout.maximum_new_tokens") != 1:
        raise LFM2DdrMapError("fixed-position static smoke requires one token")

    m_axi = _mapping(document.get("m_axi"), "layout.m_axi")
    base = _integer(m_axi.get("base"), "m_axi.base")
    limit = _integer(m_axi.get("limit"), "m_axi.limit")
    if base & 7 or limit & 7 or base >= limit:
        raise LFM2DdrMapError("m_axi aperture must be ordered and 8-byte aligned")

    layout_root = layout_path.resolve().parent
    command = _load_file_segment(
        "command", _mapping(document.get("command"), "layout.command"),
        layout_root, base, limit
    )
    if command.address & (CMD128_BYTES - 1) or command.bytes % CMD128_BYTES:
        raise LFM2DdrMapError("command image must be 16-byte aligned and sized")
    token_command_count = command.bytes // CMD128_BYTES

    state_segment, state_count, state_fills = _load_state_init(
        _mapping(document.get("l1_state_init_program"), "layout.l1_state_init_program"),
        layout_root,
        base,
        limit,
    )
    regions = _mapping(document.get("regions"), "layout.regions")
    region_spans: list[Segment | ZeroRegion] = []
    for name in ("input", "weight", "work", "output", "kv"):
        region_spans.append(
            _load_region(
                name,
                _mapping(regions.get(name), f"layout.regions.{name}"),
                layout_root,
                base,
                limit,
            )
        )
    tokenizer = _load_file_segment(
        "tokenizer", _mapping(document.get("tokenizer"), "layout.tokenizer"),
        layout_root, base, limit
    )
    _validate_nonoverlapping((command, state_segment, tokenizer, *region_spans))

    segments = tuple(
        item
        for item in (command, state_segment, tokenizer, *region_spans)
        if isinstance(item, Segment)
    )
    zero_regions = tuple(item for item in region_spans if isinstance(item, ZeroRegion))
    return DdrMap(
        base=base,
        limit=limit,
        token_command_count=token_command_count,
        state_init_command_count=state_count,
        state_init_dma_fill_commands=state_fills,
        segments=segments,
        zero_regions=zero_regions,
    )


def _required_mapped_bytes(ddr_map: DdrMap) -> int:
    # ``m_axi.limit`` is an inclusive byte address in the driver ABI.  A
    # contiguous deployment image therefore covers the full aperture, even
    # when its last byte is only alignment padding after the final artifact.
    return ddr_map.limit - ddr_map.base + 1


def _package_segment(ddr_map: DdrMap, package_path: Path) -> Segment:
    try:
        package_bytes = package_path.stat().st_size
    except FileNotFoundError as error:
        raise LFM2DdrMapError(f"package does not exist: {package_path}") from error
    required_bytes = _required_mapped_bytes(ddr_map)
    if package_bytes < required_bytes:
        raise LFM2DdrMapError(
            f"package bytes {package_bytes} do not cover layout {required_bytes}"
        )
    # A deployment writer can retain trailing file-system or transport padding.
    # The SoC aperture ends at the layout's final byte, so expose only that
    # prefix to the DPI model even when the package file itself is larger.
    return Segment(
        name="package",
        address=ddr_map.base,
        bytes=required_bytes,
        path=package_path.resolve(),
    )


def _manifest_package_segment(ddr_map: DdrMap, manifest_path: Path) -> Segment:
    """Load one packager manifest and derive its DDR mapping contract.

    The compiler layout remains the source for command/state semantic checks.
    The contiguous image's physical base, inclusive limit and logical extent
    are deliberately read from the deployment manifest so a stale or shifted
    package cannot silently masquerade as this layout.
    """

    try:
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
    except OSError as error:
        raise LFM2DdrMapError(f"cannot read image manifest {manifest_path}") from error
    except json.JSONDecodeError as error:
        raise LFM2DdrMapError(
            f"image manifest {manifest_path} is not valid JSON"
        ) from error
    document = _mapping(document, "image manifest")
    if document.get("format") != IMAGE_MANIFEST_FORMAT:
        raise LFM2DdrMapError(
            f"image manifest.format must be {IMAGE_MANIFEST_FORMAT}"
        )
    image = _mapping(document.get("image"), "image manifest.image")
    image_base = _integer(image.get("physical_base"), "image.physical_base")
    image_limit = _integer(image.get("physical_limit"), "image.physical_limit")
    image_bytes = _integer(image.get("logical_bytes"), "image.logical_bytes", minimum=1)
    required_bytes = _required_mapped_bytes(ddr_map)
    if image_base != ddr_map.base or image_limit != ddr_map.limit:
        raise LFM2DdrMapError(
            "image manifest physical aperture does not match the compiler layout"
        )
    if image_bytes != required_bytes:
        raise LFM2DdrMapError(
            "image manifest logical_bytes does not cover exactly the compiler aperture"
        )
    image_name = Path(_string(image.get("file"), "image.file"))
    package_path = image_name if image_name.is_absolute() else manifest_path.parent / image_name
    try:
        package_bytes = package_path.stat().st_size
    except FileNotFoundError as error:
        raise LFM2DdrMapError(f"image.file does not exist: {package_path}") from error
    if package_bytes < image_bytes:
        raise LFM2DdrMapError(
            f"image.file bytes {package_bytes} do not cover logical image {image_bytes}"
        )

    expected_segments = {segment.name: segment for segment in ddr_map.segments}
    seen_segments: set[str] = set()
    records = document.get("segments")
    if not isinstance(records, list):
        raise LFM2DdrMapError("image manifest.segments must be an array")
    for index, raw_record in enumerate(records):
        record = _mapping(raw_record, f"image manifest.segments[{index}]")
        name = _string(record.get("name"), f"image manifest.segments[{index}].name")
        expected = expected_segments.get(name)
        if expected is None:
            continue
        address = _integer(
            record.get("physical_address"),
            f"image manifest.segments[{index}].physical_address",
        )
        bytes_ = _integer(
            record.get("bytes"), f"image manifest.segments[{index}].bytes", minimum=1
        )
        image_offset = _integer(
            record.get("image_offset"),
            f"image manifest.segments[{index}].image_offset",
        )
        if (address, bytes_, image_offset) != (
            expected.address,
            expected.bytes,
            expected.address - image_base,
        ):
            raise LFM2DdrMapError(
                f"image manifest segment {name} does not match the compiler layout"
            )
        if name in seen_segments:
            raise LFM2DdrMapError(f"image manifest repeats segment {name}")
        seen_segments.add(name)
    missing_segments = sorted(set(expected_segments) - seen_segments)
    if missing_segments:
        raise LFM2DdrMapError(
            "image manifest misses compiler artifact(s): " + ", ".join(missing_segments)
        )
    return Segment(
        name="package",
        address=image_base,
        bytes=image_bytes,
        path=package_path.resolve(),
    )


def write_ddr_map(
    ddr_map: DdrMap,
    output_path: Path,
    *,
    package_path: Path | None = None,
    image_manifest_path: Path | None = None,
) -> None:
    """Write a deterministic tab-separated DPI loader manifest."""

    if package_path is not None and image_manifest_path is not None:
        raise LFM2DdrMapError("choose either package_path or image_manifest_path")

    lines = [
        f"format\t{MAP_FORMAT}",
        f"m_axi_base\t0x{ddr_map.base:x}",
        f"m_axi_limit\t0x{ddr_map.limit:x}",
        f"token_command_count\t{ddr_map.token_command_count}",
        f"state_init_command_count\t{ddr_map.state_init_command_count}",
        f"state_init_dma_fill_commands\t{ddr_map.state_init_dma_fill_commands}",
        f"required_mapped_bytes\t{_required_mapped_bytes(ddr_map)}",
    ]
    package_segment = (
        _package_segment(ddr_map, package_path)
        if package_path is not None
        else _manifest_package_segment(ddr_map, image_manifest_path)
        if image_manifest_path is not None
        else None
    )
    segments = (package_segment,) if package_segment is not None else ddr_map.segments
    for segment in segments:
        lines.append(
            "\t".join(
                (
                    "segment",
                    segment.name,
                    f"0x{segment.address:x}",
                    str(segment.bytes),
                    str(segment.path),
                )
            )
        )
    if package_segment is None:
        for region in ddr_map.zero_regions:
            lines.append(
                "\t".join(
                    ("zero", region.name, f"0x{region.address:x}", str(region.bytes))
                )
            )
    payload = "\n".join(lines) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    os.replace(temporary, output_path)


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--package",
        type=Path,
        help="optional contiguous DDR image beginning at layout m_axi.base",
    )
    source.add_argument(
        "--image-manifest",
        type=Path,
        help="packager manifest for a contiguous DDR image",
    )
    return parser.parse_args()


def main() -> int:
    arguments = _parse_arguments()
    try:
        write_ddr_map(
            build_ddr_map(arguments.layout),
            arguments.output,
            package_path=arguments.package,
            image_manifest_path=arguments.image_manifest,
        )
    except LFM2DdrMapError as error:
        print(f"lfm2_static_decode_ddr_map: {error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
