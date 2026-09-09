#!/usr/bin/env python3
"""Pack an LFM2 static-decode deployment into one sparse DDR image.

The compiler emits distinct command, embedding, weight, KV/RoPE, tokenizer,
and ShortConv-state-init artifacts because they are independently generated
and audited.  The bare-metal program, however, addresses all of them through
one physical M_AXI aperture.  This tool preserves that physical contract in a
single file: byte ``physical - m_axi.base`` is stored at the same offset in
the resulting image.

The output is deliberately a sparse file.  It has a contiguous *logical*
address range from ``m_axi.base`` through ``m_axi.limit`` inclusive, while
alignment gaps and the initial work/output regions are holes that read as
zero.  Artifact payloads are copied in bounded chunks; neither packing nor
verification loads the approximately 450 MiB image into host memory.

The JSON manifest is also a single-file DPI contract.  A simulator can mmap
``image.file`` once, subtract ``physical_base`` from an AXI address, and use
the recorded segment offsets for auditing without reconstructing the old
multi-file map.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


AREF_WINDOW_BYTES = 1 << 24
CMD128_BYTES = 16
COPY_CHUNK_BYTES = 1 << 20
IMAGE_FORMAT = "lfm2_static_decode_ddr_image_v1"
LAYOUT_FORMAT = "lfm2_soc_ddr_layout_v1"


class LFM2DdrImageError(ValueError):
    """Raised when a compiler DDR layout cannot form one safe image."""


@dataclass(frozen=True)
class FileSegment:
    """One immutable artifact placed at its fixed physical DDR address."""

    name: str
    address: int
    bytes: int
    path: Path
    aref_window_bytes: int | None = None
    static_aref_base_ref: int | None = None


@dataclass(frozen=True)
class ZeroRegion:
    """An initially-zero, writable static AREF region."""

    name: str
    address: int
    bytes: int
    aref_window_bytes: int
    static_aref_base_ref: int


@dataclass(frozen=True)
class DdrLayout:
    """Validated physical deployment contract consumed by the packer."""

    path: Path
    base: int
    limit: int
    segments: tuple[FileSegment, ...]
    zero_regions: tuple[ZeroRegion, ...]

    @property
    def logical_bytes(self) -> int:
        return self.limit - self.base + 1


@dataclass(frozen=True)
class Hole:
    """A zero-filled span that is not a declared work/output region."""

    address: int
    bytes: int


def _mapping(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise LFM2DdrImageError(f"{location} must be an object")
    return value


def _integer(value: Any, location: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise LFM2DdrImageError(f"{location} must be an integer >= {minimum}")
    return value


def _string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value:
        raise LFM2DdrImageError(f"{location} must be a non-empty string")
    return value


def _span_end(address: int, bytes_: int, location: str) -> int:
    if address < 0 or bytes_ <= 0:
        raise LFM2DdrImageError(f"{location} must be a non-empty span")
    end = address + bytes_
    if end <= address:
        raise LFM2DdrImageError(f"{location} overflows")
    return end


def _check_inside_aperture(
    address: int, bytes_: int, base: int, limit: int, location: str
) -> None:
    end = _span_end(address, bytes_, location)
    if address < base or end - 1 > limit:
        raise LFM2DdrImageError(f"{location} is outside the M_AXI aperture")


def _resolve_source(layout_path: Path, file_name: str, location: str) -> Path:
    source = (layout_path.parent / file_name).resolve()
    try:
        status = source.stat()
    except OSError as error:
        raise LFM2DdrImageError(f"{location} does not exist: {source}") from error
    if not source.is_file() or status.st_size <= 0:
        raise LFM2DdrImageError(f"{location} must name a non-empty regular file")
    return source


def _parse_file_segment(
    name: str,
    record: Mapping[str, Any],
    layout_path: Path,
    base: int,
    limit: int,
    *,
    require_cmd128: bool = False,
    require_aref: bool = False,
) -> FileSegment:
    address = _integer(record.get("address"), f"{name}.address")
    bytes_ = _integer(record.get("bytes"), f"{name}.bytes", minimum=1)
    if address & 7:
        raise LFM2DdrImageError(f"{name}.address must be 8-byte aligned")
    if require_cmd128 and (address & (CMD128_BYTES - 1) or bytes_ % CMD128_BYTES):
        raise LFM2DdrImageError(f"{name} must be CMD128 aligned and sized")
    _check_inside_aperture(address, bytes_, base, limit, name)
    source = _resolve_source(layout_path, _string(record.get("file"), f"{name}.file"), name)
    if source.stat().st_size != bytes_:
        raise LFM2DdrImageError(
            f"{name}.file bytes {source.stat().st_size} do not match layout {bytes_}"
        )

    aref_window_bytes: int | None = None
    static_aref_base_ref: int | None = None
    if require_aref:
        if address % AREF_WINDOW_BYTES:
            raise LFM2DdrImageError(
                f"{name}.address must be {AREF_WINDOW_BYTES}-byte AREF aligned"
            )
        aref_window_bytes = _integer(
            record.get("aref_window_bytes"), f"{name}.aref_window_bytes", minimum=1
        )
        if aref_window_bytes != AREF_WINDOW_BYTES:
            raise LFM2DdrImageError(
                f"{name}.aref_window_bytes must be the fixed 16 MiB AREF window"
            )
        static_aref_base_ref = _integer(
            record.get("static_aref_base_ref"), f"{name}.static_aref_base_ref"
        )
        if static_aref_base_ref != 0:
            raise LFM2DdrImageError(
                f"{name}.static_aref_base_ref must be zero for the current static ABI"
            )
    return FileSegment(
        name=name,
        address=address,
        bytes=bytes_,
        path=source,
        aref_window_bytes=aref_window_bytes,
        static_aref_base_ref=static_aref_base_ref,
    )


def _parse_zero_region(
    name: str, record: Mapping[str, Any], base: int, limit: int
) -> ZeroRegion:
    if record.get("file") is not None:
        raise LFM2DdrImageError(f"{name}.file must be null: this region starts zero")
    address = _integer(record.get("address"), f"{name}.address")
    bytes_ = _integer(record.get("bytes"), f"{name}.bytes", minimum=1)
    if address % AREF_WINDOW_BYTES:
        raise LFM2DdrImageError(
            f"{name}.address must be {AREF_WINDOW_BYTES}-byte AREF aligned"
        )
    _check_inside_aperture(address, bytes_, base, limit, name)
    window = _integer(record.get("aref_window_bytes"), f"{name}.aref_window_bytes")
    if window != AREF_WINDOW_BYTES:
        raise LFM2DdrImageError(
            f"{name}.aref_window_bytes must be the fixed 16 MiB AREF window"
        )
    aref_base_ref = _integer(
        record.get("static_aref_base_ref"), f"{name}.static_aref_base_ref"
    )
    if aref_base_ref != 0:
        raise LFM2DdrImageError(
            f"{name}.static_aref_base_ref must be zero for the current static ABI"
        )
    return ZeroRegion(
        name=name,
        address=address,
        bytes=bytes_,
        aref_window_bytes=window,
        static_aref_base_ref=aref_base_ref,
    )


def _validate_nonoverlap(spans: Sequence[FileSegment | ZeroRegion]) -> None:
    prior_name = ""
    prior_end = -1
    for span in sorted(spans, key=lambda item: item.address):
        end = _span_end(span.address, span.bytes, span.name)
        if span.address < prior_end:
            raise LFM2DdrImageError(f"{span.name} overlaps {prior_name}")
        prior_name = span.name
        prior_end = end


def load_ddr_layout(layout_path: Path) -> DdrLayout:
    """Load the compiler's v1 T17 layout without changing any addresses."""

    layout_path = layout_path.resolve()
    try:
        raw_document = json.loads(layout_path.read_text(encoding="utf-8"))
    except OSError as error:
        raise LFM2DdrImageError(f"cannot read layout {layout_path}") from error
    except json.JSONDecodeError as error:
        raise LFM2DdrImageError(f"layout {layout_path} is not valid JSON") from error
    document = _mapping(raw_document, "layout")
    if document.get("format") != LAYOUT_FORMAT:
        raise LFM2DdrImageError(f"layout.format must be {LAYOUT_FORMAT}")

    m_axi = _mapping(document.get("m_axi"), "layout.m_axi")
    base = _integer(m_axi.get("base"), "layout.m_axi.base")
    limit = _integer(m_axi.get("limit"), "layout.m_axi.limit")
    if base >= limit or base & 7 or limit & 7:
        raise LFM2DdrImageError("layout M_AXI aperture must be ordered and 8-byte aligned")

    command = _parse_file_segment(
        "command",
        _mapping(document.get("command"), "layout.command"),
        layout_path,
        base,
        limit,
        require_cmd128=True,
    )
    state_init_record = _mapping(
        document.get("l1_state_init_program"), "layout.l1_state_init_program"
    )
    state_init = _parse_file_segment(
        "l1_state_init_program",
        state_init_record,
        layout_path,
        base,
        limit,
        require_cmd128=True,
    )
    state_commands = _integer(
        state_init_record.get("command_count"),
        "layout.l1_state_init_program.command_count",
        minimum=1,
    )
    if state_init.bytes != state_commands * CMD128_BYTES:
        raise LFM2DdrImageError(
            "l1_state_init_program.bytes must equal command_count * 16"
        )
    tokenizer = _parse_file_segment(
        "tokenizer",
        _mapping(document.get("tokenizer"), "layout.tokenizer"),
        layout_path,
        base,
        limit,
    )

    regions = _mapping(document.get("regions"), "layout.regions")
    input_region = _parse_file_segment(
        "regions.input",
        _mapping(regions.get("input"), "layout.regions.input"),
        layout_path,
        base,
        limit,
        require_aref=True,
    )
    weight_region = _parse_file_segment(
        "regions.weight",
        _mapping(regions.get("weight"), "layout.regions.weight"),
        layout_path,
        base,
        limit,
        require_aref=True,
    )
    kv_region = _parse_file_segment(
        "regions.kv",
        _mapping(regions.get("kv"), "layout.regions.kv"),
        layout_path,
        base,
        limit,
        require_aref=True,
    )
    work_region = _parse_zero_region(
        "regions.work", _mapping(regions.get("work"), "layout.regions.work"), base, limit
    )
    output_region = _parse_zero_region(
        "regions.output", _mapping(regions.get("output"), "layout.regions.output"), base, limit
    )

    segments = (command, input_region, weight_region, kv_region, tokenizer, state_init)
    zero_regions = (work_region, output_region)
    _validate_nonoverlap((*segments, *zero_regions))
    return DdrLayout(
        path=layout_path,
        base=base,
        limit=limit,
        segments=tuple(sorted(segments, key=lambda item: item.address)),
        zero_regions=tuple(sorted(zero_regions, key=lambda item: item.address)),
    )


def _stream_sha256(path: Path, bytes_: int | None = None) -> str:
    digest = hashlib.sha256()
    remaining = bytes_
    with path.open("rb") as source:
        while remaining is None or remaining:
            request = COPY_CHUNK_BYTES if remaining is None else min(COPY_CHUNK_BYTES, remaining)
            block = source.read(request)
            if not block:
                break
            digest.update(block)
            if remaining is not None:
                remaining -= len(block)
    if remaining not in (None, 0):
        raise LFM2DdrImageError(f"short read while hashing {path}")
    return digest.hexdigest()


def _copy_segment(source: Path, output: Any, bytes_: int) -> str:
    """Copy one source into an already-seeked output and return its SHA-256."""

    digest = hashlib.sha256()
    remaining = bytes_
    with source.open("rb") as input_file:
        while remaining:
            block = input_file.read(min(COPY_CHUNK_BYTES, remaining))
            if not block:
                raise LFM2DdrImageError(f"short read while copying {source}")
            output.write(block)
            digest.update(block)
            remaining -= len(block)
        if input_file.read(1):
            raise LFM2DdrImageError(f"source size changed while copying {source}")
    return digest.hexdigest()


def _holes(layout: DdrLayout) -> tuple[Hole, ...]:
    """Return the unassigned zero holes, excluding named zero regions."""

    spans = sorted((*layout.segments, *layout.zero_regions), key=lambda item: item.address)
    cursor = layout.base
    holes: list[Hole] = []
    for span in spans:
        if cursor < span.address:
            holes.append(Hole(address=cursor, bytes=span.address - cursor))
        cursor = _span_end(span.address, span.bytes, span.name)
    if cursor <= layout.limit:
        holes.append(Hole(address=cursor, bytes=layout.limit - cursor + 1))
    return tuple(holes)


def _relative_path(path: Path, parent: Path) -> str:
    return os.path.relpath(path.resolve(), parent.resolve())


def _atomic_json_write(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(document, output, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _assert_output_is_distinct(
    layout: DdrLayout, image_path: Path, manifest_path: Path
) -> None:
    resolved_image = image_path.resolve()
    resolved_manifest = manifest_path.resolve()
    if resolved_image == resolved_manifest:
        raise LFM2DdrImageError("image and manifest paths must differ")
    if resolved_image == layout.path or resolved_manifest == layout.path:
        raise LFM2DdrImageError("image and manifest cannot overwrite the layout")
    for segment in layout.segments:
        if resolved_image == segment.path or resolved_manifest == segment.path:
            raise LFM2DdrImageError(
                f"image or manifest would overwrite source segment {segment.name}"
            )


def pack_ddr_image(
    layout_path: Path, image_path: Path, manifest_path: Path
) -> Mapping[str, Any]:
    """Stream the compiler layout into one sparse physical DDR image.

    The return value is the manifest document already written to
    ``manifest_path``.  File contents are never accumulated in a Python
    buffer beyond :data:`COPY_CHUNK_BYTES`.
    """

    layout = load_ddr_layout(layout_path)
    image_path = image_path.resolve()
    manifest_path = manifest_path.resolve()
    _assert_output_is_distinct(layout, image_path, manifest_path)
    image_path.parent.mkdir(parents=True, exist_ok=True)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{image_path.name}.", suffix=".tmp", dir=image_path.parent
    )
    temporary = Path(temporary_name)
    segment_records: list[dict[str, Any]] = []
    try:
        with os.fdopen(descriptor, "w+b") as image:
            # A sparse truncate establishes the complete contiguous logical
            # DDR range.  seek/write below materializes only source payloads.
            image.truncate(layout.logical_bytes)
            for segment in layout.segments:
                offset = segment.address - layout.base
                image.seek(offset)
                sha256 = _copy_segment(segment.path, image, segment.bytes)
                record: dict[str, Any] = {
                    "bytes": segment.bytes,
                    "image_offset": offset,
                    "name": segment.name,
                    "physical_address": segment.address,
                    "sha256": sha256,
                    "source_file": _relative_path(segment.path, layout.path.parent),
                }
                if segment.aref_window_bytes is not None:
                    record["aref_window_bytes"] = segment.aref_window_bytes
                    record["static_aref_base_ref"] = segment.static_aref_base_ref
                segment_records.append(record)
            image.flush()
            os.fsync(image.fileno())

        status = temporary.stat()
        zero_records = [
            {
                "aref_window_bytes": region.aref_window_bytes,
                "bytes": region.bytes,
                "image_offset": region.address - layout.base,
                "name": region.name,
                "physical_address": region.address,
                "static_aref_base_ref": region.static_aref_base_ref,
            }
            for region in layout.zero_regions
        ]
        hole_records = [
            {
                "bytes": hole.bytes,
                "image_offset": hole.address - layout.base,
                "physical_address": hole.address,
            }
            for hole in _holes(layout)
        ]
        document: dict[str, Any] = {
            "format": IMAGE_FORMAT,
            "image": {
                "allocated_bytes": status.st_blocks * 512,
                "file": _relative_path(image_path, manifest_path.parent),
                "logical_bytes": layout.logical_bytes,
                "physical_base": layout.base,
                "physical_limit": layout.limit,
                "sparse": True,
            },
            "segments": segment_records,
            "source_layout": {
                "file": _relative_path(layout.path, manifest_path.parent),
                "format": LAYOUT_FORMAT,
                "sha256": _stream_sha256(layout.path),
            },
            "unassigned_zero_holes": hole_records,
            "zero_regions": zero_records,
        }
        os.replace(temporary, image_path)
        _atomic_json_write(manifest_path, document)
        return document
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _manifest_span(record: Mapping[str, Any], location: str) -> tuple[int, int, int]:
    address = _integer(record.get("physical_address"), f"{location}.physical_address")
    offset = _integer(record.get("image_offset"), f"{location}.image_offset")
    bytes_ = _integer(record.get("bytes"), f"{location}.bytes", minimum=1)
    return address, offset, bytes_


def _hash_image_span(image: Any, offset: int, bytes_: int) -> str:
    digest = hashlib.sha256()
    image.seek(offset)
    remaining = bytes_
    while remaining:
        block = image.read(min(COPY_CHUNK_BYTES, remaining))
        if not block:
            raise LFM2DdrImageError("short read while checking packed image")
        digest.update(block)
        remaining -= len(block)
    return digest.hexdigest()


def _check_zero_span(image: Any, offset: int, bytes_: int) -> None:
    image.seek(offset)
    remaining = bytes_
    while remaining:
        block = image.read(min(COPY_CHUNK_BYTES, remaining))
        if len(block) != min(COPY_CHUNK_BYTES, remaining):
            raise LFM2DdrImageError("short read while checking zero span")
        if any(block):
            raise LFM2DdrImageError(f"packed image zero span is non-zero at offset {offset}")
        offset += len(block)
        remaining -= len(block)


def verify_ddr_image(manifest_path: Path) -> Mapping[str, int]:
    """Verify segment readback and every declared zero gap without full buffering."""

    manifest_path = manifest_path.resolve()
    try:
        document = _mapping(json.loads(manifest_path.read_text(encoding="utf-8")), "manifest")
    except OSError as error:
        raise LFM2DdrImageError(f"cannot read manifest {manifest_path}") from error
    except json.JSONDecodeError as error:
        raise LFM2DdrImageError(f"manifest {manifest_path} is not valid JSON") from error
    if document.get("format") != IMAGE_FORMAT:
        raise LFM2DdrImageError(f"manifest.format must be {IMAGE_FORMAT}")

    image_record = _mapping(document.get("image"), "manifest.image")
    image_file = _string(image_record.get("file"), "manifest.image.file")
    image_path = (manifest_path.parent / image_file).resolve()
    logical_bytes = _integer(
        image_record.get("logical_bytes"), "manifest.image.logical_bytes", minimum=1
    )
    base = _integer(image_record.get("physical_base"), "manifest.image.physical_base")
    limit = _integer(image_record.get("physical_limit"), "manifest.image.physical_limit")
    if limit - base + 1 != logical_bytes:
        raise LFM2DdrImageError("manifest image logical bytes do not match base/limit")
    try:
        if image_path.stat().st_size != logical_bytes:
            raise LFM2DdrImageError("packed image logical file size is wrong")
    except OSError as error:
        raise LFM2DdrImageError(f"cannot inspect packed image {image_path}") from error

    raw_segments = document.get("segments")
    raw_zero_regions = document.get("zero_regions")
    raw_holes = document.get("unassigned_zero_holes")
    if not isinstance(raw_segments, list) or not isinstance(raw_zero_regions, list) or not isinstance(raw_holes, list):
        raise LFM2DdrImageError("manifest segments and zero spans must be arrays")

    spans: list[tuple[int, int, str]] = []
    checked_segment_bytes = 0
    checked_zero_bytes = 0
    with image_path.open("rb") as image:
        for index, raw_record in enumerate(raw_segments):
            record = _mapping(raw_record, f"manifest.segments[{index}]")
            address, offset, bytes_ = _manifest_span(record, f"manifest.segments[{index}]")
            if address - base != offset or offset + bytes_ > logical_bytes:
                raise LFM2DdrImageError("segment physical/image offsets are inconsistent")
            expected_sha = _string(record.get("sha256"), f"manifest.segments[{index}].sha256")
            actual_sha = _hash_image_span(image, offset, bytes_)
            if actual_sha != expected_sha:
                raise LFM2DdrImageError(f"segment SHA-256 mismatch: {record.get('name', index)}")
            spans.append((address, bytes_, f"segment[{index}]"))
            checked_segment_bytes += bytes_
        for collection_name, raw_collection in (
            ("zero_regions", raw_zero_regions),
            ("unassigned_zero_holes", raw_holes),
        ):
            for index, raw_record in enumerate(raw_collection):
                record = _mapping(raw_record, f"manifest.{collection_name}[{index}]")
                address, offset, bytes_ = _manifest_span(
                    record, f"manifest.{collection_name}[{index}]"
                )
                if address - base != offset or offset + bytes_ > logical_bytes:
                    raise LFM2DdrImageError("zero physical/image offsets are inconsistent")
                _check_zero_span(image, offset, bytes_)
                spans.append((address, bytes_, f"{collection_name}[{index}]"))
                checked_zero_bytes += bytes_

    cursor = base
    for address, bytes_, name in sorted(spans):
        if address != cursor:
            raise LFM2DdrImageError(f"manifest has an uncovered or overlapping span before {name}")
        cursor = address + bytes_
    if cursor != limit + 1:
        raise LFM2DdrImageError("manifest spans do not cover the complete DDR image")
    return {
        "checked_segment_bytes": checked_segment_bytes,
        "checked_zero_bytes": checked_zero_bytes,
        "logical_bytes": logical_bytes,
        "segment_count": len(raw_segments),
        "zero_span_count": len(raw_zero_regions) + len(raw_holes),
    }


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("pack", help="write one sparse physical DDR image")
    pack.add_argument("--layout", required=True, type=Path)
    pack.add_argument("--image", required=True, type=Path)
    pack.add_argument("--manifest", required=True, type=Path)
    verify = commands.add_parser("verify", help="stream-check one packed DDR image")
    verify.add_argument("--manifest", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    arguments = _parse_arguments()
    try:
        if arguments.command == "pack":
            document = pack_ddr_image(arguments.layout, arguments.image, arguments.manifest)
            image = _mapping(document["image"], "image")
            print(
                "LFM2_STATIC_DECODE_DDR_IMAGE_PACK_PASS "
                f"logical_bytes={image['logical_bytes']} "
                f"allocated_bytes={image['allocated_bytes']} "
                f"segments={len(document['segments'])}"
            )
        else:
            result = verify_ddr_image(arguments.manifest)
            print(
                "LFM2_STATIC_DECODE_DDR_IMAGE_VERIFY_PASS "
                f"logical_bytes={result['logical_bytes']} "
                f"segments={result['segment_count']} "
                f"checked_zero_bytes={result['checked_zero_bytes']}"
            )
    except LFM2DdrImageError as error:
        print(f"lfm2_static_decode_ddr_image: {error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
