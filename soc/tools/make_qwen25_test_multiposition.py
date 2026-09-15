#!/usr/bin/env python3
"""Expand a one-position Q25FUL1 image into a test-only multi-position image.

This tool deliberately repeats the command image.  It is useful for checking
the SoC position-table, KV-ring and UART dispatch path while the producer for
position-specialized full-token graphs is still incomplete.  The resulting
manifest is marked ``test_only_repeated_position_image`` and must not be used
as a quality or release package: every position executes the source position-0
program, so numerical outputs after position zero are not expected to match
the model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path


HEADER = struct.Struct("<8s16I8Q32s")
RECORD = struct.Struct("<IIQIIQ32s")
MAGIC = b"Q25FUL1\0"
HEADER_BYTES = 256
RECORD_BYTES = 64
BODY_OFFSET = HEADER_BYTES + RECORD_BYTES
SOC_DDR_BASE = 0x0000001000000000


def _align(value: int, alignment: int = 64) -> int:
    return (value + alignment - 1) & -alignment


def _fail(message: str) -> "NoReturn":
    raise SystemExit(f"error: {message}")


def build(source: Path, output: Path, position_count: int) -> dict[str, object]:
    if position_count < 2 or position_count > 262144:
        _fail("position-count must be in [2, 262144]")
    source = source.resolve()
    output = output.resolve()
    if source == output:
        _fail("output must differ from input")
    try:
        source_bytes = source.read_bytes()
    except OSError as error:
        _fail(f"cannot read {source}: {error}")
    if len(source_bytes) < BODY_OFFSET:
        _fail("source Q25FUL1 image is truncated")
    values = list(HEADER.unpack_from(source_bytes, 0))
    if values[0] != MAGIC or values[1:4] != [1, HEADER_BYTES, RECORD_BYTES]:
        _fail("source is not Q25FUL1 version 1")
    if values[4] != 1 or values[5] != 0:
        _fail("source must contain exactly one position-0 record")
    if values[17] != len(source_bytes):
        _fail("source total_bytes does not match file size")
    kv_capacity = values[6]
    if position_count > kv_capacity:
        _fail(
            f"position-count {position_count} exceeds source KV capacity {kv_capacity}"
        )
    source_record = RECORD.unpack_from(source_bytes, HEADER_BYTES)
    command_offset = source_record[2]
    command_bytes = source_record[3] * 16
    if command_offset < BODY_OFFSET or command_offset + command_bytes > len(source_bytes):
        _fail("source position-0 command range is invalid")

    # Inserting records before the existing body moves every package section.
    # External MQR4 pointers are absolute DDR addresses; patch those command
    # words by the same delta as the tokenizer/KV section.
    delta = (position_count - 1) * RECORD_BYTES
    shifted = bytearray(source_bytes[BODY_OFFSET:])
    old_tokenizer = SOC_DDR_BASE + values[23]
    old_initial_kv = SOC_DDR_BASE + values[24]
    new_tokenizer = old_tokenizer + delta
    pointer_count = 0
    for command in range(command_offset, command_offset + command_bytes, 16):
        command_local = command - BODY_OFFSET
        low, high = struct.unpack_from("<QQ", shifted, command_local)
        opcode = (high >> 58) & 0x3F
        if opcode in (48, 50) and old_tokenizer <= low < old_initial_kv:
            struct.pack_into("<Q", shifted, command_local, low + delta)
            pointer_count += 1

    values[4] = position_count
    values[17] += delta
    for index in range(19, 25):
        values[index] += delta
    values[25] = bytes(32)
    header = HEADER.pack(*values)
    records = bytearray()
    for position in range(position_count):
        records.extend(
            RECORD.pack(
                position,
                min(position + 1, kv_capacity),
                source_record[2] + delta,
                source_record[3],
                position % kv_capacity,
                source_record[5],
                source_record[6],
            )
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    try:
        temporary.write_bytes(
            header + bytes(HEADER_BYTES - HEADER.size) + records + shifted
        )
        image = bytearray(temporary.read_bytes())
        digest = hashlib.sha256(image).digest()
        image[HEADER.size - 32 : HEADER.size] = digest
        temporary.write_bytes(image)
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()

    manifest = {
        "format": "transformer_npu.qwen25_static_numeric_soc_test_multiposition.v1",
        "package": str(output),
        "package_bytes": output.stat().st_size,
        "package_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "source_package": str(source),
        "source_package_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "position_count": position_count,
        "repeated_source_position": 0,
        "external_descriptor_pointers_shifted": pointer_count,
        "test_only_repeated_position_image": True,
        "whole_token_executable": False,
        "three_turn_acceptance": False,
        "release_sampling_executable": False,
        "warning": (
            "Position records intentionally reuse the source position-0 command "
            "image; this package validates SoC dispatch/KV bounds only."
        ),
    }
    manifest_path = output.with_suffix(output.suffix + ".json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--position-count", type=int, default=1024)
    args = parser.parse_args()
    print(json.dumps(build(args.input, args.output, args.position_count), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
