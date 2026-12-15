"""Relocate static-token external descriptors into a Q25FUL1 DDR image."""

from __future__ import annotations

import struct
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


COMMAND_BYTES = 16
DESCRIPTOR_BYTES = 256
AXI_ADDRESS_LIMIT = 1 << 40
EXTERNAL_DESCRIPTOR_OPCODES = frozenset({48, 50})


class Qwen25Mqr4SocRelocationError(ValueError):
    """An external descriptor cannot be safely linked into the SoC image."""


@dataclass(frozen=True)
class RelocationResult:
    commands: bytes
    relocated_commands: int
    source_parameter_base: int
    source_parameter_bytes: int
    target_parameter_base: int
    target_parameter_bytes: int


def _external_commands(commands: bytes) -> list[tuple[int, int, int]]:
    """Return ``(command index, opcode field, pointer)`` records."""

    records: list[tuple[int, int, int]] = []
    for offset in range(0, len(commands), COMMAND_BYTES):
        low, high = struct.unpack_from("<QQ", commands, offset)
        opcode = (high >> 58) & 0x3F
        if opcode in EXTERNAL_DESCRIPTOR_OPCODES:
            records.append((offset // COMMAND_BYTES, opcode, low))
    return records


def _integer(value: Any, location: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise Qwen25Mqr4SocRelocationError(
            f"{location} must be an integer >= {minimum}"
        )
    return value


def _mqr4_metadata(document: Mapping[str, Any]) -> Mapping[str, Any] | None:
    value = document.get("main_graph_mqr4_v2")
    if value is None and isinstance(document.get("metadata"), Mapping):
        value = document["metadata"].get("main_graph_mqr4_v2")
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise Qwen25Mqr4SocRelocationError("main_graph_mqr4_v2 must be an object")
    return value


def relocate_external_descriptors(
    commands: bytes,
    document: Mapping[str, Any],
    *,
    source_parameter_base: int,
    source_parameter_bytes: int,
    target_parameter_base: int,
    target_parameter_bytes: int,
    axi_guard_base: int,
    axi_guard_bytes: int,
) -> RelocationResult:
    """Relocate fields 48/50 while proving both source and target ranges.

    The producer emits absolute pointers for its contiguous CModel image.  A
    Q25FUL1 image places the same static parameter bytes in selector 5, so the
    final linker must preserve the parameter-relative offset and replace only
    the low 64 payload bits of external-descriptor commands.
    """

    if len(commands) % COMMAND_BYTES:
        raise Qwen25Mqr4SocRelocationError("command image is not 128-bit aligned")
    external_commands = _external_commands(commands)
    metadata = _mqr4_metadata(document)
    if metadata is not None and not isinstance(metadata.get("enabled", False), bool):
        raise Qwen25Mqr4SocRelocationError("main_graph_mqr4_v2.enabled must be boolean")
    if metadata is None or metadata.get("enabled", False) is not True:
        if external_commands:
            raise Qwen25Mqr4SocRelocationError(
                "external descriptor commands require enabled MQR4 relocation metadata"
            )
        return RelocationResult(
            commands=commands,
            relocated_commands=0,
            source_parameter_base=source_parameter_base,
            source_parameter_bytes=source_parameter_bytes,
            target_parameter_base=target_parameter_base,
            target_parameter_bytes=target_parameter_bytes,
        )
    if metadata.get("soc_descriptor_relocation_required") is not True:
        raise Qwen25Mqr4SocRelocationError(
            "enabled MQR4 graph must require SoC descriptor relocation"
        )
    if metadata.get("descriptor_pointer_layout") != "cmodel_full_token_physical":
        raise Qwen25Mqr4SocRelocationError("unsupported descriptor pointer layout")

    for name, value in (
        ("source_parameter_base", source_parameter_base),
        ("source_parameter_bytes", source_parameter_bytes),
        ("target_parameter_base", target_parameter_base),
        ("target_parameter_bytes", target_parameter_bytes),
        ("axi_guard_base", axi_guard_base),
        ("axi_guard_bytes", axi_guard_bytes),
    ):
        _integer(value, name, minimum=1 if name.endswith("bytes") else 0)
    source_end = source_parameter_base + source_parameter_bytes
    target_end = target_parameter_base + target_parameter_bytes
    guard_end = axi_guard_base + axi_guard_bytes
    if source_end > AXI_ADDRESS_LIMIT:
        raise Qwen25Mqr4SocRelocationError("source parameter image exceeds 40-bit AXI")
    if target_end > AXI_ADDRESS_LIMIT or guard_end > AXI_ADDRESS_LIMIT:
        raise Qwen25Mqr4SocRelocationError("target package exceeds 40-bit AXI")
    if target_parameter_base < axi_guard_base or target_end > guard_end:
        raise Qwen25Mqr4SocRelocationError(
            "target parameter image is outside the Q25FUL1 AXI guard"
        )

    linears = metadata.get("linears")
    if not isinstance(linears, list) or not linears:
        raise Qwen25Mqr4SocRelocationError("enabled MQR4 graph has no Linear records")
    linear_count = _integer(metadata.get("linear_count"), "linear_count", minimum=1)
    if linear_count != len(linears):
        raise Qwen25Mqr4SocRelocationError(
            "MQR4 linear_count does not match the Linear records"
        )
    expected: dict[int, int] = {}
    occupied: list[tuple[int, int]] = []
    for index, record in enumerate(linears):
        if not isinstance(record, Mapping):
            raise Qwen25Mqr4SocRelocationError(f"linears[{index}] must be an object")
        offset = _integer(
            record.get("descriptor_parameter_offset"),
            f"linears[{index}].descriptor_parameter_offset",
        )
        size = _integer(
            record.get("descriptor_bytes"),
            f"linears[{index}].descriptor_bytes",
            minimum=DESCRIPTOR_BYTES,
        )
        if offset % 64 or size % DESCRIPTOR_BYTES:
            raise Qwen25Mqr4SocRelocationError(
                f"linears[{index}] descriptor range is not ABI aligned"
            )
        if offset + size > source_parameter_bytes or offset + size > target_parameter_bytes:
            raise Qwen25Mqr4SocRelocationError(
                f"linears[{index}] descriptor range leaves the static parameter image"
            )
        if any(offset < stop and start < offset + size for start, stop in occupied):
            raise Qwen25Mqr4SocRelocationError("MQR4 descriptor ranges overlap")
        occupied.append((offset, offset + size))
        for relative in range(offset, offset + size, DESCRIPTOR_BYTES):
            old = source_parameter_base + relative
            new = target_parameter_base + relative
            if old % 64 or new % 64 or new < axi_guard_base or new >= guard_end:
                raise Qwen25Mqr4SocRelocationError("descriptor pointer violates SoC ABI")
            expected[old] = new

    extra_descriptors = metadata.get("additional_external_descriptors", [])
    if not isinstance(extra_descriptors, list):
        raise Qwen25Mqr4SocRelocationError(
            "additional_external_descriptors must be a list"
        )
    for index, record in enumerate(extra_descriptors):
        if not isinstance(record, Mapping):
            raise Qwen25Mqr4SocRelocationError(
                f"additional_external_descriptors[{index}] must be an object"
            )
        offset = _integer(
            record.get("offset"),
            f"additional_external_descriptors[{index}].offset",
        )
        size = _integer(
            record.get("bytes"),
            f"additional_external_descriptors[{index}].bytes",
            minimum=DESCRIPTOR_BYTES,
        )
        if offset % 64 or size % DESCRIPTOR_BYTES:
            raise Qwen25Mqr4SocRelocationError(
                f"additional descriptor range {index} is not ABI aligned"
            )
        if offset + size > source_parameter_bytes or offset + size > target_parameter_bytes:
            raise Qwen25Mqr4SocRelocationError(
                f"additional descriptor range {index} leaves the static parameter image"
            )
        if any(offset < stop and start < offset + size for start, stop in occupied):
            raise Qwen25Mqr4SocRelocationError(
                "additional descriptor range overlaps another descriptor range"
            )
        occupied.append((offset, offset + size))
        for relative in range(offset, offset + size, DESCRIPTOR_BYTES):
            old = source_parameter_base + relative
            new = target_parameter_base + relative
            if old % 64 or new % 64 or new < axi_guard_base or new >= guard_end:
                raise Qwen25Mqr4SocRelocationError(
                    "additional descriptor pointer violates SoC ABI"
                )
            expected[old] = new

    patched = bytearray(commands)
    seen: set[int] = set()
    relocated = 0
    for offset in range(0, len(patched), COMMAND_BYTES):
        high = struct.unpack_from("<Q", patched, offset + 8)[0]
        opcode = (high >> 58) & 0x3F
        if opcode not in EXTERNAL_DESCRIPTOR_OPCODES:
            continue
        if high & 0xFFFF or ((high >> 16) & 0x3) != 2:
            raise Qwen25Mqr4SocRelocationError(
                f"command {offset // COMMAND_BYTES} has a malformed external pointer"
            )
        old = struct.unpack_from("<Q", patched, offset)[0]
        if old not in expected:
            if old < source_parameter_base or (
                old + DESCRIPTOR_BYTES > source_end
            ):
                raise Qwen25Mqr4SocRelocationError(
                    f"command {offset // COMMAND_BYTES} descriptor pointer is outside "
                    "the source static parameter image"
                )
            raise Qwen25Mqr4SocRelocationError(
                f"command {offset // COMMAND_BYTES} descriptor pointer is outside "
                "the declared MQR4 descriptor ranges"
            )
        if old in seen:
            raise Qwen25Mqr4SocRelocationError("descriptor pointer is referenced more than once")
        seen.add(old)
        struct.pack_into("<Q", patched, offset, expected[old])
        relocated += 1

    missing = set(expected) - seen
    if missing:
        raise Qwen25Mqr4SocRelocationError(
            f"{len(missing)} declared descriptors are absent from the command image"
        )
    return RelocationResult(
        commands=bytes(patched),
        relocated_commands=relocated,
        source_parameter_base=source_parameter_base,
        source_parameter_bytes=source_parameter_bytes,
        target_parameter_base=target_parameter_base,
        target_parameter_bytes=target_parameter_bytes,
    )
