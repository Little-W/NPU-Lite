#!/usr/bin/env python3
"""Shared Q25FUL2 context descriptor ABI.

The descriptor is a fixed-size package record.  Position, KV-ring and chunk
fields are deliberately explicit so the compiler, freestanding runtime and
SoC host can validate the same arithmetic without making a position table.
The command graph itself is supplied by the producer; this module does not
claim that a structural graph is executable.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from compiler.tvm_backend import qwen25_32k_context as context


MAGIC = b"Q25CTX2\0"
MAGIC_U64 = 0x0032585443353251
VERSION = 2
DESCRIPTOR_BYTES = 256
FLAG_CONTEXT_PATCHED = 1 << 0
FLAG_KV_RING = 1 << 1
FLAG_ONLINE_SOFTMAX_PV = 1 << 2
PREFILL_ENTRY_MAGIC = b"NPUPRF1\0"
PREFILL_ENTRY = struct.Struct("<8sII16x")

# magic, fourteen u32 fields, nine u64 fields, digest/reserved, padding.
DESCRIPTOR = struct.Struct("<8s14I9Q32s88x")
if DESCRIPTOR.size != DESCRIPTOR_BYTES:  # pragma: no cover - import invariant
    raise AssertionError("Q25FUL2 descriptor must be 256 bytes")


class ReusableContextAbiError(ValueError):
    """Malformed or unsupported Q25FUL2 descriptor."""


@dataclass(frozen=True)
class ReusableContextDescriptor:
    absolute_position: int
    valid_tokens: int
    retained_first: int
    kv_write_slot: int
    capacity_tokens: int
    chunk_first: int
    chunk_tokens: int
    chunk_count: int
    command_count: int
    command_offset: int
    command_bytes: int
    kv_ddr_offset: int
    kv_l1_offset: int
    online_state_l1: int
    scores_l1: int
    values_l1: int
    output_l1: int
    max_cycles: int
    # Optional producer-provided contract counts.  Keeping them in the two
    # former reserved u32 fields lets firmware avoid walking a multi-million
    # command image through uncached DDR during session init.  Zero preserves
    # the legacy fallback scan for hand-authored descriptors.
    context_patch_count: int = 0
    online_softmax_pv_count: int = 0
    flags: int = (
        FLAG_CONTEXT_PATCHED | FLAG_KV_RING | FLAG_ONLINE_SOFTMAX_PV
    )
    prefill_command_count: int = 0

    def pack(self) -> bytes:
        validate(self)
        return DESCRIPTOR.pack(
            MAGIC,
            VERSION,
            DESCRIPTOR_BYTES,
            self.flags,
            self.absolute_position,
            self.valid_tokens,
            self.retained_first,
            self.kv_write_slot,
            self.capacity_tokens,
            self.chunk_first,
            self.chunk_tokens,
            self.chunk_count,
            self.command_count,
            self.context_patch_count,
            self.online_softmax_pv_count,
            self.command_offset,
            self.command_bytes,
            self.kv_ddr_offset,
            self.kv_l1_offset,
            self.online_state_l1,
            self.scores_l1,
            self.values_l1,
            self.output_l1,
            self.max_cycles,
            (PREFILL_ENTRY.pack(PREFILL_ENTRY_MAGIC, 1, self.prefill_command_count)
             if self.prefill_command_count else bytes(32)),
        )


def validate(value: ReusableContextDescriptor) -> None:
    """Validate ranges shared by package creation and firmware loading."""

    fields = (
        ("absolute_position", value.absolute_position),
        ("valid_tokens", value.valid_tokens),
        ("retained_first", value.retained_first),
        ("kv_write_slot", value.kv_write_slot),
        ("capacity_tokens", value.capacity_tokens),
        ("chunk_first", value.chunk_first),
        ("chunk_tokens", value.chunk_tokens),
        ("chunk_count", value.chunk_count),
        ("command_count", value.command_count),
    )
    for name, field in fields:
        if isinstance(field, bool) or not isinstance(field, int) or field < 0:
            raise ReusableContextAbiError(f"{name} must be a non-negative integer")
        if field > 0xFFFFFFFF:
            raise ReusableContextAbiError(f"{name} exceeds uint32")
    for name, field in (
        ("command_offset", value.command_offset),
        ("command_bytes", value.command_bytes),
        ("kv_ddr_offset", value.kv_ddr_offset),
        ("kv_l1_offset", value.kv_l1_offset),
        ("online_state_l1", value.online_state_l1),
        ("scores_l1", value.scores_l1),
        ("values_l1", value.values_l1),
        ("output_l1", value.output_l1),
        ("max_cycles", value.max_cycles),
    ):
        if isinstance(field, bool) or not isinstance(field, int) or field < 0:
            raise ReusableContextAbiError(f"{name} must be a non-negative integer")
        if field > 0xFFFFFFFFFFFFFFFF:
            raise ReusableContextAbiError(f"{name} exceeds uint64")
    if not 1 <= value.capacity_tokens <= context.HARDWARE_CONTEXT_MAX_TOKENS:
        raise ReusableContextAbiError("capacity is outside the hardware limit")
    if value.absolute_position >= context.HARDWARE_CONTEXT_MAX_TOKENS:
        raise ReusableContextAbiError("position is outside the hardware limit")
    expected_valid = min(value.absolute_position + 1, value.capacity_tokens)
    if value.valid_tokens != expected_valid:
        raise ReusableContextAbiError("valid_tokens does not match position and capacity")
    if value.retained_first != value.absolute_position + 1 - value.valid_tokens:
        raise ReusableContextAbiError("retained_first does not match the ring")
    if value.kv_write_slot != value.absolute_position % value.capacity_tokens:
        raise ReusableContextAbiError("kv_write_slot does not match the ring")
    if not 1 <= value.chunk_tokens <= context.KV_CHUNK_TOKENS:
        raise ReusableContextAbiError("chunk_tokens exceeds the 128-token limit")
    if value.chunk_count == 0:
        raise ReusableContextAbiError("chunk_count must be non-zero")
    if value.command_count == 0 or value.command_bytes != value.command_count * 16:
        raise ReusableContextAbiError("command bytes must equal count * 16")
    if (isinstance(value.prefill_command_count, bool)
            or not isinstance(value.prefill_command_count, int)
            or not (value.prefill_command_count == 0 or
                    3 <= value.prefill_command_count < value.command_count)):
        raise ReusableContextAbiError("prefill entry must be a proper command prefix")
    if (value.context_patch_count == 0) != (value.online_softmax_pv_count == 0):
        raise ReusableContextAbiError(
            "contract counts must both be zero or both be positive"
        )
    if value.context_patch_count > value.command_count:
        raise ReusableContextAbiError("context patch count exceeds command count")
    if value.online_softmax_pv_count > value.command_count:
        raise ReusableContextAbiError("online operation count exceeds command count")
    if value.max_cycles == 0:
        raise ReusableContextAbiError("max_cycles must be non-zero")
    if value.kv_l1_offset + value.chunk_tokens * context.KV_TOKEN_STRIDE_BYTES > context.L1_HISTORY_BYTES:
        raise ReusableContextAbiError("KV chunk exceeds the L1 history arena")
    if value.flags & FLAG_ONLINE_SOFTMAX_PV == 0:
        raise ReusableContextAbiError("ONLINE_SOFTMAX_PV capability flag is required")


def unpack(raw: bytes, *, validate_descriptor: bool = True) -> ReusableContextDescriptor:
    if len(raw) < DESCRIPTOR_BYTES:
        raise ReusableContextAbiError("descriptor is truncated")
    fields = DESCRIPTOR.unpack_from(raw)
    if fields[0] != MAGIC or fields[1] != VERSION or fields[2] != DESCRIPTOR_BYTES:
        raise ReusableContextAbiError("descriptor magic, version or size is invalid")
    prefill_count = 0
    if any(fields[24]):
        magic, version, prefill_count = PREFILL_ENTRY.unpack(fields[24])
        if magic != PREFILL_ENTRY_MAGIC or version != 1 or any(fields[24][16:]):
            raise ReusableContextAbiError("invalid prefill entry extension")
        if prefill_count == 0:
            raise ReusableContextAbiError("prefill entry is empty")
    value = ReusableContextDescriptor(
        absolute_position=fields[4],
        valid_tokens=fields[5],
        retained_first=fields[6],
        kv_write_slot=fields[7],
        capacity_tokens=fields[8],
        chunk_first=fields[9],
        chunk_tokens=fields[10],
        chunk_count=fields[11],
        command_count=fields[12],
        context_patch_count=fields[13],
        online_softmax_pv_count=fields[14],
        command_offset=fields[15],
        command_bytes=fields[16],
        kv_ddr_offset=fields[17],
        kv_l1_offset=fields[18],
        online_state_l1=fields[19],
        scores_l1=fields[20],
        values_l1=fields[21],
        output_l1=fields[22],
        max_cycles=fields[23],
        flags=fields[3],
        prefill_command_count=prefill_count,
    )
    if validate_descriptor:
        validate(value)
    return value


def for_context(
    position: int,
    capacity_tokens: int,
    *,
    command_offset: int,
    command_count: int,
    max_cycles: int = 1,
    max_chunk_tokens: int | None = None,
    kv_l1_offset: int = 0,
    online_state_l1: int = 0xF0000,
    scores_l1: int = 0xE0000,
    values_l1: int = 0xD0000,
    output_l1: int = 0xC0000,
) -> ReusableContextDescriptor:
    """Create a descriptor template for a position-independent command graph."""

    plan = context.plan_context(position, capacity_tokens)
    first = plan.chunks[0]
    chunk_tokens = min(first.token_count, max_chunk_tokens or context.KV_CHUNK_TOKENS)
    descriptor = ReusableContextDescriptor(
        absolute_position=position,
        valid_tokens=plan.valid_tokens,
        retained_first=plan.retained_first,
        kv_write_slot=plan.write_slot,
        capacity_tokens=capacity_tokens,
        chunk_first=first.first_token,
        chunk_tokens=chunk_tokens,
        chunk_count=plan.chunk_count,
        command_count=command_count,
        command_offset=command_offset,
        command_bytes=command_count * 16,
        kv_ddr_offset=first.ddr_offset,
        kv_l1_offset=kv_l1_offset,
        online_state_l1=online_state_l1,
        scores_l1=scores_l1,
        values_l1=values_l1,
        output_l1=output_l1,
        max_cycles=max_cycles,
    )
    validate(descriptor)
    return descriptor


def for_reusable_capacity(
    capacity_tokens: int,
    *,
    command_offset: int,
    command_count: int,
    max_cycles: int = 1,
    kv_l1_offset: int = 0,
    online_state_l1: int = 0xF0000,
    scores_l1: int = 0xE0000,
    values_l1: int = 0xD0000,
    output_l1: int = 0xC0000,
    context_patch_count: int = 0,
    online_softmax_pv_count: int = 0,
    prefill_command_count: int = 0,
) -> ReusableContextDescriptor:
    """Create the static descriptor for a position-independent command graph.

    ``for_context`` describes one already selected decoder position.  A
    Q25FUL2 command image instead describes the complete ring template: its
    initial runtime state is position zero, while ``chunk_count`` advertises
    the number of 128-token chunks the reusable graph contains.  Keeping this
    constructor separate prevents a package from accidentally recording
    ``chunk_count=1`` merely because its first invocation has one valid token.
    """

    if capacity_tokens <= 0:
        raise ReusableContextAbiError("capacity must be positive")
    try:
        wrap_log2 = context.reusable_ring_mask_log2(capacity_tokens)
    except context.Qwen25ContextPlanError as error:
        raise ReusableContextAbiError(str(error)) from error
    del wrap_log2  # the descriptor carries the count; patches carry the mask
    chunk_count = (capacity_tokens + context.KV_CHUNK_TOKENS - 1) // context.KV_CHUNK_TOKENS
    descriptor = ReusableContextDescriptor(
        absolute_position=0,
        valid_tokens=1,
        retained_first=0,
        kv_write_slot=0,
        capacity_tokens=capacity_tokens,
        chunk_first=0,
        chunk_tokens=min(capacity_tokens, context.KV_CHUNK_TOKENS),
        chunk_count=chunk_count,
        command_count=command_count,
        command_offset=command_offset,
        command_bytes=command_count * 16,
        kv_ddr_offset=0,
        kv_l1_offset=kv_l1_offset,
        online_state_l1=online_state_l1,
        scores_l1=scores_l1,
        values_l1=values_l1,
        output_l1=output_l1,
        max_cycles=max_cycles,
        context_patch_count=context_patch_count,
        online_softmax_pv_count=online_softmax_pv_count,
        prefill_command_count=prefill_command_count,
    )
    validate(descriptor)
    return descriptor
