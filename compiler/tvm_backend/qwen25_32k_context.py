"""Hardware-facing context plan for a reusable Qwen2.5 32K decode graph.

The current Q25FUL1 image is position-specialized.  This module keeps the
position-independent memory contract in one place so a later Q25FUL2 linker
and the RTL descriptor patch path use exactly the same arithmetic.  It does
not claim that Q25FUL1 can execute this plan: callers must check the package
capability before launching it.
"""

from __future__ import annotations

from dataclasses import dataclass


HARDWARE_CONTEXT_MAX_TOKENS = 1 << 18
DEFAULT_CONTEXT_TOKENS = 1 << 15
LAYERS = 24
KV_RECORD_BYTES = 512  # two KV heads x 64 values x int16
KV_TOKEN_STRIDE_BYTES = KV_RECORD_BYTES
KV_CHUNK_TOKENS = 128
KV_CHUNK_BYTES = KV_CHUNK_TOKENS * KV_TOKEN_STRIDE_BYTES
L1_BYTES_1M = 1 << 20
L1_BYTES_2M = 1 << 21
L1_BYTES = L1_BYTES_1M
VALID_L1_BYTES = (L1_BYTES_1M, L1_BYTES_2M)
L1_HIGH_HALF_BASE = L1_BYTES_1M
L1_HISTORY_BYTES = 64 * 1024
# In 2 MiB VU13P L1 mode, isolate two 64 KiB KV history ping-pong arenas in the
# upper 1 MiB half so DMA can prefetch chunk i+1 while Complex runs
# ONLINE_SOFTMAX_PV on chunk i, without overlapping lower-1 MiB Q prefetch slots.
L1_HISTORY_PINGPONG_SLOTS_2M = (
    L1_HIGH_HALF_BASE,
    L1_HIGH_HALF_BASE + L1_HISTORY_BYTES,
)
ONLINE_STATE_BYTES = 320
KV_WINDOW_BYTES = 1 << 24
KV_WINDOW_COUNT = 256


class Qwen25ContextPlanError(ValueError):
    """The requested context cannot be represented by the NPU memory ABI."""


@dataclass(frozen=True)
class KvChunk:
    """One contiguous layer-major KV transfer into the 64 KiB L1 arena."""

    first_token: int
    token_count: int
    ddr_offset: int
    l1_offset: int = 0

    @property
    def byte_count(self) -> int:
        return self.token_count * KV_TOKEN_STRIDE_BYTES

    @property
    def kv_window(self) -> int:
        return self.ddr_offset // KV_WINDOW_BYTES

    def position_bias(self, position: int) -> int:
        """Return the signed CONTEXT_PATCH bias for this chunk.

        The sequencer evaluates ``runtime_position + bias`` before applying
        the KV-ring mask.  Keeping this arithmetic beside the planner avoids
        silently encoding a position-specialized absolute address in a
        reusable Q25FUL2 command image.
        """

        if not 0 <= position < HARDWARE_CONTEXT_MAX_TOKENS:
            raise Qwen25ContextPlanError(
                "position is outside the hardware context range"
            )
        bias = self.first_token - position
        if not -(1 << 21) <= bias <= (1 << 21) - 1:
            raise Qwen25ContextPlanError("chunk position bias exceeds CONTEXT_PATCH")
        return bias


@dataclass(frozen=True)
class ContextPlan:
    """Validated memory and state requirements for one decoder position."""

    position: int
    capacity_tokens: int
    valid_tokens: int
    write_slot: int
    retained_first: int
    chunks: tuple[KvChunk, ...]

    @property
    def layer_kv_bytes(self) -> int:
        return self.capacity_tokens * KV_TOKEN_STRIDE_BYTES

    @property
    def total_kv_bytes(self) -> int:
        return LAYERS * self.layer_kv_bytes

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)


def reusable_ring_mask_log2(capacity_tokens: int) -> int:
    """Return the hardware ring-mask width for a reusable command graph.

    ``CONTEXT_PATCH`` applies a power-of-two mask in the sequencer.  A
    position-independent graph therefore cannot safely implement an arbitrary
    modulo ring by merely filling in ``wrap_log2``; non-power-of-two capacities
    need a software-selected position image (or a future modulo instruction).
    Keeping this check in the compiler prevents a Q25FUL2 package from
    advertising a capacity that its patch arithmetic cannot represent.
    """

    _check_capacity(capacity_tokens)
    if capacity_tokens & (capacity_tokens - 1):
        raise Qwen25ContextPlanError(
            "reusable context capacity must be a power of two for the RTL ring mask"
        )
    return capacity_tokens.bit_length() - 1


def _check_capacity(capacity_tokens: int) -> None:
    if not 1 <= capacity_tokens <= HARDWARE_CONTEXT_MAX_TOKENS:
        raise Qwen25ContextPlanError(
            f"capacity must be in 1..{HARDWARE_CONTEXT_MAX_TOKENS}"
        )
    total_bytes = LAYERS * capacity_tokens * KV_TOKEN_STRIDE_BYTES
    if total_bytes > KV_WINDOW_BYTES * KV_WINDOW_COUNT:
        raise Qwen25ContextPlanError("KV ring exceeds the 256-window address space")


def _check_l1_bytes(l1_bytes: int) -> None:
    if isinstance(l1_bytes, bool) or not isinstance(l1_bytes, int) or l1_bytes not in VALID_L1_BYTES:
        raise Qwen25ContextPlanError(
            f"l1_bytes must be one of {VALID_L1_BYTES}"
        )


def plan_context(
    position: int,
    capacity_tokens: int,
    *,
    layer: int = 0,
    l1_bytes: int = L1_BYTES,
    double_buffer_kv: bool = False,
) -> ContextPlan:
    """Return the layer-major 128-token transfer plan for ``position``.

    A chunk is never larger than the 64 KiB L1 history arena.  In default 1 MiB
    mode the destination is reused at offset 0 for every chunk; in 2 MiB VU13P
    mode with ``double_buffer_kv=True`` chunks alternate across the two
    upper-half 64 KiB ping-pong slots (``0x100000``, ``0x110000``) so DMA
    prefetch can overlap ``ONLINE_SOFTMAX_PV``.
    """

    _check_capacity(capacity_tokens)
    _check_l1_bytes(l1_bytes)
    if double_buffer_kv and l1_bytes < L1_BYTES_2M:
        raise Qwen25ContextPlanError(
            "double-buffered KV history ping-pong requires 2 MiB L1"
        )
    if not 0 <= layer < LAYERS:
        raise Qwen25ContextPlanError("layer is outside the decoder")
    if not 0 <= position < HARDWARE_CONTEXT_MAX_TOKENS:
        raise Qwen25ContextPlanError("position is outside the hardware context range")
    valid_tokens = min(position + 1, capacity_tokens)
    retained_first = position + 1 - valid_tokens
    layer_base = layer * capacity_tokens * KV_TOKEN_STRIDE_BYTES
    chunk_list: list[KvChunk] = []
    start = retained_first
    while start <= position:
        slot = start % capacity_tokens
        count = min(
            KV_CHUNK_TOKENS,
            position + 1 - start,
            capacity_tokens - slot,
            (KV_WINDOW_BYTES - (layer_base + slot * KV_TOKEN_STRIDE_BYTES) % KV_WINDOW_BYTES)
            // KV_TOKEN_STRIDE_BYTES,
        )
        if count <= 0:
            raise Qwen25ContextPlanError("KV chunk cannot be represented in one window")
        l1_offset = (
            L1_HISTORY_PINGPONG_SLOTS_2M[len(chunk_list) % len(L1_HISTORY_PINGPONG_SLOTS_2M)]
            if double_buffer_kv else 0
        )
        chunk_list.append(
            KvChunk(
                first_token=start,
                token_count=count,
                ddr_offset=layer_base + slot * KV_TOKEN_STRIDE_BYTES,
                l1_offset=l1_offset,
            )
        )
        start += count
    chunks = tuple(chunk_list)
    if not chunks:
        raise Qwen25ContextPlanError("a non-empty context must have one KV chunk")
    plan = ContextPlan(
        position=position,
        capacity_tokens=capacity_tokens,
        valid_tokens=valid_tokens,
        write_slot=position % capacity_tokens,
        retained_first=retained_first,
        chunks=chunks,
    )
    validate_context_plan(plan, l1_bytes=l1_bytes)
    return plan


def validate_context_plan(plan: ContextPlan, *, l1_bytes: int = L1_BYTES) -> None:
    """Check bounds shared by compiler, driver and the eventual RTL path."""

    _check_capacity(plan.capacity_tokens)
    _check_l1_bytes(l1_bytes)
    if not 0 <= plan.position < HARDWARE_CONTEXT_MAX_TOKENS:
        raise Qwen25ContextPlanError("position is outside the hardware context range")
    if plan.valid_tokens != min(plan.position + 1, plan.capacity_tokens):
        raise Qwen25ContextPlanError("valid token count is inconsistent")
    if plan.retained_first != plan.position + 1 - plan.valid_tokens:
        raise Qwen25ContextPlanError("retained first position is inconsistent")
    if plan.write_slot != plan.position % plan.capacity_tokens:
        raise Qwen25ContextPlanError("KV write slot is inconsistent")
    expected_start = plan.retained_first
    for chunk in plan.chunks:
        if chunk.first_token != expected_start:
            raise Qwen25ContextPlanError("KV chunks are not contiguous")
        if not 1 <= chunk.token_count <= KV_CHUNK_TOKENS:
            raise Qwen25ContextPlanError("KV chunk exceeds the 128-token limit")
        fits_lower_arena = (
            chunk.l1_offset >= 0
            and chunk.l1_offset + chunk.byte_count <= L1_HISTORY_BYTES
        )
        fits_upper_pingpong = (
            l1_bytes >= L1_BYTES_2M
            and chunk.l1_offset >= L1_HIGH_HALF_BASE
            and chunk.l1_offset % 64 == 0
            and chunk.l1_offset + chunk.byte_count <= l1_bytes
        )
        if not (fits_lower_arena or fits_upper_pingpong):
            raise Qwen25ContextPlanError("KV chunk does not fit the L1 history arena")
        if chunk.ddr_offset % KV_RECORD_BYTES:
            raise Qwen25ContextPlanError("KV chunk is not record aligned")
        if chunk.ddr_offset // KV_WINDOW_BYTES != (
            chunk.ddr_offset + chunk.byte_count - 1
        ) // KV_WINDOW_BYTES:
            raise Qwen25ContextPlanError("KV chunk crosses an address window")
        expected_start += chunk.token_count
    if expected_start != plan.position + 1:
        raise Qwen25ContextPlanError("KV chunks do not cover the retained context")
    if plan.layer_kv_bytes > KV_WINDOW_BYTES * KV_WINDOW_COUNT:
        raise Qwen25ContextPlanError("one layer KV image exceeds the address space")


def context_summary(
    capacity_tokens: int = DEFAULT_CONTEXT_TOKENS,
    *,
    l1_bytes: int = L1_BYTES,
) -> dict[str, int]:
    """Return the static 32K resource figures used by acceptance reports."""

    _check_capacity(capacity_tokens)
    _check_l1_bytes(l1_bytes)
    return {
        "capacity_tokens": capacity_tokens,
        "layer_count": LAYERS,
        "kv_record_bytes": KV_RECORD_BYTES,
        "kv_token_stride_bytes": KV_TOKEN_STRIDE_BYTES,
        "layer_kv_bytes": capacity_tokens * KV_TOKEN_STRIDE_BYTES,
        "total_kv_bytes": LAYERS * capacity_tokens * KV_TOKEN_STRIDE_BYTES,
        "chunk_tokens": KV_CHUNK_TOKENS,
        "chunk_bytes": KV_CHUNK_BYTES,
        "chunks_at_full_capacity": (
            capacity_tokens + KV_CHUNK_TOKENS - 1
        ) // KV_CHUNK_TOKENS,
        "l1_bytes": l1_bytes,
        "l1_history_bytes": L1_HISTORY_BYTES,
        "l1_history_pingpong_slots": (
            len(L1_HISTORY_PINGPONG_SLOTS_2M) if l1_bytes >= L1_BYTES_2M else 1
        ),
        "online_state_bytes": ONLINE_STATE_BYTES,
        "kv_window_bytes": KV_WINDOW_BYTES,
        "kv_window_count": KV_WINDOW_COUNT,
    }
