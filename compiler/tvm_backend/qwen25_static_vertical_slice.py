#!/usr/bin/env python3
"""Build an activation-replay-free Qwen2.5 AWQ layer-0 command slice.

The emitted program accepts one scalar token ID in L1 and executes an INT8
embedding lookup through position-zero Attention o_proj and its first
residual on the NPU.  It deliberately identifies itself as a partial vertical
slice and cannot be packed as a ``Q25FUL1`` whole-token program.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import struct
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
try:
    from safetensors import safe_open
except ModuleNotFoundError:  # pragma: no cover - optional checkpoint dependency
    def safe_open(*_args: Any, **_kwargs: Any) -> Any:
        raise ModuleNotFoundError(
            "safetensors is required to load .safetensors checkpoints"
        )

from compiler.traditional import integer_requant, npu_assembler
from compiler.tvm_backend import qwen25_32k_context as context_contract


FORMAT = "transformer_npu.qwen25_static_qkv_vertical_slice.v1"
L1_BYTES = 1 << 20
GADDR_WINDOW_BYTES = 1 << 24
# Keep the live input index out of the aggressively reused activation arena.
# The Q25FUL2 command graph can overlap its first GATHER_ND index read with
# later L1 traffic; placing this 4-byte index in the otherwise-unused final
# 16-byte L1 slot prevents an activation write from corrupting the gather
# index while preserving the 1 MiB L1 and existing gather descriptor ABI.
TOKEN_INDEX_L1 = L1_BYTES - 16
EMBEDDING_L1 = 0x11000
NORM_GAMMA_L1 = 0x12000
NORM_PARAMS_L1 = 0x12380
WIDE_NORM_PARAMS_L1 = 0x12700
EMBEDDING_REQUANT_PARAMS_L1 = 0x12740
NORM_OUTPUT_REQUANT_PARAMS_L1 = 0x12780
NORM_INT16_OUTPUT_L1 = 0x13000
# The AWQ projection parameter ping-pong buffers occupy 0x0040..0x5ebf and
# 0x8000..0xdebf.  Keep the normalized activation in the gap between them;
# placing it at 0x1000 lets the first MQR1 DMA overwrite the input before the
# matrix engine consumes it.
Q_PROJ_INPUT_L1 = 0x6000
Q_PROJ_OUTPUT_L1 = 0xB0000
K_PROJ_OUTPUT_L1 = 0xB0E00
V_PROJ_OUTPUT_L1 = 0xB1000
Q_PACKED_L1 = 0xB2000
Q_ROPE_L1 = 0xB2800
K_PACKED_L1 = 0xB3000
K_ROPE_L1 = 0xB3200
V_PACKED_L1 = 0xB3300
ROPE_COEFFICIENT_L1 = 0xB3400
KV_INDEX_L1 = 0xB3480
ATTENTION_PARAMS_L1 = 0xB3500
ATTENTION_Q_PANEL_L1 = 0xB3800
# Per-query-head panels stay resident across the reusable context loop.  They
# alias the MQR4 final-output scratch at 0xE1000, whose lifetime ends before
# Q-panel production and resumes only for O projection after the last QK read.
# The range is after online-score rows and before the online Softmax state.
ATTENTION_Q_PANEL_BANKS_L1 = 0xE1000
ATTENTION_K_PANEL_L1 = 0xB3A00
ATTENTION_MATRIX_C_L1 = 0xB4200
ATTENTION_SCORE_L1 = 0xB4300
ATTENTION_PROBABILITY_L1 = 0xB4700
# DIRECT_GEMM requires each scalar A tile to start on a 64-byte boundary.
# Expand the contiguous softmax row into aligned scalar slots once per head;
# the matrix engine can then consume the whole PV history without alignment
# fixups or CPU-side gathers.
ATTENTION_PROBABILITY_PANEL_L1 = 0xA0000
ATTENTION_V_PANEL_L1 = 0xB4B00
ATTENTION_CONTEXT_L1 = 0xB4C00
ATTENTION_ACCUM_L1 = 0xB5000
# Cache each history position's complete K/V pair once.  Qwen2.5 GQA has
# fourteen query heads sharing two KV heads; gathering the same 512-byte pair
# once per query head wastes DDR bandwidth and dominates longer contexts.
# The 1-MiB implementation leaves 0xF0000..0xFFFFF as a 64-KiB staging
# window.  The current streaming schedule is capped at 32 tokens, so its
# 16-KiB K/V working set fits without changing the DDR-resident KV capacity.
# The static position-zero graph needs only the first record at this address.
# A dynamic decode schedule must explicitly cap its resident history against
# ``L1_BYTES`` below; it may not silently rely on the former 1536-KiB L1.
ATTENTION_KV_HISTORY_L1 = 0xF0000
# The upper 64 KiB is reserved for a layer's contiguous K/V history.  A K/V
# record is 512 B, so a full pre-Softmax history resident in this arena holds
# 128 tokens.  Longer contexts use contiguous chunks; the score/PV streaming
# composer owns the second pass after Softmax.
ATTENTION_KV_HISTORY_BYTES = L1_BYTES - ATTENTION_KV_HISTORY_L1
O_PROJ_OUTPUT_L1 = 0xB6000
O_PROJ_INT8_L1 = 0xB7000
O_PROJ_INT16_L1 = 0xA8000
O_PROJ_REQUANT_PARAMS_L1 = 0xB7400
ATTENTION_RESIDUAL_PARAMS_L1 = 0xB7440
POST_ATTENTION_RESIDUAL_L1 = 0xB7800
O_PROJ_PACKED_L1 = 0xB8000
POST_NORM_GAMMA_L1 = 0xB8C00
POST_NORM_PARAMS_L1 = 0xB8F80
WIDE_POST_NORM_PARAMS_L1 = 0xB9300
POST_NORM_REQUANT_PARAMS_L1 = 0xB9340
FFN_PARAMS_L1 = 0xB9400
WIDE_FFN_PARAMS_L1 = 0xB9380
FFN_PARAMETER_RECORD_BYTES = 6 * 64
FFN_SILU_LUT_OFFSET = FFN_PARAMETER_RECORD_BYTES
FFN_PARAMETER_BYTES = FFN_PARAMETER_RECORD_BYTES + integer_requant.QACT_LUT_TABLE_BYTES
POST_NORM_OUTPUT_L1 = 0xB9800
POST_NORM_INT16_OUTPUT_L1 = O_PROJ_OUTPUT_L1
GATE_RAW_L1 = 0xC0000
UP_RAW_L1 = 0xC5000
GATE_PACKED_L1 = 0xCA000
UP_PACKED_L1 = 0xCD000
GATE_INT8_L1 = 0xD0000
UP_INT8_L1 = 0xD1400
SILU_INT8_L1 = 0xD2800
FFN_PRODUCT_INT8_L1 = 0xD4000
DOWN_RAW_L1 = 0xD6000
DOWN_PACKED_L1 = 0xD7000
DOWN_INT8_L1 = 0xD7800
DOWN_INT16_L1 = 0xD8400
LAYER0_OUTPUT_L1 = 0xD7C00
QWEN25_HIDDEN = 896
QWEN25_VOCAB = 151936
QWEN25_LAYERS = 24
QWEN25_QUERY_HEADS = 14
QWEN25_KV_HEADS = 2
QWEN25_HEAD_DIM = 64
ATTENTION_Q_PANEL_BYTES = QWEN25_HEAD_DIM * 8
QWEN25_HARDWARE_CONTEXT_MAX_TOKENS = 1 << 18
QWEN25_DEFAULT_CONTEXT_TOKENS = 1 << 15
KV_RECORD_BYTES = QWEN25_KV_HEADS * QWEN25_HEAD_DIM * 2
NORM_PARAMETER_BYTES = 64
ATTENTION_PARAMETER_BYTES = 3 * 64
ATTENTION_SCORE_STRIDE_BYTES = 64
# Reusable Q25FUL2 attention workspaces.  They are deliberately outside the
# MQR4 tile-local scratch range and are reused for every 128-token history
# chunk.  A score row is 128 INT16 values (256 bytes); values are laid out as
# 128 rows x 64 INT16 lanes per KV head (16 KiB/head); each online state is a
# 64-lane FP32 numerator plus four words of metadata (320 bytes).
ONLINE_SCORES_L1 = 0xE0000
ONLINE_VALUES_L1 = 0xA1000
ONLINE_STATE_L1 = 0xEE400
ONLINE_STATE_BYTES = 320
ONLINE_SCORE_ROW_BYTES = 256
ONLINE_VALUE_HEAD_BYTES = 128 * QWEN25_HEAD_DIM * 2
ONLINE_VALUES_BYTES = QWEN25_KV_HEADS * ONLINE_VALUE_HEAD_BYTES
ONLINE_SCORES_BYTES = QWEN25_QUERY_HEADS * ONLINE_SCORE_ROW_BYTES
ONLINE_STATES_BYTES = QWEN25_QUERY_HEADS * ONLINE_STATE_BYTES


class Qwen25VerticalSliceError(ValueError):
    """Input artifacts cannot produce the fixed numeric vertical slice."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _align64(value: int) -> int:
    return (value + 63) & ~63


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise Qwen25VerticalSliceError(f"cannot read {path}: {error}") from error
    if not isinstance(value, dict):
        raise Qwen25VerticalSliceError(f"{path} must contain a JSON object")
    return value


def _calibration_scale(calibration: Mapping[str, Any], name: str) -> float:
    matches = [item for item in calibration.get("tensors", []) if item.get("name") == name]
    if len(matches) != 1:
        raise Qwen25VerticalSliceError(f"calibration must contain exactly one {name}")
    quantization = matches[0].get("quantization")
    if not isinstance(quantization, Mapping) or quantization.get("dtype") != "int8":
        raise Qwen25VerticalSliceError(f"{name} must have an INT8 calibration")
    scale = float(quantization.get("scale", 0.0))
    if not np.isfinite(scale) or scale <= 0.0 or int(quantization.get("zero_point", 1)) != 0:
        raise Qwen25VerticalSliceError(f"{name} has an invalid symmetric scale")
    return scale


def _load_projection_segments(
    composition_dir: Path,
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], dict[str, Any]]]]:
    composition = _read_json(composition_dir / "composition.json")
    segments = composition.get("segments")
    linears = composition.get("linears")
    if not isinstance(segments, list) or not segments or not isinstance(linears, list):
        raise Qwen25VerticalSliceError("composition has no Linear segments")
    expected_names = (
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.up_proj",
        "model.layers.0.mlp.down_proj",
    )
    actual_names = [
        item.get("name") if isinstance(item, Mapping) else None
        for item in linears[: len(expected_names)]
    ]
    if actual_names != list(expected_names):
        raise Qwen25VerticalSliceError(
            "composition layer-0 Linear order does not match Qwen2.5"
        )
    result: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for linear_index, expected_name in enumerate(expected_names):
        expected_start = 0
        linear_segments = [
            segment
            for segment in segments
            if int(segment.get("linear_index", -1)) == linear_index
        ]
        if not linear_segments or (linear_index < 4 and len(linear_segments) != 1):
            raise Qwen25VerticalSliceError(
                f"{expected_name} has an unsupported segment count"
            )
        for segment in linear_segments:
            columns = [int(value) for value in segment.get("columns", [])]
            if (
                len(columns) != 2
                or columns[0] != expected_start
                or columns[1] <= columns[0]
                or columns[1] > int(linears[linear_index].get("n", -1))
            ):
                raise Qwen25VerticalSliceError(
                    f"{expected_name} has a discontinuous column range"
                )
            expected_start = columns[1]
            record = segment.get("assembler_document")
            if not isinstance(record, Mapping):
                raise Qwen25VerticalSliceError(
                    f"{expected_name} has no assembler document"
                )
            path = composition_dir / str(record["file"])
            try:
                with path.open("rb") as source:
                    source.seek(int(record["offset"]))
                    raw = source.read(int(record["size_bytes"]))
            except OSError as error:
                raise Qwen25VerticalSliceError(
                    f"cannot read {expected_name} document: {error}"
                ) from error
            # JSONL records are hashed before their line terminator is appended.
            if _sha256(raw.rstrip(b"\n")) != str(record["sha256"]):
                raise Qwen25VerticalSliceError(
                    f"{expected_name} document SHA-256 mismatch"
                )
            result.append((segment, json.loads(raw)))
        if expected_start != int(linears[linear_index].get("n", -1)):
            raise Qwen25VerticalSliceError(
                f"{expected_name} segment coverage is incomplete"
            )
    return composition, result


def _load_first_segment(
    composition_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compatibility helper used by the focused q-only structural test."""

    composition, projections = _load_projection_segments(composition_dir)
    return composition, projections[0][1]


def _quantize_embedding_table(weight: np.ndarray, scale: float) -> bytes:
    if weight.shape != (QWEN25_VOCAB, QWEN25_HIDDEN):
        raise Qwen25VerticalSliceError(f"unexpected embedding shape {weight.shape}")
    output = np.empty(weight.shape, dtype=np.int8)
    for start in range(0, weight.shape[0], 2048):
        stop = min(start + 2048, weight.shape[0])
        block = np.asarray(weight[start:stop], dtype=np.float32)
        output[start:stop] = np.clip(np.rint(block / scale), -127, 127).astype(np.int8)
    return output.tobytes(order="C")


def _quantize_gamma(weight: np.ndarray) -> tuple[bytes, float, float]:
    values = np.asarray(weight, dtype=np.float32)
    if values.shape != (QWEN25_HIDDEN,) or not np.all(np.isfinite(values)):
        raise Qwen25VerticalSliceError("layer-0 RMSNorm gamma is invalid")
    scale = float(np.float32(max(float(np.max(np.abs(values))) / 127.0, 2.0**-24)))
    codes = np.clip(np.rint(values / scale), -127, 127).astype(np.int8)
    error = float(np.max(np.abs(values - codes.astype(np.float32) * scale)))
    return codes.tobytes(), scale, error


def _quantize_gamma_int16(weight: np.ndarray) -> tuple[bytes, float, float]:
    values = np.asarray(weight, dtype=np.float32)
    if values.shape != (QWEN25_HIDDEN,) or not np.all(np.isfinite(values)):
        raise Qwen25VerticalSliceError("RMSNorm gamma is invalid")
    scale = float(
        np.float32(max(float(np.max(np.abs(values))) / 32767.0, 2.0**-24))
    )
    codes = np.clip(np.rint(values / scale), -32767, 32767).astype("<i2")
    error = float(np.max(np.abs(values - codes.astype(np.float32) * scale)))
    return codes.tobytes(), scale, error


def _rope_coefficient_record(position: int, theta: float) -> bytes:
    if position < 0 or not math.isfinite(theta) or theta <= 0.0:
        raise Qwen25VerticalSliceError("invalid RoPE position or theta")

    def q15(value: float) -> int:
        return max(-32768, min(32767, int(round(value * 32768.0))))

    cosine: list[int] = []
    sine: list[int] = []
    for pair in range(QWEN25_HEAD_DIM // 2):
        frequency = theta ** (-(2.0 * pair) / QWEN25_HEAD_DIM)
        angle = float(position) * frequency
        cosine.append(q15(math.cos(angle)))
        sine.append(q15(math.sin(angle)))
    return struct.pack(f"<{QWEN25_HEAD_DIM}h", *(cosine + sine))


def _layer0_kv_record_indices(
    position: int, capacity: int, *, layer: int = 0
) -> tuple[int, int]:
    """Return adjacent K/V record indices in the layer-major KV ring.

    Each layer owns a circular, token-contiguous K/V region.  This permits a
    decoder layer to fetch its complete resident history with one DMA burst;
    the former token-major layout required one indexed transaction per history
    token and layer.  K and V stay adjacent so the existing SCATTER_ND write
    ABI remains unchanged.
    """

    if (
        position < 0
        or capacity <= 0
        or capacity > QWEN25_HARDWARE_CONTEXT_MAX_TOKENS
        or not 0 <= layer < QWEN25_LAYERS
    ):
        raise Qwen25VerticalSliceError("position, KV capacity or layer is invalid")
    slot = position % capacity
    key = (layer * capacity + slot) * 2
    return key, key + 1


def kv_history_dma_plan(
    position: int, capacity: int, *, layer: int
) -> tuple[tuple[str, int, int], ...]:
    """Plan layer-major contiguous KV DMA reads without exceeding 1 MiB L1.

    Each tuple is ``(phase, ring_byte_offset, byte_count)``.  Contexts that
    fit the 64-KiB history arena are retained through the single online
    Softmax--PV instruction and therefore need one read.  Longer contexts are
    streamed in 128-token chunks; every chunk feeds QK then ONLINE_SOFTMAX_PV
    before its L1 window is reused.  The state record retains running max,
    sum and 64-lane numerator, so PV never reloads the same K/V bytes.
    """

    if position < 0 or capacity <= 0 or capacity > QWEN25_HARDWARE_CONTEXT_MAX_TOKENS:
        raise Qwen25VerticalSliceError("KV history position or capacity is invalid")
    if not 0 <= layer < QWEN25_LAYERS:
        raise Qwen25VerticalSliceError("KV history layer is outside the decoder")
    if ATTENTION_KV_HISTORY_BYTES % (2 * KV_RECORD_BYTES):
        raise Qwen25VerticalSliceError("KV history L1 arena is not record aligned")
    try:
        plan = context_contract.plan_context(position, capacity, layer=layer)
    except context_contract.Qwen25ContextPlanError as error:
        raise Qwen25VerticalSliceError(str(error)) from error
    resident_limit = ATTENTION_KV_HISTORY_BYTES
    return tuple(
        (
            "resident" if chunk.byte_count <= resident_limit and len(plan.chunks) == 1 else "online",
            chunk.ddr_offset,
            chunk.byte_count,
        )
        for chunk in plan.chunks
    )


def tiled_attention_schedule(
    position: int, capacity: int, *, layer: int
) -> tuple[dict[str, Any], ...]:
    """Return executable dependencies for one-read tiled Attention.

    Each chunk is copied once from the layer-major DDR KV ring.  Its QK scores
    and resident V rows feed ``ONLINE_SOFTMAX_PV`` immediately.  The Complex
    state is L1-resident and serialised by the preceding update event; FINAL
    divides the 64-lane numerator only after the final chunk.  No CPU-side
    score materialisation, state update or second PV DMA is permitted.
    """

    dma_plan = kv_history_dma_plan(position, capacity, layer=layer)
    schedule: list[dict[str, Any]] = []
    prior_update: list[str] = []
    for index, (_phase, offset, byte_count) in enumerate(dma_plan):
        copy_name = f"kv_copy_{index}"
        gemm_name = f"qk_gemm_{index}"
        update_name = f"online_softmax_pv_{index}"
        schedule.extend((
            {
                "name": copy_name, "phase": "attention", "opcode": "COPY_1D",
                "ring_byte_offset": offset, "byte_count": byte_count,
                "l1_addr": ATTENTION_KV_HISTORY_L1, "depends_on": prior_update,
            },
            {
                "name": gemm_name, "phase": "qk", "opcode": "MATRIX_QK",
                "depends_on": [copy_name],
            },
            {
                "name": update_name, "phase": "online_softmax_pv",
                "opcode": "ONLINE_SOFTMAX_PV",
                "online_mode": "init" if index == 0 else "update",
                "depends_on": [gemm_name],
            },
        ))
        prior_update = [update_name]
    schedule.append({
        "name": "online_softmax_pv_final", "phase": "online_softmax_pv",
        "opcode": "ONLINE_SOFTMAX_PV", "online_mode": "final",
        "depends_on": prior_update,
    })
    return tuple(schedule)


def reusable_tiled_attention_schedule(
    capacity: int, *, layer: int, chunk_tokens: int = context_contract.KV_CHUNK_TOKENS
) -> tuple[dict[str, Any], ...]:
    """Lower a position-independent 32K attention history into chunk metadata.

    The returned sequence is the compiler contract for a future Q25FUL2
    command linker.  Every history chunk is guarded by ``valid_tokens_le``;
    the following INT16 online reduction receives a patch for the tail valid
    length.  The KV history source is a fixed layer-major address: for a
    capacity-sized ring the reusable graph is only used while the absolute
    position is in ``[0, capacity)`` and therefore no source relocation is
    needed.  This is important because a single ``CONTEXT_PATCH`` can only
    add the runtime position to an AREF; it cannot derive ``chunk_first`` from
    an unknown position.  The current-token KV write is relocated separately
    through ``dst_aref``.  The schedule deliberately contains no CPU copy or
    score materialisation.  It is kept separate from
    :func:`tiled_attention_schedule` because the latter describes one
    already-known position.

    The current sequencer's ring arithmetic is a mask rather than a modulo,
    so a reusable template is emitted only for power-of-two capacities.  This
    is exactly the 32K deployment contract; non-power-of-two capacities remain
    valid for position-specialized Q25FUL1 images.
    """

    if not 1 <= chunk_tokens <= context_contract.KV_CHUNK_TOKENS:
        raise Qwen25VerticalSliceError(
            "reusable attention chunk_tokens must be in 1..128"
        )
    try:
        context_contract.reusable_ring_mask_log2(capacity)
        plan = context_contract.plan_context(capacity - 1, capacity, layer=layer)
    except context_contract.Qwen25ContextPlanError as error:
        raise Qwen25VerticalSliceError(str(error)) from error
    if any(chunk.token_count > chunk_tokens for chunk in plan.chunks):
        raise Qwen25VerticalSliceError(
            "reusable attention chunk_tokens cannot split a compiler KV chunk"
        )

    chunk = plan.chunks[0]
    prefix = "reusable_attention.chunk_loop"
    body = [
        {
            "name": f"{prefix}.patch_source",
            "opcode": "CONTEXT_PATCH",
            "target": "src0_aref",
            "stride_bytes": 2 * KV_RECORD_BYTES,
            "wrap_log2": capacity.bit_length() - 1,
            "position_bias": 0,
            "position_source": "loop_chunk",
        },
        {
            "name": f"{prefix}.kv_copy",
            "opcode": "COPY_1D",
            "byte_count": chunk.byte_count,
            "chunk_first": 0,
            "chunk_tokens": chunk.token_count,
            "source_aref_relocated": True,
            "source_ddr_offset": chunk.ddr_offset,
        },
        {
            "name": f"{prefix}.qk",
            "opcode": "MATRIX_QK",
            "chunk_tokens": chunk.token_count,
            "depends_on": [f"{prefix}.kv_copy"],
        },
        {
            "name": f"{prefix}.patch_valid_length",
            "opcode": "CONTEXT_PATCH",
            "target": "online_valid_length",
            "stride_bytes": 0,
            "wrap_log2": 0,
            "position_bias": 0,
            "position_source": "loop_chunk",
            "depends_on": [f"{prefix}.qk"],
        },
        {
            "name": f"{prefix}.online_softmax_pv",
            "opcode": "ONLINE_SOFTMAX_PV",
            "online_mode": "init",
            "length": chunk.token_count,
            "valid_length_runtime": True,
            "depends_on": [f"{prefix}.patch_valid_length"],
        },
    ]
    schedule: list[dict[str, Any]] = [
        {
            "name": f"{prefix}.begin",
            "opcode": "CONTEXT_LOOP_BEGIN",
            "body_commands": len(body),
            "chunk_log2": int(math.log2(chunk_tokens)),
        },
        *body,
        {"name": f"{prefix}.end", "opcode": "CONTEXT_LOOP_END"},
    ]
    schedule.append(
        {
            "name": "reusable_attention.final",
            "opcode": "ONLINE_SOFTMAX_PV",
            "online_mode": "final",
            "depends_on": [
                f"{prefix}.online_softmax_pv"
            ],
        }
    )
    return tuple(schedule)


def tiled_attention_dma_lower_bound_cycles(
    position: int, capacity: int, *, layer: int, bytes_per_cycle: int = 8
) -> int:
    """Return transfer-only cycles for the tiled history plan.

    This deliberately excludes DMA launch/arbitration and Matrix/Complex work;
    it is a lower bound used by compiler tests, not a CModel timing result.
    """

    if bytes_per_cycle <= 0:
        raise Qwen25VerticalSliceError("DMA bytes per cycle must be positive")
    return sum(
        (byte_count + bytes_per_cycle - 1) // bytes_per_cycle
        for _phase, _offset, byte_count in kv_history_dma_plan(
            position, capacity, layer=layer
        )
    )


def online_softmax_pv_reference(
    score_chunks: Sequence[np.ndarray], value_chunks: Sequence[np.ndarray]
) -> np.ndarray:
    """Reference the one-read online-softmax/PV recurrence for one head.

    This is a compiler test oracle, not a CPU fallback in a generated model.
    For chunk score vector ``s`` and values ``V``, the running state is
    ``(m, z, n)`` where ``m=max(s)``, ``z=sum(exp(s-m))`` and ``n`` is the
    unnormalised PV numerator.  Recentring both old terms when the chunk max
    changes gives the same result as materialising all scores then Softmax.
    """

    if len(score_chunks) != len(value_chunks) or not score_chunks:
        raise Qwen25VerticalSliceError("online Softmax requires matched non-empty chunks")
    running_max = -math.inf
    running_sum = 0.0
    numerator: np.ndarray | None = None
    for scores, values in zip(score_chunks, value_chunks, strict=True):
        score = np.asarray(scores, dtype=np.float64)
        value = np.asarray(values, dtype=np.float64)
        if score.ndim != 1 or value.ndim != 2 or value.shape[0] != score.size:
            raise Qwen25VerticalSliceError("online Softmax chunk shape is invalid")
        if score.size == 0 or not np.isfinite(score).all() or not np.isfinite(value).all():
            raise Qwen25VerticalSliceError("online Softmax chunk must be finite and non-empty")
        if numerator is None:
            numerator = np.zeros(value.shape[1], dtype=np.float64)
        elif value.shape[1] != numerator.size:
            raise Qwen25VerticalSliceError("online Softmax value widths differ")
        chunk_max = float(np.max(score))
        merged_max = max(running_max, chunk_max)
        old_scale = 0.0 if running_sum == 0.0 else math.exp(running_max - merged_max)
        weights = np.exp(score - merged_max)
        numerator = numerator * old_scale + weights @ value
        running_sum = running_sum * old_scale + float(np.sum(weights))
        running_max = merged_max
    assert numerator is not None and running_sum > 0.0
    return numerator / running_sum


def _rewrite_tensor_references(value: Any, names: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return names.get(value, value)
    if isinstance(value, list):
        return [_rewrite_tensor_references(item, names) for item in value]
    if isinstance(value, dict):
        return {
            key: _rewrite_tensor_references(item, names)
            for key, item in value.items()
        }
    return value


def _prepare_projection(
    document: Mapping[str, Any],
    *,
    prefix: str,
    expected_activation_dma: str | None,
    output_delta: int,
    weight_offset: int,
    parameter_offset: int,
    activation_l1_addr: int = Q_PROJ_INPUT_L1,
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    operations = copy.deepcopy(list(document.get("operations", [])))
    source_tensors = copy.deepcopy(dict(document.get("tensors", {})))
    if not operations or (
        expected_activation_dma is not None
        and operations[0].get("name") != expected_activation_dma
    ):
        raise Qwen25VerticalSliceError(
            f"projection does not start with {expected_activation_dma}"
        )
    source_activation_l1 = int(
        source_tensors.get("activation_l1", {}).get("addr", -1)
    )
    if source_activation_l1 < 0:
        raise Qwen25VerticalSliceError("projection has no activation L1 binding")
    output_addresses = [
        int(tensor["addr"])
        for name, tensor in source_tensors.items()
        if tensor.get("space") == "l1"
        and (name.startswith("output_i32_t") or name.startswith("output_l1_t"))
    ]
    if not output_addresses:
        raise Qwen25VerticalSliceError("projection has no output L1 binding")
    source_output_l1 = min(output_addresses)
    target_output_l1 = Q_PROJ_OUTPUT_L1 + output_delta
    source_tensors.pop("activation_ddr", None)
    names = {name: f"{prefix}{name}" for name in source_tensors}
    tensors: dict[str, Any] = {}
    for old_name, tensor in source_tensors.items():
        tensor = copy.deepcopy(tensor)
        if tensor.get("space") == "ddr":
            selector = tensor.get("base_select")
            if selector == "weight":
                tensor["addr"] = int(tensor.get("addr", 0)) + weight_offset
            elif selector == "work":
                tensor["addr"] = int(tensor.get("addr", 0)) + parameter_offset
        if tensor.get("space") == "l1" and (
            old_name == "bias_l1"
            or old_name.startswith("output_i32_t")
            or old_name.startswith("output_l1_t")
        ):
            tensor["addr"] = (
                target_output_l1 + int(tensor["addr"]) - source_output_l1
            )
        if tensor.get("space") == "l1" and old_name.startswith("activation_l1"):
            tensor["addr"] = (
                activation_l1_addr
                + int(tensor["addr"])
                - source_activation_l1
            )
        tensors[names[old_name]] = tensor

    removed = str(operations[0]["name"]) if expected_activation_dma else ""
    rewritten: list[dict[str, Any]] = []
    for operation in operations[1 if expected_activation_dma else 0:]:
        operation["fields"] = _rewrite_tensor_references(
            operation["fields"], names
        )
        operation.pop("command_id", None)
        rewritten.append(operation)
    return tensors, rewritten, removed


def _drop_removed_dependency(
    operation: dict[str, Any], removed_producer: str
) -> None:
    if not removed_producer:
        return
    dependencies = [
        value for value in operation.get("depends_on", [])
        if str(value) != removed_producer
    ]
    if dependencies:
        operation["depends_on"] = dependencies
    else:
        operation.pop("depends_on", None)


def _append_reusable_attention(
    operations: list[dict[str, Any]],
    tensors: dict[str, Any],
    *,
    capacity: int,
    layer: int,
    rope_table_offset: int,
    attention_scales: Mapping[str, float],
    chunk_tokens: int = context_contract.KV_CHUNK_TOKENS,
    fuse_strided_kv_transpose: bool = True,
    batch_qk_heads: bool = False,
) -> None:
    """Replace the position-specialized attention body with a Q25FUL2 graph.

    The graph is a bounded ring template.  Each configured chunk is copied once
    from the layer-major KV ring, QK is evaluated in 16-token Direct tiles,
    and the Complex online Softmax/PV state is updated before the next chunk
    reuses the L1 workspace.  Only the final state is converted to INT8, so
    long contexts never require a CPU-side score or KV tensor.
    """

    if capacity <= 0 or capacity & (capacity - 1):
        raise Qwen25VerticalSliceError(
            "reusable context capacity must be a power of two"
        )
    if not 0 <= layer < QWEN25_LAYERS:
        raise Qwen25VerticalSliceError("reusable attention layer is invalid")
    if (
        chunk_tokens < 32
        or chunk_tokens > context_contract.KV_CHUNK_TOKENS
        or chunk_tokens & (chunk_tokens - 1)
        or chunk_tokens % 16
        or capacity % chunk_tokens
    ):
        raise Qwen25VerticalSliceError(
            "reusable attention chunk_tokens must be a power of two in 32..128 "
            "and divide the context capacity"
        )
    chunk_count = (capacity + chunk_tokens - 1) // chunk_tokens
    wrap_log2 = capacity.bit_length() - 1
    score_scale = float(attention_scales.get("qk_score", 1.0))
    value_scale = float(attention_scales.get("value_raw", 1.0))
    if not math.isfinite(score_scale) or score_scale <= 0.0:
        raise Qwen25VerticalSliceError("reusable score scale is invalid")
    if not math.isfinite(value_scale) or value_scale <= 0.0:
        raise Qwen25VerticalSliceError("reusable value scale is invalid")

    def power2(value: float, minimum: int, maximum: int) -> float:
        exponent = max(minimum, min(maximum, int(round(math.log2(value)))))
        return math.ldexp(1.0, exponent)

    online_score_scale = power2(score_scale, -8, 7)
    online_value_scale = power2(value_scale, -32, 31)
    online_score_stride = ((chunk_tokens + 7) // 8) * 16
    tensors.update(
        {
            "full_rope_table_ddr": {
                "addr": int(rope_table_offset),
                "space": "ddr",
                "base_select": "work",
                "dtype": "int16",
                "region_bytes": capacity * QWEN25_HEAD_DIM * 2,
            },
            "full_attention_online_scores_l1": {
                "addr": ONLINE_SCORES_L1,
                "space": "l1",
                "dtype": "int16",
                "region_bytes": ONLINE_SCORES_BYTES,
            },
            "full_attention_online_values_l1": {
                "addr": ONLINE_VALUES_L1,
                "space": "l1",
                "dtype": "int16",
                "region_bytes": ONLINE_VALUES_BYTES,
            },
            "full_attention_online_state_l1": {
                "addr": ONLINE_STATE_L1,
                "space": "l1",
                "dtype": "int32",
                "region_bytes": ONLINE_STATES_BYTES,
            },
            "full_attention_online_kv_stage_l1": {
                "addr": ATTENTION_PROBABILITY_PANEL_L1,
                "space": "l1",
                "dtype": "int16",
                "region_bytes": 16 * QWEN25_HEAD_DIM * 2,
            },
            "full_attention_online_kv_transpose_l1": {
                "addr": ATTENTION_PROBABILITY_PANEL_L1
                + 16 * QWEN25_HEAD_DIM * 2,
                "space": "l1",
                "dtype": "int16",
                "region_bytes": 16 * QWEN25_HEAD_DIM * 2,
            },
        }
    )
    for qhead in range(QWEN25_QUERY_HEADS):
        tensors[f"full_attention_q_panel_head{qhead}_l1"] = {
            "addr": ATTENTION_Q_PANEL_BANKS_L1
            + qhead * ATTENTION_Q_PANEL_BYTES,
            "space": "l1",
            "dtype": "int16",
            "region_bytes": ATTENTION_Q_PANEL_BYTES,
        }

    def command(
        name: str,
        engine: str,
        opcode: str,
        fields: dict[str, Any],
        *,
        ordered: bool = True,
    ) -> dict[str, Any]:
        operation = {
            "name": name,
            "engine": engine,
            "opcode": opcode,
            "fields": fields,
        }
        # The program sequencer consumes CONTEXT_GUARD/PATCH before the
        # normal command frontend. Their marker occupies the complete
        # dtype/timeout/flags byte, so an ``ordered`` flag would turn marker
        # 0x01/0x02 into 0x11/0x12 and make RTL reject an otherwise valid
        # reusable image. Metadata is already serialized in the command
        # stream. The only ordinary commands allowed to overlap are the
        # next-KV prefetch and the current chunk's independent PV updates.
        if ordered and not (engine == "control" and opcode in (
            "CONTEXT_GUARD", "CONTEXT_PATCH",
            "CONTEXT_LOOP_BEGIN", "CONTEXT_LOOP_END",
        )):
            operation["flags"] = {"ordered": True}
        return operation

    def patch(
        target: str,
        stride: int,
        bias: int = 0,
        *,
        position_source: str = "runtime",
    ) -> dict[str, Any]:
        return command(
            "unused", "control", "CONTEXT_PATCH",
            {"control": {
                "target": target,
                "stride_bytes": stride,
                "wrap_log2": wrap_log2 if target != "online_valid_length" else 0,
                "position_bias": bias,
                "position_source": position_source,
            }},
        )

    # Dynamic current-position RoPE coefficient and KV destination.  The
    # index table remains [0,1]; the destination AREF patch supplies the
    # layer's runtime ring slot.  The static 136-byte record is split into a
    # patched 128-byte coefficient copy and a fixed [0,1] index copy.
    operations_by_name = {str(item["name"]): index for index, item in enumerate(operations)}
    rope_name = "full.layer0.rope_and_kv_indices.parameters"
    rope_index = operations_by_name.get(rope_name)
    if rope_index is not None:
        index_source_addr = int(tensors["full_rope_index_constants_ddr"]["addr"]) + 128
        tensors["full_kv_index_constants_ddr"] = {
            "addr": index_source_addr,
            "space": "ddr",
            "base_select": "work",
            "dtype": "int8",
            "region_bytes": 8,
        }
        rope_operation = operations[rope_index]
        rope_operation["name"] = "full.layer0.reusable_rope_coefficients"
        rope_operation["fields"]["common"]["src0"] = "full_rope_table_ddr"
        # COPY_1D counts elements, not bytes.  The former destination kept
        # the combined fixed-position record's INT8 alias and used count=128;
        # this converted each Q15 coefficient to INT8 (32767 -> 127) and the
        # ROPE engine later read pairs of those bytes as 0x7f7f.  Bind the
        # coefficient-only INT16 view and copy 64 Q15 elements.
        rope_operation["fields"]["common"]["dst"] = "full_rope_coeff_l1"
        rope_operation["fields"]["dma"] = {
            "shape": [QWEN25_HEAD_DIM], "count": QWEN25_HEAD_DIM,
        }
        operations.insert(rope_index, patch("src0_aref", QWEN25_HEAD_DIM * 2))
        operations.insert(
            rope_index + 2,
            command(
                "full.layer0.reusable_kv_index_constants", "dma", "COPY_1D",
                {"common": {
                    "src0": "full_kv_index_constants_ddr",
                    "dst": {"addr": KV_INDEX_L1, "space": "l1", "dtype": "int8",
                            "region_bytes": 8},
                }, "dma": {"shape": [8], "count": 8}},
            ),
        )
        operations[rope_index]["name"] = "full.layer0.reusable_rope_coeff_patch"
    scatter_name = "full.layer0.kv_ring_scatter"
    # The rope patch above inserts commands before the scatter operation.  Do
    # not reuse the stale index captured before those insertions: doing so
    # places the destination AREF patch in front of a ROPE command, and the
    # reusable CModel/SoC path then tries to patch the ROPE destination rather
    # than the KV-ring SCATTER_ND command.
    scatter_index = next(
        (index for index, item in enumerate(operations)
         if str(item.get("name")) == scatter_name),
        None,
    )
    if scatter_index is not None:
        operations.insert(
            scatter_index,
            # SCATTER_ND reuses the GATHER global-AREF wire slot at cmd128
            # bits [79:52].  The frontend interprets that slot as a
            # destination for scatter, but CONTEXT_PATCH names it src0_aref
            # because target 0 patches the physical [79:52] field.  Using
            # dst_aref patched the unrelated [47:24] local/index payload and
            # every position overwrote KV slot zero.
            patch("src0_aref", 2 * KV_RECORD_BYTES),
        )
        operations[scatter_index]["name"] = "full.layer0.kv_ring_slot_patch"

    # Remove the position-specialized QK/Softmax/PV commands.  Keep the
    # marker context-requant name because the MQR4 linker uses it as the
    # insertion point for the output projection.
    def static_attention(name: str) -> bool:
        return (
            ".attention.parameters" in name
            or ".attention.kv_history.copy" in name
            or ".attention.qk." in name
            or ".attention.score_requant." in name
            or ".attention.softmax." in name
            or ".attention.pv." in name
            or ".attention.context_requant." in name
        )

    operations[:] = [item for item in operations if not static_attention(str(item["name"]))]
    insertion = next(
        (index for index, item in enumerate(operations)
         if str(item["name"]).startswith("full.layer0.attention.o_proj")),
        len(operations),
    )
    # The position-specialized schedule used to copy the three attention
    # parameter records into ATTENTION_PARAMS_L1.  Reusable attention removes
    # that body, but the score/softmax/context commands still consume the same
    # L1 records on every invocation.  Restore the small 192-byte DMA here;
    # otherwise the first score REQUANTIZE sees stale/zero qparams and RTL
    # correctly reports BAD_DESC.  This is intentionally per layer (the L1
    # parameter slot is reused) and is independent of the KV chunk guards.
    dynamic: list[dict[str, Any]] = [
        command(
            "full.layer0.reusable_attention.parameters", "dma", "COPY_1D",
            {"common": {
                "src0": "full_attention_parameter_bytes_ddr",
                "dst": "full_attention_parameter_bytes_l1",
            }, "dma": {
                "shape": [ATTENTION_PARAMETER_BYTES],
                "count": ATTENTION_PARAMETER_BYTES,
            }},
        )
    ]
    # Q_ROPE is fixed for this token while the context loop walks KV chunks.
    # Materialize each query head's strided Direct-A panel once, then retain it
    # in its own 512-byte slot for every QK tile.
    batched_qk = None
    if batch_qk_heads:
        from compiler.tvm_backend.npu_attention_qk_pipeline import (
            build_qk_pipeline, interleave_qk_pipeline,
        )
        query_preloads, qk_commands, qk_terminals = build_qk_pipeline(
            prefix="full.layer0.reusable_attention.batched_qk",
            query_base=Q_ROPE_L1, history_base=ATTENTION_KV_HISTORY_L1,
            score_base=ONLINE_SCORES_L1, score_row_bytes=ONLINE_SCORE_ROW_BYTES,
            quant_params={"addr": ATTENTION_PARAMS_L1, "space": "l1",
                          "dtype": "int32", "region_bytes": 64},
            query_heads=QWEN25_QUERY_HEADS, kv_heads=QWEN25_KV_HEADS,
            head_dim=QWEN25_HEAD_DIM, chunk_tokens=chunk_tokens,
            query_scratch=ATTENTION_Q_PANEL_BANKS_L1,
            key_scratch=ATTENTION_PROBABILITY_PANEL_L1,
            result_scratch=ATTENTION_Q_PANEL_BANKS_L1 + 4096,
            compact_scratch=ATTENTION_MATRIX_C_L1,
            query_stage_scratch=ATTENTION_Q_PANEL_BANKS_L1 + 6144,
        )
        # Score requant is the first 64-byte record, exactly as on scalar QK.
        dynamic.extend(query_preloads)
        batched_qk, _ = interleave_qk_pipeline(qk_commands)
        batched_qk[-1]["flags"] = {"ordered": True}
        # The real ordered fence subsumes the last score's local waits.
        # Do not leave a dependency spanning the event-pool flush before it.
        batched_qk[-1].pop("depends_on", None)
    else:
        for qhead in range(QWEN25_QUERY_HEADS):
            dynamic.append(
                command(
                    f"full.layer0.reusable_attention.q{qhead}.a_panel",
                    "dma", "SPLIT", {"common": {
                        "src0": {"addr": Q_ROPE_L1
                                 + qhead * QWEN25_HEAD_DIM * 2,
                                 "space": "l1", "dtype": "int16"},
                        "dst": f"full_attention_q_panel_head{qhead}_l1",
                    }, "dma": {
                        "segment_count": QWEN25_HEAD_DIM,
                        "segment_bytes": 2, "segment_stride": 8,
                    }},
                )
            )
    # A layer contains one physical attention body of ``chunk_tokens`` rows.
    # The program sequencer repeats this body ceil(valid_tokens/chunk_tokens)
    # times and exposes the current loop chunk to CONTEXT_PATCH.  Maximum
    # context changes only the ring mask/KV allocation, never the number of emitted
    # Matrix/Complex commands.
    for chunk in range(1):
        first = chunk * chunk_tokens
        prefix = f"full.layer0.reusable_attention.chunk{chunk}"
        body: list[dict[str, Any]] = []
        # The KV ring is physically indexed by slot, so its chunk base is
        # static (``first * token_stride``).  Runtime position is used only
        # for the guard and online valid-length patch.  A source AREF patch
        # here would add the current position a second time and would read
        # the wrong slot after the first token.  Each chunk gets its own
        # windowed tensor below because one 16 MiB KV layer spans the whole
        # 32K ring but a command AREF may address only one window.
        ring_name = "full_kv_ring_ddr_loop_chunk"
        tensors[ring_name] = {
            "addr": (layer * capacity * 2 * KV_RECORD_BYTES
                     + first * 2 * KV_RECORD_BYTES) % GADDR_WINDOW_BYTES,
            "space": "ddr",
            "base_select": "output",
            # The COPY_1D is a byte-for-byte ring transfer.  Keep the source
            # alias INT8 even though the following PACK operations interpret
            # the staged records as INT16; otherwise the assembler multiplies
            # the byte count by two and rejects every 128-token chunk.
            "dtype": "int8",
            "region_bytes": chunk_tokens * 2 * KV_RECORD_BYTES,
            "kv_layer_offset": layer * capacity * 2 * KV_RECORD_BYTES
            + first * 2 * KV_RECORD_BYTES,
        }
        # Prime chunk zero before entering the loop. Later chunks are
        # prefetched at the QK/PV boundary below, where this scratch buffer is
        # dead for QK and PV consumes only ONLINE_SCORES/ONLINE_VALUES.
        dynamic.append(
            command(
                f"{prefix}.kv_history.copy_initial", "dma", "COPY_1D",
                {"common": {
                    "src0": ring_name,
                    "dst": {"addr": ATTENTION_KV_HISTORY_L1,
                            "space": "l1", "dtype": "int8",
                            "region_bytes": chunk_tokens * 2 * KV_RECORD_BYTES},
                }, "dma": {
                    "shape": [chunk_tokens * 2 * KV_RECORD_BYTES],
                    "count": chunk_tokens * 2 * KV_RECORD_BYTES,
                }},
            )
        )
        value_pack_ops: list[dict[str, Any]] = []
        for kv_head in range(QWEN25_KV_HEADS):
            # PACK's segment counter is six bits in the current DMA ABI;
            # split the 128-row value panel into two 64-row bursts.
            for value_half in range(0, chunk_tokens, 64):
                value_pack_ops.append(
                    command(
                        f"{prefix}.kv{kv_head}.values{value_half}", "dma", "PACK",
                        {"common": {
                            "src0": {"addr": ATTENTION_KV_HISTORY_L1
                                      + value_half * 2 * KV_RECORD_BYTES
                                      + KV_RECORD_BYTES
                                      + kv_head * QWEN25_HEAD_DIM * 2,
                                      "space": "l1", "dtype": "int16"},
                            "dst": {"addr": ONLINE_VALUES_L1
                                    + kv_head * ONLINE_VALUE_HEAD_BYTES
                                    + value_half * QWEN25_HEAD_DIM * 2,
                                    "space": "l1", "dtype": "int16",
                                    "region_bytes": ONLINE_VALUE_HEAD_BYTES},
                        }, "dma": {
                            "segment_count": min(64, chunk_tokens - value_half),
                            "segment_bytes": QWEN25_HEAD_DIM * 2,
                            "segment_stride": 2 * KV_RECORD_BYTES,
                        }},
                    )
                )
        if batched_qk is not None:
            body.extend(value_pack_ops)
            body.extend(batched_qk)
        else:
            # Keep the first value PACK ordered as the loop-iteration entry
            # fence (draining any prior iteration's prefetch_next & PV).
            # Interleave the remaining value PACKs (ordered=False) and ping-pong
            # K-panel / Matrix-C slots with explicit <=2-wait event edges so
            # DMA (transpose + value PACK), Matrix (DIRECT_GEMM), and Complex
            # (score REQUANTIZE) overlap across tiles and heads.
            body.append(value_pack_ops[0])
            deferred_values = value_pack_ops[1:]
            for vop in deferred_values:
                vop.pop("flags", None)
            k_panel_names = ("full_attention_k_panel_l1", "full_attention_k_panel_alt_l1")
            c_slot_names = ("full_attention_matrix_c_l1", "full_attention_matrix_c_alt_l1")
            last_k_reader: list[str | None] = [None, None]
            last_c_reader: list[str | None] = [None, None]
            kv_step = 0
            c_step = 0
            tiles = list(range(0, chunk_tokens, 16))
            use_event_pipeline = fuse_strided_kv_transpose and all(
                min(16, chunk_tokens - t) == 16 for t in tiles
            )
            if not use_event_pipeline:
                for vop in deferred_values:
                    vop["flags"] = {"ordered": True}
                    body.append(vop)
            for tile_idx, tile in enumerate(tiles):
                tile_count = min(16, chunk_tokens - tile)
                for kv_head in range(QWEN25_KV_HEADS):
                    panel_is_dense = tile_count == 16
                    fuse_dense_tile = panel_is_dense and fuse_strided_kv_transpose
                    k_bank = kv_step % 2
                    k_panel_name = k_panel_names[k_bank] if use_event_pipeline else "full_attention_k_panel_l1"
                    transpose_name = f"{prefix}.qk.t{tile}.kv{kv_head}.transpose"
                    if not fuse_dense_tile:
                        body.append(
                            command(
                                f"{prefix}.qk.t{tile}.kv{kv_head}.stage",
                                "dma", "PACK", {"common": {
                                    "src0": {"addr": ATTENTION_KV_HISTORY_L1
                                              + tile * 2 * KV_RECORD_BYTES
                                              + kv_head * QWEN25_HEAD_DIM * 2,
                                              "space": "l1", "dtype": "int16"},
                                    "dst": "full_attention_online_kv_stage_l1",
                                }, "dma": {
                                    "segment_count": tile_count,
                                    "segment_bytes": QWEN25_HEAD_DIM * 2,
                                    "segment_stride": 2 * KV_RECORD_BYTES,
                                }},
                            )
                        )
                    transpose_op = command(
                        transpose_name,
                        "dma", "TRANSPOSE_2D", {"common": {
                            "src0": ({"addr": ATTENTION_KV_HISTORY_L1
                                      + tile * 2 * KV_RECORD_BYTES
                                      + kv_head * QWEN25_HEAD_DIM * 2,
                                      "space": "l1", "dtype": "int16"}
                                     if fuse_dense_tile else
                                     "full_attention_online_kv_stage_l1"),
                            # A full 16-token tile already transposes to the
                            # Direct B-panel's 32-byte row stride.  Write it
                            # there directly and omit the redundant SPLIT.
                            "dst": (k_panel_name if panel_is_dense
                                    else "full_attention_online_kv_transpose_l1"),
                        }, "dma": {
                            "shape": [tile_count, QWEN25_HEAD_DIM],
                            **({"src_stride_bytes": 2 * KV_RECORD_BYTES}
                               if fuse_dense_tile else {}),
                        }},
                        ordered=not use_event_pipeline,
                    )
                    if use_event_pipeline and last_k_reader[k_bank] is not None:
                        transpose_op["depends_on"] = [last_k_reader[k_bank]]
                    body.append(transpose_op)
                    if not panel_is_dense:
                        body.append(
                            command(
                                f"{prefix}.qk.t{tile}.kv{kv_head}.b_panel",
                                "dma", "SPLIT", {"common": {
                                    "src0": "full_attention_online_kv_transpose_l1",
                                    "dst": "full_attention_k_panel_l1",
                                }, "dma": {
                                    "segment_count": QWEN25_HEAD_DIM,
                                    "segment_bytes": tile_count * 2,
                                    "segment_stride": 32,
                                }},
                            )
                        )
                    for subhead in range(QWEN25_QUERY_HEADS // QWEN25_KV_HEADS):
                        qhead = kv_head * (QWEN25_QUERY_HEADS // QWEN25_KV_HEADS) + subhead
                        c_bank = c_step % 2
                        c_slot_name = c_slot_names[c_bank] if use_event_pipeline else "full_attention_matrix_c_l1"
                        gemm_name = f"{prefix}.qk.t{tile}.q{qhead}.gemm"
                        requant_name = f"{prefix}.qk.t{tile}.q{qhead}.score_requant"
                        gemm_op = command(
                            gemm_name,
                            "matrix", "DIRECT_GEMM", {"common": {
                                "src0": f"full_attention_q_panel_head{qhead}_l1",
                                "src1": k_panel_name,
                                "dst": c_slot_name,
                            }, "matrix": {
                                "m": 1, "n": tile_count,
                                "k": QWEN25_HEAD_DIM,
                                "requant_shift": 0,
                                "accumulate_c": False,
                                "compact_a": True, "compact_c": True,
                                "final_output": True,
                                "overflow_mode": "saturate",
                            }},
                            ordered=not use_event_pipeline,
                        )
                        if use_event_pipeline:
                            gemm_deps = [transpose_name]
                            if last_c_reader[c_bank] is not None:
                                gemm_deps.append(last_c_reader[c_bank])
                            gemm_op["depends_on"] = gemm_deps
                        requant_op = command(
                            requant_name,
                            "complex", "REQUANTIZE", {"common": {
                                "src0": c_slot_name,
                                "dst": {"addr": ONLINE_SCORES_L1
                                        + qhead * ONLINE_SCORE_ROW_BYTES
                                        + tile * 2,
                                        "space": "l1", "dtype": "int16",
                                        "row_stride_bytes": ONLINE_SCORE_ROW_BYTES},
                                "quant_params": "full_attention_score_requant_l1",
                            }, "complex": {"rows": 1, "length": tile_count}},
                            ordered=not use_event_pipeline,
                        )
                        if use_event_pipeline:
                            requant_op["depends_on"] = [gemm_name]
                        body.append(gemm_op)
                        body.append(requant_op)
                        last_k_reader[k_bank] = gemm_name
                        last_c_reader[c_bank] = requant_name
                        c_step += 1
                    if use_event_pipeline and kv_step < len(deferred_values):
                        body.append(deferred_values[kv_step])
                    kv_step += 1
            if use_event_pipeline:
                # Emit any remaining deferred value PACKs before the QK exit fence.
                while kv_step < len(deferred_values):
                    body.append(deferred_values[kv_step])
                    kv_step += 1
                # Final ordered fence on the last score_requant drains all QK
                # and value PACK operations before kv_history.prefetch_guard.
                last_req_idx = next(
                    i for i in range(len(body) - 1, -1, -1)
                    if body[i]["opcode"] == "REQUANTIZE"
                )
                if last_req_idx != len(body) - 1:
                    last_req = body.pop(last_req_idx)
                    body.append(last_req)
                body[-1]["flags"] = {"ordered": True}
                body[-1].pop("depends_on", None)
        # All QK commands above are ordered, so reaching this point means the
        # final score row is complete and ATTENTION_KV_HISTORY_L1 is no longer
        # being read. Fetch the next ring chunk while Complex performs the
        # current chunk's online Softmax/PV. The loop-relative patch adds one
        # chunk to this iteration and wraps at the configured KV capacity.
        # A one-chunk context has no next chunk; skip both metadata and DMA in
        # that common short-prompt case rather than issuing a useless 64 KiB
        # read. Longer contexts still overfetch at most the final ring chunk.
        body.append(
            command(
                f"{prefix}.kv_history.prefetch_guard", "control",
                "CONTEXT_GUARD", {"control": {
                    "predicate": "valid_tokens_le",
                    "compare_value": chunk_tokens,
                    "skip_commands": 2,
                }},
            )
        )
        prefetch_patch = patch(
            "src0_aref", 2 * KV_RECORD_BYTES, chunk_tokens,
            position_source="loop_chunk",
        )
        # CONTEXT_PATCH must survive the full-token linker as a physical
        # command.  The shared helper's placeholder name "unused" is treated
        # as an elidable operation there; dropping it makes skip_commands=2
        # skip the following PV valid-length patch as well as the DMA.
        prefetch_patch["name"] = f"{prefix}.kv_history.prefetch_patch"
        body.append(prefetch_patch)
        body.append(
            command(
                f"{prefix}.kv_history.prefetch_next", "dma", "COPY_1D",
                {"common": {
                    "src0": ring_name,
                    "dst": {"addr": ATTENTION_KV_HISTORY_L1,
                            "space": "l1", "dtype": "int8",
                            "region_bytes": chunk_tokens * 2 * KV_RECORD_BYTES},
                }, "dma": {
                    "shape": [chunk_tokens * 2 * KV_RECORD_BYTES],
                    "count": chunk_tokens * 2 * KV_RECORD_BYTES,
                }},
                ordered=False,
            )
        )
        for qhead in range(QWEN25_QUERY_HEADS):
            kv_head = qhead // (QWEN25_QUERY_HEADS // QWEN25_KV_HEADS)
            state = ONLINE_STATE_L1 + qhead * ONLINE_STATE_BYTES
            valid_patch = patch(
                "online_valid_length", 0,
                position_source="loop_chunk",
            )
            valid_patch["name"] = f"{prefix}.q{qhead}.valid_length_patch"
            body.append(valid_patch)
            body.append(
                command(
                    f"{prefix}.q{qhead}.online_softmax_pv",
                    "complex", "ONLINE_SOFTMAX_PV", {"common": {
                        "src0": {"addr": ONLINE_SCORES_L1
                                  + qhead * ONLINE_SCORE_ROW_BYTES,
                                  "space": "l1", "dtype": "int16",
                                  "row_stride_bytes": online_score_stride},
                        "src1": {"addr": ONLINE_VALUES_L1
                                  + kv_head * ONLINE_VALUE_HEAD_BYTES,
                                  "space": "l1", "dtype": "int16",
                                  "row_stride_bytes": 128},
                        "dst": {"addr": state, "space": "l1", "dtype": "int32"},
                    }, "complex": {
                        "rows": 1, "length": chunk_tokens,
                        # Iteration zero keeps INIT; the loop-relative valid
                        # patch changes this field to UPDATE on later passes.
                        "online_mode": "init",
                        "src0_scale": online_score_scale,
                        "src1_scale": online_value_scale,
                    }},
                    ordered=False,
                )
            )
        if batched_qk is not None:
            # 首头 score 已完整驻留 INT32/INT16 行缓冲后，PV 与第二个 KV 头的
            # QK 没有数据相关性。将 patch+PV 原子对前移，不跨越其真实生产者；
            # 后续 QK 只写独立 raw-score 行，不会被 PV 的 Complex 占用反压。
            pv_index = next(i for i, op in enumerate(body)
                            if op["name"] == f"{prefix}.q0.valid_length_patch")
            pv_pair = body[pv_index:pv_index+2]
            del body[pv_index:pv_index+2]
            pv_pair[1]["depends_on"] = [qk_terminals[0]]
            q0_ready = next(i for i, op in enumerate(body)
                            if op["name"] == qk_terminals[0])
            next_matrix = next(i for i, op in enumerate(body)
                               if op["engine"] == "matrix" and ".kv1." in op["name"])
            anchor = max(q0_ready, next_matrix) + 1
            body[anchor:anchor] = pv_pair

        dynamic.extend(
            [
                command(
                    f"{prefix}.loop_begin", "control", "CONTEXT_LOOP_BEGIN",
                    {"control": {
                        "body_commands": len(body),
                        "chunk_log2": int(math.log2(chunk_tokens)),
                    }},
                ),
                *body,
                command(
                    f"{prefix}.loop_end", "control", "CONTEXT_LOOP_END",
                    {"control": {}},
                ),
            ]
        )
    for qhead in range(QWEN25_QUERY_HEADS):
        state = ONLINE_STATE_L1 + qhead * ONLINE_STATE_BYTES
        kv_head = qhead // (QWEN25_QUERY_HEADS // QWEN25_KV_HEADS)
        dynamic.append(
            command(
                f"full.layer0.attention.context_requant.head{qhead}.c0",
                "complex", "ONLINE_SOFTMAX_PV", {"common": {
                "src0": {"addr": ONLINE_SCORES_L1
                              + qhead * ONLINE_SCORE_ROW_BYTES,
                              "space": "l1", "dtype": "int16",
                              "row_stride_bytes": online_score_stride},
                        "src1": {"addr": ONLINE_VALUES_L1 + kv_head * ONLINE_VALUE_HEAD_BYTES,
                              "space": "l1", "dtype": "int16",
                              "row_stride_bytes": 128,
                              "region_bytes": ONLINE_VALUE_HEAD_BYTES},
                    "dst": {"addr": state, "space": "l1", "dtype": "int32"},
                }, "complex": {
                    "rows": 1, "length": chunk_tokens,
                    "online_mode": "final",
                    "src0_scale": online_score_scale,
                    "src1_scale": online_value_scale,
                }},
            )
        )
        dynamic.append(
            command(
                f"full.layer0.attention.context_requant.head{qhead}.c48",
                "complex", "FP32_REQUANTIZE", {"common": {
                    "src0": {"addr": state + 16, "space": "l1", "dtype": "int32",
                              "region_bytes": QWEN25_HEAD_DIM * 4},
                    "dst": {"addr": ATTENTION_CONTEXT_L1
                            + qhead * QWEN25_HEAD_DIM,
                            "space": "l1", "dtype": "int8"},
                    "quant_params": "full_attention_context_requant_l1",
                }, "complex": {"rows": 1, "length": QWEN25_HEAD_DIM}},
            )
        )
    operations[insertion:insertion] = dynamic


def build_document(
    q_projection: Mapping[str, Any],
    k_projection: Mapping[str, Any] | None = None,
    v_projection: Mapping[str, Any] | None = None,
    o_projection: Mapping[str, Any] | None = None,
    *,
    ffn_projections: Sequence[Mapping[str, Any]] | None = None,
    ffn_segment_counts: Sequence[int] | None = None,
    projection_segments: Sequence[Mapping[str, Any]] | None = None,
    constants_parameter_bytes: int = 0,
    ffn_parameter_offset: int = 0,
    position: int | None = None,
    kv_capacity: int = 1024,
    kv_layer: int = 0,
    wide_residual: bool = False,
    serialize_extra_projections: bool = True,
    reusable_context: bool = False,
    reusable_rope_table_offset: int = 0,
    reusable_attention_scales: Mapping[str, float] | None = None,
    reusable_attention_chunk_tokens: int = context_contract.KV_CHUNK_TOKENS,
    fuse_strided_kv_transpose: bool = True,
    batch_qk_heads: bool = False,
) -> dict[str, Any]:
    """Connect embedding through the complete position-zero layer-0 graph."""

    documents = [q_projection]
    if not 0 <= kv_layer < QWEN25_LAYERS:
        raise Qwen25VerticalSliceError("KV layer is outside the decoder range")
    if (k_projection is None) != (v_projection is None):
        raise Qwen25VerticalSliceError("K and V projection documents are inseparable")
    if k_projection is not None and v_projection is not None:
        documents.extend([k_projection, v_projection])
    if o_projection is not None:
        if k_projection is None or v_projection is None or position is None:
            raise Qwen25VerticalSliceError(
                "o_proj requires the complete position-specialized Attention producer"
            )
        documents.append(o_projection)
    ffn_documents = list(ffn_projections or [])
    if ffn_documents:
        if ffn_segment_counts is None:
            ffn_counts = (4, 4, 3)
        else:
            ffn_counts = tuple(int(value) for value in ffn_segment_counts)
        if (
            o_projection is None
            or len(ffn_counts) != 3
            or any(value < 1 for value in ffn_counts)
            or sum(ffn_counts) != len(ffn_documents)
        ):
            raise Qwen25VerticalSliceError(
                "layer-0 FFN requires gate/up/down segment counts matching its documents"
            )
    else:
        if ffn_segment_counts not in (None, (), []):
            raise Qwen25VerticalSliceError(
                "FFN segment counts require FFN projection documents"
            )
        ffn_counts = (0, 0, 0)
    expected_segment_count = len(documents) + len(ffn_documents)
    if projection_segments is None:
        segments: Sequence[Mapping[str, Any]] = [
            {"weight_image": {"offset": 0}, "parameter_image": {"offset": 0}}
            for _ in range(expected_segment_count)
        ]
    else:
        segments = projection_segments
    if len(segments) != expected_segment_count:
        raise Qwen25VerticalSliceError("projection segment/document count mismatch")

    norm_params_l1 = WIDE_NORM_PARAMS_L1 if wide_residual else NORM_PARAMS_L1
    o_requant_l1 = O_PROJ_INT16_L1 if wide_residual else O_PROJ_INT8_L1
    post_norm_params_l1 = (
        WIDE_POST_NORM_PARAMS_L1 if wide_residual else POST_NORM_PARAMS_L1
    )
    ffn_params_l1 = WIDE_FFN_PARAMS_L1 if wide_residual else FFN_PARAMS_L1
    down_requant_l1 = DOWN_INT16_L1 if wide_residual else DOWN_INT8_L1

    tensors: dict[str, Any] = {
        "full_token_index": {"addr": TOKEN_INDEX_L1, "space": "l1", "dtype": "int32"},
        "full_embedding_ddr": {
            "addr": 0,
            "space": "ddr",
            "base_select": "input",
            "dtype": "int8",
        },
        "full_embedding_l1": {
            "addr": EMBEDDING_L1,
            "space": "l1",
            "dtype": "int16" if wide_residual else "int8",
            "region_bytes": QWEN25_HIDDEN * (2 if wide_residual else 1),
        },
        "full_norm_gamma_ddr": {
            "addr": constants_parameter_bytes,
            "space": "ddr",
            "base_select": "work",
            "dtype": "int16" if wide_residual else "int8",
            "region_bytes": (
                QWEN25_HIDDEN * 2 + 3 * NORM_PARAMETER_BYTES
                if wide_residual else QWEN25_HIDDEN + NORM_PARAMETER_BYTES
            ),
        },
        "full_norm_gamma_l1": {
            "addr": NORM_GAMMA_L1,
            "space": "l1",
            "dtype": "int16" if wide_residual else "int8",
            "region_bytes": (
                QWEN25_HIDDEN * 2 + 3 * NORM_PARAMETER_BYTES
                if wide_residual else QWEN25_HIDDEN + NORM_PARAMETER_BYTES
            ),
        },
        # COPY_1D counts elements rather than bytes.  The packed norm record
        # contains gamma plus several differently typed parameter records, so
        # move the aggregate as an INT8 byte view and keep the typed aliases
        # above/below for its consumers.
        "full_norm_parameter_bytes_ddr": {
            "addr": constants_parameter_bytes,
            "space": "ddr",
            "base_select": "work",
            "dtype": "int8",
            "region_bytes": (
                QWEN25_HIDDEN * 2 + 3 * NORM_PARAMETER_BYTES
                if wide_residual else QWEN25_HIDDEN + NORM_PARAMETER_BYTES
            ),
        },
        "full_norm_parameter_bytes_l1": {
            "addr": NORM_GAMMA_L1,
            "space": "l1",
            "dtype": "int8",
            "region_bytes": (
                QWEN25_HIDDEN * 2 + 3 * NORM_PARAMETER_BYTES
                if wide_residual else QWEN25_HIDDEN + NORM_PARAMETER_BYTES
            ),
        },
        "full_norm_params_l1": {
            "addr": norm_params_l1,
            "space": "l1",
            "dtype": "int32",
            "region_bytes": NORM_PARAMETER_BYTES,
        },
    }
    if wide_residual:
        tensors.update(
            {
                "full_embedding_int8_l1": {
                    "addr": Q_PROJ_INPUT_L1,
                    "space": "l1",
                    "dtype": "int8",
                    "region_bytes": QWEN25_HIDDEN,
                },
                "full_embedding_requant_params_l1": {
                    "addr": EMBEDDING_REQUANT_PARAMS_L1,
                    "space": "l1",
                    "dtype": "int32",
                    "region_bytes": NORM_PARAMETER_BYTES,
                },
                "full_norm_output_requant_params_l1": {
                    "addr": NORM_OUTPUT_REQUANT_PARAMS_L1,
                    "space": "l1",
                    "dtype": "int32",
                    "region_bytes": NORM_PARAMETER_BYTES,
                },
                "full_norm_int16_output_l1": {
                    "addr": NORM_INT16_OUTPUT_L1,
                    "space": "l1",
                    "dtype": "int16",
                    "region_bytes": QWEN25_HIDDEN * 2,
                },
            }
        )
    if position is not None:
        if position < 0 or kv_capacity <= 0:
            raise Qwen25VerticalSliceError("position and KV capacity must be positive")
        kv_bytes = kv_capacity * QWEN25_LAYERS * 2 * KV_RECORD_BYTES
        if kv_bytes > 256 * 16 * 1024 * 1024:
            raise Qwen25VerticalSliceError(
                "vertical-slice KV ring exceeds the 256-window global address space"
            )
        tensors.update(
            {
                "full_rope_index_constants_ddr": {
                    "addr": constants_parameter_bytes
                    + QWEN25_HIDDEN * (2 if wide_residual else 1)
                    + NORM_PARAMETER_BYTES * (3 if wide_residual else 1),
                    "space": "ddr",
                    "base_select": "work",
                    "dtype": "int8",
                    "region_bytes": 136,
                },
                "full_rope_index_constants_l1": {
                    "addr": ROPE_COEFFICIENT_L1,
                    "space": "l1",
                    "dtype": "int8",
                    "region_bytes": 136,
                },
                "full_rope_coeff_l1": {
                    "addr": ROPE_COEFFICIENT_L1,
                    "space": "l1",
                    "dtype": "int16",
                    "region_bytes": 128,
                },
                "full_kv_indices_l1": {
                    "addr": KV_INDEX_L1,
                    "space": "l1",
                    "dtype": "int32",
                    "region_bytes": 8,
                },
                "full_q_packed_l1": {
                    "addr": Q_PACKED_L1,
                    "space": "l1",
                    "dtype": "int16",
                    "region_bytes": QWEN25_HIDDEN * 2,
                },
                "full_q_rope_l1": {
                    "addr": Q_ROPE_L1,
                    "space": "l1",
                    "dtype": "int16",
                    "region_bytes": QWEN25_HIDDEN * 2,
                },
                "full_k_packed_l1": {
                    "addr": K_PACKED_L1,
                    "space": "l1",
                    "dtype": "int16",
                    "region_bytes": KV_RECORD_BYTES,
                },
                "full_k_rope_l1": {
                    "addr": K_ROPE_L1,
                    "space": "l1",
                    "dtype": "int16",
                    "region_bytes": KV_RECORD_BYTES,
                },
                "full_v_packed_l1": {
                    "addr": V_PACKED_L1,
                    "space": "l1",
                    "dtype": "int16",
                    "region_bytes": KV_RECORD_BYTES,
                },
                "full_kv_ring_ddr": {
                    "addr": 0,
                    "space": "ddr",
                    "base_select": "output",
                    "dtype": "int16",
                },
            }
        )
        if position is not None:
            attention_parameter_offset = _align64(
                constants_parameter_bytes
                + QWEN25_HIDDEN * (2 if wide_residual else 1)
                + NORM_PARAMETER_BYTES * (3 if wide_residual else 1)
                + 136
                + (position + 1) * 8
            )
            tensors.update(
                {
                    "full_attention_parameters_ddr": {
                        "addr": attention_parameter_offset,
                        "space": "ddr",
                        "base_select": "work",
                        "dtype": "int32",
                        "region_bytes": ATTENTION_PARAMETER_BYTES,
                    },
                    "full_attention_parameter_bytes_ddr": {
                        "addr": attention_parameter_offset,
                        "space": "ddr",
                        "base_select": "work",
                        "dtype": "int8",
                        "region_bytes": ATTENTION_PARAMETER_BYTES,
                    },
                    "full_attention_output_parameters_ddr": {
                        "addr": attention_parameter_offset
                        + ATTENTION_PARAMETER_BYTES,
                        "space": "ddr",
                        "base_select": "work",
                        "dtype": "int32",
                        "region_bytes": 128,
                    },
                    "full_attention_output_parameter_bytes_ddr": {
                        "addr": attention_parameter_offset
                        + ATTENTION_PARAMETER_BYTES,
                        "space": "ddr",
                        "base_select": "work",
                        "dtype": "int8",
                        "region_bytes": 128,
                    },
                    "full_attention_score_requant_l1": {
                        "addr": ATTENTION_PARAMS_L1,
                        "space": "l1",
                        "dtype": "int32",
                        "region_bytes": 64,
                    },
                    "full_attention_softmax_l1": {
                        "addr": ATTENTION_PARAMS_L1 + 64,
                        "space": "l1",
                        "dtype": "int32",
                        "region_bytes": 64,
                    },
                    "full_attention_context_requant_l1": {
                        "addr": ATTENTION_PARAMS_L1 + 128,
                        "space": "l1",
                        "dtype": "int32",
                        "region_bytes": 64,
                    },
                    "full_attention_parameter_bytes_l1": {
                        "addr": ATTENTION_PARAMS_L1,
                        "space": "l1",
                        "dtype": "int8",
                        "region_bytes": ATTENTION_PARAMETER_BYTES,
                    },
                    "full_attention_kv_history_l1": {
                        "addr": ATTENTION_KV_HISTORY_L1,
                        "space": "l1",
                        "dtype": "int16",
                        "region_bytes": (position + 1) * 2 * KV_RECORD_BYTES,
                    },
                    "full_attention_accum_l1": {
                        "addr": ATTENTION_ACCUM_L1,
                        "space": "l1",
                        "dtype": "int32",
                        "region_bytes": QWEN25_QUERY_HEADS * 4 * 64,
                    },
                    "full_attention_q_panel_l1": {
                        "addr": ATTENTION_Q_PANEL_L1,
                        "space": "l1",
                        "dtype": "int16",
                        "region_bytes": QWEN25_HEAD_DIM * 8,
                    },
                    "full_attention_k_panel_l1": {
                        "addr": ATTENTION_K_PANEL_L1,
                        "space": "l1",
                        "dtype": "int16",
                        "region_bytes": QWEN25_HEAD_DIM * 32,
                    },
                    "full_attention_k_panel_alt_l1": {
                        "addr": ATTENTION_PROBABILITY_PANEL_L1,
                        "space": "l1",
                        "dtype": "int16",
                        "region_bytes": QWEN25_HEAD_DIM * 32,
                    },
                    "full_attention_matrix_c_l1": {
                        "addr": ATTENTION_MATRIX_C_L1,
                        "space": "l1",
                        "dtype": "int32",
                        "region_bytes": 64,
                    },
                    "full_attention_matrix_c_alt_l1": {
                        "addr": ATTENTION_MATRIX_C_L1 + 64,
                        "space": "l1",
                        "dtype": "int32",
                        "region_bytes": 64,
                    },
                    "full_attention_scores_l1": {
                        "addr": ATTENTION_SCORE_L1,
                        "space": "l1",
                        "dtype": "int16",
                        "region_bytes": QWEN25_QUERY_HEADS
                        * ATTENTION_SCORE_STRIDE_BYTES,
                    },
                    "full_attention_probabilities_l1": {
                        "addr": ATTENTION_PROBABILITY_L1,
                        "space": "l1",
                        "dtype": "int16",
                        "region_bytes": QWEN25_QUERY_HEADS
                        * ATTENTION_SCORE_STRIDE_BYTES,
                    },
                    # The two 2-KiB buffers turn a contiguous <=16-token
                    # history tile into DIRECT_GEMM's [K][N] int16 B panel.
                    # They are live only before Softmax, so they reuse the
                    # former probability-panel arena below the O-proj buffer.
                    "full_attention_history_stage_l1": {
                        "addr": ATTENTION_PROBABILITY_PANEL_L1,
                        "space": "l1",
                        "dtype": "int16",
                        "region_bytes": 16 * QWEN25_HEAD_DIM * 2,
                    },
                    "full_attention_history_transpose_l1": {
                        "addr": ATTENTION_PROBABILITY_PANEL_L1
                        + 16 * QWEN25_HEAD_DIM * 2,
                        "space": "l1",
                        "dtype": "int16",
                        "region_bytes": 16 * QWEN25_HEAD_DIM * 2,
                    },
                    "full_attention_context_l1": {
                        "addr": ATTENTION_CONTEXT_L1,
                        "space": "l1",
                        "dtype": "int8",
                        "region_bytes": QWEN25_HIDDEN,
                    },
                    "full_o_proj_int8_l1": {
                        "addr": o_requant_l1,
                        "space": "l1",
                        "dtype": "int16" if wide_residual else "int8",
                        "region_bytes": QWEN25_HIDDEN * (2 if wide_residual else 1),
                    },
                    "full_o_proj_requant_params_l1": {
                        "addr": O_PROJ_REQUANT_PARAMS_L1,
                        "space": "l1",
                        "dtype": "int32",
                        "region_bytes": 64,
                    },
                    "full_attention_output_parameter_bytes_l1": {
                        "addr": O_PROJ_REQUANT_PARAMS_L1,
                        "space": "l1",
                        "dtype": "int8",
                        "region_bytes": 128,
                    },
                    "full_attention_residual_params_l1": {
                        "addr": ATTENTION_RESIDUAL_PARAMS_L1,
                        "space": "l1",
                        "dtype": "int32",
                        "region_bytes": 64,
                    },
                    "full_post_attention_residual_l1": {
                        "addr": POST_ATTENTION_RESIDUAL_L1,
                        "space": "l1",
                        "dtype": "int16" if wide_residual else "int8",
                        "region_bytes": QWEN25_HIDDEN * (2 if wide_residual else 1),
                    },
                    "full_o_proj_packed_l1": {
                        "addr": O_PROJ_PACKED_L1,
                        "space": "l1",
                        "dtype": "int16",
                        "region_bytes": QWEN25_HIDDEN * 2,
                    },
                }
            )
            if ffn_documents:
                tensors.update(
                    {
                        "full_layer0_post_norm_constants_ddr": {
                            "addr": ffn_parameter_offset,
                            "space": "ddr",
                            "base_select": "work",
                            "dtype": "int16" if wide_residual else "int8",
                            "region_bytes": QWEN25_HIDDEN * (2 if wide_residual else 1)
                            + NORM_PARAMETER_BYTES * (2 if wide_residual else 1),
                        },
                        "full_layer0_post_norm_constant_bytes_ddr": {
                            "addr": ffn_parameter_offset,
                            "space": "ddr",
                            "base_select": "work",
                            "dtype": "int8",
                            "region_bytes": QWEN25_HIDDEN * (2 if wide_residual else 1)
                            + NORM_PARAMETER_BYTES * (2 if wide_residual else 1),
                        },
                        "full_layer0_ffn_parameters_ddr": {
                            "addr": ffn_parameter_offset
                            + QWEN25_HIDDEN * (2 if wide_residual else 1)
                            + NORM_PARAMETER_BYTES * (2 if wide_residual else 1),
                            "space": "ddr",
                            "base_select": "work",
                            "dtype": "int32",
                            "region_bytes": FFN_PARAMETER_BYTES,
                        },
                        "full_layer0_ffn_parameter_bytes_ddr": {
                            "addr": ffn_parameter_offset
                            + QWEN25_HIDDEN * (2 if wide_residual else 1)
                            + NORM_PARAMETER_BYTES * (2 if wide_residual else 1),
                            "space": "ddr",
                            "base_select": "work",
                            "dtype": "int8",
                            "region_bytes": FFN_PARAMETER_BYTES,
                        },
                        "full_layer0_post_norm_gamma_l1": {
                            "addr": POST_NORM_GAMMA_L1,
                            "space": "l1",
                            "dtype": "int16" if wide_residual else "int8",
                            "region_bytes": QWEN25_HIDDEN * (2 if wide_residual else 1) + 64,
                        },
                        "full_layer0_post_norm_constant_bytes_l1": {
                            "addr": POST_NORM_GAMMA_L1,
                            "space": "l1",
                            "dtype": "int8",
                            "region_bytes": QWEN25_HIDDEN * (2 if wide_residual else 1)
                            + NORM_PARAMETER_BYTES * (2 if wide_residual else 1),
                        },
                        "full_layer0_post_norm_params_l1": {
                            "addr": post_norm_params_l1,
                            "space": "l1",
                            "dtype": "int32",
                            "region_bytes": 64,
                        },
                        "full_layer0_post_norm_requant_params_l1": {
                            "addr": POST_NORM_REQUANT_PARAMS_L1,
                            "space": "l1",
                            "dtype": "int32",
                            "region_bytes": 64,
                        },
                        "full_layer0_post_norm_int16_output_l1": {
                            "addr": POST_NORM_INT16_OUTPUT_L1,
                            "space": "l1",
                            "dtype": "int16",
                            "region_bytes": QWEN25_HIDDEN * 2,
                        },
                        "full_layer0_post_norm_output_l1": {
                            "addr": POST_NORM_OUTPUT_L1,
                            "space": "l1",
                            "dtype": "int8",
                            "region_bytes": QWEN25_HIDDEN,
                        },
                        "full_layer0_ffn_params_l1": {
                            "addr": ffn_params_l1,
                            "space": "l1",
                            "dtype": "int32",
                            "region_bytes": FFN_PARAMETER_BYTES,
                        },
                        "full_layer0_ffn_parameter_bytes_l1": {
                            "addr": ffn_params_l1,
                            "space": "l1",
                            "dtype": "int8",
                            "region_bytes": FFN_PARAMETER_BYTES,
                        },
                    }
                )
                for name, addr, dtype, size in (
                    ("gate_raw", GATE_RAW_L1, "int16", 4864 * 4),
                    ("up_raw", UP_RAW_L1, "int16", 4864 * 4),
                    ("gate_packed", GATE_PACKED_L1, "int16", 4864 * 2),
                    ("up_packed", UP_PACKED_L1, "int16", 4864 * 2),
                    ("gate_int8", GATE_INT8_L1, "int8", 4864),
                    ("up_int8", UP_INT8_L1, "int8", 4864),
                    ("silu_int8", SILU_INT8_L1, "int8", 4864),
                    ("product_int8", FFN_PRODUCT_INT8_L1, "int8", 4864),
                    ("down_raw", DOWN_RAW_L1, "int16", QWEN25_HIDDEN * 4),
                    ("down_packed", DOWN_PACKED_L1, "int16", QWEN25_HIDDEN * 2),
                    (
                        "down_int8", down_requant_l1,
                        "int16" if wide_residual else "int8",
                        QWEN25_HIDDEN * (2 if wide_residual else 1),
                    ),
                    (
                        "output", LAYER0_OUTPUT_L1,
                        "int16" if wide_residual else "int8",
                        QWEN25_HIDDEN * (2 if wide_residual else 1),
                    ),
                ):
                    tensors[f"full_layer0_{name}_l1"] = {
                        "addr": addr,
                        "space": "l1",
                        "dtype": dtype,
                        "region_bytes": size,
                    }
    operations: list[dict[str, Any]] = []

    def append(
        name: str,
        engine: str,
        opcode: str,
        fields: dict[str, Any],
        *,
        ordered: bool = True,
    ) -> None:
        operation: dict[str, Any] = {
            "name": name,
            "engine": engine,
            "opcode": opcode,
            "fields": fields,
            # These control/Complex glue operations form a deliberately
            # serial vertical slice.  ``ordered`` makes the scheduler drain
            # every older task before admitting the operation and avoids
            # consuming one permanent event ID per step in a long static
            # program.  The large GEMM documents retain their own bounded
            # dependency graph and can still overlap DMA with Matrix work.
            "flags": {"ordered": True} if ordered else {},
        }
        operations.append(operation)

    append(
        "full.embedding.gather",
        "dma",
        "GATHER_ND",
        {
            "common": {
                "src0": "full_embedding_ddr",
                "aux0": "full_token_index",
                "dst": "full_embedding_int8_l1" if wide_residual else "full_embedding_l1",
            },
            "dma": {"block_count": 1, "block_bytes": QWEN25_HIDDEN},
        },
    )
    append(
        "full.layer0.input_norm.parameters",
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": "full_norm_parameter_bytes_ddr",
                "dst": "full_norm_parameter_bytes_l1",
            },
            "dma": {
                "shape": [QWEN25_HIDDEN * (2 if wide_residual else 1)
                          + NORM_PARAMETER_BYTES * (3 if wide_residual else 1)],
                "count": QWEN25_HIDDEN * (2 if wide_residual else 1)
                         + NORM_PARAMETER_BYTES * (3 if wide_residual else 1),
            },
        },
        ordered=False,
    )
    if wide_residual:
        for start in range(0, QWEN25_HIDDEN, 256):
            length = min(256, QWEN25_HIDDEN - start)
            append(
                f"full.embedding.requant.{start}",
                "complex", "REQUANTIZE",
                {
                    "common": {
                        "src0": {"addr": Q_PROJ_INPUT_L1 + start, "space": "l1", "dtype": "int8"},
                        "dst": {"addr": EMBEDDING_L1 + start * 2, "space": "l1", "dtype": "int16"},
                        "quant_params": "full_embedding_requant_params_l1",
                    },
                    "complex": {"rows": 1, "length": length},
                },
            )
    roles = ["reduce0_partial"] * 3 + ["reduce0_final"] + ["output_partial"] * 3 + ["output_final"]
    for phase, role in enumerate(roles):
        start = (phase % 4) * 256
        length = min(256, QWEN25_HIDDEN - start)
        append(
            f"full.layer0.input_norm.{phase}",
            "complex",
            "NORM",
            {
                "common": {
                    "src0": {"addr": EMBEDDING_L1 + start * (2 if wide_residual else 1), "space": "l1", "dtype": "int16" if wide_residual else "int8"},
                    "src1": {"addr": NORM_GAMMA_L1 + start * (2 if wide_residual else 1), "space": "l1", "dtype": "int16" if wide_residual else "int8"},
                    "dst": {
                        "addr": (
                            NORM_INT16_OUTPUT_L1 + start * 2
                            if wide_residual else Q_PROJ_INPUT_L1 + start
                        ),
                        "space": "l1",
                        "dtype": "int16" if wide_residual else "int8",
                    },
                    "quant_params": "full_norm_params_l1",
                },
                "complex": {"rows": 1, "length": length, "function": "rmsnorm", "slice_role": role},
            },
        )
    if wide_residual:
        for start in range(0, QWEN25_HIDDEN, 256):
            length = min(256, QWEN25_HIDDEN - start)
            append(
                f"full.layer0.input_norm.requant.{start}",
                "complex",
                "REQUANTIZE",
                {
                    "common": {
                        "src0": {
                            "addr": NORM_INT16_OUTPUT_L1 + start * 2,
                            "space": "l1",
                            "dtype": "int16",
                        },
                        "dst": {
                            "addr": Q_PROJ_INPUT_L1 + start,
                            "space": "l1",
                            "dtype": "int8",
                        },
                        "quant_params": "full_norm_output_requant_params_l1",
                    },
                    "complex": {"rows": 1, "length": length},
                },
            )

    projection_specs = (
        ("q_", "l0_q_proj_c0_896.activation_dma", 0, Q_PROJ_INPUT_L1),
        ("k_", "l0_k_proj_c0_128.activation_dma", K_PROJ_OUTPUT_L1 - Q_PROJ_OUTPUT_L1, Q_PROJ_INPUT_L1),
        ("v_", "l0_v_proj_c0_128.activation_dma", V_PROJ_OUTPUT_L1 - Q_PROJ_OUTPUT_L1, Q_PROJ_INPUT_L1),
        ("o_", "l0_o_proj_c0_896.activation_dma", O_PROJ_OUTPUT_L1 - Q_PROJ_OUTPUT_L1, ATTENTION_CONTEXT_L1),
    )
    terminal = operations[-1]["name"]
    initial_projection_count = 3 if o_projection is not None else len(documents)
    for document, segment, (prefix, activation_dma, output_delta, activation_addr) in zip(
        documents[:initial_projection_count],
        segments[:initial_projection_count],
        projection_specs[:initial_projection_count],
        strict=True,
    ):
        projection_tensors, projection_ops, removed = _prepare_projection(
            document,
            prefix=prefix,
            expected_activation_dma=activation_dma,
            output_delta=output_delta,
            weight_offset=int(segment["weight_image"]["offset"]),
            parameter_offset=int(segment["parameter_image"]["offset"]),
            activation_l1_addr=activation_addr,
        )
        collisions = set(tensors) & set(projection_tensors)
        if collisions:
            raise Qwen25VerticalSliceError(f"tensor collision: {sorted(collisions)}")
        tensors.update(projection_tensors)
        for operation in projection_ops:
            operation["depends_on"] = [
                terminal if value == removed else value
                for value in operation.get("depends_on", [])
            ]
            operations.append(operation)
        terminal = operations[-1]["name"]

    qkv = len(documents) >= 3
    coverage = ["embedding_lookup", "layer_0_input_rmsnorm", "layer_0_q_proj"]
    if qkv:
        coverage.extend(["layer_0_k_proj", "layer_0_v_proj"])

    if position is not None:
        if not qkv:
            raise Qwen25VerticalSliceError("RoPE/KV scatter requires Q/K/V projections")
        append(
            "full.layer0.rope_and_kv_indices.parameters",
            "dma",
            "COPY_1D",
            {
                "common": {
                    "src0": "full_rope_index_constants_ddr",
                    "dst": "full_rope_index_constants_l1",
                },
                "dma": {"shape": [136], "count": 136},
            },
        )
        for name, source, destination, segments_count in (
            ("q", Q_PROJ_OUTPUT_L1, Q_PACKED_L1, 56),
            ("k", K_PROJ_OUTPUT_L1, K_PACKED_L1, 8),
            ("v", V_PROJ_OUTPUT_L1, V_PACKED_L1, 8),
        ):
            append(
                f"full.layer0.{name}_compact_c_pack",
                "dma",
                "PACK",
                {
                    "common": {
                        "src0": {"addr": source, "space": "l1", "dtype": "int16"},
                        "dst": {"addr": destination, "space": "l1", "dtype": "int16"},
                    },
                    "dma": {
                        "segment_count": segments_count,
                        "segment_bytes": 32,
                        "segment_stride": 64,
                    },
                },
            )
        for name, source, destination, heads in (
            ("q", Q_PACKED_L1, Q_ROPE_L1, 14),
            ("k", K_PACKED_L1, K_ROPE_L1, QWEN25_KV_HEADS),
        ):
            for head in range(heads):
                append(
                    f"full.layer0.{name}_rope.head{head}",
                    "complex",
                    "ROPE",
                    {
                        "common": {
                            "src0": {
                                "addr": source + head * QWEN25_HEAD_DIM * 2,
                                "space": "l1",
                                "dtype": "int16",
                            },
                            "src1": "full_rope_coeff_l1",
                            "dst": {
                                "addr": destination + head * QWEN25_HEAD_DIM * 2,
                                "space": "l1",
                                "dtype": "int16",
                            },
                        },
                        "complex": {"rows": 1, "length": QWEN25_HEAD_DIM},
                    },
                )
        append(
            "full.layer0.kv_ring_scatter",
            "dma",
            "SCATTER_ND",
            {
                "common": {
                    "src0": "full_k_rope_l1",
                    "aux0": "full_kv_indices_l1",
                    "dst": "full_kv_ring_ddr",
                },
                "dma": {"block_count": 2, "block_bytes": KV_RECORD_BYTES},
            },
        )
        coverage.extend(
            ["layer_0_q_rope", "layer_0_k_rope", "layer_0_kv_ring_update"]
        )
        if position is not None and o_projection is not None:
            context_length = position + 1
            if context_length > ATTENTION_SCORE_STRIDE_BYTES // 2:
                raise Qwen25VerticalSliceError(
                    "first streaming Attention schedule supports at most 32 tokens"
                )
            if (
                ATTENTION_KV_HISTORY_L1 + context_length * 2 * KV_RECORD_BYTES
                > L1_BYTES
            ):
                raise Qwen25VerticalSliceError(
                    "streaming Attention KV history exceeds the 1 MiB L1BUF"
                )
            append(
                "full.layer0.attention.parameters",
                "dma",
                "COPY_1D",
                {
                    "common": {
                        "src0": "full_attention_parameter_bytes_ddr",
                        "dst": "full_attention_parameter_bytes_l1",
                    },
                    "dma": {
                        "shape": [ATTENTION_PARAMETER_BYTES],
                        "count": ATTENTION_PARAMETER_BYTES,
                    },
                },
            )
            query_heads_per_kv_head = QWEN25_QUERY_HEADS // QWEN25_KV_HEADS
            # The layer-major ring makes all resident K/V records for this
            # decoder layer token-contiguous.  Fetch them in one DMA command
            # instead of the former 24 * context indexed transactions.  The
            # compiler still emits SCATTER_ND for the current K/V pair, so no
            # new hardware addressing mode or CPU-side copy is introduced.
            history_dma = kv_history_dma_plan(position, kv_capacity, layer=kv_layer)
            # The current score buffer covers 32 tokens, which is below the
            # 128-token resident limit.  Keep the long-context plan explicit
            # so the future MQR4 streaming composer cannot silently create an
            # L1-overflowing one-shot DMA.
            if len(history_dma) != 1 or history_dma[0][0] != "resident":
                raise Qwen25VerticalSliceError(
                    "long-context KV DMA requires the tiled MQR4 attention composer"
                )
            _history_phase, history_ddr_offset, history_bytes = history_dma[0]
            # A long-context layer-major KV ring can cross the 16 MiB AREF
            # window.  Keep the short position-specialized form inline for
            # compatibility, but expose larger offsets as a compiler-owned
            # KV tensor so the full-token composer can reduce the address and
            # emit the matching SET_KV_WINDOW barrier.  Leaving this as an
            # absolute inline AREF makes 32K exports fail before assembly.
            history_source: Any
            if history_ddr_offset >= GADDR_WINDOW_BYTES:
                history_ring_name = "full_kv_ring_ddr_history"
                tensors[history_ring_name] = {
                    "addr": history_ddr_offset % GADDR_WINDOW_BYTES,
                    "space": "ddr",
                    "base_select": "output",
                    "dtype": "int8",
                    "region_bytes": history_bytes,
                    "kv_layer_offset": history_ddr_offset,
                }
                history_source = history_ring_name
            else:
                history_source = {
                    "addr": history_ddr_offset,
                    "space": "ddr",
                    "base_select": "output",
                    "dtype": "int8",
                    "region_bytes": history_bytes,
                }
            append(
                "full.layer0.attention.kv_history.copy",
                "dma",
                "COPY_1D",
                {
                    "common": {
                        "src0": history_source,
                        "dst": {
                            "addr": ATTENTION_KV_HISTORY_L1,
                            "space": "l1", "dtype": "int8",
                            "region_bytes": history_bytes,
                        },
                    },
                    "dma": {
                        "shape": [history_bytes],
                        "count": history_bytes,
                    },
                },
            )
            # Batch the history dimension in native 16-column Direct panels.
            # Before this schedule, every QK scalar and every PV vector issued
            # a separate DIRECT_GEMM for each history token.  The panel ABI is
            # already able to express N,K up to 16: rows are collected into a
            # contiguous stage, transposed for QK, then split into the 32-byte
            # B-panel row stride.  One matrix command now handles a complete
            # history tile while preserving the old int32 accumulation order.
            history_tiles = [
                (start, min(16, context_length - start))
                for start in range(0, context_length, 16)
            ]
            history_stage = ATTENTION_PROBABILITY_PANEL_L1
            history_transpose = history_stage + 16 * QWEN25_HEAD_DIM * 2

            # The Direct A panel is shared storage, so each Q row is packed
            # immediately before its GEMM.  It remains independent of DDR and
            # costs one local DMA per (query-head, history-tile).

            # Each GQA KV head owns seven query heads.  A K tile is fetched
            # from the resident history once, transformed to [K][N], then
            # reused by all seven Q rows.
            for tile_index, (history_start, history_count) in enumerate(history_tiles):
                for kv_head in range(QWEN25_KV_HEADS):
                    panel_is_dense = history_count == 16
                    fuse_dense_tile = panel_is_dense and fuse_strided_kv_transpose
                    if not fuse_dense_tile:
                        append(
                            f"full.layer0.attention.qk.t{tile_index}.kv{kv_head}.stage",
                            "dma", "PACK",
                            {
                                "common": {
                                    "src0": {
                                        "addr": ATTENTION_KV_HISTORY_L1
                                        + history_start * 2 * KV_RECORD_BYTES
                                        + kv_head * QWEN25_HEAD_DIM * 2,
                                        "space": "l1", "dtype": "int16",
                                    },
                                    "dst": "full_attention_history_stage_l1",
                                },
                                "dma": {
                                    "segment_count": history_count,
                                    "segment_bytes": QWEN25_HEAD_DIM * 2,
                                    "segment_stride": 2 * KV_RECORD_BYTES,
                                },
                            },
                        )
                    append(
                        f"full.layer0.attention.qk.t{tile_index}.kv{kv_head}.transpose",
                        "dma", "TRANSPOSE_2D",
                        {
                            "common": {
                                "src0": (
                                    {
                                        "addr": ATTENTION_KV_HISTORY_L1
                                        + history_start * 2 * KV_RECORD_BYTES
                                        + kv_head * QWEN25_HEAD_DIM * 2,
                                        "space": "l1", "dtype": "int16",
                                    }
                                    if fuse_dense_tile
                                    else "full_attention_history_stage_l1"
                                ),
                                # A 16-token transpose has a native 32-byte
                                # destination row stride, matching the Direct
                                # B panel.  Avoid writing and rereading a
                                # temporary panel through SPLIT.
                                "dst": (
                                    "full_attention_k_panel_l1"
                                    if panel_is_dense
                                    else "full_attention_history_transpose_l1"
                                ),
                            },
                            "dma": {
                                "shape": [history_count, QWEN25_HEAD_DIM],
                                **({"src_stride_bytes": 2 * KV_RECORD_BYTES}
                                   if fuse_dense_tile else {}),
                            },
                        },
                    )
                    if not panel_is_dense:
                        append(
                            f"full.layer0.attention.qk.t{tile_index}.kv{kv_head}.b_panel",
                            "dma", "SPLIT",
                            {
                                "common": {
                                    "src0": "full_attention_history_transpose_l1",
                                    "dst": "full_attention_k_panel_l1",
                                },
                                "dma": {
                                    "segment_count": QWEN25_HEAD_DIM,
                                    "segment_bytes": history_count * 2,
                                    "segment_stride": 32,
                                },
                            },
                        )
                    for subhead in range(query_heads_per_kv_head):
                        query_head = kv_head * query_heads_per_kv_head + subhead
                        append(
                            f"full.layer0.attention.qk.t{tile_index}.q{query_head}_panel",
                            "dma", "SPLIT",
                            {
                                "common": {
                                    "src0": {
                                        "addr": Q_ROPE_L1
                                        + query_head * QWEN25_HEAD_DIM * 2,
                                        "space": "l1", "dtype": "int16",
                                    },
                                    "dst": "full_attention_q_panel_l1",
                                },
                                "dma": {
                                    "segment_count": QWEN25_HEAD_DIM,
                                    "segment_bytes": 2, "segment_stride": 8,
                                },
                            },
                        )
                        append(
                            f"full.layer0.attention.qk.t{tile_index}.q{query_head}",
                            "matrix", "DIRECT_GEMM",
                            {
                                "common": {
                                    "src0": "full_attention_q_panel_l1",
                                    "src1": "full_attention_k_panel_l1",
                                    "dst": "full_attention_matrix_c_l1",
                                },
                                "matrix": {
                                    "m": 1, "n": history_count, "k": QWEN25_HEAD_DIM,
                                    "requant_shift": 0, "accumulate_c": False,
                                    "compact_a": True, "compact_c": True,
                                    "final_output": True, "overflow_mode": "saturate",
                                },
                            },
                        )
                        append(
                            f"full.layer0.attention.score_requant.t{tile_index}.q{query_head}",
                            "complex", "REQUANTIZE",
                            {
                                "common": {
                                    "src0": "full_attention_matrix_c_l1",
                                    "dst": {
                                        "addr": ATTENTION_SCORE_L1
                                        + query_head * ATTENTION_SCORE_STRIDE_BYTES
                                        + history_start * 2,
                                        "space": "l1", "dtype": "int16",
                                    },
                                    "quant_params": "full_attention_score_requant_l1",
                                },
                                "complex": {"rows": 1, "length": history_count},
                            },
                        )

            for query_head in range(QWEN25_QUERY_HEADS):
                append(
                    f"full.layer0.attention.softmax.head{query_head}",
                    "complex",
                    "SOFTMAX",
                    {
                        "common": {
                            "src0": {
                                "addr": ATTENTION_SCORE_L1
                                + query_head * ATTENTION_SCORE_STRIDE_BYTES,
                                "space": "l1", "dtype": "int16",
                            },
                            "dst": {
                                "addr": ATTENTION_PROBABILITY_L1
                                + query_head * ATTENTION_SCORE_STRIDE_BYTES,
                                "space": "l1", "dtype": "int16",
                            },
                            "quant_params": "full_attention_softmax_l1",
                        },
                        "complex": {
                            "rows": 1, "length": context_length,
                            "valid_length": context_length,
                            "function": "softmax", "mask_mode": "none",
                        },
                    },
                )

            # PV consumes the same <=16-token tiles.  The V tile is already
            # [K][16], so it only needs a PACK into the Direct B panel; each
            # query probability row is split into its compact A panel.
            for tile_index, (history_start, history_count) in enumerate(history_tiles):
                for query_head in range(QWEN25_QUERY_HEADS):
                    append(
                        f"full.layer0.attention.pv.t{tile_index}.q{query_head}_a_panel",
                        "dma", "SPLIT",
                        {
                            "common": {
                                "src0": {
                                    "addr": ATTENTION_PROBABILITY_L1
                                    + query_head * ATTENTION_SCORE_STRIDE_BYTES
                                    + history_start * 2,
                                    "space": "l1", "dtype": "int16",
                                },
                                "dst": {
                                    "addr": ATTENTION_PROBABILITY_PANEL_L1
                                    + query_head * 128,
                                    "space": "l1", "dtype": "int16",
                                },
                            },
                            "dma": {
                                "segment_count": history_count,
                                "segment_bytes": 2, "segment_stride": 8,
                            },
                        },
                    )
                for kv_head in range(QWEN25_KV_HEADS):
                    for output_start in range(0, QWEN25_HEAD_DIM, 16):
                        append(
                            f"full.layer0.attention.pv.t{tile_index}.kv{kv_head}.c{output_start}_b_panel",
                            "dma", "PACK",
                            {
                                "common": {
                                    "src0": {
                                        "addr": ATTENTION_KV_HISTORY_L1
                                        + history_start * 2 * KV_RECORD_BYTES
                                        + KV_RECORD_BYTES
                                        + kv_head * QWEN25_HEAD_DIM * 2 + output_start * 2,
                                        "space": "l1", "dtype": "int16",
                                    },
                                    "dst": "full_attention_k_panel_l1",
                                },
                                "dma": {
                                    "segment_count": history_count,
                                    "segment_bytes": 32,
                                    "segment_stride": 2 * KV_RECORD_BYTES,
                                },
                            },
                        )
                        for subhead in range(query_heads_per_kv_head):
                            query_head = kv_head * query_heads_per_kv_head + subhead
                            accumulator = ATTENTION_ACCUM_L1 + (
                                query_head * 4 + output_start // 16
                            ) * 64
                            append(
                                f"full.layer0.attention.pv.t{tile_index}.head{query_head}.c{output_start}",
                                "matrix", "DIRECT_GEMM",
                                {
                                    "common": {
                                        "src0": {
                                            "addr": ATTENTION_PROBABILITY_PANEL_L1
                                            + query_head * 128,
                                            "space": "l1", "dtype": "int16",
                                        },
                                        "src1": "full_attention_k_panel_l1",
                                        "dst": {
                                            "addr": accumulator,
                                            "space": "l1", "dtype": "int32",
                                        },
                                    },
                                    "matrix": {
                                        "m": 1, "n": 16, "k": history_count,
                                        "requant_shift": 0,
                                        "accumulate_c": tile_index != 0,
                                        "compact_a": True, "compact_c": True,
                                        "final_output": True, "overflow_mode": "saturate",
                                    },
                                },
                            )
            for query_head in range(QWEN25_QUERY_HEADS):
                for output_start in range(0, QWEN25_HEAD_DIM, 16):
                    accumulator = ATTENTION_ACCUM_L1 + (
                        query_head * 4 + output_start // 16
                    ) * 64
                    append(
                        f"full.layer0.attention.context_requant.head{query_head}.c{output_start}",
                        "complex",
                        "REQUANTIZE",
                        {
                            "common": {
                                "src0": {"addr": accumulator, "space": "l1", "dtype": "int32"},
                                "dst": {
                                    "addr": ATTENTION_CONTEXT_L1
                                    + query_head * QWEN25_HEAD_DIM + output_start,
                                    "space": "l1", "dtype": "int8",
                                },
                                "quant_params": "full_attention_context_requant_l1",
                            },
                            "complex": {"rows": 1, "length": 16},
                        },
                    )
            coverage.extend(
                ["layer_0_attention_qk", "layer_0_attention_softmax", "layer_0_attention_pv"]
            )
            if o_projection is not None:
                o_segment = segments[3]
                o_tensors, o_ops, _removed = _prepare_projection(
                    o_projection,
                    prefix="o_",
                    expected_activation_dma="l0_o_proj_c0_896.activation_dma",
                    output_delta=O_PROJ_OUTPUT_L1 - Q_PROJ_OUTPUT_L1,
                    weight_offset=int(o_segment["weight_image"]["offset"]),
                    parameter_offset=int(o_segment["parameter_image"]["offset"]),
                    activation_l1_addr=ATTENTION_CONTEXT_L1,
                )
                collisions = set(tensors) & set(o_tensors)
                if collisions:
                    raise Qwen25VerticalSliceError(
                        f"o_proj tensor collision: {sorted(collisions)}"
                    )
                tensors.update(o_tensors)
                for operation in o_ops:
                    # The current wire format has 256 public Event IDs and
                    # the assembler does not recycle automatically allocated
                    # dependency events inside one document.  Q/K/V already
                    # consume that budget.  Keep this functional vertical
                    # slice deterministic by serializing the fourth real AWQ
                    # document; later full-graph scheduling can window and
                    # explicitly rearm its original dependency graph.
                    if serialize_extra_projections:
                        operation.pop("depends_on", None)
                        operation["flags"] = {"ordered": True}
                    else:
                        _drop_removed_dependency(operation, _removed)
                    operations.append(operation)
                append(
                    "full.layer0.attention.output_parameters",
                    "dma",
                    "COPY_1D",
                    {
                        "common": {
                            "src0": "full_attention_output_parameter_bytes_ddr",
                            "dst": "full_attention_output_parameter_bytes_l1",
                        },
                        "dma": {"shape": [128], "count": 128},
                    },
                    ordered=False,
                )
                append(
                    "full.layer0.attention.o_proj_pack",
                    "dma",
                    "PACK",
                    {
                        "common": {
                            "src0": {
                                "addr": O_PROJ_OUTPUT_L1,
                                "space": "l1",
                                "dtype": "int16",
                            },
                            "dst": "full_o_proj_packed_l1",
                        },
                        "dma": {
                            "segment_count": QWEN25_HIDDEN // 16,
                            "segment_bytes": 32,
                            "segment_stride": 64,
                        },
                    },
                )
                for start in range(0, QWEN25_HIDDEN, 256):
                    length = min(256, QWEN25_HIDDEN - start)
                    append(
                        f"full.layer0.attention.o_proj_requant.{start}",
                        "complex",
                        "REQUANTIZE",
                        {
                            "common": {
                                "src0": {
                                    "addr": O_PROJ_PACKED_L1 + start * 2,
                                    "space": "l1",
                                    "dtype": "int16",
                                },
                                "dst": {
                                    "addr": o_requant_l1 + start * (2 if wide_residual else 1),
                                    "space": "l1",
                                    "dtype": "int16" if wide_residual else "int8",
                                },
                                "quant_params": "full_o_proj_requant_params_l1",
                            },
                            "complex": {
                                "rows": 1,
                                "length": length,
                            },
                        },
                    )
                for start in range(0, QWEN25_HIDDEN, 256):
                    length = min(256, QWEN25_HIDDEN - start)
                    append(
                        f"full.layer0.attention.residual.{start}",
                        "complex",
                        "ADD_RESCALE",
                        {
                            "common": {
                                "src0": {
                                    "addr": EMBEDDING_L1 + start * (2 if wide_residual else 1),
                                    "space": "l1",
                                    "dtype": "int16" if wide_residual else "int8",
                                },
                                "src1": {
                                    "addr": o_requant_l1 + start * (2 if wide_residual else 1),
                                    "space": "l1",
                                    "dtype": "int16" if wide_residual else "int8",
                                },
                                "dst": {
                                    "addr": POST_ATTENTION_RESIDUAL_L1 + start * (2 if wide_residual else 1),
                                    "space": "l1",
                                    "dtype": "int16" if wide_residual else "int8",
                                },
                                "quant_params": "full_attention_residual_params_l1",
                            },
                            "complex": {"rows": 1, "length": length},
                        },
                    )
                coverage.extend(
                    ["layer_0_attention_o_proj", "layer_0_attention_residual"]
                )
                if ffn_documents:
                    append(
                        "full.layer0.post_attention_norm.constants",
                        "dma",
                        "COPY_1D",
                        {
                            "common": {
                                "src0": "full_layer0_post_norm_constant_bytes_ddr",
                                "dst": "full_layer0_post_norm_constant_bytes_l1",
                            },
                            "dma": {
                                "shape": [QWEN25_HIDDEN * (2 if wide_residual else 1)
                                          + NORM_PARAMETER_BYTES * (2 if wide_residual else 1)],
                                "count": QWEN25_HIDDEN * (2 if wide_residual else 1)
                                         + NORM_PARAMETER_BYTES * (2 if wide_residual else 1),
                            },
                        },
                        ordered=False,
                    )
                    append(
                        "full.layer0.ffn.parameters",
                        "dma",
                        "COPY_1D",
                        {
                            "common": {
                                "src0": "full_layer0_ffn_parameter_bytes_ddr",
                                "dst": "full_layer0_ffn_parameter_bytes_l1",
                            },
                            "dma": {
                                "shape": [FFN_PARAMETER_BYTES],
                                "count": FFN_PARAMETER_BYTES,
                            },
                        },
                        ordered=False,
                    )
                    roles = (
                        ["reduce0_partial"] * 3
                        + ["reduce0_final"]
                        + ["output_partial"] * 3
                        + ["output_final"]
                    )
                    for phase, role in enumerate(roles):
                        start = (phase % 4) * 256
                        length = min(256, QWEN25_HIDDEN - start)
                        append(
                            f"full.layer0.post_attention_norm.{phase}",
                            "complex",
                            "NORM",
                            {
                                "common": {
                                    "src0": {
                                        "addr": POST_ATTENTION_RESIDUAL_L1
                                        + start * (2 if wide_residual else 1),
                                        "space": "l1",
                                        "dtype": "int16" if wide_residual else "int8",
                                    },
                                    "src1": {
                                        "addr": POST_NORM_GAMMA_L1
                                        + start * (2 if wide_residual else 1),
                                        "space": "l1",
                                        "dtype": "int16" if wide_residual else "int8",
                                    },
                                    "dst": {
                                        "addr": (
                                            POST_NORM_INT16_OUTPUT_L1 + start * 2
                                            if wide_residual else POST_NORM_OUTPUT_L1 + start
                                        ),
                                        "space": "l1",
                                        "dtype": "int16" if wide_residual else "int8",
                                    },
                                    "quant_params": "full_layer0_post_norm_params_l1",
                                },
                                "complex": {
                                    "rows": 1,
                                    "length": length,
                                    "function": "rmsnorm",
                                    "slice_role": role,
                                },
                            },
                        )

                    if wide_residual:
                        for start in range(0, QWEN25_HIDDEN, 256):
                            length = min(256, QWEN25_HIDDEN - start)
                            append(
                                f"full.layer0.post_attention_norm.requant.{start}",
                                "complex",
                                "REQUANTIZE",
                                {
                                    "common": {
                                        "src0": {
                                            "addr": POST_NORM_INT16_OUTPUT_L1 + start * 2,
                                            "space": "l1",
                                            "dtype": "int16",
                                        },
                                        "dst": {
                                            "addr": POST_NORM_OUTPUT_L1 + start,
                                            "space": "l1",
                                            "dtype": "int8",
                                        },
                                        "quant_params": "full_layer0_post_norm_requant_params_l1",
                                    },
                                    "complex": {"rows": 1, "length": length},
                                },
                            )

                    gate_count, up_count, down_count = ffn_counts
                    ffn_specs: list[tuple[str, str | None, int, int]] = []
                    document_offset = 0
                    for label, count, output_addr in (
                        ("gate", gate_count, GATE_RAW_L1),
                        ("up", up_count, UP_RAW_L1),
                    ):
                        first_name = str(
                            ffn_documents[document_offset]["operations"][0]["name"]
                        )
                        ffn_specs.extend(
                            (
                                f"{label}{index}_",
                                first_name if index == 0 else None,
                                POST_NORM_OUTPUT_L1,
                                output_addr,
                            )
                            for index in range(count)
                        )
                        document_offset += count
                    for local_index, spec in enumerate(ffn_specs):
                        prefix, activation_dma, activation_addr, output_addr = spec
                        segment = segments[4 + local_index]
                        segment_tensors, segment_ops, _removed = _prepare_projection(
                            ffn_documents[local_index],
                            prefix=prefix,
                            expected_activation_dma=activation_dma,
                            output_delta=(
                                output_addr
                                + (int(segment["columns"][0]) // 16) * 64
                                - Q_PROJ_OUTPUT_L1
                            ),
                            weight_offset=int(segment["weight_image"]["offset"]),
                            parameter_offset=int(segment["parameter_image"]["offset"]),
                            activation_l1_addr=activation_addr,
                        )
                        collisions = set(tensors) & set(segment_tensors)
                        if collisions:
                            raise Qwen25VerticalSliceError(
                                f"FFN tensor collision: {sorted(collisions)}"
                            )
                        tensors.update(segment_tensors)
                        for operation in segment_ops:
                            if serialize_extra_projections:
                                operation.pop("depends_on", None)
                                operation["flags"] = {"ordered": True}
                            else:
                                _drop_removed_dependency(operation, _removed)
                            operations.append(operation)

                    for name, raw_addr, packed_addr in (
                        ("gate", GATE_RAW_L1, GATE_PACKED_L1),
                        ("up", UP_RAW_L1, UP_PACKED_L1),
                    ):
                        for segment_start in range(0, 4864 // 16, 64):
                            segment_count = min(64, 4864 // 16 - segment_start)
                            append(
                                f"full.layer0.ffn.{name}_pack.{segment_start}",
                                "dma",
                                "PACK",
                                {
                                    "common": {
                                        "src0": {
                                            "addr": raw_addr + segment_start * 64,
                                            "space": "l1",
                                            "dtype": "int16",
                                        },
                                        "dst": {
                                            "addr": packed_addr + segment_start * 32,
                                            "space": "l1",
                                            "dtype": "int16",
                                        },
                                    },
                                    "dma": {
                                        "segment_count": segment_count,
                                        "segment_bytes": 32,
                                        "segment_stride": 64,
                                    },
                                },
                            )

                    def ffn_param(index: int) -> dict[str, Any]:
                        return {
                            "addr": ffn_params_l1 + index * 64,
                            "space": "l1",
                            "dtype": "int32",
                        }

                    for start in range(0, 4864, 256):
                        length = min(256, 4864 - start)
                        for name, source, destination, parameter_index in (
                            ("gate", GATE_PACKED_L1, GATE_INT8_L1, 0),
                            ("up", UP_PACKED_L1, UP_INT8_L1, 1),
                        ):
                            append(
                                f"full.layer0.ffn.{name}_requant.{start}",
                                "complex",
                                "REQUANTIZE",
                                {
                                    "common": {
                                        "src0": {
                                            "addr": source + start * 2,
                                            "space": "l1",
                                            "dtype": "int16",
                                        },
                                        "dst": {
                                            "addr": destination + start,
                                            "space": "l1",
                                            "dtype": "int8",
                                        },
                                        "quant_params": ffn_param(parameter_index),
                                    },
                                    "complex": {"rows": 1, "length": length},
                                },
                            )
                        append(
                            f"full.layer0.ffn.silu.{start}",
                            "complex",
                            "ACT",
                            {
                                "common": {
                                    "src0": {
                                        "addr": GATE_INT8_L1 + start,
                                        "space": "l1",
                                        "dtype": "int8",
                                    },
                                    "dst": {
                                        "addr": SILU_INT8_L1 + start,
                                        "space": "l1",
                                        "dtype": "int8",
                                    },
                                    "quant_params": ffn_param(2),
                                },
                                "complex": {
                                    "rows": 1,
                                    "length": length,
                                    # QLT1 contents change with every decoder
                                    # layer even though the compiler reuses the
                                    # same L1 parameter address.  Route the first
                                    # tile through the compatible controller so
                                    # it validates the record and reloads the
                                    # layer's static LUT; the remaining tiles
                                    # consume that table through the 8-lane
                                    # stream datapath.
                                    "function": (
                                        "silu" if start == 0 else "silu_stream"
                                    ),
                                },
                            },
                        )
                        append(
                            f"full.layer0.ffn.swiglu.{start}",
                            "complex",
                            "MUL_RESCALE",
                            {
                                "common": {
                                    "src0": {
                                        "addr": SILU_INT8_L1 + start,
                                        "space": "l1",
                                        "dtype": "int8",
                                    },
                                    "src1": {
                                        "addr": UP_INT8_L1 + start,
                                        "space": "l1",
                                        "dtype": "int8",
                                    },
                                    "dst": {
                                        "addr": FFN_PRODUCT_INT8_L1 + start,
                                        "space": "l1",
                                        "dtype": "int8",
                                    },
                                    "quant_params": ffn_param(3),
                                },
                                "complex": {"rows": 1, "length": length},
                            },
                        )

                    down_offset = gate_count + up_count
                    down_activation_dma = str(
                        ffn_documents[down_offset]["operations"][0]["name"]
                    )
                    for down_index in range(down_count):
                        local_index = down_offset + down_index
                        segment = segments[4 + local_index]
                        activation_dma = down_activation_dma if down_index == 0 else None
                        segment_tensors, segment_ops, _removed = _prepare_projection(
                            ffn_documents[local_index],
                            prefix=f"down{down_index}_",
                            expected_activation_dma=activation_dma,
                            output_delta=(
                                DOWN_RAW_L1
                                + (int(segment["columns"][0]) // 16) * 64
                                - Q_PROJ_OUTPUT_L1
                            ),
                            weight_offset=int(segment["weight_image"]["offset"]),
                            parameter_offset=int(segment["parameter_image"]["offset"]),
                            activation_l1_addr=FFN_PRODUCT_INT8_L1,
                        )
                        collisions = set(tensors) & set(segment_tensors)
                        if collisions:
                            raise Qwen25VerticalSliceError(
                                f"down_proj tensor collision: {sorted(collisions)}"
                            )
                        tensors.update(segment_tensors)
                        for operation in segment_ops:
                            if serialize_extra_projections:
                                operation.pop("depends_on", None)
                                operation["flags"] = {"ordered": True}
                            else:
                                _drop_removed_dependency(operation, _removed)
                            operations.append(operation)
                    append(
                        "full.layer0.ffn.down_pack",
                        "dma",
                        "PACK",
                        {
                            "common": {
                                "src0": {
                                    "addr": DOWN_RAW_L1,
                                    "space": "l1",
                                    "dtype": "int16",
                                },
                                "dst": "full_layer0_down_packed_l1",
                            },
                            "dma": {
                                "segment_count": QWEN25_HIDDEN // 16,
                                "segment_bytes": 32,
                                "segment_stride": 64,
                            },
                        },
                    )
                    for start in range(0, QWEN25_HIDDEN, 256):
                        length = min(256, QWEN25_HIDDEN - start)
                        append(
                            f"full.layer0.ffn.down_requant.{start}",
                            "complex",
                            "REQUANTIZE",
                            {
                                "common": {
                                    "src0": {
                                        "addr": DOWN_PACKED_L1 + start * 2,
                                        "space": "l1",
                                        "dtype": "int16",
                                    },
                                    "dst": {
                                        "addr": down_requant_l1
                                        + start * (2 if wide_residual else 1),
                                        "space": "l1",
                                        "dtype": "int16" if wide_residual else "int8",
                                    },
                                    "quant_params": ffn_param(4),
                                },
                                "complex": {"rows": 1, "length": length},
                            },
                        )
                        append(
                            f"full.layer0.ffn.residual.{start}",
                            "complex",
                            "ADD_RESCALE",
                            {
                                "common": {
                                    "src0": {
                                        "addr": POST_ATTENTION_RESIDUAL_L1
                                        + start * (2 if wide_residual else 1),
                                        "space": "l1",
                                        "dtype": "int16" if wide_residual else "int8",
                                    },
                                    "src1": {
                                        "addr": down_requant_l1
                                        + start * (2 if wide_residual else 1),
                                        "space": "l1",
                                        "dtype": "int16" if wide_residual else "int8",
                                    },
                                    "dst": {
                                        "addr": LAYER0_OUTPUT_L1
                                        + start * (2 if wide_residual else 1),
                                        "space": "l1",
                                        "dtype": "int16" if wide_residual else "int8",
                                    },
                                    "quant_params": ffn_param(5),
                                },
                                "complex": {"rows": 1, "length": length},
                            },
                        )
                    coverage.extend(
                        [
                            "layer_0_post_attention_rmsnorm",
                            "layer_0_mlp_gate_proj",
                            "layer_0_mlp_up_proj",
                            "layer_0_mlp_silu",
                            "layer_0_mlp_swiglu",
                            "layer_0_mlp_down_proj",
                            "layer_0_output_residual",
                        ]
                    )

    if reusable_context:
        if position is None:
            raise Qwen25VerticalSliceError(
                "reusable context requires a seed position for parameter layout"
            )
        if o_projection is None:
            raise Qwen25VerticalSliceError(
                "reusable context requires the complete attention output projection"
            )
        _append_reusable_attention(
            operations,
            tensors,
            capacity=kv_capacity,
            layer=kv_layer,
            rope_table_offset=reusable_rope_table_offset,
            attention_scales=reusable_attention_scales or {},
            chunk_tokens=reusable_attention_chunk_tokens,
            fuse_strided_kv_transpose=fuse_strided_kv_transpose,
            batch_qk_heads=batch_qk_heads,
        )

    for command_index, operation in enumerate(operations):
        operation["command_id"] = command_index % (npu_assembler.MAX_COMMAND_ID + 1)

    return {
        "schema_version": 1,
        "target": {
            "command_format": npu_assembler.COMMAND_FORMAT,
            "axi_addr_bits": 40,
            "relocatable_gaddr": True,
            "compiler_managed_command_id_reuse": True,
        },
        "tensors": tensors,
        "operations": operations,
        "metadata": {
            "artifact_kind": "qwen25_activation_replay_free_vertical_slice",
            "coverage": coverage,
            "next_missing_operator": (
                "layer_1_input_rmsnorm" if ffn_documents
                else "layer_0_post_attention_layernorm" if o_projection is not None
                else "layer_0_attention_o_proj" if position == 0
                else "layer_0_attention_qk" if position is not None
                else "layer_0_q_rope" if qkv
                else "layer_0_k_proj"
            ),
            "whole_token_executable": False,
            "activation_replay": False,
            "runtime_cpu_scalar_bytes_per_token": 4,
            "runtime_cpu_large_tensor_bytes_per_token": 0,
            "runtime_cpu_float_math": False,
            "token_id_l1_addr": TOKEN_INDEX_L1,
            "q_proj_output_l1_addr": Q_PROJ_OUTPUT_L1,
            "k_proj_output_l1_addr": K_PROJ_OUTPUT_L1 if qkv else None,
            "v_proj_output_l1_addr": V_PROJ_OUTPUT_L1 if qkv else None,
            "compact_c_tile_stride_bytes": 64,
            "fixed_position": position,
            "reusable_context": reusable_context,
            "kv_capacity": kv_capacity if position is not None else None,
            "kv_write_slot": position % kv_capacity if position is not None else None,
            "kv_layout": "layer_major_token_interleaved_kv",
            "kv_token_stride_bytes": 2 * KV_RECORD_BYTES if position is not None else None,
            "kv_layer_stride_bytes": (
                kv_capacity * 2 * KV_RECORD_BYTES if position is not None else None
            ),
        },
    }


def produce(
    checkpoint: Path,
    calibration_path: Path,
    composition_dir: Path,
    output_dir: Path,
    *,
    position: int | None = None,
    kv_capacity: int = 1024,
) -> dict[str, Any]:
    calibration = _read_json(calibration_path)
    composition, projections = _load_projection_segments(composition_dir)
    projection_counts = tuple(
        sum(int(segment["linear_index"]) == linear_index for segment, _ in projections)
        for linear_index in range(7)
    )
    if projection_counts[:4] != (1, 1, 1, 1):
        raise Qwen25VerticalSliceError(
            "layer-0 Q/K/V/O projections must each use one composition segment"
        )
    embedding_scale = _calibration_scale(calibration, "model.embed_tokens.output")
    norm_output_scale = _calibration_scale(calibration, "model.layers.0.input_layernorm.output")
    projection_names = ("q_proj", "k_proj", "v_proj")
    for index, projection_name in enumerate(projection_names):
        input_scale = _calibration_scale(
            calibration,
            f"model.layers.0.self_attn.{projection_name}.input",
        )
        if norm_output_scale != input_scale:
            raise Qwen25VerticalSliceError(
                f"RMSNorm producer scale does not equal {projection_name} consumer scale"
            )
        if float(composition["linears"][index]["activation_scale"]) != input_scale:
            raise Qwen25VerticalSliceError(
                f"composition {projection_name} scale does not match calibration"
            )
    attention_output_scale = _calibration_scale(
        calibration, "model.layers.0.self_attn.o_proj.input"
    )
    if float(composition["linears"][3]["activation_scale"]) != attention_output_scale:
        raise Qwen25VerticalSliceError(
            "composition o_proj input scale does not match calibration"
        )
    layer_input_scale = _calibration_scale(calibration, "model.layers.0.input")
    if layer_input_scale != embedding_scale:
        raise Qwen25VerticalSliceError(
            "layer-0 residual input scale does not match embedding producer"
        )
    o_proj_output_scale = _calibration_scale(
        calibration, "model.layers.0.self_attn.o_proj.output"
    )
    post_attention_residual_scale = _calibration_scale(
        calibration, "model.layers.0.post_attention_layernorm.input"
    )
    post_norm_output_scale = _calibration_scale(
        calibration, "model.layers.0.post_attention_layernorm.output"
    )
    gate_output_scale = _calibration_scale(
        calibration, "model.layers.0.mlp.gate_proj.output"
    )
    up_output_scale = _calibration_scale(
        calibration, "model.layers.0.mlp.up_proj.output"
    )
    silu_output_scale = _calibration_scale(
        calibration, "model.layers.0.mlp.act_fn.output"
    )
    product_output_scale = _calibration_scale(
        calibration, "model.layers.0.mlp.down_proj.input"
    )
    down_output_scale = _calibration_scale(
        calibration, "model.layers.0.mlp.down_proj.output"
    )
    layer0_output_scale = _calibration_scale(
        calibration, "model.layers.0.output"
    )
    for linear_index in (4, 5):
        if float(composition["linears"][linear_index]["activation_scale"]) != post_norm_output_scale:
            raise Qwen25VerticalSliceError(
                "composition gate/up input scale does not match post-Attention Norm"
            )
    if float(composition["linears"][6]["activation_scale"]) != product_output_scale:
        raise Qwen25VerticalSliceError(
            "composition down_proj input scale does not match SwiGLU output"
        )
    config = _read_json(checkpoint / "config.json")
    if int(config.get("hidden_size", -1)) != QWEN25_HIDDEN or int(config.get("vocab_size", -1)) != QWEN25_VOCAB:
        raise Qwen25VerticalSliceError("checkpoint is not Qwen2.5-0.5B")
    epsilon = float(config.get("rms_norm_eps", 0.0))
    if epsilon <= 0.0:
        raise Qwen25VerticalSliceError("checkpoint has no RMSNorm epsilon")
    theta = float(config.get("rope_theta", 0.0))
    if theta <= 0.0:
        raise Qwen25VerticalSliceError("checkpoint has no RoPE theta")
    prompt = calibration.get("prompt", {})
    prompt_ids = prompt.get("token_ids", []) if isinstance(prompt, Mapping) else []
    if position is None:
        position = len(prompt_ids) - 1
    if position < 0 or position >= int(config.get("max_position_embeddings", 0)):
        raise Qwen25VerticalSliceError("fixed position is outside the checkpoint context")

    with safe_open(checkpoint / "model.safetensors", framework="np") as handle:
        embedding_image = _quantize_embedding_table(handle.get_tensor("model.embed_tokens.weight"), embedding_scale)
        gamma_image, gamma_scale, gamma_error = _quantize_gamma(handle.get_tensor("model.layers.0.input_layernorm.weight"))
        post_gamma_image, post_gamma_scale, post_gamma_error = _quantize_gamma(
            handle.get_tensor("model.layers.0.post_attention_layernorm.weight")
        )
    qnorm = integer_requant.prepare_qnorm_parameters(
        embedding_scale, 0, gamma_scale, 0, norm_output_scale, 0, "int8", epsilon=epsilon
    ).pack()
    active_projection_count = len(projections) if position == 0 else 3
    last_segment = projections[active_projection_count - 1][0]
    parameter_end = int(last_segment["parameter_image"]["offset"]) + int(
        last_segment["parameter_image"]["size_bytes"]
    )
    with (composition_dir / "parameters.mqr1_bias_i32.bin").open("rb") as source:
        projection_parameters = source.read(parameter_end)
    if len(projection_parameters) != parameter_end:
        raise Qwen25VerticalSliceError("projection parameter image is truncated")
    kv_slot = position % kv_capacity
    key_record, value_record = _layer0_kv_record_indices(position, kv_capacity)
    rope_and_indices = _rope_coefficient_record(position, theta) + struct.pack(
        "<II", key_record, value_record
    )
    constants_image = projection_parameters + gamma_image + qnorm + rope_and_indices
    attention_profile: dict[str, float] | None = None
    ffn_profile: dict[str, float] | None = None
    ffn_parameter_offset = 0
    if position == 0:
        q_scale = float(composition["linears"][0]["output_scale"])
        k_scale = float(composition["linears"][1]["output_scale"])
        v_scale = float(composition["linears"][2]["output_scale"])
        # The position-zero QK dot products already exceed the signed INT16
        # range at 1/256.  Keep enough headroom for the calibrated layer-0
        # range so clipping does not distort the following softmax.
        score_scale = 1.0 / 32.0
        probability_scale = 1.0 / 32767.0
        score_requant = integer_requant.prepare_qrequant_parameters(
            q_scale * k_scale / math.sqrt(QWEN25_HEAD_DIM),
            score_scale,
            0,
            "int16",
        ).pack()
        softmax = integer_requant.prepare_qsoftmax_parameters(
            score_scale,
            0,
            probability_scale,
            0,
            "int16",
        ).pack()
        context_requant = integer_requant.prepare_qrequant_parameters(
            probability_scale * v_scale,
            attention_output_scale,
            0,
            "int8",
        ).pack()
        o_proj_requant = integer_requant.prepare_qrequant_parameters(
            float(composition["linears"][3]["output_scale"]),
            o_proj_output_scale,
            0,
            "int8",
        ).pack()
        attention_residual = integer_requant.prepare_qadd_parameters(
            embedding_scale,
            0,
            o_proj_output_scale,
            0,
            post_attention_residual_scale,
            0,
            "int8",
        ).pack()
        attention_offset = _align64(len(constants_image))
        constants_image += bytes(attention_offset - len(constants_image))
        constants_image += (
            score_requant
            + softmax
            + context_requant
            + o_proj_requant
            + attention_residual
        )
        attention_profile = {
            "score_scale": score_scale,
            "score_zero_point": 0,
            "probability_scale": probability_scale,
            "probability_zero_point": 0,
            "context_output_scale": attention_output_scale,
            "context_output_zero_point": 0,
            "o_proj_raw_output_scale": float(
                composition["linears"][3]["output_scale"]
            ),
            "o_proj_output_scale": o_proj_output_scale,
            "o_proj_output_zero_point": 0,
            "residual_input_scale": embedding_scale,
            "residual_output_scale": post_attention_residual_scale,
            "residual_output_zero_point": 0,
        }
        post_norm = integer_requant.prepare_qnorm_parameters(
            post_attention_residual_scale,
            0,
            post_gamma_scale,
            0,
            post_norm_output_scale,
            0,
            "int8",
            epsilon=epsilon,
        ).pack()
        gate_requant = integer_requant.prepare_qrequant_parameters(
            float(composition["linears"][4]["output_scale"]),
            gate_output_scale,
            0,
            "int8",
        ).pack()
        up_requant = integer_requant.prepare_qrequant_parameters(
            float(composition["linears"][5]["output_scale"]),
            up_output_scale,
            0,
            "int8",
        ).pack()
        silu_params = integer_requant.prepare_qactivation_parameters(
            gate_output_scale,
            0,
            silu_output_scale,
            0,
            "int8",
            record_magic=integer_requant.QACT_LUT_PARAMS_MAGIC,
            lut_addr=FFN_PARAMS_L1 + FFN_SILU_LUT_OFFSET,
        )
        silu = silu_params.pack()
        silu_lut = integer_requant.build_qactivation_silu_lut(silu_params)
        swiglu = integer_requant.prepare_qmul_parameters(
            silu_output_scale,
            0,
            up_output_scale,
            0,
            product_output_scale,
            0,
            "int8",
        ).pack()
        down_requant = integer_requant.prepare_qrequant_parameters(
            float(composition["linears"][6]["output_scale"]),
            down_output_scale,
            0,
            "int8",
        ).pack()
        output_residual = integer_requant.prepare_qadd_parameters(
            post_attention_residual_scale,
            0,
            down_output_scale,
            0,
            layer0_output_scale,
            0,
            "int8",
        ).pack()
        ffn_parameter_offset = _align64(len(constants_image))
        constants_image += bytes(ffn_parameter_offset - len(constants_image))
        constants_image += (
            post_gamma_image
            + post_norm
            + gate_requant
            + up_requant
            + silu
            + swiglu
            + down_requant
            + output_residual
            + silu_lut
        )
        ffn_profile = {
            "post_norm_gamma_scale": post_gamma_scale,
            "post_norm_gamma_max_abs_error": post_gamma_error,
            "post_norm_output_scale": post_norm_output_scale,
            "gate_raw_output_scale": float(composition["linears"][4]["output_scale"]),
            "gate_output_scale": gate_output_scale,
            "up_raw_output_scale": float(composition["linears"][5]["output_scale"]),
            "up_output_scale": up_output_scale,
            "silu_output_scale": silu_output_scale,
            "product_output_scale": product_output_scale,
            "down_raw_output_scale": float(composition["linears"][6]["output_scale"]),
            "down_output_scale": down_output_scale,
            "layer0_output_scale": layer0_output_scale,
        }
    minimum_constants = parameter_end + QWEN25_HIDDEN + NORM_PARAMETER_BYTES + 136
    if len(constants_image) < minimum_constants:
        raise AssertionError("unexpected constants image size")
    document = build_document(
        projections[0][1],
        projections[1][1],
        projections[2][1],
        projections[3][1] if position == 0 else None,
        ffn_projections=(
            [item[1] for item in projections[4:]] if position == 0 else None
        ),
        ffn_segment_counts=projection_counts[4:] if position == 0 else None,
        projection_segments=[
            item[0] for item in projections[:active_projection_count]
        ],
        constants_parameter_bytes=parameter_end,
        ffn_parameter_offset=ffn_parameter_offset,
        position=position,
        kv_capacity=kv_capacity,
    )
    compiled, command_image = npu_assembler.compile_document(document)

    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "commands": ("vertical.cmd128.bin", command_image),
        "embedding": ("embedding.fixed_i8.bin", embedding_image),
        "constants": ("layer0.fixed_constants.bin", constants_image),
        "document": ("vertical.npuasm.json", (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode()),
    }
    records: dict[str, Any] = {}
    for name, (filename, payload) in artifacts.items():
        destination = output_dir / filename
        with tempfile.NamedTemporaryFile(dir=output_dir, delete=False) as temporary:
            temporary.write(payload)
            temporary_path = Path(temporary.name)
        os.replace(temporary_path, destination)
        records[name] = {"file": filename, "bytes": len(payload), "sha256": _sha256(payload)}
    first_segment = projections[0][0]
    weight_end = int(last_segment["weight_image"]["offset"]) + int(
        last_segment["weight_image"]["size_bytes"]
    )
    validation_target = {
        "prompt_text": str(prompt.get("text", "")) if isinstance(prompt, Mapping) else "",
        "position": position,
        "token_id": int(prompt_ids[position]) if position < len(prompt_ids) else -1,
    }
    manifest: dict[str, Any] = {
        "format": FORMAT,
        "format_version": 1,
        "whole_token_executable": False,
        "fail_closed_at": (
            "layer_1_input_rmsnorm" if position == 0
            else "layer_0_attention_qk"
        ),
        "coverage": document["metadata"]["coverage"],
        "activation_replay": False,
        "host_dynamic_quantization": False,
        "validation_target": validation_target,
        "runtime": {
            "cpu_scalar_bytes_per_token": 4,
            "cpu_large_tensor_bytes_per_token": 0,
            "cpu_float_math": False,
            "token_id_l1_addr": TOKEN_INDEX_L1,
            "q_proj_output_l1_addr": Q_PROJ_OUTPUT_L1,
            "k_proj_output_l1_addr": K_PROJ_OUTPUT_L1,
            "v_proj_output_l1_addr": V_PROJ_OUTPUT_L1,
            "q_rope_output_l1_addr": Q_ROPE_L1,
            "k_rope_output_l1_addr": K_ROPE_L1,
            "compact_c_tile_stride_bytes": 64,
            "fixed_position": position,
            "kv_capacity": kv_capacity,
            "kv_write_slot": kv_slot,
            "kv_token_stride_bytes": QWEN25_LAYERS * 2 * KV_RECORD_BYTES,
            "attention_context_l1_addr": (
                ATTENTION_CONTEXT_L1 if position == 0 else None
            ),
            "attention_o_proj_l1_addr": (
                O_PROJ_OUTPUT_L1 if position == 0 else None
            ),
            "attention_o_proj_int8_l1_addr": (
                O_PROJ_INT8_L1 if position == 0 else None
            ),
            "post_attention_residual_l1_addr": (
                POST_ATTENTION_RESIDUAL_L1 if position == 0 else None
            ),
            "layer0_output_l1_addr": LAYER0_OUTPUT_L1 if position == 0 else None,
            "command_count": len(compiled),
            "global_base_selectors": {
                "embedding": 1,
                "projection_weights": 2,
                "projection_parameters": 3,
                "kv_ring": 4,
                "tokenizer_reserved": 5,
            },
        },
        "fixed_quantization_profile": {
            "embedding_scale": embedding_scale,
            "embedding_zero_point": 0,
            "norm_gamma_scale": gamma_scale,
            "norm_output_scale": norm_output_scale,
            "norm_output_zero_point": 0,
            "epsilon": epsilon,
            "rope_theta": theta,
            "gamma_max_abs_error": gamma_error,
            "position_zero_attention": attention_profile,
            "layer0_ffn": ffn_profile,
        },
        "artifacts": records,
        "external_ranges": {
            "projection_weights": {
                "file": "weights.w4.bin",
                "offset": int(first_segment["weight_image"]["offset"]),
                "size_bytes": weight_end,
            },
        },
    }
    manifest_raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    (output_dir / "manifest.json").write_bytes(manifest_raw)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--composition", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--position", type=int)
    parser.add_argument("--kv-capacity", type=int, default=1024)
    args = parser.parse_args(argv)
    manifest = produce(
        args.checkpoint,
        args.calibration,
        args.composition,
        args.output,
        position=args.position,
        kv_capacity=args.kv_capacity,
    )
    print(json.dumps({"format": manifest["format"], "coverage": manifest["coverage"], "whole_token_executable": False, "commands": manifest["runtime"]["command_count"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
