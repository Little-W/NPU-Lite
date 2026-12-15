#!/usr/bin/env python3
"""Build the formal Qwen2.5 position-specialized full-token command graph.

The first milestone emitted by this module is deliberately structural.  It
contains every one of the 24 transformer blocks, final RMSNorm, the real AWQ
LM-head composition and streaming NPU Argmax, but remains fail-closed until
the per-layer nonlinear parameter image has passed numerical validation.
Captured activations and host tensor arithmetic are never accepted.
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
from compiler.traditional.npu_memory_contract import attach_static_activation_table
from compiler.tvm_backend.npu_chunk_pipeline import pipeline_pointwise_chunks
from compiler.tvm_backend.awq_w4a8_lowering import (
    M4TS_STATIC_OUTPUT_SCALE,
    MQR4_V3_ENTRY_BYTES,
    build_mqr4_v2_tiled_document,
    pack_m4ts_v2_initial_state,
    pack_mqr4_v3_tiled_profiles,
)
from compiler.tvm_backend.mqr4_bias_epilogue import (
    add_mqr4_v2_batched_bias_epilogue,
    pack_mqr4_bias_epilogue_constants,
)
from compiler.tvm_backend import qwen25_static_vertical_slice as vertical
from compiler.tvm_backend import qwen25_32k_context as context_contract
from compiler.tvm_backend import qwen25_static_full_package as full_package
from compiler.tvm_backend import qwen25_w4a8_calibration as calibration_api
from compiler.tvm_backend import qwen25_mqr4_mixed_image as mixed_image
from compiler.tvm_backend import qwen25_mqr4_soc_relocation as mqr4_relocation
from compiler.tvm_backend import qwen25_weight_window_repacker as window_repacker
from compiler.tvm_backend import qwen25_mqr4_v2_linear_graph as mqr4_v2_graph


FORMAT = "transformer_npu.qwen25_static_full_token_structure.v1"
QWEN25_LINEAR_COUNT = vertical.QWEN25_LAYERS * 7 + 1
ARGMAX_RESULT_L1 = 0xE0000
LM_HEAD_WINDOW_L1 = vertical.Q_PROJ_OUTPUT_L1
FINAL_NORM_GAMMA_L1 = vertical.NORM_GAMMA_L1
FINAL_NORM_PARAMS_L1 = vertical.WIDE_NORM_PARAMS_L1
FINAL_NORM_STATE_L1 = vertical.EMBEDDING_REQUANT_PARAMS_L1
FINAL_NORM_INT16_OUTPUT_L1 = vertical.EMBEDDING_L1
# The MQR3 LM-head profiles consume the complete 0x00000..0x0ffff L1
# parameter arena when every vocabulary column keeps its own W4 scale.  The
# decoder's 0x06000 projection-input slot therefore cannot hold the final
# normalized row: a profile DMA would overwrite that row before DIRECT_GEMM.
# The dynamic token index occupies the reserved final L1 slot. Keep the
# historical 0x10000 activation scratch available for the LM-head lifetime.
LM_HEAD_ACTIVATION_L1 = 0x10000
FINAL_NORM_OUTPUT_L1 = LM_HEAD_ACTIVATION_L1
Q_REQUANT_PARAMS_L1 = vertical.ATTENTION_RESIDUAL_PARAMS_L1 + 0xC0
K_REQUANT_PARAMS_L1 = Q_REQUANT_PARAMS_L1 + 0x40
GADDR_WINDOW_BYTES = 1 << 24
L1_BYTES_1M = 1 << 20
L1_BYTES_2M = 1 << 21
L1_BYTES = L1_BYTES_1M
VALID_L1_BYTES = (L1_BYTES_1M, L1_BYTES_2M)
L1_UPPER_HALF_BASE = L1_BYTES_1M
# In 2 MiB VU13P L1 mode, KV history ping-pong arenas occupy the upper 1 MiB
# half (0x100000..0x11FFFF) while MQR4 20-bit inline operands and 4-batch
# cross-layer Q prefetch slots stay cleanly isolated in the lower 1 MiB.
L1_2M_KV_HISTORY_PINGPONG = (0x100000, 0x110000)
L1_2M_COMPLEX_STAGING_BASE = 0x120000


def _validate_l1_bytes(l1_bytes: int) -> int:
    if isinstance(l1_bytes, bool) or not isinstance(l1_bytes, int) or l1_bytes not in VALID_L1_BYTES:
        raise Qwen25StaticFullTokenError(
            f"l1_bytes must be one of {VALID_L1_BYTES} (1 MiB or 2 MiB)"
        )
    return l1_bytes
DEFAULT_KV_CAPACITY = 1129
# A reusable graph is intended for the long-context runtime.  Keep the
# historical 1129-token default for position-specialized diagnostic exports,
# but never silently emit a short Q25FUL2 ring when the caller asks for a
# reusable package.
DEFAULT_REUSABLE_KV_CAPACITY = 1 << 15
KV_TOKEN_BYTES = vertical.QWEN25_LAYERS * 2 * vertical.KV_RECORD_BYTES
INT8_TO_INT16_SCALE = 127.0 / 32767.0
MQR4_LINEARS_PER_LAYER = 7
MQR4_DECODER_LINEAR_COUNT = vertical.QWEN25_LAYERS * MQR4_LINEARS_PER_LAYER
MQR4_LAYER0_COUNT = MQR4_LINEARS_PER_LAYER
MQR4_LAYER0_PROJECTIONS = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)
MQR4_REQUANT_PARAMS_L1 = 0xF1800
MQR4_SHARED_DYNAMIC_STATE_L1 = 0xF1C00
MQR4_BATCH_FINAL_OUTPUT_L1 = 0xE1000
MQR4_BATCH_FINAL_OUTPUT_ALT_L1 = 0xD9000
MQR4_OUTPUT_SCALE_ALT_L1 = 0x37500
MQR4_BATCH_WIDENED_L1 = 0xE4000
MQR4_BATCH_FP32_OUTPUT_L1 = 0xE9000
# Bias epilogues alternate Matrix FINAL/output-scale banks by projection. Keep
# the widening and FP32 scratch in a second bank so the next projection can
# widen while Complex consumes the previous bank. The probability panel at
# 0xA0000..0xA4000 is dead during MQR4 epilogues.
MQR4_BATCH_WIDENED_ALT_L1 = 0xA4000
MQR4_BATCH_FP32_OUTPUT_ALT_L1 = 0xA9000
MQR4_BATCH_ONES_L1 = 0xEE000
MQR4_BATCH_COLUMNS = 256
MQR4_MAX_OUTPUT_COLUMNS = 4864
MQR4_BATCH_ONES_BYTES = MQR4_BATCH_COLUMNS * 4
# One immutable decoder-Linear profile is at most 155,648 bytes (gate/up).
# This otherwise-unused L1 range holds it once while weight panels continue
# to ping-pong through the two small panel buffers.
MQR4_RESIDENT_PROFILE_L1 = 0x53000
MQR4_RESIDENT_PROFILE_LIMIT = 0xA0000

# Decoder projections with K=896 consume one 7-KiB W4 panel per output tile.
# Two adjacent panels fit below both of the legacy ping-pong addresses.  The
# compiler therefore transfers two contiguous DDR panels with one COPY_1D,
# then presents their individual subranges to Matrix.  Four 14-KiB batches
# keep several future transfers in flight while Matrix consumes earlier
# batches without occupying the eight-entry RTL task table with independent
# panel DMA tasks.  The smaller batch also keeps the first Matrix tile close
# to the dynamic-A8 boundary.  Four-batch cross-layer Q prefetch remains
# opt-in: its earlier comparison used a September v31 image generated by an
# older compiler graph, so only a same-source comparison can judge it.  The
# extra L1 windows also require long-context liveness validation.
MQR4_WEIGHT_PANEL_BYTES = 7 * 1024
MQR4_WEIGHT_BATCH_PANELS = 2
MQR4_WEIGHT_BATCH_L1_RING = (
    mqr4_v2_graph.L1_LAYOUT["weight"],
    mqr4_v2_graph.L1_LAYOUT["weight_alt"],
    0x43000,
    0x47000,
)
# Optional cross-layer Q panels use two disjoint 14-KiB windows in the high L1
# staging arena. This arena is reused for attention KV history only after the
# Q projection has consumed these panels. The ordinary 0x43000/0x47000 ring
# slots overlap the current layer's down-projection ring.
MQR4_CROSS_LAYER_Q_PREFETCH_L1 = (0xF2000, 0xF6000)

# Down projection has a 38-KiB weight panel (4864/128 groups * 1024 bytes).
# While SwiGLU produces its input, attention scratch and the tail below the
# resident down profile are dead.  Keep nine complete panels in L1 so DMA can
# fill tiles 2..8 during that otherwise-idle interval.  These are compiler
# allocations for one operation lifetime; no cache size is fixed in RTL.
MQR4_DOWN_WEIGHT_PANEL_BYTES = 38 * 1024
MQR4_DOWN_WEIGHT_L1_RING = (
    mqr4_v2_graph.L1_LAYOUT["weight"],
    mqr4_v2_graph.L1_LAYOUT["weight_alt"],
    mqr4_v2_graph.L1_LAYOUT["profile_alt"],
    0x75200,
    0x7EA00,
    0x88200,
    0x91A00,
    vertical.ATTENTION_PROBABILITY_PANEL_L1,
    0xA9800,
)

# q/k/v consume one quantization of the input RMSNorm row; gate/up consume one
# quantization of the post-attention RMSNorm row.  A compact state snapshot
# preserves the runtime A8 scale while each consumer reloads its own
# N-dependent total_tiles/count fields.
MQR4_DYNAMIC_A8_OWNER = {
    0: 0,
    1: 0,
    2: 0,
    3: 3,
    4: 4,
    5: 4,
    6: 6,
}


def _fused_rms_a8_binding(
    fragment: dict[str, Any], *, layer: int, projection_offset: int, name: str,
) -> bool:
    """Turn a decoder norm owner's Dynamic A8 descriptor into RMS_A8.

    Q consumes the block input RMSNorm row; gate consumes the post-attention
    RMSNorm row.  Their M4TS state and A8 code buffers already have the exact
    Matrix contract required by the fused producer, so no staging tensor or
    extra public command field is needed.
    """

    if projection_offset not in (0, 4):
        return False
    dynamic_name = f"{name}_dynamic_a8"
    dynamic = next(
        (item for item in fragment["operations"]
         if item.get("name") == dynamic_name),
        None,
    )
    if dynamic is None:
        raise Qwen25StaticFullTokenError(
            f"{name} has no Dynamic A8 producer to fuse"
        )
    common = dynamic["fields"]["common"]
    state = common["src1"]
    codes = common["dst"]
    if projection_offset == 0:
        source_addr = (
            vertical.EMBEDDING_L1 if layer == 0 else vertical.LAYER0_OUTPUT_L1
        )
        gamma_addr = vertical.NORM_GAMMA_L1
        qparams_addr = vertical.WIDE_NORM_PARAMS_L1
        role = "input"
    else:
        source_addr = vertical.POST_ATTENTION_RESIDUAL_L1
        gamma_addr = vertical.POST_NORM_GAMMA_L1
        qparams_addr = vertical.WIDE_POST_NORM_PARAMS_L1
        role = "post_attention"
    length = int(fragment["tensors"]["codes"]["region_bytes"])
    fragment["tensors"].update({
        "fused_norm_source": {
            "addr": source_addr, "space": "l1", "dtype": "int16",
            "region_bytes": length * 2,
        },
        "fused_norm_gamma": {
            "addr": gamma_addr, "space": "l1", "dtype": "int16",
            "region_bytes": length * 2,
        },
        "fused_norm_qparams": {
            "addr": qparams_addr, "space": "l1", "dtype": "int8",
            "region_bytes": 64,
        },
    })
    dynamic["opcode"] = "RMS_A8"
    dynamic["fields"]["common"] = {
        "src0": "fused_norm_source",
        "src1": "fused_norm_gamma",
        "src2": state,
        "quant_params": "fused_norm_qparams",
        "dst": codes,
    }
    fragment.setdefault("metadata", {}).update({
        "dynamic_a8_fused_rmsnorm": True,
        "fused_rmsnorm_role": role,
    })
    return True


def _bind_fused_norm_parameter_dependencies(
    operations: list[dict[str, Any]], *, layer: int,
) -> None:
    """Keep fused RMS readers behind the DMA publishing their parameters.

    The old ordered NORM command provided this join. Replacing it with an
    event-driven RMS_A8 removes that barrier: the state DMA can finish while
    the gamma/QNorm DMA is still pending. Instruction order, even between two
    DMA commands, does not establish completion order for other engines.
    Bind after prefetch rewrites so they cannot discard the parameter edge.
    """
    by_name = {str(item["name"]): item for item in operations}
    for projection, producer_suffix in (
        ("q_proj", "input_norm.parameters"),
        ("gate_proj", "post_attention_norm.constants"),
    ):
        consumer = by_name.get(
            f"full.layer{layer}.mqr4.{projection}.{projection}_dynamic_a8"
        )
        if consumer is None or consumer.get("opcode") != "RMS_A8":
            continue
        producer_name = f"full.layer{layer}.{producer_suffix}"
        producer = by_name.get(producer_name)
        if producer is None or producer.get("engine") != "dma":
            raise Qwen25StaticFullTokenError(
                f"{consumer['name']} has no parameter DMA {producer_name}"
            )
        dependencies = list(consumer.get("depends_on", []))
        if producer_name not in dependencies:
            dependencies.append(producer_name)
        if len(dependencies) > 2:
            raise Qwen25StaticFullTokenError(
                f"{consumer['name']} parameter join exceeds two event waits"
            )
        consumer["depends_on"] = dependencies


class Qwen25StaticFullTokenError(ValueError):
    """The composition cannot form an auditable full-token structure."""


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise Qwen25StaticFullTokenError(f"cannot read {path}: {error}") from error
    if not isinstance(value, dict):
        raise Qwen25StaticFullTokenError(f"{path} must contain an object")
    return value


def _expected_linear_names() -> list[str]:
    names: list[str] = []
    for layer in range(vertical.QWEN25_LAYERS):
        root = f"model.layers.{layer}"
        names.extend(
            [
                f"{root}.self_attn.q_proj",
                f"{root}.self_attn.k_proj",
                f"{root}.self_attn.v_proj",
                f"{root}.self_attn.o_proj",
                f"{root}.mlp.gate_proj",
                f"{root}.mlp.up_proj",
                f"{root}.mlp.down_proj",
            ]
        )
    names.append("lm_head")
    return names


def load_composition_documents(
    composition_dir: Path,
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], dict[str, Any]]]]:
    """Load and authenticate every JSONL assembler document in composition."""

    composition = _read_json(composition_dir / "composition.json")
    linears = composition.get("linears")
    segments = composition.get("segments")
    if not isinstance(linears, list) or not isinstance(segments, list):
        raise Qwen25StaticFullTokenError("composition has no Linear/segment arrays")
    expected = _expected_linear_names()
    actual = [item.get("name") if isinstance(item, Mapping) else None for item in linears]
    if actual != expected:
        raise Qwen25StaticFullTokenError(
            "composition Linear order is not the Qwen2.5 24-layer contract"
        )
    loaded: list[tuple[dict[str, Any], dict[str, Any]]] = []
    next_column = [0] * len(linears)
    for index, raw_segment in enumerate(segments):
        if not isinstance(raw_segment, dict):
            raise Qwen25StaticFullTokenError(f"segments[{index}] must be an object")
        linear_index = int(raw_segment.get("linear_index", -1))
        if linear_index < 0 or linear_index >= len(linears):
            raise Qwen25StaticFullTokenError(f"segments[{index}] has invalid linear_index")
        columns = raw_segment.get("columns")
        if (
            not isinstance(columns, list)
            or len(columns) != 2
            or int(columns[0]) != next_column[linear_index]
            or int(columns[1]) <= int(columns[0])
        ):
            raise Qwen25StaticFullTokenError(
                f"segments[{index}] does not continue its Linear column range"
            )
        next_column[linear_index] = int(columns[1])
        record = raw_segment.get("assembler_document")
        if not isinstance(record, Mapping):
            raise Qwen25StaticFullTokenError(f"segments[{index}] has no assembler document")
        path = composition_dir / str(record.get("file", ""))
        try:
            with path.open("rb") as source:
                source.seek(int(record["offset"]))
                payload = source.read(int(record["size_bytes"]))
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise Qwen25StaticFullTokenError(
                f"cannot read segments[{index}] assembler document: {error}"
            ) from error
        if _sha256(payload.rstrip(b"\n")) != str(record.get("sha256", "")):
            raise Qwen25StaticFullTokenError(
                f"segments[{index}] assembler document SHA-256 mismatch"
            )
        document = json.loads(payload)
        if not isinstance(document, dict):
            raise Qwen25StaticFullTokenError(
                f"segments[{index}] assembler document is not an object"
            )
        loaded.append((raw_segment, document))
    for index, linear in enumerate(linears):
        if next_column[index] != int(linear.get("n", -1)):
            raise Qwen25StaticFullTokenError(
                f"Linear {linear.get('name')} segment coverage is incomplete"
            )
    return composition, loaded


def _segments_by_linear(
    composition: Mapping[str, Any],
    loaded: Sequence[tuple[dict[str, Any], dict[str, Any]]],
) -> list[list[tuple[dict[str, Any], dict[str, Any]]]]:
    result: list[list[tuple[dict[str, Any], dict[str, Any]]]] = [
        [] for _ in composition["linears"]
    ]
    for segment, document in loaded:
        result[int(segment["linear_index"])].append((segment, document))
    return result


def _plan_repacked_segments(
    loaded: Sequence[tuple[dict[str, Any], dict[str, Any]]]
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], int, int]:
    """Place every segment wholly within one 16 MiB AREF window."""

    cursors = {"weight_image": 0, "parameter_image": 0}
    planned: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for source_segment, document in loaded:
        segment = copy.deepcopy(source_segment)
        for key in cursors:
            size = int(segment[key]["size_bytes"])
            if size <= 0 or size > GADDR_WINDOW_BYTES:
                raise Qwen25StaticFullTokenError(
                    f"{segment.get('name')} {key} cannot fit one GADDR window"
                )
            cursor = cursors[key]
            if cursor % GADDR_WINDOW_BYTES + size > GADDR_WINDOW_BYTES:
                cursor = (
                    (cursor + GADDR_WINDOW_BYTES - 1) // GADDR_WINDOW_BYTES
                ) * GADDR_WINDOW_BYTES
            segment[key]["offset"] = cursor
            cursors[key] = cursor + size
        planned.append((segment, document))
    if cursors["weight_image"] > 16 * GADDR_WINDOW_BYTES:
        raise Qwen25StaticFullTokenError("repacked weights exceed 16 hardware windows")
    if cursors["parameter_image"] > 3 * GADDR_WINDOW_BYTES:
        raise Qwen25StaticFullTokenError("repacked parameters exceed three selectors")
    return planned, cursors["weight_image"], cursors["parameter_image"]


def _relocate_shared_tensors(
    tensors: Mapping[str, dict[str, Any]], repack: Mapping[str, Any]
) -> tuple[dict[str, int], dict[str, int]]:
    """Bind composition weight and MQR1 AREFs to the authenticated shared image."""

    placements = repack.get("segments")
    if not isinstance(placements, list):
        raise Qwen25StaticFullTokenError("weight-window repack has no segment map")
    ranges: dict[str, list[tuple[int, int, Mapping[str, Any]]]] = {
        "weight": [], "work": []
    }
    for placement in placements:
        for selector, label in (("weight", "weight"), ("work", "parameter")):
            source = placement["source"][label]
            start = int(source["offset"])
            ranges[selector].append(
                (start, start + int(source["size_bytes"]), placement[label])
            )
    weight_windows: dict[str, int] = {}
    kv_windows: dict[str, int] = {}
    for name, tensor in tensors.items():
        selector = tensor.get("base_select")
        if (
            tensor.get("space") != "ddr"
            or selector not in ranges
            or "_full_" in name
            or ".mqr4." in name
        ):
            continue
        address = int(tensor.get("addr", 0))
        matches = [item for item in ranges[selector] if item[0] <= address < item[1]]
        if len(matches) != 1:
            raise Qwen25StaticFullTokenError(
                f"{name} has no unique shared-image relocation"
            )
        start, _stop, target = matches[0]
        tensor["addr"] = int(target["byte_offset"]) + address - start
        tensor["base_select"] = str(target["base_select"])
        window = target.get("weight_window")
        if window is not None:
            weight_windows[name] = int(window)
        kv_window = target.get("kv_window")
        if kv_window is not None:
            kv_windows[name] = int(kv_window)
    return weight_windows, kv_windows


def _map_layer_arefs(
    tensors: Mapping[str, dict[str, Any]], *, kv_ring_offset: int,
    shared_repack: bool = False,
    kv_windows: dict[str, int] | None = None,
    reusable_context: bool = False,
) -> dict[str, int]:
    weight_windows: dict[str, int] = {}
    for name, tensor in tensors.items():
        if tensor.get("space") != "ddr":
            continue
        if "full_kv_ring_ddr" in name and tensor.get("kv_layer_offset") is not None:
            if tensor.get("kv_layer_offset") is not None:
                # Q25FUL2 uses selector ``kv`` as one windowed address space
                # for both immutable parameter records and the runtime KV
                # ring.  The ring is a separate shared artifact in the
                # package, so its logical offset starts after the constants
                # and tokenizer sections rather than at selector offset 0.
                logical = int(kv_ring_offset) + int(tensor["kv_layer_offset"])
                tensor["base_select"] = "kv"
                tensor["addr"] = logical % GADDR_WINDOW_BYTES
                tensor["kv_window"] = logical // GADDR_WINDOW_BYTES
                if kv_windows is not None:
                    kv_windows[name] = logical // GADDR_WINDOW_BYTES
            else:
                tensor["base_select"] = "output"
                tensor["addr"] = kv_ring_offset
        elif (
            "_full_" in name
            and tensor.get("base_select") == "work"
            and not reusable_context
        ):
            tensor["base_select"] = "kv"
        elif tensor.get("base_select") == "weight":
            if shared_repack:
                continue
            logical = int(tensor.get("addr", 0))
            weight_windows[name] = logical // GADDR_WINDOW_BYTES
            tensor["addr"] = logical % GADDR_WINDOW_BYTES
    return weight_windows


def _referenced_names(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, Mapping):
        result: set[str] = set()
        for item in value.values():
            result.update(_referenced_names(item))
        return result
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        result = set()
        for item in value:
            result.update(_referenced_names(item))
        return result
    return set()


def _insert_weight_window_controls(
    operations: Sequence[dict[str, Any]], weight_windows: Mapping[str, int]
) -> list[dict[str, Any]]:
    """Compatibility wrapper for a weight-only address-window schedule."""

    return _insert_address_window_controls(operations, weight_windows, {})


def _insert_address_window_controls(
    operations: Sequence[dict[str, Any]],
    weight_windows: Mapping[str, int],
    kv_windows: Mapping[str, int],
) -> list[dict[str, Any]]:
    """Insert ordered selector changes for every DDR AREF in execution order."""

    result: list[dict[str, Any]] = []
    current = {"weight": 0, "kv": 0}
    transitions = {"weight": 0, "kv": 0}
    for operation in operations:
        referenced = _referenced_names(operation.get("fields", {}))
        for selector, windows, opcode, field in (
            ("weight", weight_windows, "SET_WEIGHT_WINDOW", "weight_window"),
            ("kv", kv_windows, "SET_KV_WINDOW", "kv_window"),
        ):
            required = {windows[name] for name in referenced if name in windows}
            if len(required) > 1:
                raise Qwen25StaticFullTokenError(
                    f"{operation['name']} references multiple {selector} windows"
                )
            if required and (window := next(iter(required))) != current[selector]:
                result.append(
                    {
                        "name": (
                            f"full.{selector}_window."
                            f"{transitions[selector]}.w{window}"
                        ),
                        "engine": "control",
                        "opcode": opcode,
                        "fields": {"control": {field: window}},
                        "flags": {"ordered": True},
                    }
                )
                transitions[selector] += 1
                current[selector] = window
        result.append(operation)
    for selector, opcode, field in (
        ("weight", "SET_WEIGHT_WINDOW", "weight_window"),
        ("kv", "SET_KV_WINDOW", "kv_window"),
    ):
        if current[selector] != 0:
            result.append(
                {
                    "name": (
                        f"full.{selector}_window."
                        f"{transitions[selector]}.restore_w0"
                    ),
                    "engine": "control",
                    "opcode": opcode,
                    "fields": {"control": {field: 0}},
                    "flags": {"ordered": True},
                }
            )
    return result


def _audit_windowed_arefs(
    tensors: Mapping[str, Mapping[str, Any]],
    weight_windows: Mapping[str, int],
    kv_windows: Mapping[str, int],
) -> None:
    """Prove every windowed DDR tensor fits its 24-bit AREF slice."""

    for name, tensor in tensors.items():
        if tensor.get("space") != "ddr":
            continue
        selector = tensor.get("base_select")
        if selector not in {"weight", "kv"}:
            continue
        address = int(tensor.get("addr", -1))
        size = int(tensor.get("region_bytes", 1))
        if address < 0 or size <= 0 or address + size > GADDR_WINDOW_BYTES:
            raise Qwen25StaticFullTokenError(
                f"{name} crosses its 16 MiB {selector} AREF window"
            )
        windows = weight_windows if selector == "weight" else kv_windows
        window = int(windows.get(name, 0))
        window_count = 16 if selector == "weight" else 256
        if window < 0 or window >= window_count:
            raise Qwen25StaticFullTokenError(
                f"{name} requests an invalid {selector} window {window}"
            )


def _calibration_scale(calibration: Mapping[str, Any], name: str) -> float:
    try:
        return vertical._calibration_scale(calibration, name)
    except vertical.Qwen25VerticalSliceError as error:
        raise Qwen25StaticFullTokenError(str(error)) from error


def _build_static_parameter_image(
    checkpoint: Path,
    calibration: Mapping[str, Any],
    composition: Mapping[str, Any],
    *,
    logical_base: int,
    position: int,
    kv_capacity: int = DEFAULT_KV_CAPACITY,
    reusable_context: bool = False,
) -> tuple[bytes, list[dict[str, Any]], dict[str, int]]:
    """Create every layer's compile-time Complex parameter records."""

    config = _read_json(checkpoint / "config.json")
    epsilon = float(config.get("rms_norm_eps", 0.0))
    theta = float(config.get("rope_theta", 0.0))
    if epsilon <= 0.0 or theta <= 0.0:
        raise Qwen25StaticFullTokenError("checkpoint RMSNorm/RoPE config is invalid")
    if (
        kv_capacity <= 0
        or kv_capacity > vertical.QWEN25_HARDWARE_CONTEXT_MAX_TOKENS
    ):
        raise Qwen25StaticFullTokenError(
            "KV capacity must be in 1..262144 tokens"
        )
    linears = composition["linears"]
    payload = bytearray()
    layouts: list[dict[str, Any]] = []

    def align64() -> None:
        payload.extend(bytes((-len(payload)) & 63))

    with safe_open(checkpoint / "model.safetensors", framework="np") as handle:
        for layer in range(vertical.QWEN25_LAYERS):
            align64()
            start = logical_base + len(payload)
            root = f"model.layers.{layer}"
            input_scale = _calibration_scale(calibration, f"{root}.input")
            residual_input_scale = input_scale * INT8_TO_INT16_SCALE
            norm_scale = _calibration_scale(
                calibration, f"{root}.input_layernorm.output"
            )
            norm_wide_scale = norm_scale * INT8_TO_INT16_SCALE
            gamma, gamma_scale, _error = vertical._quantize_gamma_int16(
                handle.get_tensor(f"{root}.input_layernorm.weight")
            )
            payload.extend(gamma)
            payload.extend(
                integer_requant.prepare_qnorm_parameters(
                    residual_input_scale, 0, gamma_scale, 0, norm_wide_scale, 0,
                    "int16", epsilon=epsilon,
                ).pack()
            )
            payload.extend(
                integer_requant.prepare_qrequant_parameters(
                    input_scale, residual_input_scale, 0, "int16",
                    input_dtype="int8",
                ).pack()
            )
            payload.extend(
                integer_requant.prepare_qrequant_parameters(
                    norm_wide_scale, norm_scale, 0, "int8",
                    input_dtype="int16",
                ).pack()
            )
            key_record, value_record = vertical._layer0_kv_record_indices(
                position, kv_capacity, layer=layer
            )
            payload.extend(vertical._rope_coefficient_record(position, theta))
            payload.extend(struct.pack("<II", key_record, value_record))
            for history_position in range(position + 1):
                history_record, history_value_record = (
                    vertical._layer0_kv_record_indices(
                        history_position, kv_capacity, layer=layer
                    )
                )
                payload.extend(
                    struct.pack("<II", history_record, history_value_record)
                )
            align64()
            attention_offset = logical_base + len(payload)
            static_attention = calibration_api.attention_static_scales(
                calibration, layer
            )
            linear_base = layer * 7
            q_raw = float(linears[linear_base]["output_scale"])
            k_raw = float(linears[linear_base + 1]["output_scale"])
            v_raw = float(linears[linear_base + 2]["output_scale"])
            # Q/K are requantized before RoPE. Reserve range for the actual
            # Q15 butterfly, then use the same fixed scales for KV and QK at
            # every position. Reusing the existing records adds no commands.
            q_rope = integer_requant.prepare_q15_rope_input_parameters(
                q_raw, static_attention["query_post_rope"]
            )
            k_rope = integer_requant.prepare_q15_rope_input_parameters(
                k_raw, static_attention["key_post_rope"]
            )
            q_scale, k_scale = q_rope.output_scale, k_rope.output_scale
            score_scale = static_attention["qk_score"]
            online_score_scale = math.ldexp(
                1, max(-8, min(7, int(round(math.log2(score_scale)))))
            )
            probability_scale = static_attention["softmax_probability"]
            context_scale = static_attention["pv_context"]
            attention_records = (
                integer_requant.prepare_qrequant_parameters(
                    q_scale * k_scale / math.sqrt(vertical.QWEN25_HEAD_DIM),
                    online_score_scale if reusable_context else score_scale,
                    0, "int16",
                ),
                integer_requant.prepare_qsoftmax_parameters(
                    score_scale, 0, probability_scale, 0, "int16",
                ),
                integer_requant.prepare_qfp32_requant_parameters(
                    context_scale, 0, "int8",
                ) if reusable_context else
                integer_requant.prepare_qrequant_parameters(
                    probability_scale * v_raw, context_scale, 0, "int8",
                ),
            )
            for record in attention_records:
                payload.extend(record.pack())
            o_output_scale = _calibration_scale(
                calibration, f"{root}.self_attn.o_proj.output"
            )
            o_output_scale *= INT8_TO_INT16_SCALE
            residual_scale = _calibration_scale(
                calibration, f"{root}.post_attention_layernorm.input"
            )
            residual_scale *= INT8_TO_INT16_SCALE
            payload.extend(
                integer_requant.prepare_qrequant_parameters(
                    float(linears[linear_base + 3]["output_scale"]),
                    o_output_scale, 0, "int16",
                    input_dtype="int16",
                ).pack()
            )
            payload.extend(
                integer_requant.prepare_qadd_parameters(
                    residual_input_scale, 0, o_output_scale, 0,
                    residual_scale, 0, "int16",
                ).pack()
            )
            payload.extend(q_rope.requant.pack())
            payload.extend(k_rope.requant.pack())
            align64()
            ffn_offset = logical_base + len(payload)
            post_norm_scale = _calibration_scale(
                calibration, f"{root}.post_attention_layernorm.output"
            )
            post_norm_wide_scale = post_norm_scale * INT8_TO_INT16_SCALE
            post_gamma, post_gamma_scale, _error = vertical._quantize_gamma_int16(
                handle.get_tensor(f"{root}.post_attention_layernorm.weight")
            )
            payload.extend(post_gamma)
            payload.extend(
                integer_requant.prepare_qnorm_parameters(
                    residual_scale, 0, post_gamma_scale, 0,
                    post_norm_wide_scale, 0, "int16", epsilon=epsilon,
                ).pack()
            )
            payload.extend(
                integer_requant.prepare_qrequant_parameters(
                    post_norm_wide_scale, post_norm_scale, 0, "int8",
                    input_dtype="int16",
                ).pack()
            )
            gate_scale = _calibration_scale(
                calibration, f"{root}.mlp.gate_proj.output"
            )
            up_scale = _calibration_scale(
                calibration, f"{root}.mlp.up_proj.output"
            )
            silu_scale = _calibration_scale(
                calibration, f"{root}.mlp.act_fn.output"
            )
            product_scale = _calibration_scale(
                calibration, f"{root}.mlp.down_proj.input"
            )
            down_scale = _calibration_scale(
                calibration, f"{root}.mlp.down_proj.output"
            ) * INT8_TO_INT16_SCALE
            output_scale = _calibration_scale(calibration, f"{root}.output")
            output_scale *= INT8_TO_INT16_SCALE
            silu_params = integer_requant.prepare_qactivation_parameters(
                gate_scale, 0, silu_scale, 0, "int8",
                record_magic=integer_requant.QACT_LUT_PARAMS_MAGIC,
                lut_addr=(
                    vertical.WIDE_FFN_PARAMS_L1
                    + vertical.FFN_SILU_LUT_OFFSET
                ),
            )
            records = (
                integer_requant.prepare_qrequant_parameters(
                    float(linears[linear_base + 4]["output_scale"]),
                    gate_scale, 0, "int8",
                    input_dtype="int16",
                ),
                integer_requant.prepare_qrequant_parameters(
                    float(linears[linear_base + 5]["output_scale"]),
                    up_scale, 0, "int8",
                    input_dtype="int16",
                ),
                silu_params,
                integer_requant.prepare_qmul_parameters(
                    silu_scale, 0, up_scale, 0,
                    product_scale, 0, "int8",
                ),
                integer_requant.prepare_qrequant_parameters(
                    float(linears[linear_base + 6]["output_scale"]),
                    down_scale, 0, "int16",
                    input_dtype="int16",
                ),
                integer_requant.prepare_qadd_parameters(
                    residual_scale, 0, down_scale, 0,
                    output_scale, 0, "int16",
                ),
            )
            for record in records:
                payload.extend(record.pack())
            payload.extend(integer_requant.build_qactivation_silu_lut(silu_params))
            layouts.append(
                {
                    "constants": start,
                    "attention": attention_offset,
                    "qk_requant": attention_offset + 5 * 64,
                    "ffn": ffn_offset,
                    "query_post_rope_scale": q_scale,
                    "key_post_rope_scale": k_scale,
                    "rope_input_limit": q_rope.input_limit,
                    "rope_coefficient_l1_bound": q_rope.coefficient_l1_bound,
                }
            )
        align64()
        final_start = logical_base + len(payload)
        gamma, gamma_scale, _error = vertical._quantize_gamma_int16(
            handle.get_tensor("model.norm.weight")
        )
        payload.extend(gamma)
        final_input_scale = _calibration_scale(
            calibration, f"model.layers.{vertical.QWEN25_LAYERS - 1}.output"
        ) * INT8_TO_INT16_SCALE
        final_output_scale = _calibration_scale(calibration, "model.norm.output")
        # The fused final RMS_A8 operation writes the same static INT8 scale
        # consumed by the LM head. Its M4TS mode bit selects this scale; it
        # does not run the per-token Dynamic-A8 normalization.
        payload.extend(
            integer_requant.prepare_qnorm_parameters(
                final_input_scale, 0, gamma_scale, 0,
                final_output_scale, 0, "int16", epsilon=epsilon,
            ).pack()
        )
        payload.extend(
            pack_m4ts_v2_initial_state(
                total_tiles=1, clipping_ratio=1.0,
                flags=M4TS_STATIC_OUTPUT_SCALE,
            )
        )
        rope_table_offset = logical_base + len(payload)
        if reusable_context:
            for rope_position in range(kv_capacity):
                payload.extend(vertical._rope_coefficient_record(rope_position, theta))
    final_layout = {"constants": final_start}
    if reusable_context:
        final_layout["rope_table"] = rope_table_offset
    return bytes(payload), layouts, final_layout


def _write_repacked_image(
    source_path: Path,
    original: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    planned: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    key: str,
    destination: Path,
    *,
    final_bytes: int,
    appended_offset: int | None = None,
    appended_payload: bytes = b"",
) -> None:
    if len(original) != len(planned):
        raise Qwen25StaticFullTokenError("repack segment tables differ")
    with source_path.open("rb") as source, destination.open("wb") as output:
        for (old_segment, _), (new_segment, _) in zip(
            original, planned, strict=True
        ):
            size = int(old_segment[key]["size_bytes"])
            source.seek(int(old_segment[key]["offset"]))
            payload = source.read(size)
            if len(payload) != size:
                raise Qwen25StaticFullTokenError(
                    f"{source_path} is truncated while repacking {old_segment.get('name')}"
                )
            output.seek(int(new_segment[key]["offset"]))
            output.write(payload)
        if appended_offset is not None:
            output.seek(appended_offset)
            output.write(appended_payload)
        output.truncate(final_bytes)


def _append_aligned(image: bytearray, absolute_start: int, payload: bytes) -> int:
    offset = (absolute_start + len(image) + 63) & ~63
    image.extend(bytes(offset - absolute_start - len(image)))
    image.extend(payload)
    return offset


def _append_window_aligned(
    image: bytearray, absolute_start: int, payload: bytes
) -> int:
    """Append one 64-byte-aligned AREF object without crossing 16 MiB."""

    offset = (absolute_start + len(image) + 63) & ~63
    if offset // GADDR_WINDOW_BYTES != (
        offset + len(payload) - 1
    ) // GADDR_WINDOW_BYTES:
        offset = ((offset // GADDR_WINDOW_BYTES) + 1) * GADDR_WINDOW_BYTES
    image.extend(bytes(offset - absolute_start - len(image)))
    image.extend(payload)
    return offset


def _share_mqr4_dynamic_a8(
    fragment: dict[str, Any], *, name: str, projection_offset: int
) -> None:
    """Retain one DYNAMIC_A8 per distinct decoder activation row.

    Owners snapshot the READY flag and runtime scale fields before Matrix
    mutates its M4TS state.  A reuse consumer loads its own initial state (and
    therefore its own ``total_tiles``), copies only the shared runtime fields,
    then publishes READY.  Matrix descriptors move down by one slot when the
    consumer's Complex descriptor is removed, keeping every declared external
    descriptor range dense for final SoC relocation.
    """

    owner = MQR4_DYNAMIC_A8_OWNER[projection_offset]
    operations = fragment["operations"]
    tensors = fragment["tensors"]
    dynamic_name = f"{name}_dynamic_a8"
    dynamic_index = next(
        (index for index, item in enumerate(operations)
         if item.get("name") == dynamic_name),
        None,
    )
    if dynamic_index is None:
        raise Qwen25StaticFullTokenError(f"{name} has no DYNAMIC_A8 operation")

    state_addr = int(tensors["state"]["addr"])
    shared = MQR4_SHARED_DYNAMIC_STATE_L1
    tensors.update({
        "shared_dynamic_state": {
            "addr": shared, "space": "l1", "dtype": "int8",
            "region_bytes": 64,
        },
        "shared_dynamic_ready": {
            "addr": shared + 8, "space": "l1", "dtype": "int8",
            "region_bytes": 4,
        },
        "shared_dynamic_runtime": {
            "addr": shared + 16, "space": "l1", "dtype": "int8",
            "region_bytes": 16,
        },
        "state_ready": {
            "addr": state_addr + 8, "space": "l1", "dtype": "int8",
            "region_bytes": 4,
        },
        "state_runtime": {
            "addr": state_addr + 16, "space": "l1", "dtype": "int8",
            "region_bytes": 16,
        },
    })
    if owner == projection_offset:
        snapshot_name = f"{name}_snapshot_dynamic_state"
        snapshot = {
            "name": snapshot_name,
            "engine": "dma",
            "opcode": "COPY_1D",
            "depends_on": [dynamic_name],
            "fields": {
                "common": {"src0": "state_l1_bytes", "dst": "shared_dynamic_state"},
                "dma": {"shape": [64], "count": 64},
            },
        }
        operations.insert(dynamic_index + 1, snapshot)
        for operation in operations[dynamic_index + 2:]:
            dependencies = list(operation.get("depends_on", []))
            if dynamic_name in dependencies:
                operation["depends_on"] = [
                    snapshot_name if value == dynamic_name else value
                    for value in dependencies
                ]
        fragment.setdefault("metadata", {})["dynamic_a8_role"] = "owner"
        return

    descriptor_addresses = []
    for operation in operations:
        if operation.get("opcode") != "MQR4_GEMM":
            continue
        fields = operation["fields"]["matrix"]
        descriptor = int(fields["descriptor_addr"])
        if descriptor < 256:
            raise Qwen25StaticFullTokenError(
                f"{name} MQR4 descriptor cannot drop the DYNAMIC_A8 slot"
            )
        fields["descriptor_addr"] = descriptor - 256
        descriptor_addresses.append(descriptor - 256)
    if not descriptor_addresses:
        raise Qwen25StaticFullTokenError(f"{name} has no MQR4 descriptors")

    operations.pop(dynamic_index)
    dma_state_name = f"{name}_dma_state"
    state_index = next(
        (index for index, item in enumerate(operations)
         if item.get("name") == dma_state_name),
        None,
    )
    if state_index is None:
        raise Qwen25StaticFullTokenError(f"{name} has no state load")
    runtime_name = f"{name}_reuse_dynamic_runtime"
    ready_name = f"{name}_reuse_dynamic_ready"
    operations[state_index + 1:state_index + 1] = [
        {
            "name": runtime_name,
            "engine": "dma",
            "opcode": "COPY_1D",
            "depends_on": [dma_state_name],
            "fields": {
                "common": {"src0": "shared_dynamic_runtime", "dst": "state_runtime"},
                "dma": {"shape": [16], "count": 16},
            },
        },
        {
            "name": ready_name,
            "engine": "dma",
            "opcode": "COPY_1D",
            "depends_on": [runtime_name],
            "fields": {
                "common": {"src0": "shared_dynamic_ready", "dst": "state_ready"},
                "dma": {"shape": [4], "count": 4},
            },
        },
    ]
    for operation in operations[state_index + 3:]:
        dependencies = list(operation.get("depends_on", []))
        if dynamic_name in dependencies:
            operation["depends_on"] = [
                ready_name if value == dynamic_name else value
                for value in dependencies
            ]
    fragment.setdefault("metadata", {}).update({
        "dynamic_a8_role": "consumer",
        "dynamic_a8_owner_projection_offset": owner,
        "shared_codes_l1": int(tensors["codes"]["addr"]),
        "shared_state_snapshot_l1": shared,
    })


def _validate_dynamic_a8_reuse_contracts(
    linears: Sequence[Mapping[str, Any]], layer_count: int,
) -> None:
    """Require identical source quantization contracts within reuse groups."""

    for layer in range(layer_count):
        layer_linears = linears[
            layer * MQR4_LINEARS_PER_LAYER:(layer + 1) * MQR4_LINEARS_PER_LAYER
        ]
        for offsets in ((0, 1, 2), (4, 5)):
            source_contracts = {
                (int(layer_linears[offset]["k"]),
                 float(layer_linears[offset]["activation_scale"]),
                 1.0)  # pack_m4ts_v2_initial_state clipping_ratio
                for offset in offsets
            }
            if len(source_contracts) != 1:
                names = ", ".join(
                    str(layer_linears[offset]["name"]) for offset in offsets
                )
                raise Qwen25StaticFullTokenError(
                    f"DYNAMIC_A8 reuse source/scale contract differs for {names}"
                )


def _validate_mqr4_fragment_l1(
    name: str,
    tensors: Mapping[str, Mapping[str, Any]],
    scratch_ranges: Mapping[str, tuple[int, int]],
    *,
    l1_bytes: int = L1_BYTES,
) -> int:
    """Validate declared MQR4 tensor extents against the one-MiB ABI.

    Tile aliases within the core MQR4 workspace are intentional.  The six
    conversion/epilogue scratch allocations, however, must remain disjoint
    from every core tensor and each declared range must include its user.
    """

    scratch_tensor_keys = {
        "input_widened": "input_widened",
        "input_scale_l1": "input_scale",
        "requant_l1": "requant",
        f"{name}_bias_epilogue_ones_l1": "ones",
        f"{name}_bias_epilogue_widened": "output_widened",
        f"{name}_bias_epilogue_fp32_output": "output_fp32",
        "shared_dynamic_state": "shared_dynamic_state",
        "shared_dynamic_ready": "shared_dynamic_state",
        "shared_dynamic_runtime": "shared_dynamic_state",
    }
    maximum_end = 0
    for tensor_name, tensor in tensors.items():
        if tensor.get("space") != "l1":
            continue
        address = tensor.get("addr")
        size = tensor.get("region_bytes")
        if (
            isinstance(address, bool) or not isinstance(address, int)
            or isinstance(size, bool) or not isinstance(size, int) or size <= 0
        ):
            raise Qwen25StaticFullTokenError(
                f"{name} L1 tensor {tensor_name} has no valid declared extent"
            )
        stop = address + size
        _validate_l1_bytes(l1_bytes)
        if address < 0 or stop > l1_bytes:
            raise Qwen25StaticFullTokenError(
                f"{name} L1 tensor {tensor_name} exceeds {l1_bytes // (1 << 20)} MiB"
            )
        maximum_end = max(maximum_end, stop)
        scratch_key = scratch_tensor_keys.get(tensor_name)
        if tensor_name.startswith(("final_output_", f"{name}_bias_epilogue_final_batch_")):
            for bank_name, bank_address in (
                ("final_output", MQR4_BATCH_FINAL_OUTPUT_L1),
                ("final_output_alt", MQR4_BATCH_FINAL_OUTPUT_ALT_L1),
            ):
                if bank_address <= address < bank_address + MQR4_MAX_OUTPUT_COLUMNS * 2:
                    scratch_key = bank_name
                    break
        elif tensor_name == "output_scale" and address == MQR4_OUTPUT_SCALE_ALT_L1:
            scratch_key = "output_scale_alt"
        elif tensor_name.endswith("_bias_epilogue_widened") or tensor_name.startswith(
            f"{name}_bias_epilogue_widened_batch_"
        ):
            alternate_start = MQR4_BATCH_WIDENED_ALT_L1
            alternate_end = (
                alternate_start + MQR4_MAX_OUTPUT_COLUMNS * 4
            )
            scratch_key = (
                "output_widened_alt"
                if alternate_start <= address < alternate_end
                else "output_widened"
            )
        elif tensor_name.endswith("_bias_epilogue_fp32_output") or tensor_name.startswith(
            f"{name}_bias_epilogue_fp32_batch_"
        ):
            alternate_start = MQR4_BATCH_FP32_OUTPUT_ALT_L1
            alternate_end = (
                alternate_start + MQR4_MAX_OUTPUT_COLUMNS * 4
            )
            scratch_key = (
                "output_fp32_alt"
                if alternate_start <= address < alternate_end
                else "output_fp32"
            )
        if (
            scratch_key is None
            and tensor_name.startswith("output_l1_")
            and any(
                bounds[0] <= address < bounds[1]
                for bounds in (
                    scratch_ranges["final_output"],
                    scratch_ranges["final_output_alt"],
                )
            )
        ):
            for bank_name in ("final_output", "final_output_alt"):
                start, stop = scratch_ranges[bank_name]
                if start <= address < stop:
                    scratch_key = bank_name
                    break
        if scratch_key is not None:
            scratch_start, scratch_stop = scratch_ranges[scratch_key]
            if address < scratch_start or stop > scratch_stop:
                raise Qwen25StaticFullTokenError(
                    f"{name} L1 tensor {tensor_name} range [{address:#x}, {stop:#x}) "
                    f"exceeds {scratch_key} scratch [{scratch_start:#x}, {scratch_stop:#x})"
                )
            continue
        for scratch_name, (scratch_start, scratch_stop) in scratch_ranges.items():
            if address < scratch_stop and stop > scratch_start:
                raise Qwen25StaticFullTokenError(
                    f"{name} L1 tensor {tensor_name} overlaps {scratch_name} scratch"
                )
    return maximum_end


def _make_mqr4_profile_resident(
    fragment: dict[str, Any], *, name: str,
) -> int:
    """Replace per-tile profile copies with one contiguous Linear preload."""

    tensors = fragment.get("tensors")
    operations = fragment.get("operations")
    if not isinstance(tensors, dict) or not isinstance(operations, list):
        raise Qwen25StaticFullTokenError(f"{name} MQR4 fragment is malformed")

    tiles: list[int] = []
    for tensor_name in tensors:
        if tensor_name.startswith("profile_ddr_") and tensor_name.endswith("_bytes"):
            middle = tensor_name[len("profile_ddr_"):-len("_bytes")]
            if middle.isdigit():
                tiles.append(int(middle))
    tiles.sort()
    if not tiles or tiles != list(range(len(tiles))):
        raise Qwen25StaticFullTokenError(
            f"{name} MQR4 profile tiles are not dense"
        )

    first_ddr = int(tensors["profile_ddr_0_bytes"]["addr"])
    cursor = first_ddr
    offsets: dict[int, int] = {}
    for tile in tiles:
        source = tensors[f"profile_ddr_{tile}_bytes"]
        address = int(source["addr"])
        size = int(source["region_bytes"])
        if address != cursor or size <= 0:
            raise Qwen25StaticFullTokenError(
                f"{name} MQR4 profile image is not contiguous at tile {tile}"
            )
        offsets[tile] = address - first_ddr
        cursor += size
    total_bytes = cursor - first_ddr
    if MQR4_RESIDENT_PROFILE_L1 + total_bytes > MQR4_RESIDENT_PROFILE_LIMIT:
        raise Qwen25StaticFullTokenError(
            f"{name} MQR4 resident profile exceeds reserved L1 range"
        )

    tensors["profile_ddr_resident_bytes"] = {
        **tensors["profile_ddr_0_bytes"],
        "addr": first_ddr,
        "region_bytes": total_bytes,
    }
    tensors["profile_l1_resident_bytes"] = {
        "addr": MQR4_RESIDENT_PROFILE_L1,
        "space": "l1",
        "dtype": "int8",
        "region_bytes": total_bytes,
    }
    for tile in tiles:
        address = MQR4_RESIDENT_PROFILE_L1 + offsets[tile]
        tensors[f"profile_l1_{tile}_bytes"]["addr"] = address
        tensors[f"profile_{tile}"]["addr"] = address

    profile_names = {f"{name}_dma_profile_{tile}" for tile in tiles}
    first_index = next(
        (index for index, item in enumerate(operations)
         if item.get("name") == f"{name}_dma_profile_0"),
        None,
    )
    if first_index is None:
        raise Qwen25StaticFullTokenError(
            f"{name} MQR4 profile DMA chain is missing"
        )
    first = operations[first_index]
    preload_name = f"{name}_dma_profile_resident"
    preload = {
        "name": preload_name,
        "engine": "dma",
        "opcode": "COPY_1D",
        "depends_on": list(first.get("depends_on", [])),
        "fields": {
            "common": {
                "src0": "profile_ddr_resident_bytes",
                "dst": "profile_l1_resident_bytes",
            },
            "dma": {"shape": [total_bytes], "count": total_bytes},
        },
    }
    operations[:] = [
        item for item in operations if str(item.get("name")) not in profile_names
    ]
    operations.insert(first_index, preload)

    # Tile 1's alternate weight buffer was originally ready directly from
    # dma_state.  Serialize that refill behind the resident profile preload;
    # later weight tiles are already released by the tile-2 Matrix consumer.
    if len(tiles) > 1:
        weight_one = next(
            item for item in operations
            if item.get("name") == f"{name}_dma_weight_1"
        )
        weight_one["depends_on"] = [preload_name]

    for tile in tiles:
        matrix_name = f"{name}_accum_{tile}"
        matrix = next(
            (item for item in operations if item.get("name") == matrix_name),
            None,
        )
        if matrix is None:
            raise Qwen25StaticFullTokenError(
                f"{name} MQR4 Matrix tile {tile} is missing"
            )
        dependencies = [
            str(value) for value in matrix.get("depends_on", [])
            if str(value) not in profile_names
        ]
        dependency = (
            preload_name if tile == 0 else f"{name}_dma_weight_{tile}"
        )
        if dependency not in dependencies:
            dependencies.append(dependency)
        matrix["depends_on"] = dependencies
    return total_bytes


def _decode_composition_mqr3_profile(
    composition: Mapping[str, Any], linear_index: int, linear: Mapping[str, Any],
    parameter_path: Path,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Recover static W scale/ZP from the exact MQR3 records used by v7.

    The composition may contain SmoothQuant/output-reconstruction W4 codes and
    scales which deliberately differ from the source checkpoint.  MQR3 stores
    ``sA*sW/sY`` at Q31 bit-9 precision, so recovering ``sW`` from that record
    keeps the deployed codebook and its effective scale contract together.
    """

    n = int(linear["n"])
    group_count = int(linear["group_count"])
    activation_scale = float(linear["activation_scale"])
    output_scale = float(linear["output_scale"])
    scales = np.zeros((group_count, n), dtype=np.float64)
    zero_points = np.zeros((group_count, n), dtype=np.int8)
    covered = np.zeros(n, dtype=np.bool_)
    max_ratio_error = 0.0
    segments = composition.get("segments")
    if not isinstance(segments, list):
        raise Qwen25StaticFullTokenError("composition has no segment table")
    selected = [
        segment for segment in segments
        if int(segment.get("linear_index", -1)) == linear_index
    ]
    if not selected:
        raise Qwen25StaticFullTokenError(f"{linear['name']} has no MQR3 segments")
    with parameter_path.open("rb") as stream:
        for segment in sorted(selected, key=lambda item: int(item["columns"][0])):
            if segment.get("matrix_requant", {}).get("record_format") != "MQR3":
                raise Qwen25StaticFullTokenError(
                    f"{linear['name']} source profile is not MQR3"
                )
            column_start, column_stop = map(int, segment["columns"])
            image = segment["parameter_image"]
            cursor = int(image["offset"])
            end = cursor + int(image["size_bytes"])
            if bool(linear.get("has_bias")):
                cursor += (column_stop - column_start) * 4
            for tile_start in range(column_start, column_stop, 16):
                columns = min(16, column_stop - tile_start)
                for group in range(group_count):
                    stream.seek(cursor)
                    record = stream.read(64)
                    if len(record) != 64:
                        raise Qwen25StaticFullTokenError(
                            f"{linear['name']} MQR3 record is truncated"
                        )
                    cursor += 64
                    for lane, word in enumerate(struct.unpack("<16I", record)):
                        if lane >= columns:
                            break
                        encoded_multiplier = word & ((1 << 22) - 1)
                        shift = ((word >> 22) & 0xF) + 23
                        zp = (word >> 26) & 0xF
                        if zp & 0x8:
                            zp -= 16
                        column = tile_start + lane
                        ratio = float(encoded_multiplier << 9) / float(1 << shift)
                        # MQR4 stores the static W scale as FP32, matching the
                        # native deployment package.  Keeping the recovered
                        # division in binary64 leaks artificial low Q31 bits
                        # into the compact-v3 encoder even though no deployed
                        # parameter can carry them.
                        scale = float(np.float32(
                            ratio * output_scale / activation_scale
                        ))
                        if not np.isfinite(scale) or scale <= 0.0:
                            raise Qwen25StaticFullTokenError(
                                f"{linear['name']} has invalid recovered W scale"
                            )
                        scales[group, column] = scale
                        zero_points[group, column] = zp
                        reconstructed = activation_scale * scale / output_scale
                        max_ratio_error = max(max_ratio_error, abs(reconstructed - ratio))
                covered[tile_start:tile_start + columns] = True
            if cursor != end:
                raise Qwen25StaticFullTokenError(
                    f"{linear['name']} MQR3 segment layout mismatch: {cursor} != {end}"
                )
    if not bool(np.all(covered)):
        raise Qwen25StaticFullTokenError(f"{linear['name']} MQR3 columns are incomplete")
    return scales, zero_points, max_ratio_error


def audit_decoder_mqr4_sources(
    composition_dir: Path,
    composition: Mapping[str, Any],
) -> dict[str, Any]:
    """Audit all decoder W4/MQR3 sources before a 24-layer static link.

    This intentionally does not claim that the resulting address plan is a
    runnable mixed decoder/LM-head image.  It proves that every decoder
    Linear can enter MQR4 without W4 recoding and that its effective MQR3
    scale/zero-point contract is recoverable.  The independent compact-window
    plan gives the later physical linker a checked baseline.
    """

    linears = composition.get("linears")
    artifacts = composition.get("artifacts")
    if not isinstance(linears, list) or len(linears) != QWEN25_LINEAR_COUNT:
        raise Qwen25StaticFullTokenError("composition must contain 169 Linears")
    if [item.get("name") for item in linears] != _expected_linear_names():
        raise Qwen25StaticFullTokenError(
            "composition Linear order is not the Qwen2.5 24-layer contract"
        )
    if not isinstance(artifacts, Mapping):
        raise Qwen25StaticFullTokenError("composition has no artifact table")
    weight_artifact = artifacts.get("weights")
    parameter_artifact = artifacts.get("parameters")
    if (
        not isinstance(weight_artifact, Mapping)
        or not isinstance(parameter_artifact, Mapping)
    ):
        raise Qwen25StaticFullTokenError("composition has no weight/parameter artifact")
    weight_path = composition_dir / str(weight_artifact.get("file", ""))
    parameter_path = composition_dir / str(parameter_artifact.get("file", ""))
    if not weight_path.is_file() or not parameter_path.is_file():
        raise Qwen25StaticFullTokenError("composition weight/parameter artifact is missing")

    records: list[dict[str, Any]] = []
    packed_cursor = 0
    raw_weight_bytes = 0
    max_ratio_error = 0.0
    with weight_path.open("rb") as weights:
        for linear_index, linear in enumerate(linears[:MQR4_DECODER_LINEAR_COUNT]):
            name = str(linear["name"])
            scales, zero_points, ratio_error = _decode_composition_mqr3_profile(
                composition, linear_index, linear, parameter_path
            )
            ranges = linear.get("artifact_ranges")
            if (
                not isinstance(ranges, Mapping)
                or not isinstance(ranges.get("weights"), Mapping)
            ):
                raise Qwen25StaticFullTokenError(f"{name} has no weight artifact range")
            source_range = ranges["weights"]
            weights.seek(int(source_range["offset"]))
            tile_major = weights.read(int(source_range["size_bytes"]))
            k, n = int(linear["k"]), int(linear["n"])
            group_count = int(linear["group_count"])
            if len(tile_major) != k * n // 2:
                raise Qwen25StaticFullTokenError(f"{name} W4 panel is truncated")

            candidate = (packed_cursor + 63) & ~63
            if candidate // GADDR_WINDOW_BYTES != (
                candidate + len(tile_major) - 1
            ) // GADDR_WINDOW_BYTES:
                candidate = (
                    (candidate // GADDR_WINDOW_BYTES) + 1
                ) * GADDR_WINDOW_BYTES
            records.append({
                "linear_index": linear_index,
                "layer": linear_index // MQR4_LINEARS_PER_LAYER,
                "projection": name.rsplit(".", 1)[-1],
                "name": name,
                "k": k,
                "n": n,
                "group_count": group_count,
                "weight_offset": candidate,
                "weight_window": candidate // GADDR_WINDOW_BYTES,
                "weight_window_offset": candidate % GADDR_WINDOW_BYTES,
                "weight_bytes": len(tile_major),
                "composition_weight_sha256": _sha256(tile_major),
                "tile_major_weight_sha256": _sha256(tile_major),
                "composition_weight_layout": "tile_major_group_inner_w4a8",
                "weight_code_roundtrip_exact": True,
                "weight_zero_point_min": int(np.min(zero_points)),
                "weight_zero_point_max": int(np.max(zero_points)),
                "recovered_scale_min": float(np.min(scales)),
                "recovered_scale_max": float(np.max(scales)),
                "mqr3_ratio_recovery_max_abs_error": float(ratio_error),
            })
            packed_cursor = candidate + len(tile_major)
            raw_weight_bytes += len(tile_major)
            max_ratio_error = max(max_ratio_error, ratio_error)

    return {
        "schema": "transformer_npu.qwen25_decoder_mqr4_source_audit.v1",
        "decoder_layers": vertical.QWEN25_LAYERS,
        "linear_count": len(records),
        "projection_order": list(MQR4_LAYER0_PROJECTIONS),
        "source_profile": "composition_mqr3_fixed_ratio_recovered",
        "weight_code_transform": "identity_tile_major_no_requantization",
        "all_weight_code_roundtrips_exact": all(
            record["weight_code_roundtrip_exact"] for record in records
        ),
        "raw_weight_bytes": raw_weight_bytes,
        "compact_windowed_weight_bytes": packed_cursor,
        "compact_weight_window_count": (
            (packed_cursor + GADDR_WINDOW_BYTES - 1) // GADDR_WINDOW_BYTES
        ),
        "fits_sixteen_weight_windows": packed_cursor <= 16 * GADDR_WINDOW_BYTES,
        "mqr3_ratio_recovery_max_abs_error": float(max_ratio_error),
        "records": records,
        "executable": False,
        "fail_closed_at": "mixed_decoder_lm_head_weight_image_binding",
    }


def _layer0_mqr4_static_link(
    checkpoint: Path,
    composition_dir: Path,
    composition: Mapping[str, Any],
    *,
    repacked_weight_bytes: int,
    static_parameter_bytes: int,
    embedding_bytes: int,
    layer_count: int = 1,
    mixed_weight_plan: Mapping[str, Any] | None = None,
    reusable_context: bool = False,
    l1_bytes: int = L1_BYTES,
) -> dict[str, Any]:
    """Link real decoder AWQ Linears for the main command graph.

    The returned weight/parameter suffixes are appended to the existing full
    token images.  External descriptor pointers use the exact layout of the
    CModel full-token runner; their parameter-relative offsets are retained so
    a final SoC packager can relocate them instead of treating this partial
    candidate as a release package.
    """

    linears = composition.get("linears")
    if not isinstance(linears, list) or len(linears) != QWEN25_LINEAR_COUNT:
        raise Qwen25StaticFullTokenError("composition must contain 169 Linears")
    artifacts = composition.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise Qwen25StaticFullTokenError("composition has no artifact table")
    weight_artifact = artifacts.get("weights")
    parameter_artifact = artifacts.get("parameters")
    if not isinstance(weight_artifact, Mapping) or not isinstance(parameter_artifact, Mapping):
        raise Qwen25StaticFullTokenError("composition has no weight/parameter artifact")
    weight_path = composition_dir / str(weight_artifact.get("file", ""))
    parameter_path = composition_dir / str(parameter_artifact.get("file", ""))
    if not weight_path.is_file() or not parameter_path.is_file():
        raise Qwen25StaticFullTokenError("composition weight/parameter artifact is missing")

    if layer_count < 1 or layer_count > vertical.QWEN25_LAYERS:
        raise Qwen25StaticFullTokenError("MQR4 link layer count is invalid")
    linear_count = layer_count * MQR4_LINEARS_PER_LAYER
    _validate_dynamic_a8_reuse_contracts(linears, layer_count)
    mixed_placements: dict[int, Mapping[str, Any]] = {}
    if mixed_weight_plan is not None:
        values = mixed_weight_plan.get("decoder_linears")
        if not isinstance(values, list) or len(values) < linear_count:
            raise Qwen25StaticFullTokenError(
                "mixed weight plan does not cover requested decoder Linears"
            )
        mixed_placements = {
            int(value["linear_index"]): value for value in values
        }
        if sorted(mixed_placements)[:linear_count] != list(range(linear_count)):
            raise Qwen25StaticFullTokenError(
                "mixed weight plan decoder indices are not contiguous"
            )

    weight_suffix = bytearray()
    records: list[dict[str, Any]] = []
    for index, linear in enumerate(linears[:linear_count]):
        name = str(linear["name"])
        scales, zero_points, max_ratio_error = _decode_composition_mqr3_profile(
            composition, index, linear, parameter_path
        )
        source_output_scale = float(linear["output_scale"])
        if reusable_context and index % MQR4_LINEARS_PER_LAYER == 2:
            # Reusable ONLINE_SOFTMAX_PV carries a signed six-bit power-of-two
            # V exponent inline.  Make the MQR4 producer emit codes in that
            # exact scale domain, instead of merely reinterpreting codes that
            # were produced for an unrelated calibrated FP32 scale.
            exponent = max(
                -32, min(31, int(round(math.log2(source_output_scale))))
            )
            linear["output_scale"] = math.ldexp(1.0, exponent)
        ranges = linear.get("artifact_ranges")
        if not isinstance(ranges, Mapping) or not isinstance(ranges.get("weights"), Mapping):
            raise Qwen25StaticFullTokenError(f"{name} has no weight artifact range")
        weight_range = ranges["weights"]
        offset = int(weight_range["offset"])
        size = int(weight_range["size_bytes"])
        with weight_path.open("rb") as source:
            source.seek(offset)
            tile_major = source.read(size)
        k, n = int(linear["k"]), int(linear["n"])
        group_count = int(linear["group_count"])
        expected_bytes = k * n // 2
        if len(tile_major) != expected_bytes:
            raise Qwen25StaticFullTokenError(
                f"{name} W4 panel has {len(tile_major)} bytes, expected {expected_bytes}"
            )
        if mixed_weight_plan is None:
            current = repacked_weight_bytes + len(weight_suffix)
            candidate = (current + 63) & ~63
            if candidate // GADDR_WINDOW_BYTES != (
                candidate + len(tile_major) - 1
            ) // GADDR_WINDOW_BYTES:
                candidate = (
                    (candidate // GADDR_WINDOW_BYTES) + 1
                ) * GADDR_WINDOW_BYTES
            weight_suffix.extend(bytes(candidate - current))
            weight_suffix.extend(tile_major)
        else:
            placement = mixed_placements[index]
            candidate = int(placement["weight"]["image_offset"])
            if (
                int(placement["weight"]["size_bytes"]) != len(tile_major)
                or int(placement["weight"]["weight_window"])
                != candidate // GADDR_WINDOW_BYTES
                or int(placement["weight"]["byte_offset"])
                != candidate % GADDR_WINDOW_BYTES
            ):
                raise Qwen25StaticFullTokenError(
                    f"{name} mixed weight placement is inconsistent"
                )
        records.append({
            "linear_index": index,
            "linear": linear,
            "weight_scales": scales,
            "weight_zero_points": zero_points,
            "mqr3_ratio_recovery_max_abs_error": max_ratio_error,
            "source_output_scale": source_output_scale,
            "runtime_output_scale": float(linear["output_scale"]),
            "weight_offset": candidate,
            "weight_bytes": len(tile_major),
            # The compositor already emits [tile,group] W4A8 panels.  MQR4
            # consumes that order directly; another permutation corrupts all
            # groups after the first output tile.
            "composition_weight_sha256": _sha256(tile_major),
            "tile_major_weight_sha256": _sha256(tile_major),
            "composition_weight_layout": "tile_major_group_inner_w4a8",
            "dynamic_a8_owner": (
                MQR4_DYNAMIC_A8_OWNER[index % MQR4_LINEARS_PER_LAYER]
                == index % MQR4_LINEARS_PER_LAYER
            ),
            "dynamic_a8_owner_projection_offset": MQR4_DYNAMIC_A8_OWNER[
                index % MQR4_LINEARS_PER_LAYER
            ],
        })
    final_weight_bytes = (
        int(mixed_weight_plan["shared_image"]["size_bytes"])
        if mixed_weight_plan is not None
        else repacked_weight_bytes + len(weight_suffix)
    )
    if final_weight_bytes > 16 * GADDR_WINDOW_BYTES:
        raise Qwen25StaticFullTokenError(
            "layer0 MQR4 weights exceed the sixteen weight windows"
        )

    scratch_ranges = {
        "requant": (MQR4_REQUANT_PARAMS_L1, MQR4_REQUANT_PARAMS_L1 + 64),
        "final_output": (
            MQR4_BATCH_FINAL_OUTPUT_L1,
            MQR4_BATCH_FINAL_OUTPUT_L1 + MQR4_MAX_OUTPUT_COLUMNS * 2,
        ),
        "final_output_alt": (
            MQR4_BATCH_FINAL_OUTPUT_ALT_L1,
            MQR4_BATCH_FINAL_OUTPUT_ALT_L1 + MQR4_MAX_OUTPUT_COLUMNS * 2,
        ),
        "output_scale_alt": (
            MQR4_OUTPUT_SCALE_ALT_L1,
            MQR4_OUTPUT_SCALE_ALT_L1 + 16,
        ),
        "output_widened": (
            MQR4_BATCH_WIDENED_L1,
            MQR4_BATCH_WIDENED_L1 + MQR4_MAX_OUTPUT_COLUMNS * 4,
        ),
        "output_widened_alt": (
            MQR4_BATCH_WIDENED_ALT_L1,
            MQR4_BATCH_WIDENED_ALT_L1 + MQR4_MAX_OUTPUT_COLUMNS * 4,
        ),
        "output_fp32": (
            MQR4_BATCH_FP32_OUTPUT_L1,
            MQR4_BATCH_FP32_OUTPUT_L1 + MQR4_MAX_OUTPUT_COLUMNS * 4,
        ),
        "output_fp32_alt": (
            MQR4_BATCH_FP32_OUTPUT_ALT_L1,
            MQR4_BATCH_FP32_OUTPUT_ALT_L1 + MQR4_MAX_OUTPUT_COLUMNS * 4,
        ),
        "ones": (
            MQR4_BATCH_ONES_L1,
            MQR4_BATCH_ONES_L1 + MQR4_BATCH_ONES_BYTES,
        ),
        "shared_dynamic_state": (
            MQR4_SHARED_DYNAMIC_STATE_L1,
            MQR4_SHARED_DYNAMIC_STATE_L1 + 64,
        ),
    }
    ordered_scratch = sorted(scratch_ranges.items(), key=lambda item: item[1][0])
    for index, (name, (start, stop)) in enumerate(ordered_scratch):
        _validate_l1_bytes(l1_bytes)
        if start % 64 or stop > l1_bytes:
            raise Qwen25StaticFullTokenError(
                f"MQR4 scratch {name} is outside {l1_bytes // (1 << 20)} MiB L1"
            )
        if index and start < ordered_scratch[index - 1][1][1]:
            raise Qwen25StaticFullTokenError("MQR4 scratch ranges overlap")
        if start < 0xF0200 and stop > 0xF0000:
            raise Qwen25StaticFullTokenError(
                f"MQR4 scratch {name} overlaps attention KV staging"
            )

    parameter_suffix = bytearray()
    parameter_start = (static_parameter_bytes + 63) & ~63
    parameter_suffix.extend(bytes(parameter_start - static_parameter_bytes))
    append_parameter = (
        _append_window_aligned
        if mixed_weight_plan is not None else _append_aligned
    )
    with safe_open(checkpoint / "model.safetensors", framework="np") as handle:
        for record in records:
            linear = record["linear"]
            name = str(linear["name"])
            profile, _ = pack_mqr4_v3_tiled_profiles(
                record["weight_scales"], record["weight_zero_points"]
            )
            state = pack_m4ts_v2_initial_state(
                total_tiles=(int(linear["n"]) + 15) // 16, clipping_ratio=1.0,
                source_scale=float(linear["activation_scale"]),
            )
            has_bias = bool(linear.get("has_bias"))
            raw_bias = (
                handle.get_tensor(f"{name}.bias").reshape(-1).tolist()
                if has_bias else [0.0]
            )
            output_scale = float(linear["output_scale"])
            output_zero_point = int(linear.get("output_zero_point", 0))
            if output_zero_point != 0:
                raise Qwen25StaticFullTokenError(
                    f"{name} streamed F2I epilogue requires symmetric output"
                )
            inverse_output_scale = 1.0 / output_scale
            bias, local_ones = pack_mqr4_bias_epilogue_constants(
                [float(value) * inverse_output_scale for value in raw_bias],
                ones_count=MQR4_BATCH_COLUMNS,
                multiplicand=inverse_output_scale,
            )
            # MQR4's FP32 scale epilogue emits codes in the composition
            # Linear's raw output scale.  Gate/up therefore remain INT16 here
            # and pass through the layer's calibrated INT16 -> INT8
            # requantizer before SiLU/SwiGLU.  Writing these raw codes directly
            # to INT8 silently saturated/truncated most MLP elements.
            output_dtype = "int16"
            record.update({
                "profile_offset": append_parameter(
                    parameter_suffix, static_parameter_bytes, profile
                ),
                "profile_bytes": len(profile),
                "state_offset": append_parameter(
                    parameter_suffix, static_parameter_bytes, state
                ),
                "bias_offset": (
                    append_parameter(parameter_suffix, static_parameter_bytes, bias)
                    if has_bias else 0
                ),
                "bias_bytes": len(bias) if has_bias else 0,
                "has_bias": has_bias,
                "ones_offset": append_parameter(
                    parameter_suffix, static_parameter_bytes, local_ones
                ),
                "output_dtype": output_dtype,
            })
    for record in records:
        tiles = (int(record["linear"]["n"]) + 15) // 16
        # Each Linear keeps one full descriptor for ACCUM tile0.  REDUCE
        # tile0 and FINAL tile0 use MQR4_INLINE; later tiled ACCUM/FINAL
        # commands use MQR4_CONTINUE and carry only four L1 addresses.
        descriptor_bytes = (
            1 + int(bool(record["dynamic_a8_owner"]))
        ) * 256
        descriptor_offset = append_parameter(
            parameter_suffix, static_parameter_bytes, bytes(descriptor_bytes)
        )
        record["descriptor_offset"] = descriptor_offset
        record["descriptor_bytes"] = descriptor_bytes

    # One static Complex descriptor drives the fused final RMS_A8 operation.
    # Keep it in the same authenticated parameter image as the MQR4 records so
    # Q25FUL1/Q25FUL2 relocation can patch it without a new memory section.
    final_norm_descriptor_offset = append_parameter(
        parameter_suffix, static_parameter_bytes, bytes(256)
    )

    weight_base = (embedding_bytes + 63) & ~63
    parameter_base = (weight_base + final_weight_bytes + 63) & ~63
    fragments: list[dict[str, Any]] = []
    input_l1 = (
        vertical.Q_PROJ_INPUT_L1,
        vertical.Q_PROJ_INPUT_L1,
        vertical.Q_PROJ_INPUT_L1,
        vertical.ATTENTION_CONTEXT_L1,
        0xB9800,
        0xB9800,
        0xD4000,
    )
    output_l1 = (
        vertical.Q_PACKED_L1,
        vertical.K_PACKED_L1,
        vertical.V_PACKED_L1,
        0xA8000,
        vertical.GATE_PACKED_L1,
        vertical.UP_PACKED_L1,
        0xD8400,
    )
    descriptor_records: list[dict[str, Any]] = []
    for record in records:
        projection_offset = int(record["linear_index"]) % MQR4_LINEARS_PER_LAYER
        # Q/K/V may be issued concurrently, so each Linear keeps its own ones
        # ready dependency. Bias-free projections use FP32_MUL_SCALE and do
        # not allocate or preload a zero destination operand.
        source_l1 = input_l1[projection_offset]
        target_l1 = output_l1[projection_offset]
        linear = record["linear"]
        name = str(linear["name"])
        short = name.rsplit(".", 1)[-1]
        k, n = int(linear["k"]), int(linear["n"])
        window = int(record["weight_offset"]) // GADDR_WINDOW_BYTES
        descriptor_physical = parameter_base + int(record["descriptor_offset"])
        fragment = build_mqr4_v2_tiled_document(
            name=short, k=k, n=n,
            source_ddr=0,
            weight_ddr=int(record["weight_offset"]) % GADDR_WINDOW_BYTES,
            profile_ddr=int(record["profile_offset"]) % GADDR_WINDOW_BYTES,
            state_ddr=int(record["state_offset"]) % GADDR_WINDOW_BYTES,
            output_ddr=0,
            descriptor_ddr=descriptor_physical,
            wide_spill_ddr=0, shift_spill_ddr=0,
            source_l1=mqr4_v2_graph.L1_LAYOUT["source"],
            weight_l1=mqr4_v2_graph.L1_LAYOUT["weight"],
            weight_l1_alt=mqr4_v2_graph.L1_LAYOUT["weight_alt"],
            profile_l1=mqr4_v2_graph.L1_LAYOUT["profile"],
            profile_l1_alt=mqr4_v2_graph.L1_LAYOUT["profile_alt"],
            state_l1=mqr4_v2_graph.L1_LAYOUT["state"],
            codes_l1=mqr4_v2_graph.L1_LAYOUT["codes"],
            wide_l1=mqr4_v2_graph.L1_LAYOUT["wide"],
            shifts_l1=mqr4_v2_graph.L1_LAYOUT["shift"],
            summaries_l1=mqr4_v2_graph.L1_LAYOUT["summary"],
            output_l1=mqr4_v2_graph.L1_LAYOUT["output"],
            final_output_l1=(
                (
                    MQR4_BATCH_FINAL_OUTPUT_L1,
                    MQR4_BATCH_FINAL_OUTPUT_ALT_L1,
                )[projection_offset % 2]
            ),
            output_scale_l1=(
                (
                    mqr4_v2_graph.L1_LAYOUT["output_scale"],
                    MQR4_OUTPUT_SCALE_ALT_L1,
                )[projection_offset % 2]
            ),
            profile_entry_bytes=MQR4_V3_ENTRY_BYTES,
        )
        _share_mqr4_dynamic_a8(
            fragment,
            name=short,
            projection_offset=projection_offset,
        )
        fused_rms_a8 = _fused_rms_a8_binding(
            fragment,
            layer=int(record["linear_index"]) // MQR4_LINEARS_PER_LAYER,
            projection_offset=projection_offset,
            name=short,
        )
        # Non-Norm owners consume the preceding static INT8 result directly.
        # Q/gate instead bind their descriptor to the INT16 residual, gamma
        # and QNorm record, producing Matrix-ready A8 codes in one stream.
        fragment["operations"] = [
            item for item in fragment["operations"]
            if item["name"] != f"{short}_dma_source"
        ]
        fragment["tensors"].pop("source_ddr_bytes", None)
        fragment["tensors"].pop("source_l1_bytes", None)
        if not fused_rms_a8:
            fragment["tensors"].update({
                "static_input": {
                    "addr": source_l1, "space": "l1", "dtype": "int8",
                    "region_bytes": k,
                },
            })
        dynamic = next(
            (item for item in fragment["operations"]
             if item["name"] == f"{short}_dynamic_a8"),
            None,
        )
        if dynamic is not None and not fused_rms_a8:
            dynamic["fields"]["common"]["src0"] = "static_input"
        profile_resident_bytes = _make_mqr4_profile_resident(
            fragment, name=short
        )
        fragment = add_mqr4_v2_batched_bias_epilogue(
            fragment, name=short, n=n,
            bias_ddr=int(record["bias_offset"]) % GADDR_WINDOW_BYTES,
            ones_ddr=int(record["ones_offset"]) % GADDR_WINDOW_BYTES,
            output_ddr=0,
            widened_l1=(MQR4_BATCH_WIDENED_L1,
                        MQR4_BATCH_WIDENED_ALT_L1)[projection_offset % 2],
            fp32_output_l1=(MQR4_BATCH_FP32_OUTPUT_L1,
                            MQR4_BATCH_FP32_OUTPUT_ALT_L1)[projection_offset % 2],
            ones_l1=MQR4_BATCH_ONES_L1,
            bias_present=bool(record["has_bias"]),
            ones_preloaded=False,
            batch_columns=MQR4_BATCH_COLUMNS,
        )
        for tensor_name, tensor in fragment["tensors"].items():
            if tensor.get("space") != "ddr":
                continue
            if tensor_name.startswith("weight_ddr_"):
                tensor["base_select"] = "weight"
                tensor["weight_window"] = window
            else:
                tensor["base_select"] = "kv"
                if tensor_name.startswith("profile_ddr_"):
                    tensor["kv_window"] = (
                        int(record["profile_offset"]) // GADDR_WINDOW_BYTES
                    )
                elif tensor_name == "state_ddr_bytes":
                    tensor["kv_window"] = (
                        int(record["state_offset"]) // GADDR_WINDOW_BYTES
                    )
                elif "bias_epilogue_bias_ddr_" in tensor_name:
                    tensor["kv_window"] = (
                        int(record["bias_offset"]) // GADDR_WINDOW_BYTES
                    )
                elif tensor_name.endswith("bias_epilogue_ones_ddr"):
                    tensor["kv_window"] = (
                        int(record["ones_offset"]) // GADDR_WINDOW_BYTES
                    )
                else:
                    tensor.setdefault("kv_window", 0)
        f2i_before: dict[str, dict[str, Any]] = {}
        for batch, start in enumerate(range(0, n, MQR4_BATCH_COLUMNS)):
            output_name = f"{short}_bias_epilogue_output_ddr_batch_{batch}"
            fragment["tensors"].pop(output_name, None)
            op_name = f"{short}_dma_output_batch_{batch}"
            operation = next(item for item in fragment["operations"] if item["name"] == op_name)
            columns = min(MQR4_BATCH_COLUMNS, n - start)
            fp32_source = operation["fields"]["common"]["src0"]
            f2i_name = f"{short}_f2i_output_batch_{batch}"
            f2i_scratch = {
                "addr": (
                    MQR4_BATCH_WIDENED_L1,
                    MQR4_BATCH_WIDENED_ALT_L1,
                )[projection_offset % 2] + start * 4,
                "space": "l1", "dtype": "int32",
                "region_bytes": columns * 4,
            }
            f2i_operation = {
                "name": f2i_name,
                "engine": "complex",
                "opcode": "F2I",
                "depends_on": list(operation.get("depends_on", [])),
                "fields": {
                    "common": {"src0": fp32_source, "dst": f2i_scratch},
                    "complex": {
                        "rows": 1, "length": columns, "fraction_bits": 0,
                    },
                },
            }
            operation["depends_on"] = [f2i_name]
            operation["fields"] = {
                "common": {
                    "src0": f2i_scratch,
                    "dst": {"addr": target_l1 + start * (1 if record["output_dtype"] == "int8" else 2),
                            "space": "l1", "dtype": record["output_dtype"]},
                },
                "dma": {"shape": [columns], "count": columns},
            }
            f2i_before[op_name] = f2i_operation
        rewritten_epilogue: list[dict[str, Any]] = []
        for operation in fragment["operations"]:
            before = f2i_before.get(str(operation.get("name", "")))
            if before is not None:
                rewritten_epilogue.append(before)
            rewritten_epilogue.append(operation)
        fragment["operations"] = rewritten_epilogue

        l1_declared_region_end = _validate_mqr4_fragment_l1(
            short, fragment["tensors"], scratch_ranges
        )

        ordered = copy.deepcopy(fragment)
        ordered.setdefault("target", {})["compiler_managed_command_id_reuse"] = True
        for command_id, operation in enumerate(ordered["operations"]):
            operation.pop("depends_on", None)
            operation["flags"] = {"ordered": True}
            operation["command_id"] = command_id % 1024
        compiled_fragment, _ = npu_assembler.compile_document(ordered)
        descriptors = b"".join(
            item.descriptor for item in compiled_fragment if item.descriptor
        )
        if len(descriptors) != int(record["descriptor_bytes"]):
            raise Qwen25StaticFullTokenError(
                f"{name} MQR4 descriptor byte count mismatch"
            )
        mqr4_full_command_count = sum(
            item.get("opcode") == "MQR4_GEMM"
            for item in fragment["operations"]
        )
        mqr4_continue_command_count = sum(
            item.get("opcode") == "MQR4_CONTINUE"
            for item in fragment["operations"]
        )
        mqr4_inline_command_count = sum(
            item.get("opcode") == "MQR4_INLINE"
            for item in fragment["operations"]
        )
        mqr4_command_count = (
            mqr4_full_command_count + mqr4_continue_command_count +
            mqr4_inline_command_count
        )
        dynamic_a8_command_count = sum(
            item.get("opcode") in ("DYNAMIC_A8", "RMS_A8")
            for item in fragment["operations"]
        )
        rms_a8_command_count = sum(
            item.get("opcode") == "RMS_A8"
            for item in fragment["operations"]
        )
        descriptor_count = len(descriptors) // 256
        expected_dynamic_count = int(bool(record["dynamic_a8_owner"]))
        if dynamic_a8_command_count != expected_dynamic_count or descriptor_count != (
            mqr4_full_command_count + dynamic_a8_command_count
        ):
            raise Qwen25StaticFullTokenError(
                f"{name} MQR4 descriptor/command count mismatch"
            )
        relative = int(record["descriptor_offset"]) - static_parameter_bytes
        parameter_suffix[relative:relative + len(descriptors)] = descriptors
        fragment["metadata"] = {
            "linear_index": int(record["linear_index"]),
            "name": name,
            "k": k,
            "n": n,
            "group_count": int(linear["group_count"]),
            "tile_count": (n + 15) // 16,
            "weight_window": window,
            "weight_window_offset": int(record["weight_offset"]) % GADDR_WINDOW_BYTES,
            "weight_bytes": int(record["weight_bytes"]),
            "weight_code_transform": "identity_tile_major_no_requantization",
            "composition_weight_sha256": record["composition_weight_sha256"],
            "tile_major_weight_sha256": record["tile_major_weight_sha256"],
            "descriptor_parameter_offset": int(record["descriptor_offset"]),
            "descriptor_kv_window": (
                int(record["descriptor_offset"]) // GADDR_WINDOW_BYTES
            ),
            "descriptor_bytes": len(descriptors),
            "descriptor_count": descriptor_count,
            "mqr4_gemm_command_count": mqr4_command_count,
            "mqr4_full_descriptor_command_count": mqr4_full_command_count,
            "mqr4_continue_command_count": mqr4_continue_command_count,
            "mqr4_inline_command_count": mqr4_inline_command_count,
            "dynamic_a8_command_count": dynamic_a8_command_count,
            "rms_a8_command_count": rms_a8_command_count,
            "dynamic_a8_role": (
                "owner" if record["dynamic_a8_owner"] else "consumer"
            ),
            "dynamic_a8_owner_projection_offset": int(
                record["dynamic_a8_owner_projection_offset"]
            ),
            "shared_codes_l1": mqr4_v2_graph.L1_LAYOUT["codes"],
            "shared_state_snapshot_l1": MQR4_SHARED_DYNAMIC_STATE_L1,
            "max_l1_declared_region_end": l1_declared_region_end,
            "source_l1": source_l1,
            "output_l1": target_l1,
            "output_dtype": record["output_dtype"],
            "profile_source": "composition_mqr3_fixed_ratio_recovered",
            "profile_dma_layout": "one_resident_linear_preload",
            "profile_dma_command_count": 1,
            "profile_resident_bytes": profile_resident_bytes,
            "mqr3_ratio_recovery_max_abs_error": float(
                record["mqr3_ratio_recovery_max_abs_error"]
            ),
        }
        fragments.append(fragment)
        descriptor_records.append(dict(fragment["metadata"]))

    return {
        "weight_suffix": bytes(weight_suffix),
        "parameter_suffix": bytes(parameter_suffix),
        "final_norm_descriptor_offset": final_norm_descriptor_offset,
        "additional_external_descriptors": [
            {"offset": final_norm_descriptor_offset, "bytes": 256}
        ],
        "final_weight_bytes": final_weight_bytes,
        "final_parameter_bytes": static_parameter_bytes + len(parameter_suffix),
        "parameter_physical_base": parameter_base,
        "fragments": fragments,
        "bindings": descriptor_records,
        "layer_count": layer_count,
        "real_weight_profile_binding": True,
        "dynamic_a8_reuse_bound": True,
        "dynamic_a8_owner_count": 4 * layer_count,
        "mixed_decoder_lm_head_weight_image_binding": mixed_weight_plan is not None,
        "soc_descriptor_relocation_integrated": mixed_weight_plan is not None,
        "parameter_window_count": (
            (static_parameter_bytes + len(parameter_suffix)
             + GADDR_WINDOW_BYTES - 1) // GADDR_WINDOW_BYTES
        ),
        "scratch_l1_ranges": {
            name: {"start": start, "end": stop, "bytes": stop - start}
            for name, (start, stop) in scratch_ranges.items()
        },
    }


def _rename_first_activation(
    document: Mapping[str, Any], expected_name: str | None
) -> dict[str, Any]:
    result = copy.deepcopy(dict(document))
    operations = result.get("operations")
    if not isinstance(operations, list) or not operations:
        raise Qwen25StaticFullTokenError("Linear segment has no operations")
    if expected_name is not None:
        old_name = str(operations[0].get("name", ""))
        operations[0]["name"] = expected_name
        for operation in operations[1:]:
            dependencies = operation.get("depends_on")
            if isinstance(dependencies, list):
                operation["depends_on"] = [
                    expected_name if value == old_name else value
                    for value in dependencies
                ]
    return result


def _layer_projection_inputs(
    grouped: Sequence[Sequence[tuple[dict[str, Any], dict[str, Any]]]],
    layer: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], tuple[int, int, int]]:
    base = layer * 7
    rows = [grouped[base + offset] for offset in range(7)]
    counts = tuple(len(row) for row in rows)
    if counts[:4] != (1, 1, 1, 1) or any(count < 1 for count in counts[4:]):
        raise Qwen25StaticFullTokenError(
            f"layer {layer} has unsupported composition segment counts {counts}"
        )
    flat = [item for row in rows for item in row]
    activation_names: tuple[str | None, ...] = (
        "l0_q_proj_c0_896.activation_dma",
        "l0_k_proj_c0_128.activation_dma",
        "l0_v_proj_c0_128.activation_dma",
        "l0_o_proj_c0_896.activation_dma",
    ) + (None,) * sum(counts[4:])
    segments = [segment for segment, _document in flat]
    documents = [
        _rename_first_activation(document, activation_name)
        for (_segment, document), activation_name in zip(
            flat, activation_names, strict=True
        )
    ]
    return segments, documents, counts[4:]


def _namespace_layer_document(
    document: Mapping[str, Any], layer: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    source_tensors = copy.deepcopy(dict(document["tensors"]))
    tensor_names = {name: f"layer{layer}_{name}" for name in source_tensors}
    tensors = {
        tensor_names[name]: vertical._rewrite_tensor_references(tensor, tensor_names)
        for name, tensor in source_tensors.items()
    }
    source_operations = copy.deepcopy(list(document["operations"]))
    if layer:
        source_operations = [
            operation
            for operation in source_operations
            if operation.get("name") != "full.embedding.gather"
            and not str(operation.get("name", "")).startswith(
                "full.embedding.requant."
            )
        ]
    operation_names: dict[str, str] = {}
    for operation in source_operations:
        old_name = str(operation["name"])
        if old_name.startswith("full.layer0."):
            new_name = old_name.replace("full.layer0.", f"full.layer{layer}.", 1)
        elif (
            old_name == "full.embedding.gather"
            or old_name.startswith("full.embedding.requant.")
        ):
            # Layer 0 still needs the embedding INT8 -> INT16 bridge before
            # RMSNorm.  Keep it outside the ``composition`` namespace so the
            # MQR4 Linear replacement does not discard it together with the
            # obsolete MQR3 projection operations.  Layer 1+ removed these
            # operations above and consumes the preceding residual directly.
            new_name = old_name
        else:
            new_name = f"full.layer{layer}.composition.{old_name}"
        operation_names[old_name] = new_name
    operations: list[dict[str, Any]] = []
    for operation in source_operations:
        old_name = str(operation["name"])
        operation["name"] = operation_names[old_name]
        operation["fields"] = vertical._rewrite_tensor_references(
            operation["fields"], tensor_names
        )
        dependencies: list[str] = []
        for dependency in operation.get("depends_on", []):
            dependency_name = str(dependency)
            if dependency_name in operation_names:
                dependencies.append(operation_names[dependency_name])
            elif layer and (
                dependency_name == "full.embedding.gather"
                or dependency_name.startswith("full.embedding.requant.")
            ):
                # The per-layer EVENT_REARM barrier makes the preceding
                # layer's residual output terminal before this layer starts.
                # Layer 1+ therefore has no embedding producer to name.
                continue
            else:
                raise Qwen25StaticFullTokenError(
                    f"layer {layer} operation {old_name} depends on missing "
                    f"producer {dependency_name}"
                )
        if dependencies:
            operation["depends_on"] = dependencies
        else:
            operation.pop("depends_on", None)
        operation.pop("signal_event", None)
        operation.pop("command_id", None)
        if (
            layer
            and old_name.startswith("full.layer0.input_norm.")
            and operation.get("opcode") == "NORM"
        ):
            source = operation["fields"]["common"]["src0"]
            source["addr"] = vertical.LAYER0_OUTPUT_L1 + (
                int(source["addr"]) - vertical.EMBEDDING_L1
            )
        if layer and old_name.startswith("full.layer0.attention.residual."):
            source = operation["fields"]["common"]["src0"]
            source["addr"] = vertical.LAYER0_OUTPUT_L1 + (
                int(source["addr"]) - vertical.EMBEDDING_L1
            )
        operations.append(operation)
    return tensors, operations


def _namespace_static_mqr4_fragment(
    fragment: Mapping[str, Any], prefix: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Namespace one linked fragment while retaining its event DAG."""

    tensor_names = {str(name) for name in fragment["tensors"]}
    operation_names = {str(item["name"]) for item in fragment["operations"]}
    names = {
        name: f"{prefix}.{name}" for name in tensor_names | operation_names
    }
    tensors = {
        names[str(name)]: vertical._rewrite_tensor_references(value, names)
        for name, value in fragment["tensors"].items()
    }
    operations: list[dict[str, Any]] = []
    for source in fragment["operations"]:
        operation = copy.deepcopy(source)
        operation["name"] = names[str(source["name"])]
        operation["fields"] = vertical._rewrite_tensor_references(
            operation["fields"], names
        )
        if "depends_on" in operation:
            operation["depends_on"] = [
                names.get(str(value), str(value))
                for value in operation["depends_on"]
            ]
        operation.pop("signal_event", None)
        operation.pop("command_id", None)
        operation.pop("flags", None)
        operations.append(operation)
    return tensors, operations


def _overlap_shared_a8_consumer(
    operations: list[dict[str, Any]],
    *,
    previous_matrix_terminal: str,
    same_bank_epilogue_terminal: str | None,
    projection: str,
) -> None:
    """Start the next shared-A8 Linear before the previous bias epilogue retires.

    Matrix work may reuse the A8 codes after the previous Linear's final Matrix
    command. FINAL output and output scale use ping-pong banks, so only the
    last epilogue that used the same bank fences the next FINAL. State, weight,
    and ACCUM work can overlap the other bank's Complex epilogue.
    """

    if not operations:
        raise Qwen25StaticFullTokenError(
            f"{projection} shared-A8 consumer has no operations"
        )
    first = operations[0]
    first["depends_on"] = [previous_matrix_terminal]
    first_final = next(
        (
            operation
            for operation in operations
            if operation.get("engine") == "matrix"
            and operation.get("fields", {}).get("matrix", {}).get("phase")
            == "final"
        ),
        None,
    )
    if first_final is None:
        raise Qwen25StaticFullTokenError(
            f"{projection} shared-A8 consumer has no Matrix FINAL"
        )
    dependencies = [str(item) for item in first_final.get("depends_on", [])]
    if (
        same_bank_epilogue_terminal is not None
        and same_bank_epilogue_terminal not in dependencies
    ):
        dependencies.append(same_bank_epilogue_terminal)
    if len(dependencies) > 2:
        raise Qwen25StaticFullTokenError(
            f"{projection} Matrix FINAL exceeds the two-event wait limit"
        )
    first_final["depends_on"] = dependencies
    if same_bank_epilogue_terminal is not None:
        # REDUCE publishes the scale in the same ping-pong bank as FINAL.
        # Its write must not overtake an older epilogue's scale read.
        reduce = next((operation for operation in operations
                       if operation.get("engine") == "matrix"
                       and operation.get("fields", {}).get("matrix", {}).get("phase") == "reduce"), None)
        if reduce is None:
            raise Qwen25StaticFullTokenError(f"{projection} has no Matrix REDUCE")
        waits = list(dict.fromkeys([*reduce.get("depends_on", []), same_bank_epilogue_terminal]))
        if len(waits) > 2:
            raise Qwen25StaticFullTokenError(f"{projection} Matrix REDUCE exceeds two events")
        reduce["depends_on"] = waits


def _replace_layer_linears_with_mqr4(
    tensors: dict[str, Any],
    operations: list[dict[str, Any]],
    fragments: Sequence[Mapping[str, Any]],
    *,
    layer: int,
) -> tuple[dict[str, int], dict[str, int], list[dict[str, Any]], list[dict[str, Any]]]:
    """Put seven MQR4 fragments on one decoder layer's execution path."""

    if len(fragments) != MQR4_LINEARS_PER_LAYER:
        raise Qwen25StaticFullTokenError(
            f"layer{layer} MQR4 link must contain seven Linears"
        )
    projections = MQR4_LAYER0_PROJECTIONS
    linked: dict[str, list[dict[str, Any]]] = {}
    weight_windows: dict[str, int] = {}
    kv_windows: dict[str, int] = {}
    bindings: list[dict[str, Any]] = []
    previous_terminal: str | None = None
    previous_matrix_terminal: str | None = None
    epilogue_terminal_by_bank: dict[int, str] = {}
    epilogue_scratch_terminal_by_bank: dict[int, str] = {}
    previous_epilogue_ones_reader: str | None = None
    for projection_offset, (projection, fragment) in enumerate(
        zip(projections, fragments, strict=True)
    ):
        prefix = f"full.layer{layer}.mqr4.{projection}"
        local_tensors, local_operations = _namespace_static_mqr4_fragment(
            fragment, prefix
        )
        output_bank = projection_offset % 2
        if output_bank in epilogue_scratch_terminal_by_bank:
            epilogue_first = next(
                (
                    item for item in local_operations
                    if "_bias_epilogue_widen_batch_0" in str(item.get("name", ""))
                ),
                None,
            )
            if epilogue_first is None:
                raise Qwen25StaticFullTokenError(
                    f"layer{layer} {projection} has no batched epilogue start"
                )
            dependencies = [
                str(value) for value in epilogue_first.get("depends_on", [])
            ]
            same_bank_terminal = epilogue_scratch_terminal_by_bank[output_bank]
            if same_bank_terminal not in dependencies:
                dependencies.append(same_bank_terminal)
            if len(dependencies) > 2:
                raise Qwen25StaticFullTokenError(
                    f"layer{layer} {projection} epilogue exceeds the two-event wait limit"
                )
            epilogue_first["depends_on"] = dependencies
        # The FP32 multiplicand vector uses a shared L1 destination across
        # projections, while its compile-time values may differ per Linear.
        # Reload only after the preceding epilogue's last MAC reader; waiting
        # for the subsequent output DMA needlessly serializes a write that no
        # longer reads this scratch.
        ones_load = next(
            (item for item in local_operations
             if item.get("name", "").endswith("_bias_epilogue_load_ones")),
            None,
        )
        if previous_epilogue_ones_reader is not None and ones_load is not None:
            dependencies = [
                str(value) for value in ones_load.get("depends_on", [])
            ]
            if previous_epilogue_ones_reader not in dependencies:
                dependencies.append(previous_epilogue_ones_reader)
            ones_load["depends_on"] = dependencies
        role = str(fragment.get("metadata", {}).get("dynamic_a8_role", "owner"))
        if role == "consumer":
            if previous_matrix_terminal is None:
                raise Qwen25StaticFullTokenError(
                    f"layer{layer} {projection} has no shared-A8 producer"
                )
            _overlap_shared_a8_consumer(
                local_operations,
                previous_matrix_terminal=previous_matrix_terminal,
                same_bank_epilogue_terminal=epilogue_terminal_by_bank.get(
                    output_bank
                ),
                projection=f"layer{layer}.{projection}",
            )
            ready_name = next(
                str(item["name"]) for item in local_operations
                if str(item["name"]).endswith("_reuse_dynamic_ready")
            )
            if not any(
                ready_name in item.get("depends_on", [])
                for item in local_operations
                if item.get("opcode") == "MQR4_GEMM"
            ):
                raise Qwen25StaticFullTokenError(
                    f"layer{layer} {projection} does not wait for shared A8 state"
                )
        elif projection_offset in (3, 6) and previous_terminal is not None:
            # o/down start a new quantization row.  Wait for the final q/k/v
            # or gate/up consumer before DYNAMIC_A8 overwrites shared codes.
            local_operations[0]["depends_on"] = [previous_terminal]
        collisions = set(tensors) & set(local_tensors)
        if collisions:
            raise Qwen25StaticFullTokenError(
                f"layer{layer} MQR4 tensor collision: {sorted(collisions)[:3]}"
            )
        tensors.update(local_tensors)
        window = int(fragment["metadata"]["weight_window"])
        for name, tensor in local_tensors.items():
            if tensor.get("space") != "ddr":
                continue
            if tensor.get("base_select") == "weight":
                weight_windows[name] = int(tensor.get("weight_window", window))
            elif tensor.get("base_select") == "kv":
                kv_windows[name] = int(tensor.get("kv_window", 0))
        linked[projection] = local_operations
        bindings.append(dict(fragment["metadata"]))
        previous_terminal = str(local_operations[-1]["name"])
        matrix_operations = [
            item for item in local_operations
            if item.get("engine") == "matrix"
            and str(item.get("opcode", "")).startswith("MQR4_")
        ]
        epilogue_operations = [
            item for item in local_operations
            if item.get("engine") == "complex"
            and "_bias_epilogue_mac_batch_" in str(item.get("name", ""))
        ]
        if matrix_operations:
            previous_matrix_terminal = str(matrix_operations[-1]["name"])
        if epilogue_operations:
            previous_epilogue_ones_reader = str(epilogue_operations[-1]["name"])
            epilogue_terminal_by_bank[output_bank] = str(
                epilogue_operations[-1]["name"]
            )
            epilogue_store_operations = [
                item for item in local_operations
                if "_dma_output_batch_" in str(item.get("name", ""))
            ]
            if epilogue_store_operations:
                epilogue_scratch_terminal_by_bank[output_bank] = str(
                    epilogue_store_operations[-1]["name"]
                )

    def obsolete(name: str) -> bool:
        root = f"full.layer{layer}"
        return (
            name.startswith(f"{root}.composition.")
            or name.startswith(f"{root}.input_norm.requant.")
            or (
                name.startswith(f"{root}.input_norm.")
                and name != f"{root}.input_norm.parameters"
            )
            or name.startswith(f"{root}.post_attention_norm.requant.")
            or (
                name.startswith(f"{root}.post_attention_norm.")
                and name != f"{root}.post_attention_norm.constants"
            )
            or name in {
                f"{root}.q_compact_c_pack",
                f"{root}.k_compact_c_pack",
                f"{root}.v_compact_c_pack",
                f"{root}.attention.o_proj_pack",
                f"{root}.ffn.down_pack",
            }
            or name.startswith(f"{root}.attention.o_proj_requant.")
            or name.startswith(f"{root}.ffn.gate_pack.")
            or name.startswith(f"{root}.ffn.up_pack.")
            or name.startswith(f"{root}.ffn.down_requant.")
        )

    result: list[dict[str, Any]] = []
    for operation in operations:
        name = str(operation["name"])
        if name == f"full.layer{layer}.input_norm.0":
            result.extend(linked["q_proj"])
            result.extend(linked["k_proj"])
            result.extend(linked["v_proj"])
            continue
        if name == f"full.layer{layer}.post_attention_norm.0":
            result.extend(linked["gate_proj"])
            result.extend(linked["up_proj"])
            continue
        if obsolete(name):
            continue
        result.append(operation)
        if name == f"full.layer{layer}.attention.context_requant.head13.c48":
            result.extend(linked["o_proj"])
        elif name == f"full.layer{layer}.ffn.swiglu.4608":
            result.extend(linked["down_proj"])

    names = {str(item["name"]) for item in result}
    for operation in result:
        dependencies = [
            dependency for dependency in operation.get("depends_on", [])
            if str(dependency) in names
        ]
        if dependencies:
            operation["depends_on"] = dependencies
        else:
            operation.pop("depends_on", None)
    for previous, current in zip(projections, projections[1:], strict=False):
        _overlap_mqr4_linear_prefetch(
            result,
            previous_prefix=f"full.layer{layer}.mqr4.{previous}.",
            next_prefix=f"full.layer{layer}.mqr4.{current}.",
        )
    for projection in projections[:-1]:
        _batch_mqr4_weight_prefetch(
            tensors, result, weight_windows,
            layer=layer, projection=projection,
        )
    _overlap_mqr4_down_state_with_swiglu(result, layer)
    _overlap_mqr4_down_weight_prefetch(tensors, result, layer)
    _overlap_mqr4_gate_glue_with_up(result, layer=layer)
    _pipeline_mqr4_up_chunks(tensors, result, layer=layer)
    _bind_fused_norm_parameter_dependencies(result, layer=layer)
    referenced_tensors: set[str] = set()
    for operation in result:
        referenced_tensors.update(_referenced_names(operation.get("fields", {})))
    for tensor_name in list(tensors):
        if tensor_name not in referenced_tensors:
            tensors.pop(tensor_name)
    return weight_windows, kv_windows, bindings, result


def _replace_layer0_linears_with_mqr4(
    tensors: dict[str, Any],
    operations: list[dict[str, Any]],
    fragments: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, int], list[dict[str, Any]], list[dict[str, Any]]]:
    """Compatibility wrapper for the first-layer MQR4 milestone."""

    weight_windows, _kv_windows, bindings, operations = _replace_layer_linears_with_mqr4(
        tensors, operations, fragments, layer=0
    )
    return weight_windows, bindings, operations


def _overlap_first_projection_panel(
    operations: list[dict[str, Any]],
    *,
    phase_prefix: str,
    projection_prefix: str,
) -> bool:
    """Prefetch one projection panel while the preceding Complex phase runs.

    The projection templates start with an independent weight/profile DMA
    chain followed by their first Matrix command.  Their L1 weight banks are
    no longer live once the preceding projection has completed.  Move that
    first chain behind the first Complex command in the following glue phase,
    then make the first Matrix command the ordered join.  This preserves all
    buffer lifetimes while allowing DMA and Complex to run concurrently.
    """

    phase = [
        index for index, operation in enumerate(operations)
        if str(operation["name"]).startswith(phase_prefix)
        and operation.get("engine") == "complex"
    ]
    if len(phase) < 2:
        return False
    projection_start = next(
        (
            index for index in range(phase[-1] + 1, len(operations))
            if str(operations[index]["name"]).startswith(projection_prefix)
        ),
        None,
    )
    if projection_start is None:
        return False
    projection_join = projection_start
    while (
        projection_join < len(operations)
        and str(operations[projection_join]["name"]).startswith(projection_prefix)
        and operations[projection_join].get("engine") == "dma"
    ):
        projection_join += 1
    if (
        projection_join == projection_start
        or projection_join >= len(operations)
        or not str(operations[projection_join]["name"]).startswith(projection_prefix)
        or operations[projection_join].get("engine") != "matrix"
    ):
        return False

    prefetch = operations[projection_start:projection_join]
    moved_names = {str(operation["name"]) for operation in prefetch}
    for operation in prefetch:
        dependencies = [
            str(value) for value in operation.get("depends_on", [])
            if str(value) in moved_names
        ]
        if dependencies:
            operation["depends_on"] = dependencies
        else:
            operation.pop("depends_on", None)
    del operations[projection_start:projection_join]
    phase = [
        index for index, operation in enumerate(operations)
        if str(operation["name"]).startswith(phase_prefix)
        and operation.get("engine") == "complex"
    ]
    for previous, current in zip(phase, phase[1:], strict=False):
        operation = operations[current]
        operation.pop("flags", None)
        dependencies = [str(value) for value in operation.get("depends_on", [])]
        predecessor = str(operations[previous]["name"])
        if predecessor not in dependencies:
            dependencies.append(predecessor)
        operation["depends_on"] = dependencies
    insertion = phase[0] + 1
    operations[insertion:insertion] = prefetch

    join = next(
        index for index, operation in enumerate(operations)
        if str(operation["name"]).startswith(projection_prefix)
        and operation.get("engine") == "matrix"
    )
    operations[join]["flags"] = {"ordered": True}
    operations[join].pop("depends_on", None)
    for operation in operations[join + 1:]:
        if not str(operation["name"]).startswith(projection_prefix):
            break
        dependencies = [
            str(value) for value in operation.get("depends_on", [])
            if str(value) not in moved_names
        ]
        if dependencies:
            operation["depends_on"] = dependencies
        else:
            operation.pop("depends_on", None)
    return True


def _overlap_mqr4_linear_prefetch(
    operations: list[dict[str, Any]],
    *,
    previous_prefix: str,
    next_prefix: str,
    tensors: dict[str, Any] | None = None,
    prefetch_batches: int = 2,
    l1_bytes: int = L1_BYTES,
) -> bool:
    """Load next Linear panels/profile during the prior tail.

    MQR4 ACCUM is the last consumer of the shared weight ping-pong banks and
    resident profile range.  REDUCE, FINAL and the Complex epilogue use the
    wide/state/output scratch instead.  Once the previous last ACCUM retires,
    the next Linear may therefore fill both weight banks and its complete
    profile while the previous Matrix/Complex tail continues.  State and A8
    setup stay in their original position because those buffers remain live
    through FINAL.
    """

    previous_accum = [
        operation for operation in operations
        if str(operation.get("name", "")).startswith(previous_prefix)
        and operation.get("opcode") in ("MQR4_GEMM", "MQR4_CONTINUE")
        and operation.get("fields", {}).get("matrix", {}).get("phase") == "accum"
    ]
    if not previous_accum:
        return False
    release_name = str(previous_accum[-1]["name"])
    # The original MQR4 graph exposed one DMA task per tile.  The current
    # compiler combines two adjacent 7-KiB tiles into ``weight_batch_N``;
    # keep this pass attached to the batched operations or the intended
    # cross-layer prefetch silently falls through to the legacy graph path.
    by_name = {
        str(operation.get("name", "")): operation
        for operation in operations
    }
    next_operation_prefix = next_prefix.rstrip(".").rsplit(".", 1)[-1]
    batched_names = [
        f"{next_prefix}{next_operation_prefix}_dma_weight_batch_0",
        f"{next_prefix}{next_operation_prefix}_dma_profile_resident",
        *(
            f"{next_prefix}{next_operation_prefix}_dma_weight_batch_{batch}"
            for batch in range(1, prefetch_batches)
        ),
    ]
    if all(name in by_name for name in batched_names):
        prefetch = [by_name[name] for name in batched_names]
    else:
        if prefetch_batches != 2:
            return False
        suffixes = (
            "_dma_weight_0",
            "_dma_profile_resident",
            "_dma_weight_1",
        )
        prefetch = []
        for suffix in suffixes:
            match = next(
                (
                    operation for operation in operations
                    if str(operation.get("name", "")).startswith(next_prefix)
                    and str(operation.get("name", "")).endswith(suffix)
                ),
                None,
            )
            if match is None:
                return False
            prefetch.append(match)
    if any(operation.get("engine") != "dma" for operation in prefetch):
        return False

    weight0_name = str(prefetch[0]["name"])
    profile_name = str(prefetch[1]["name"])
    prefetch[0]["depends_on"] = [release_name]
    prefetch[1]["depends_on"] = [weight0_name]
    prefetch[2]["depends_on"] = [profile_name]
    for index in range(3, len(prefetch)):
        prefetch[index]["depends_on"] = [str(prefetch[index - 1]["name"])]

    # Additional cross-layer Q batches use isolated high L1 slots.  The
    # normal ring's slots 2 and 3 overlap down-projection panels that are
    # live during the preceding layer tail.
    if prefetch_batches > 2:
        if tensors is None or prefetch_batches != 4:
            raise Qwen25StaticFullTokenError(
                "cross-layer Q prefetch supports two or four batches"
            )
        cross_layer_ranges: list[tuple[int, int]] = []
        for batch in range(2, prefetch_batches):
            destination = MQR4_CROSS_LAYER_Q_PREFETCH_L1[batch - 2]
            batch_key = f"{next_prefix}weight_l1_batch_{batch}_bytes"
            batch_tensor = tensors.get(batch_key)
            if not isinstance(batch_tensor, dict):
                raise Qwen25StaticFullTokenError(
                    f"cross-layer Q batch {batch} has no L1 destination"
                )
            panel_count = int(batch_tensor["region_bytes"]) // MQR4_WEIGHT_PANEL_BYTES
            if panel_count != MQR4_WEIGHT_BATCH_PANELS:
                raise Qwen25StaticFullTokenError(
                    f"cross-layer Q batch {batch} has an invalid panel count"
                )
            first_tile = batch * MQR4_WEIGHT_BATCH_PANELS
            batch_tensor["addr"] = destination
            for local in range(panel_count):
                tile = first_tile + local
                tile_address = (
                    destination + local * MQR4_WEIGHT_PANEL_BYTES
                )
                # ``weight_l1_*_bytes`` is often pruned after graph
                # construction because Matrix commands consume the
                # ``weight_*`` tensor alias directly.  Update either alias if
                # it remains, but require the actual Matrix operand.
                matrix_weight = tensors.get(f"{next_prefix}weight_{tile}")
                if not isinstance(matrix_weight, dict):
                    raise Qwen25StaticFullTokenError(
                        f"cross-layer Q tile {tile} has no weight_{tile} operand"
                    )
                matrix_weight["addr"] = tile_address
                l1_alias = tensors.get(f"{next_prefix}weight_l1_{tile}_bytes")
                if isinstance(l1_alias, dict):
                    l1_alias["addr"] = tile_address
            _validate_l1_bytes(l1_bytes)
            stop = destination + panel_count * MQR4_WEIGHT_PANEL_BYTES
            # MQR4_CONTINUE encodes weight addresses in 20 bits (< 1 MiB);
            # in 2 MiB mode KV history ping-pong moves to the upper 1 MiB half,
            # isolating these lower-half slots from attention KV staging.
            if destination % 64 or stop > min(l1_bytes, L1_BYTES_1M):
                raise Qwen25StaticFullTokenError(
                    "cross-layer Q prefetch L1 slot exceeds addressable MQR4 L1"
                )
            if any(destination < prior_stop and stop > prior_start
                   for prior_start, prior_stop in cross_layer_ranges):
                raise Qwen25StaticFullTokenError(
                    "cross-layer Q prefetch L1 slots overlap"
                )
            cross_layer_ranges.append((destination, stop))

        # A DMA command appearing earlier in the program stream does not mean
        # its asynchronous L1 write has retired.  Preserve explicit producer
        # events at the first Matrix tile that consumes each preloaded batch.
        # The previous pass moved these DMAs ahead of Q, which otherwise lets
        # the first ACCUM tile race the DMA engine and read stale weight data.
        for batch in range(prefetch_batches):
            first_tile = batch * MQR4_WEIGHT_BATCH_PANELS
            consumer = by_name.get(f"{next_prefix}{next_operation_prefix}_accum_{first_tile}")
            if consumer is None:
                raise Qwen25StaticFullTokenError(
                    f"cross-layer Q batch {batch} has no first Matrix consumer"
                )
            producer = profile_name if batch == 0 else str(prefetch[batch + 1]["name"])
            dependencies = [str(value) for value in consumer.get("depends_on", [])]
            if producer not in dependencies:
                dependencies.append(producer)
            if len(dependencies) > 2:
                raise Qwen25StaticFullTokenError(
                    f"cross-layer Q tile {first_tile} exceeds the two-event wait limit"
                )
            consumer["depends_on"] = dependencies

    for operation in prefetch:
        operations.remove(operation)
    release_index = next(
        index for index, operation in enumerate(operations)
        if operation.get("name") == release_name
    )
    operations[release_index + 1:release_index + 1] = prefetch
    return True


def _overlap_mqr4_down_state_with_swiglu(
    operations: list[dict[str, Any]], layer: int
) -> bool:
    """Load the down-projection A8 state while SwiGLU is running.

    The 64-byte MQR4 state image occupies a dedicated L1 range and is dead for
    the up projection once its final output DMA retires.  The legacy vertical
    slice marked every ACT/MUL_RESCALE tile ``ordered``; those global barriers
    made the independent down-state DMA wait for all 76 requant/SiLU/SwiGLU
    Complex commands.

    Replace only this known Complex sequence with explicit event edges.  The
    first ACT and the state DMA both wait for the up-projection terminal, each
    later ACT/MUL waits for the preceding Complex tile, and DYNAMIC_A8 joins
    the completed state load with the final SwiGLU tile.  This preserves the
    exact data order while allowing DMA and Complex to execute concurrently.
    """

    scope = f"full.layer{layer}"
    expected_names: list[str] = []
    for start in range(0, 4864, 256):
        expected_names.extend((
            f"{scope}.ffn.gate_requant.{start}",
            f"{scope}.ffn.up_requant.{start}",
            f"{scope}.ffn.silu.{start}",
            f"{scope}.ffn.swiglu.{start}",
        ))
    by_name = {
        str(operation.get("name", "")): operation
        for operation in operations
    }
    if not all(name in by_name for name in expected_names):
        return False

    state_name = f"{scope}.mqr4.down_proj.down_proj_dma_state"
    dynamic_name = f"{scope}.mqr4.down_proj.down_proj_dynamic_a8"
    if state_name not in by_name or dynamic_name not in by_name:
        return False

    chain = [by_name[name] for name in expected_names]
    chain_indices = [operations.index(operation) for operation in chain]
    state = by_name[state_name]
    dynamic = by_name[dynamic_name]
    state_index = operations.index(state)
    if chain_indices != list(
        range(chain_indices[0], chain_indices[0] + len(chain))
    ):
        raise Qwen25StaticFullTokenError(
            f"layer{layer} SwiGLU sequence is not contiguous"
        )
    if state_index != chain_indices[-1] + 1:
        raise Qwen25StaticFullTokenError(
            f"layer{layer} down state does not immediately follow SwiGLU"
        )
    if state.get("engine") != "dma" or state.get("opcode") != "COPY_1D":
        raise Qwen25StaticFullTokenError(
            f"layer{layer} down state is not a DMA COPY_1D"
        )
    if (dynamic.get("engine") != "complex"
            or dynamic.get("opcode") != "DYNAMIC_A8"):
        raise Qwen25StaticFullTokenError(
            f"layer{layer} down dynamic quantizer is not DYNAMIC_A8"
        )

    state_dependencies = list(state.get("depends_on", []))
    if len(state_dependencies) != 1:
        raise Qwen25StaticFullTokenError(
            f"layer{layer} down state must have one up-projection dependency"
        )
    up_terminal = str(state_dependencies[0])
    expected_opcodes = ("REQUANTIZE", "REQUANTIZE", "ACT", "MUL_RESCALE")
    for index, operation in enumerate(chain):
        expected_opcode = expected_opcodes[index % len(expected_opcodes)]
        if (operation.get("engine") != "complex"
                or operation.get("opcode") != expected_opcode):
            raise Qwen25StaticFullTokenError(
                f"layer{layer} malformed SwiGLU operation "
                f"{operation.get('name')}"
            )
        flags = dict(operation.get("flags", {}))
        if not flags.pop("ordered", False):
            raise Qwen25StaticFullTokenError(
                f"layer{layer} SwiGLU operation is not an ordered baseline"
            )
        if flags:
            operation["flags"] = flags
        else:
            operation.pop("flags", None)
        operation["depends_on"] = [
            up_terminal if index == 0 else expected_names[index - 1]
        ]

    dynamic_dependencies = list(dynamic.get("depends_on", []))
    if dynamic_dependencies != [state_name]:
        raise Qwen25StaticFullTokenError(
            f"layer{layer} down DYNAMIC_A8 has an unexpected dependency"
        )
    dynamic["depends_on"] = [state_name, expected_names[-1]]

    operations.pop(state_index)
    first_chain_index = operations.index(chain[0])
    operations.insert(first_chain_index, state)
    return True


def _batch_mqr4_weight_prefetch(
    tensors: dict[str, Any], operations: list[dict[str, Any]],
    weight_windows: dict[str, int], *, layer: int, projection: str,
) -> bool:
    """Transfer ordinary K=896 weights in two-panel ping-pong batches.

    Every two adjacent weight panels are contiguous in DDR.  One byte COPY
    fills a 14-KiB L1 batch and the two Matrix ACCUM commands consume disjoint
    subranges of it.  Batch 1 is placed where the old tile-1 prefetch lived;
    each later batch is issued after the last consumer of the same ping-pong
    address.  This keeps one future DDR transfer visible while reducing DMA
    tasks and completion events by four times.
    """

    if projection == "down_proj":
        return False
    tensor_prefix = f"full.layer{layer}.mqr4.{projection}."
    operation_prefix = f"{tensor_prefix}{projection}"
    by_name = {
        str(operation.get("name", "")): operation
        for operation in operations
    }

    tile_indices: list[int] = []
    for tensor_name in tensors:
        if not tensor_name.startswith(f"{tensor_prefix}weight_l1_"):
            continue
        if not tensor_name.endswith("_bytes"):
            continue
        text = tensor_name[
            len(f"{tensor_prefix}weight_l1_"):-len("_bytes")
        ]
        if text.isdigit():
            tile_indices.append(int(text))
    tile_indices.sort()
    if not tile_indices:
        return False
    if tile_indices != list(range(len(tile_indices))):
        raise Qwen25StaticFullTokenError(
            f"layer{layer} {projection} weight tiles are not dense"
        )

    if len(tile_indices) < MQR4_WEIGHT_BATCH_PANELS:
        return False
    panel_bytes = MQR4_WEIGHT_PANEL_BYTES
    batch_panels = MQR4_WEIGHT_BATCH_PANELS
    ring = MQR4_WEIGHT_BATCH_L1_RING
    ring_ranges = [
        (address, address + batch_panels * panel_bytes) for address in ring
    ]
    if any(start % 64 or stop > MQR4_RESIDENT_PROFILE_L1
           for start, stop in ring_ranges):
        raise Qwen25StaticFullTokenError(
            "ordinary MQR4 weight batch ring is outside its L1 arena"
        )
    for index, (start, stop) in enumerate(ring_ranges):
        for other_start, other_stop in ring_ranges[:index]:
            if start < other_stop and stop > other_start:
                raise Qwen25StaticFullTokenError(
                    "ordinary MQR4 weight batch slots overlap"
                )

    profile = tensors.get(f"{tensor_prefix}profile_l1_resident_bytes")
    if not isinstance(profile, Mapping):
        raise Qwen25StaticFullTokenError(
            f"layer{layer} {projection} has no resident profile"
        )
    profile_range = (
        int(profile["addr"]),
        int(profile["addr"]) + int(profile["region_bytes"]),
    )
    for start, stop in ring_ranges:
        if start < profile_range[1] and stop > profile_range[0]:
            raise Qwen25StaticFullTokenError(
                f"layer{layer} {projection} weight batch overlaps its profile"
            )

    for tile in tile_indices:
        batch = tile // batch_panels
        local = tile % batch_panels
        address = ring[batch % len(ring)] + local * panel_bytes
        for suffix in (f"weight_l1_{tile}_bytes", f"weight_{tile}"):
            tensor = tensors.get(f"{tensor_prefix}{suffix}")
            if not isinstance(tensor, dict):
                raise Qwen25StaticFullTokenError(
                    f"layer{layer} {projection} tile {tile} has no {suffix}"
                )
            if int(tensor.get("region_bytes", 0)) != panel_bytes:
                raise Qwen25StaticFullTokenError(
                    f"layer{layer} {projection} tile {tile} has an "
                    "unexpected panel size"
                )
            tensor["addr"] = address

    profile_name = f"{operation_prefix}_dma_profile_resident"
    profile_operation = by_name.get(profile_name)
    if profile_operation is None:
        raise Qwen25StaticFullTokenError(
            f"layer{layer} {projection} has no resident-profile DMA"
        )

    tile_dmas: list[dict[str, Any]] = []
    for tile in tile_indices:
        dma = by_name.get(f"{operation_prefix}_dma_weight_{tile}")
        if dma is None or dma.get("engine") != "dma" or dma.get("opcode") != "COPY_1D":
            raise Qwen25StaticFullTokenError(
                f"layer{layer} {projection} tile {tile} has no weight DMA"
            )
        tile_dmas.append(dma)

    batch_operations: list[dict[str, Any]] = []
    batch_count = (len(tile_indices) + batch_panels - 1) // batch_panels
    ring_slots = len(ring)
    for batch in range(batch_count):
        first_tile = batch * batch_panels
        last_tile = min(first_tile + batch_panels, len(tile_indices))
        count = (last_tile - first_tile) * panel_bytes
        first_source_name = f"{tensor_prefix}weight_ddr_{first_tile}_bytes"
        source = tensors.get(first_source_name)
        if not isinstance(source, Mapping):
            raise Qwen25StaticFullTokenError(
                f"layer{layer} {projection} batch {batch} has no DDR source"
            )
        source_address = int(source["addr"])
        source_contract = {
            key: source.get(key) for key in ("space", "dtype", "base_select", "weight_window")
        }
        for tile in range(first_tile, last_tile):
            item = tensors.get(f"{tensor_prefix}weight_ddr_{tile}_bytes")
            if not isinstance(item, Mapping) or int(item.get("region_bytes", 0)) != panel_bytes:
                raise Qwen25StaticFullTokenError(
                    f"layer{layer} {projection} batch {batch} has a malformed DDR panel"
                )
            if int(item["addr"]) != source_address + (tile - first_tile) * panel_bytes:
                raise Qwen25StaticFullTokenError(
                    f"layer{layer} {projection} batch {batch} is not contiguous in DDR"
                )
            if any(item.get(key) != value for key, value in source_contract.items()):
                raise Qwen25StaticFullTokenError(
                    f"layer{layer} {projection} batch {batch} crosses an address window"
                )

        source_name = f"{tensor_prefix}weight_ddr_batch_{batch}_bytes"
        destination_name = f"{tensor_prefix}weight_l1_batch_{batch}_bytes"
        tensors[source_name] = {**dict(source), "region_bytes": count}
        if first_source_name in weight_windows:
            weight_windows[source_name] = weight_windows[first_source_name]
        tensors[destination_name] = {
            "addr": ring[batch % len(ring)], "space": "l1",
            "dtype": "int8", "region_bytes": count,
        }
        name = f"{operation_prefix}_dma_weight_batch_{batch}"
        if batch == 0:
            dependencies = list(tile_dmas[0].get("depends_on", []))
        elif batch == 1:
            dependencies = [profile_name]
        elif batch < ring_slots:
            # This is the first use of a distinct L1 ring slot.  It is safe
            # to fill it as soon as the preceding DMA batch has completed;
            # waiting for an ACCUM tile here wastes the extra resident slots
            # and shortens the lookahead to a two-panel ping-pong.
            dependencies = [batch_operations[batch - 1]["name"]]
        else:
            released_batch = batch - ring_slots
            last_consumer_tile = (
                (released_batch + 1) * batch_panels - 1
            )
            dependencies = [f"{operation_prefix}_accum_{last_consumer_tile}"]
        batch_operation: dict[str, Any] = {
            "name": name, "engine": "dma", "opcode": "COPY_1D",
            "fields": {
                "common": {"src0": source_name, "dst": destination_name},
                "dma": {"shape": [count], "count": count},
            },
        }
        if dependencies:
            batch_operation["depends_on"] = dependencies
        batch_operations.append(batch_operation)

        old_dma_names = {
            f"{operation_prefix}_dma_weight_{tile}"
            for tile in range(first_tile, last_tile)
        }
        for tile in range(first_tile, last_tile):
            accum = by_name.get(f"{operation_prefix}_accum_{tile}")
            if accum is None:
                raise Qwen25StaticFullTokenError(
                    f"layer{layer} {projection} tile {tile} has no ACCUM command"
                )
            dependencies = [
                str(value) for value in accum.get("depends_on", [])
                if str(value) not in old_dma_names
            ]
            # ACCUM 0 already waits for the resident-profile preload, whose
            # dependency is rewritten to batch 0 below.  Adding batch 0 here
            # as well would encode the same transitive edge twice and exceed
            # the architectural two-event wait limit once DYNAMIC_A8 is also
            # present.  Later ACCUMs have no profile edge and must wait for
            # their batch directly.
            batch_is_transitive = tile == 0 and profile_name in dependencies
            if not batch_is_transitive and name not in dependencies:
                dependencies.append(name)
            accum["depends_on"] = dependencies

    weight0_name = f"{operation_prefix}_dma_weight_0"
    profile_operation["depends_on"] = [
        batch_operations[0]["name"] if value == weight0_name else value
        for value in profile_operation.get("depends_on", [])
    ]

    original_indices = {id(operation): index for index, operation in enumerate(operations)}
    batch0_index = original_indices[id(tile_dmas[0])]
    batch1_index = original_indices[id(tile_dmas[1])]
    for dma in tile_dmas:
        operations.remove(dma)
    operations.insert(batch0_index, batch_operations[0])
    # The old tile-1 DMA was part of the cross-projection prefetch chain.
    # Reuse its position for batch 1 so four more panels are filled early.
    if len(batch_operations) > 1:
        removed_before = sum(
            original_indices[id(dma)] < batch1_index for dma in tile_dmas
        )
        insertion = batch1_index - removed_before + 1
        operations.insert(insertion, batch_operations[1])

    # First-use ring slots have no prior Matrix consumer.  Queue those batches
    # immediately after the preceding DMA so they can fill during early ACCUM
    # tiles.  Once the ring wraps, place each refill immediately after the last
    # ACCUM that consumed the previous batch in that slot.
    for batch in range(2, min(ring_slots, len(batch_operations))):
        previous_batch = batch_operations[batch - 1]["name"]
        previous_operation = next(
            operation for operation in operations
            if operation.get("name") == previous_batch
        )
        operations.insert(
            operations.index(previous_operation) + 1,
            batch_operations[batch],
        )
    for batch in range(len(batch_operations) - 1, ring_slots - 1, -1):
        released_batch = batch - ring_slots
        last_consumer_tile = (released_batch + 1) * batch_panels - 1
        anchor_name = f"{operation_prefix}_accum_{last_consumer_tile}"
        anchor = by_name.get(anchor_name)
        if anchor is None:
            raise Qwen25StaticFullTokenError(
                f"layer{layer} {projection} batch {batch} has no release ACCUM"
            )
        operations.insert(operations.index(anchor) + 1, batch_operations[batch])
    return True


def _overlap_mqr4_down_weight_prefetch(
    tensors: dict[str, Any], operations: list[dict[str, Any]], layer: int,
    *, l1_bytes: int = L1_BYTES,
) -> bool:
    """Use released L1 regions to prefetch seven down-projection panels.

    The normal MQR4 graph alternates two weight buffers.  That is sufficient
    once Matrix is running, but leaves DMA idle throughout the preceding
    SwiGLU chain.  At that point all attention scratch is dead and the down
    profile occupies exactly ``0x53000..0x75200``.  Rebind the down weights to
    a nine-slot compiler-managed ring, move tiles 2..8 beside the already
    overlapped state load, and reuse each slot only after tile ``i-9`` retires.

    The dynamic-state snapshot is an ordered join.  It drains the independent
    DMA prefetch and Complex SwiGLU/DYNAMIC_A8 chains before the first Matrix
    command, without consuming seven additional public dependency events.
    """

    tensor_prefix = f"full.layer{layer}.mqr4.down_proj."
    operation_prefix = f"{tensor_prefix}down_proj"
    state_name = f"{operation_prefix}_dma_state"
    dynamic_name = f"{operation_prefix}_dynamic_a8"
    snapshot_name = f"{operation_prefix}_snapshot_dynamic_state"
    by_name = {
        str(operation.get("name", "")): operation
        for operation in operations
    }
    if not all(name in by_name for name in (state_name, dynamic_name, snapshot_name)):
        return False

    tile_indices: list[int] = []
    for tensor_name in tensors:
        if not tensor_name.startswith(f"{tensor_prefix}weight_l1_"):
            continue
        if not tensor_name.endswith("_bytes"):
            continue
        text = tensor_name[len(f"{tensor_prefix}weight_l1_"):-len("_bytes")]
        if text.isdigit():
            tile_indices.append(int(text))
    tile_indices.sort()
    if tile_indices != list(range(len(tile_indices))) or len(tile_indices) < len(
        MQR4_DOWN_WEIGHT_L1_RING
    ):
        raise Qwen25StaticFullTokenError(
            f"layer{layer} down weight tiles are not a dense nine-slot candidate"
        )

    ring_ranges = [
        (address, address + MQR4_DOWN_WEIGHT_PANEL_BYTES)
        for address in MQR4_DOWN_WEIGHT_L1_RING
    ]
    _validate_l1_bytes(l1_bytes)
    if any(start % 64 or stop > min(l1_bytes, L1_BYTES_1M) for start, stop in ring_ranges):
        raise Qwen25StaticFullTokenError("down weight ring is outside addressable MQR4 L1")
    for index, (start, stop) in enumerate(ring_ranges):
        for other_start, other_stop in ring_ranges[:index]:
            if start < other_stop and stop > other_start:
                raise Qwen25StaticFullTokenError("down weight ring slots overlap")

    profile = tensors.get(f"{tensor_prefix}profile_l1_resident_bytes")
    if not isinstance(profile, Mapping):
        raise Qwen25StaticFullTokenError(
            f"layer{layer} down projection has no resident profile"
        )
    profile_range = (
        int(profile["addr"]),
        int(profile["addr"]) + int(profile["region_bytes"]),
    )
    for start, stop in ring_ranges:
        if start < profile_range[1] and stop > profile_range[0]:
            raise Qwen25StaticFullTokenError(
                f"layer{layer} down weight ring overlaps its resident profile"
            )

    for tile in tile_indices:
        address = MQR4_DOWN_WEIGHT_L1_RING[
            tile % len(MQR4_DOWN_WEIGHT_L1_RING)
        ]
        for suffix in (f"weight_l1_{tile}_bytes", f"weight_{tile}"):
            tensor = tensors.get(f"{tensor_prefix}{suffix}")
            if not isinstance(tensor, dict):
                raise Qwen25StaticFullTokenError(
                    f"layer{layer} down tile {tile} has no {suffix} tensor"
                )
            if int(tensor.get("region_bytes", 0)) != MQR4_DOWN_WEIGHT_PANEL_BYTES:
                raise Qwen25StaticFullTokenError(
                    f"layer{layer} down tile {tile} has an unexpected panel size"
                )
            tensor["addr"] = address

    state = by_name[state_name]
    state_dependencies = [str(value) for value in state.get("depends_on", [])]
    if len(state_dependencies) != 1:
        raise Qwen25StaticFullTokenError(
            f"layer{layer} down state has no unique prefetch release"
        )
    release_name = state_dependencies[0]
    prefetch: list[dict[str, Any]] = []
    for tile in range(2, len(MQR4_DOWN_WEIGHT_L1_RING)):
        dma_name = f"{operation_prefix}_dma_weight_{tile}"
        dma = by_name.get(dma_name)
        if dma is None or dma.get("engine") != "dma" or dma.get("opcode") != "COPY_1D":
            raise Qwen25StaticFullTokenError(
                f"layer{layer} down tile {tile} has no weight DMA"
            )
        dma["depends_on"] = [release_name]
        prefetch.append(dma)

        accum_name = f"{operation_prefix}_accum_{tile}"
        accum = by_name.get(accum_name)
        if accum is None:
            raise Qwen25StaticFullTokenError(
                f"layer{layer} down tile {tile} has no ACCUM command"
            )
        dependencies = [
            str(value) for value in accum.get("depends_on", [])
            if str(value) != dma_name
        ]
        if dependencies != [f"{operation_prefix}_accum_{tile - 1}"]:
            raise Qwen25StaticFullTokenError(
                f"layer{layer} down tile {tile} has an unexpected ACCUM chain"
            )
        accum["depends_on"] = dependencies

    for tile in range(len(MQR4_DOWN_WEIGHT_L1_RING), len(tile_indices)):
        dma_name = f"{operation_prefix}_dma_weight_{tile}"
        dma = by_name.get(dma_name)
        accum = by_name.get(f"{operation_prefix}_accum_{tile}")
        if dma is None or accum is None:
            raise Qwen25StaticFullTokenError(
                f"layer{layer} down tile {tile} is incomplete"
            )
        dma["depends_on"] = [
            f"{operation_prefix}_accum_{tile - len(MQR4_DOWN_WEIGHT_L1_RING)}"
        ]
        accum["depends_on"] = [
            f"{operation_prefix}_accum_{tile - 1}", dma_name,
        ]

    for operation in prefetch:
        operations.remove(operation)
    state_index = operations.index(state)
    operations[state_index + 1:state_index + 1] = prefetch

    snapshot = by_name[snapshot_name]
    flags = dict(snapshot.get("flags", {}))
    flags["ordered"] = True
    snapshot["flags"] = flags
    # Ordered issue already waits for every earlier DMA/Complex task.  Keeping
    # the old name dependency across the event-pool boundary would require a
    # 256th globally allocated event even though the barrier is stronger.
    snapshot.pop("depends_on", None)
    return True


def _overlap_layer_projection_prefetch(
    operations: list[dict[str, Any]], layer: int
) -> None:
    scope = f"full.layer{layer}"
    projection = f"l{layer}"
    pairs = (
        (f"{scope}.input_norm.", f"{scope}.composition.{projection}_q_proj_"),
        (f"{scope}.attention.context_requant.",
         f"{scope}.composition.{projection}_o_proj_"),
        (f"{scope}.post_attention_norm.",
         f"{scope}.composition.{projection}_gate_proj_"),
        (f"{scope}.ffn.", f"{scope}.composition.{projection}_down_proj_"),
    )
    for phase_prefix, projection_prefix in pairs:
        _overlap_first_projection_panel(
            operations,
            phase_prefix=phase_prefix,
            projection_prefix=projection_prefix,
        )


def _overlap_cross_layer_q_prefetch(
    tensors: dict[str, Any], operations: list[dict[str, Any]], *,
    prefetch_batches: int = 2,
    l1_bytes: int = L1_BYTES,
) -> None:
    """Fill the end-of-layer Complex window with the next Q panel.

    A decoder layer ends with the down-projection Matrix operation followed by
    ``down_requant`` and residual Complex operations.  Once that Matrix
    operation retires, its weight banks are dead; the next layer's Q first
    panel is independent of the current residual result and can occupy the
    DMA engine while those Complex operations execute.  The next Q Matrix is
    kept as an ordered join, so it cannot consume the panel before both the
    residual and the DMA chain finish.

    This pass deliberately runs before event IDs are assigned.  Otherwise a
    moved next-layer producer could overlap the prior layer's event lifetime
    and reuse its numeric event ID.
    """

    for layer in range(vertical.QWEN25_LAYERS - 1):
        if _overlap_mqr4_linear_prefetch(
            operations,
            previous_prefix=f"full.layer{layer}.mqr4.down_proj.",
            next_prefix=f"full.layer{layer + 1}.mqr4.q_proj.",
            tensors=tensors,
            prefetch_batches=prefetch_batches,
            l1_bytes=l1_bytes,
        ):
            continue
        _overlap_first_projection_panel(
            operations,
            phase_prefix=f"full.layer{layer}.ffn.",
            projection_prefix=(
                f"full.layer{layer + 1}.composition.l{layer + 1}_q_proj_"
            ),
        )


def _append_reusable_event_pool(
    operations: list[dict[str, Any]], scope: str
) -> None:
    """Lower name dependencies to one event generation, then release it.

    Each decoder layer and LM-head segment is a natural event lifetime.  An
    ordered EVENT_REARM is admitted only after older tasks drain, so the same
    numeric IDs can be reused by the next lifetime without serializing tasks
    inside the current layer.
    """

    by_name = {str(operation["name"]): operation for operation in operations}
    if len(by_name) != len(operations):
        raise Qwen25StaticFullTokenError(f"{scope} has duplicate operation names")
    dependency_names: list[str] = []
    for operation in operations:
        for dependency in operation.get("depends_on", []):
            name = str(dependency)
            if name not in by_name:
                raise Qwen25StaticFullTokenError(
                    f"{scope} has cross-lifetime dependency {name}"
                )
            if name not in dependency_names:
                dependency_names.append(name)
    if len(dependency_names) > npu_assembler.MAX_EVENT_ID + 1:
        raise Qwen25StaticFullTokenError(
            f"{scope} needs {len(dependency_names)} event IDs"
        )
    for event_id, producer in enumerate(dependency_names):
        by_name[producer]["signal_event"] = event_id
    if dependency_names:
        operations.append(
            {
                "name": f"{scope}.event_rearm_range",
                "engine": "control",
                "opcode": "EVENT_REARM_RANGE",
                "fields": {"control": {}},
                "flags": {"ordered": True},
                # The range command advances every event from zero through
                # this inclusive ID.  Pools allocate IDs densely from zero.
                "signal_event": len(dependency_names) - 1,
            }
        )


def _overlap_lm_head_segment_prefetch(
    operations: list[dict[str, Any]], segment_count: int
) -> int:
    """Overlap the next LM-head panel with the current segment ARGMAX.

    A segment event-rearm command is an ordered barrier, so every Matrix read
    from the two shared weight buffers and every write to the shared output
    window has completed at that point.  Move the following segment's first
    weight/profile DMA immediately after that barrier.  The current ARGMAX
    slices then run on Complex while DMA fills the released buffers.

    Each boundary uses the first event ID above the *next* segment-local pool.
    The final ARGMAX slice signals it and the next first Matrix waits for it
    together with its profile DMA.  The next segment rearm then advances one
    dense range containing both its local producers and that join.  This
    explicit event lets the second weight DMA overlap the first Matrix instead
    of introducing another global ordered barrier.
    """

    by_name = {
        str(operation.get("name", "")): operation
        for operation in operations
    }
    rearm_operations: list[dict[str, Any]] = []
    for segment in range(segment_count):
        rearm = by_name.get(f"full.lm_head.segment{segment}.event_rearm_range")
        if rearm is None:
            # Legacy/synthetic all-ordered segments have no dependency event
            # pool and therefore no safe release barrier to overlap across.
            return 0
        if rearm.get("opcode") != "EVENT_REARM_RANGE":
            raise Qwen25StaticFullTokenError(
                f"LM-head segment {segment} has an invalid event rearm barrier"
            )
        rearm_operations.append(rearm)
    local_event_max = [
        int(rearm["signal_event"]) for rearm in rearm_operations
    ]
    argmax_join_events = [value + 1 for value in local_event_max[1:]]
    if any(
        event > npu_assembler.MAX_EVENT_ID for event in argmax_join_events
    ):
        raise Qwen25StaticFullTokenError(
            "LM-head event pool has no ID for an ARGMAX/Matrix join"
        )
    # Segment zero uses the join event's initial generation.  Every following
    # segment produces its dense local range plus the preceding ARGMAX join,
    # so its rearm may safely advance through local_max + 1.
    for segment, rearm in enumerate(rearm_operations[1:], start=1):
        rearm["signal_event"] = argmax_join_events[segment - 1]

    moved = 0
    for segment in range(segment_count - 1):
        current_prefix = f"full.lm_head.segment{segment}."
        next_prefix = f"full.lm_head.segment{segment + 1}."
        rearm_name = f"{current_prefix}event_rearm_range"
        rearm = by_name.get(rearm_name)
        assert rearm is not None
        rearm_index = operations.index(rearm)
        next_indices = [
            index for index, operation in enumerate(operations)
            if str(operation.get("name", "")).startswith(next_prefix)
        ]
        if not next_indices:
            raise Qwen25StaticFullTokenError(
                f"LM-head segment {segment + 1} is missing"
            )
        next_start = min(next_indices)
        argmax = [
            operation for operation in operations[rearm_index + 1:next_start]
            if operation.get("engine") == "complex"
            and operation.get("opcode") == "ARGMAX"
        ]
        if not argmax or len(argmax) != next_start - rearm_index - 1:
            raise Qwen25StaticFullTokenError(
                f"LM-head segment {segment} has a non-ARGMAX boundary"
            )
        argmax_join_event = argmax_join_events[segment]

        next_operations = [operations[index] for index in next_indices]
        weight = next_operations[0]
        profile = next_operations[1] if len(next_operations) > 1 else None
        matrix = next(
            (
                operation for operation in next_operations
                if operation.get("engine") == "matrix"
            ),
            None,
        )
        if (
            weight.get("engine") != "dma"
            or weight.get("opcode") != "COPY_1D"
            or not str(weight.get("name", "")).endswith(".wb0.weight_dma")
            or profile is None
            or profile.get("engine") != "dma"
            or profile.get("opcode") != "COPY_1D"
            or not str(profile.get("name", "")).endswith(".pb0.mqr1_dma")
            or profile.get("depends_on") != [weight.get("name")]
            or matrix is None
            or profile.get("name") not in matrix.get("depends_on", [])
        ):
            raise Qwen25StaticFullTokenError(
                f"LM-head segment {segment + 1} has an unexpected first panel"
            )

        operations.remove(weight)
        operations.remove(profile)
        rearm_index = operations.index(rearm)
        operations[rearm_index + 1:rearm_index + 1] = [weight, profile]
        last_chain_event = argmax_join_event + len(argmax) - 1
        if last_chain_event > npu_assembler.MAX_EVENT_ID:
            raise Qwen25StaticFullTokenError("LM-head ARGMAX chain exceeds its event pool")
        rearm_operations[segment+1]["signal_event"] = last_chain_event
        for index, operation in enumerate(argmax):
            if index:
                operation["depends_on"] = list(dict.fromkeys([
                    *operation.get("depends_on", []), str(argmax[index-1]["name"])]))
                if len(operation["depends_on"]) > 2:
                    raise Qwen25StaticFullTokenError("LM-head ARGMAX exceeds two event waits")
            operation["signal_event"] = (argmax_join_event if index+1 == len(argmax)
                                         else argmax_join_event+1+index)
            flags = dict(operation.get("flags", {}))
            flags.pop("ordered", None)
            if flags:
                operation["flags"] = flags
            else:
                operation.pop("flags", None)
        argmax[-1]["signal_event"] = argmax_join_event
        flags = dict(matrix.get("flags", {}))
        flags.pop("ordered", None)
        if flags:
            matrix["flags"] = flags
        else:
            matrix.pop("flags", None)
        matrix["depends_on"] = [
            *matrix.get("depends_on", []), str(argmax[-1]["name"]),
        ]
        moved += 1
    return moved


def _overlap_mqr4_gate_glue_with_up(
    operations: list[dict[str, Any]], *, layer: int
) -> bool:
    """Run the independent gate requant/SiLU chain while Matrix computes up.

    The gate and up projections consume the same post-attention A8 row but
    write distinct L1 outputs.  Once gate's final output DMA retires, its
    requant and SiLU commands do not depend on up.  The old vertical graph
    placed every Complex glue command after both projections and marked them
    ordered, draining the Matrix engine before each operation.  Weave the
    gate-local chunks into the UP ACCUM stream and replace the global
    barrier with a dependency on the gate terminal.  This lets Complex start
    as soon as the gate output is ready; the following Matrix command can then
    run concurrently.  The single Complex engine preserves chain order.
    """

    scope = f"full.layer{layer}"
    gate_prefix = f"{scope}.ffn.gate_requant."
    up_prefix = f"{scope}.ffn.up_requant."
    silu_prefix = f"{scope}.ffn.silu."
    swiglu_prefix = f"{scope}.ffn.swiglu."
    gate_ops = [
        operation for operation in operations
        if str(operation.get("name", "")).startswith(gate_prefix)
    ]
    up_ops = [
        operation for operation in operations
        if str(operation.get("name", "")).startswith(up_prefix)
    ]
    silu_ops = [
        operation for operation in operations
        if str(operation.get("name", "")).startswith(silu_prefix)
    ]
    swiglu_ops = [
        operation for operation in operations
        if str(operation.get("name", "")).startswith(swiglu_prefix)
    ]
    if not gate_ops or not up_ops or not silu_ops or not swiglu_ops:
        return False

    # 静态参数镜像已将QLT1指针绑定到FFN LUT。将间接读取范围交给通用
    # 调度器，避免把未知LUT访存错误地当作全引擎屏障；不改任何数值字段。
    for operation in silu_ops:
        common = operation.get('fields', {}).get('common', {})
        params = common.get('quant_params')
        source, output = common.get('src0'), common.get('dst')
        if (isinstance(params, dict) and isinstance(source, dict) and isinstance(output, dict)
                and source.get('dtype') == output.get('dtype') == 'int8'
                and params.get('addr') == vertical.WIDE_FFN_PARAMS_L1+2*64):
            attach_static_activation_table(operation,
                table_address=vertical.WIDE_FFN_PARAMS_L1+vertical.FFN_SILU_LUT_OFFSET)

    def suffix(operation: Mapping[str, Any], prefix: str) -> str:
        return str(operation["name"])[len(prefix):]

    if [suffix(item, gate_prefix) for item in gate_ops] != [
        suffix(item, silu_prefix) for item in silu_ops
    ] or [suffix(item, up_prefix) for item in up_ops] != [
        suffix(item, swiglu_prefix) for item in swiglu_ops
    ] or [suffix(item, gate_prefix) for item in gate_ops] != [
        suffix(item, up_prefix) for item in up_ops
    ]:
        raise Qwen25StaticFullTokenError(
            f"layer{layer} gate/up/SiLU/SwiGLU chunks do not match"
        )

    gate_terminal = next(
        (
            str(operation["name"])
            for operation in reversed(operations)
            if str(operation.get("name", "")).startswith(
                f"{scope}.mqr4.gate_proj."
            )
        ),
        None,
    )
    parameter_name = f"{scope}.ffn.parameters"
    if not any(
        str(operation.get("name", "")) == parameter_name
        for operation in operations
    ):
        return False
    up_first_accum = next(
        (
            str(operation["name"])
            for operation in operations
            if str(operation.get("name", "")).startswith(
                f"{scope}.mqr4.up_proj."
            )
            and operation.get("engine") == "matrix"
            and operation.get("opcode") in ("MQR4_GEMM", "MQR4_CONTINUE")
            and operation.get("fields", {}).get("matrix", {}).get("phase")
            == "accum"
        ),
        None,
    )
    if gate_terminal is None or up_first_accum is None:
        return False

    moved_names = {
        str(operation["name"]) for operation in (*gate_ops, *silu_ops)
    }
    operations[:] = [
        operation for operation in operations
        if str(operation.get("name", "")) not in moved_names
    ]
    for index, gate_operation in enumerate(gate_ops):
        if index == 0:
            dependencies = [gate_terminal, parameter_name]
        else:
            # The chunks are independent mathematically, but keep their
            # Complex writes serialized explicitly.  Do not retain the old
            # dependency on a preceding SwiGLU chunk: those chunks now run
            # after this gate chain and that edge would deadlock the queue.
            dependencies = [str(gate_ops[index - 1]["name"])]
        if len(dependencies) > 2:
            raise Qwen25StaticFullTokenError(
                f"layer{layer} gate requant exceeds the two-event wait limit"
            )
        gate_operation["depends_on"] = dependencies
    for gate_operation, silu_operation in zip(
        gate_ops, silu_ops, strict=True
    ):
        # SiLU reads only the gate projection.  It is independent of the up
        # projection requant and can run during up's Matrix accumulation.
        silu_operation["depends_on"] = [str(gate_operation["name"])]
    up_terminal = next((str(item["name"]) for item in reversed(operations)
                        if str(item.get("name", "")).startswith(f"{scope}.mqr4.up_proj.")), None)
    if up_terminal is None:
        raise Qwen25StaticFullTokenError(f"layer{layer} has no UP output terminal")
    for index, up_operation in enumerate(up_ops):
        # Gate glue now starts before UP completes, so its old implicit
        # UP-readiness proof is gone. Rebuild a real UP producer/join chain.
        waits = list(dict.fromkeys([*up_operation.get("depends_on", []),
            up_terminal if index == 0 else str(up_ops[index-1]["name"])]))
        if len(waits) > 2:
            raise Qwen25StaticFullTokenError(f"layer{layer} UP requant exceeds two events")
        up_operation["depends_on"] = waits
    for up_operation, silu_operation, swiglu_operation in zip(
        up_ops, silu_ops, swiglu_ops, strict=True
    ):
        # SwiGLU consumes both independently produced operands.  Since SiLU
        # runs during UP ACCUM before up requant, make the join explicit
        # instead of relying on the former ordered-operation barrier.
        swiglu_operation["depends_on"] = [
            str(up_operation["name"]), str(silu_operation["name"])
        ]
    for operation in (*gate_ops, *silu_ops):
        operation.pop("flags", None)
    # The scheduler has a bounded task window (eight entries in the SoC).
    # Putting all Complex chunks before the first Matrix command hides that
    # command behind the Complex queue even without ordered flags.  Weave one
    # gate/SiLU pair after every two UP ACCUM tiles, preserving the UP DMA graph
    # and all producer/join events.  This exposes both engines within one task
    # window instead of relying on unbounded lookahead.
    up_accum_names = [
        str(operation["name"]) for operation in operations
        if str(operation.get("name", "")).startswith(f"{scope}.mqr4.up_proj.")
        and operation.get("engine") == "matrix"
        and operation.get("fields", {}).get("matrix", {}).get("phase") == "accum"
    ]
    pairs_by_anchor: dict[str, list[dict[str, Any]]] = {}
    for index, (gate_operation, silu_operation) in enumerate(
        zip(gate_ops, silu_ops, strict=True)
    ):
        anchor = up_accum_names[min(index * 2, len(up_accum_names) - 1)]
        pairs_by_anchor.setdefault(anchor, []).extend([gate_operation, silu_operation])
    interleaved: list[dict[str, Any]] = []
    for operation in operations:
        interleaved.append(operation)
        interleaved.extend(pairs_by_anchor.get(str(operation.get("name", "")), ()))
    operations[:] = interleaved
    return True


def _pipeline_mqr4_up_chunks(tensors, operations, *, layer):
    """按实际 UP 输出块消费，保留 SiLU 双输入等待和整行 A8 边界。"""
    scope = f"full.layer{layer}"
    def names(prefix):
        return [str(op['name']) for op in operations
                if str(op.get('name', '')).startswith(prefix)]
    producers = names(f'{scope}.mqr4.up_proj.up_proj_dma_output_batch_')
    if not producers:
        return False
    return pipeline_pointwise_chunks(operations, tensors,
        producer_names=producers,
        requant_names=names(f'{scope}.ffn.up_requant.'),
        join_names=names(f'{scope}.ffn.swiglu.'),
        side_names=names(f'{scope}.ffn.silu.'),
        whole_terminal=producers[-1],
        parameter_producers=[f'{scope}.ffn.parameters'],
        direct_result_bypass=True,  # 与本导出器 target.private_return 硬件合同一致。
        obsolete_requant_parents=names(f'{scope}.ffn.gate_requant.'))


def _partition_reusable_event_pools(
    operations: list[dict[str, Any]], scope: str
) -> None:
    """Reuse the 255 public events across ordered dependency lifetimes.

    Projection documents carry a useful DMA/Matrix dependency graph, but a
    complete decoder layer has more producers than the public event table can
    name at once.  Ordered glue operations are already full barriers.  Split
    only at those barriers (or before a dependency set would overflow), rearm
    the events, then reuse the same IDs in the following lifetime.
    """

    result: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    pool_index = 0

    def flush() -> None:
        nonlocal pending, pool_index
        if not pending:
            return
        local_names = {str(item["name"]) for item in pending}
        for item in pending:
            dependencies = [
                dependency for dependency in item.get("depends_on", [])
                if str(dependency) in local_names
            ]
            if dependencies:
                item["depends_on"] = dependencies
            else:
                item.pop("depends_on", None)
        _append_reusable_event_pool(
            pending, f"{scope}.event_pool{pool_index}"
        )
        result.extend(pending)
        pending = []
        pool_index += 1

    for operation in operations:
        opcode = str(operation.get("opcode", ""))
        if opcode == "CONTEXT_LOOP_BEGIN":
            # The loop body owns a fresh event generation.  Keep BEGIN
            # outside that generation; it is sequencer metadata, not a task.
            flush()
            result.append(operation)
            continue
        if opcode == "CONTEXT_LOOP_END":
            # Flush appends EVENT_REARM_RANGE before END.  It therefore runs
            # on every pass and makes replaying the same command IDs/events
            # safe.  Rewrite body_commands after this inserted barrier so the
            # sequencer's physical loop boundary remains exact.
            begin_index = next(
                (
                    index for index in range(len(result) - 1, -1, -1)
                    if result[index].get("opcode") == "CONTEXT_LOOP_BEGIN"
                ),
                None,
            )
            if begin_index is None:
                raise Qwen25StaticFullTokenError(
                    f"{scope} has CONTEXT_LOOP_END without BEGIN"
                )
            flush()
            body_commands = len(result) - begin_index - 1
            result[begin_index]["fields"]["control"]["body_commands"] = body_commands
            result.append(operation)
            continue
        ordered = bool(operation.get("flags", {}).get("ordered"))
        if ordered:
            # CONTEXT_PATCH is sequencer metadata for the immediately
            # following command.  It is not an independently executable
            # task.  Flushing the current event lifetime after the patch
            # used to insert EVENT_REARM_RANGE between the two records:
            #
            #   CONTEXT_PATCH, EVENT_REARM_RANGE, patched DMA
            #
            # The runtime quite correctly applies a patch only to its direct
            # successor, so the RoPE-table DMA then kept its unpatched source
            # address.  Move a trailing patch across the generated lifetime
            # barrier and retain the architectural two-record atom.
            trailing_patch = None
            if pending and pending[-1].get("opcode") == "CONTEXT_PATCH":
                trailing_patch = pending.pop()
            flush()
            if trailing_patch is not None:
                result.append(trailing_patch)
            result.append(operation)
            continue
        candidate = [*pending, operation]
        dependency_names = {
            str(dependency)
            for item in candidate
            for dependency in item.get("depends_on", [])
        }
        if len(dependency_names) > npu_assembler.MAX_EVENT_ID + 1:
            flush()
        pending.append(operation)
    flush()
    operations[:] = result


def _refresh_context_loop_body_counts(
    operations: list[dict[str, Any]], scope: str
) -> None:
    """Bind loop lengths after all event barriers and ordered glue exist."""

    begin_index: int | None = None
    for index, operation in enumerate(operations):
        opcode = operation.get("opcode")
        if opcode == "CONTEXT_LOOP_BEGIN":
            if begin_index is not None:
                raise Qwen25StaticFullTokenError(
                    f"{scope} contains nested context loops"
                )
            begin_index = index
        elif opcode == "CONTEXT_LOOP_END":
            if begin_index is None:
                raise Qwen25StaticFullTokenError(
                    f"{scope} has CONTEXT_LOOP_END without BEGIN"
                )
            body_commands = index - begin_index - 1
            if not 1 <= body_commands <= 0xFFFF:
                raise Qwen25StaticFullTokenError(
                    f"{scope} context loop body is outside 1..65535 commands"
                )
            operations[begin_index]["fields"]["control"][
                "body_commands"
            ] = body_commands
            begin_index = None
    if begin_index is not None:
        raise Qwen25StaticFullTokenError(
            f"{scope} has unterminated CONTEXT_LOOP_BEGIN"
        )


def _merge_adjacent_parameter_dmas(
    tensors: dict[str, Any], operations: list[dict[str, Any]]
) -> int:
    """Merge the two contiguous per-layer parameter preloads.

    The post-attention norm constants and the following FFN parameter record
    are emitted as separate COPY_1D operations even though their DDR and L1
    ranges are adjacent.  They have no dependency edges or ordered flags, so
    one larger transfer is equivalent and removes a scheduler/DMA completion
    for each decoder layer.  Keep this pass deliberately narrow: arbitrary
    DMA merging could cross a lifetime or selector boundary.
    """

    merged = 0
    for layer in range(vertical.QWEN25_LAYERS):
        prefix = f"full.layer{layer}."
        first_name = f"{prefix}post_attention_norm.constants"
        second_name = f"{prefix}ffn.parameters"
        first_index = next(
            (index for index, operation in enumerate(operations)
             if operation.get("name") == first_name),
            None,
        )
        if first_index is None or first_index + 1 >= len(operations):
            continue
        first = operations[first_index]
        second = operations[first_index + 1]
        if second.get("name") != second_name:
            continue
        if any(
            operation.get("engine") != "dma"
            or operation.get("opcode") != "COPY_1D"
            for operation in (first, second)
        ):
            continue
        if first.get("depends_on") or second.get("depends_on"):
            continue
        if first.get("flags", {}).get("ordered") or second.get("flags", {}).get("ordered"):
            continue
        first_common = first.get("fields", {}).get("common", {})
        second_common = second.get("fields", {}).get("common", {})
        first_src_name = first_common.get("src0")
        first_dst_name = first_common.get("dst")
        second_src_name = second_common.get("src0")
        second_dst_name = second_common.get("dst")
        if not all(isinstance(value, str) for value in (
            first_src_name, first_dst_name, second_src_name, second_dst_name
        )):
            continue
        first_src = tensors.get(first_src_name)
        first_dst = tensors.get(first_dst_name)
        second_src = tensors.get(second_src_name)
        second_dst = tensors.get(second_dst_name)
        if not all(isinstance(value, Mapping) for value in (
            first_src, first_dst, second_src, second_dst
        )):
            continue
        first_src_bytes = int(first_src.get("region_bytes", 0))
        first_dst_bytes = int(first_dst.get("region_bytes", 0))
        second_src_bytes = int(second_src.get("region_bytes", 0))
        second_dst_bytes = int(second_dst.get("region_bytes", 0))
        if not first_src_bytes or first_src_bytes != first_dst_bytes:
            continue
        if second_src_bytes != second_dst_bytes:
            continue
        if (first_src.get("space") != second_src.get("space")
                or first_dst.get("space") != second_dst.get("space")
                or int(first_src.get("addr", 0)) + first_src_bytes
                   != int(second_src.get("addr", 0))
                or int(first_dst.get("addr", 0)) + first_dst_bytes
                   != int(second_dst.get("addr", 0))):
            continue
        first_src["region_bytes"] = first_src_bytes + second_src_bytes
        first_dst["region_bytes"] = first_dst_bytes + second_dst_bytes
        first_dma = first.setdefault("fields", {}).setdefault("dma", {})
        first_dma["shape"] = [first_src_bytes + second_src_bytes]
        first_dma["count"] = first_src_bytes + second_src_bytes
        # A merged transfer represents both producer events.  Preserve wait
        # edges that named the removed FFN-parameter DMA by redirecting them
        # to the surviving combined transfer.
        for operation in operations:
            dependencies = operation.get("depends_on")
            if not dependencies or second_name not in dependencies:
                continue
            remapped: list[str] = []
            for dependency in dependencies:
                mapped = first_name if dependency == second_name else dependency
                if mapped not in remapped:
                    remapped.append(mapped)
            operation["depends_on"] = remapped
        operations.pop(first_index + 1)
        merged += 1
    return merged


def _append_ordered(
    operations: list[dict[str, Any]],
    name: str,
    engine: str,
    opcode: str,
    fields: dict[str, Any],
) -> None:
    operations.append(
        {
            "name": name,
            "engine": engine,
            "opcode": opcode,
            "fields": fields,
            "flags": {"ordered": True},
        }
    )


def _validate_copy_1d_element_spans(
    tensors: Mapping[str, Mapping[str, Any]],
    operations: Sequence[Mapping[str, Any]],
) -> None:
    """Reject byte-count/element-count confusion in raw COPY_1D records."""

    def resolve(value: Any) -> Mapping[str, Any]:
        if isinstance(value, str):
            return tensors.get(value, {})
        return value if isinstance(value, Mapping) else {}

    for operation in operations:
        if operation.get("engine") != "dma" or operation.get("opcode") != "COPY_1D":
            continue
        fields = operation.get("fields", {})
        common = fields.get("common", {})
        dma = fields.get("dma", {})
        count = int(dma.get("count", 0))
        for role in ("src0", "dst"):
            tensor = resolve(common.get(role))
            dtype = str(tensor.get("dtype", ""))
            region = tensor.get("region_bytes")
            if not dtype or region is None:
                continue
            bits = npu_assembler.DTYPE_BITS.get(dtype)
            if bits is None:
                continue
            span = (count * bits + 7) // 8
            if span > int(region):
                raise Qwen25StaticFullTokenError(
                    f"{operation.get('name')} {role} COPY_1D span {span} "
                    f"exceeds declared region {region}; count is in elements"
                )


def _bind_qk_requant(
    document: dict[str, Any], qk_parameter_offset: int
) -> None:
    document["tensors"].update(
        {
            "full_qk_requant_params_ddr": {
                "addr": qk_parameter_offset,
                "space": "ddr",
                "base_select": "work",
                "dtype": "int32",
                "region_bytes": 128,
            },
            "full_qk_requant_parameter_bytes_ddr": {
                "addr": qk_parameter_offset,
                "space": "ddr",
                "base_select": "work",
                "dtype": "int8",
                "region_bytes": 128,
            },
            "full_q_requant_params_l1": {
                "addr": Q_REQUANT_PARAMS_L1,
                "space": "l1",
                "dtype": "int32",
                "region_bytes": 64,
            },
            "full_k_requant_params_l1": {
                "addr": K_REQUANT_PARAMS_L1,
                "space": "l1",
                "dtype": "int32",
                "region_bytes": 64,
            },
            "full_qk_requant_parameter_bytes_l1": {
                "addr": Q_REQUANT_PARAMS_L1,
                "space": "l1",
                "dtype": "int8",
                "region_bytes": 128,
            },
        }
    )
    insertion = next(
        index
        for index, operation in enumerate(document["operations"])
        if operation["name"] == "full.layer0.q_rope.head0"
    )
    added: list[dict[str, Any]] = [
        {
            "name": "full.layer0.attention.qk_requant_parameters",
            "engine": "dma",
            "opcode": "COPY_1D",
            "fields": {
                "common": {
                    "src0": "full_qk_requant_parameter_bytes_ddr",
                    "dst": "full_qk_requant_parameter_bytes_l1",
                },
                "dma": {"shape": [128], "count": 128},
            },
            "flags": {"ordered": True},
        }
    ]
    for name, address, length, parameter in (
        ("q", vertical.Q_PACKED_L1, vertical.QWEN25_HIDDEN, "full_q_requant_params_l1"),
        ("k", vertical.K_PACKED_L1, vertical.QWEN25_KV_HEADS * vertical.QWEN25_HEAD_DIM, "full_k_requant_params_l1"),
    ):
        for start in range(0, length, 256):
            count = min(256, length - start)
            added.append(
                {
                    "name": f"full.layer0.attention.{name}_requant.{start}",
                    "engine": "complex",
                    "opcode": "REQUANTIZE",
                    "fields": {
                        "common": {
                            "src0": {"addr": address + start * 2, "space": "l1", "dtype": "int16"},
                            "dst": {"addr": address + start * 2, "space": "l1", "dtype": "int16"},
                            "quant_params": parameter,
                        },
                        "complex": {"rows": 1, "length": count},
                    },
                    "flags": {"ordered": True},
                }
            )
    document["operations"][insertion:insertion] = added


def build_structural_document(
    composition: Mapping[str, Any],
    loaded: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    calibration: Mapping[str, Any],
    *,
    window_repack: Mapping[str, Any] | None = None,
    static_layouts: Sequence[Mapping[str, int]] | None = None,
    final_layout: Mapping[str, int] | None = None,
    kv_ring_offset: int = 0,
    position: int = 0,
    kv_capacity: int = DEFAULT_KV_CAPACITY,
    mqr4_layer0_link: Mapping[str, Any] | None = None,
    mqr4_decoder_link: Mapping[str, Any] | None = None,
    reusable_context: bool = False,
    reusable_rope_table_offset: int = 0,
    reusable_attention_chunk_tokens: int = context_contract.KV_CHUNK_TOKENS,
    batch_qk_heads: bool = False,
    cross_layer_q_prefetch_batches: int | None = None,
    l1_bytes: int = L1_BYTES,
    optimize_window_schedule: bool = False,
) -> dict[str, Any]:
    """Build the complete topology while keeping unvalidated scales fail-closed."""

    if mqr4_layer0_link is not None and mqr4_decoder_link is not None:
        raise Qwen25StaticFullTokenError(
            "provide either mqr4_layer0_link or mqr4_decoder_link, not both"
        )
    mqr4_link = mqr4_decoder_link or mqr4_layer0_link
    mqr4_layer_count = 0
    mqr4_real_binding = False
    mixed_weight_binding = False
    descriptor_relocation_integrated = False
    if mqr4_link is not None:
        fragments = mqr4_link.get("fragments", [])
        if (
            not isinstance(fragments, Sequence)
            or len(fragments) % MQR4_LINEARS_PER_LAYER
        ):
            raise Qwen25StaticFullTokenError(
                "MQR4 decoder link must contain complete seven-Linear layers"
            )
        mqr4_layer_count = len(fragments) // MQR4_LINEARS_PER_LAYER
        if mqr4_layer_count < 1 or mqr4_layer_count > vertical.QWEN25_LAYERS:
            raise Qwen25StaticFullTokenError("MQR4 decoder layer count is invalid")
        declared_layer_count = int(
            mqr4_link.get("layer_count", mqr4_layer_count)
        )
        if declared_layer_count != mqr4_layer_count:
            raise Qwen25StaticFullTokenError("MQR4 decoder layer count disagrees with fragments")
        mqr4_real_binding = bool(
            mqr4_link.get("real_weight_profile_binding", mqr4_layer0_link is not None)
        )
        mixed_weight_binding = bool(
            mqr4_link.get("mixed_decoder_lm_head_weight_image_binding", False)
        )
        descriptor_relocation_integrated = bool(
            mqr4_link.get("soc_descriptor_relocation_integrated", False)
        )

    if (
        kv_capacity <= 0
        or kv_capacity > vertical.QWEN25_HARDWARE_CONTEXT_MAX_TOKENS
        or position < 0
        or position >= kv_capacity
    ):
        raise Qwen25StaticFullTokenError(
            "position must address a 1..262144-token KV-ring slot"
        )
    actual_names = [
        item.get("name") if isinstance(item, Mapping) else None
        for item in composition.get("linears", [])
    ]
    if actual_names != _expected_linear_names():
        raise Qwen25StaticFullTokenError(
            "composition Linear order is not the Qwen2.5 24-layer contract"
        )
    attention_scales: list[dict[str, float]] = []
    try:
        for layer in range(vertical.QWEN25_LAYERS):
            attention_scales.append(
                calibration_api.attention_static_scales(calibration, layer)
            )
    except calibration_api.Qwen25CalibrationError as error:
        raise Qwen25StaticFullTokenError(
            f"static attention calibration is incomplete: {error}"
        ) from error
    if window_repack is None:
        planned, repacked_weight_bytes, repacked_parameter_bytes = (
            _plan_repacked_segments(loaded)
        )
    else:
        planned = list(loaded)
        repacked_weight_bytes = int(window_repack["shared_image"]["size_bytes"])
        repacked_parameter_bytes = int(
            window_repack["shared_parameter_image"]["end_offset"]
        )
    grouped = _segments_by_linear(composition, planned)
    if len(grouped) != QWEN25_LINEAR_COUNT:
        raise Qwen25StaticFullTokenError("composition must contain 169 Linears")
    tensors: dict[str, Any] = {}
    operations: list[dict[str, Any]] = []
    weight_windows: dict[str, int] = {}
    kv_windows: dict[str, int] = {}
    mqr4_bindings: list[dict[str, Any]] = []
    for layer in range(vertical.QWEN25_LAYERS):
        segments, documents, ffn_segment_counts = _layer_projection_inputs(
            grouped, layer
        )
        layer_document = vertical.build_document(
            documents[0],
            documents[1],
            documents[2],
            documents[3],
            ffn_projections=documents[4:],
            ffn_segment_counts=ffn_segment_counts,
            projection_segments=segments,
            constants_parameter_bytes=(
                int(static_layouts[layer]["constants"])
                if static_layouts is not None else layer * 0x10000
            ),
            ffn_parameter_offset=(
                int(static_layouts[layer]["ffn"])
                if static_layouts is not None else layer * 0x10000 + 0x4000
            ),
            position=position,
            kv_capacity=kv_capacity,
            kv_layer=layer,
            wide_residual=True,
            serialize_extra_projections=False,
            reusable_context=reusable_context,
            reusable_rope_table_offset=reusable_rope_table_offset,
            reusable_attention_scales={
                "qk_score": attention_scales[layer]["qk_score"],
                # Synthetic structural fixtures predating the attention
                # calibration field omit ``output_scale``.  Keep those
                # fixtures deterministic while real compositions continue to
                # carry the calibrated V projection scale.
                "value_raw": float(
                    composition["linears"][layer * 7 + 2].get(
                        "output_scale", 1.0
                    )
                ),
            },
            reusable_attention_chunk_tokens=reusable_attention_chunk_tokens,
            batch_qk_heads=batch_qk_heads,
        )
        if static_layouts is not None:
            _bind_qk_requant(
                layer_document, int(static_layouts[layer]["qk_requant"])
            )
        layer_tensors, layer_operations = _namespace_layer_document(
            layer_document, layer
        )
        if layer < mqr4_layer_count:
            fragment_start = layer * MQR4_LINEARS_PER_LAYER
            fragment_stop = fragment_start + MQR4_LINEARS_PER_LAYER
            local_weight_windows, local_kv_windows, layer_bindings, layer_operations = (
                _replace_layer_linears_with_mqr4(
                    layer_tensors,
                    layer_operations,
                    mqr4_link.get("fragments", [])[fragment_start:fragment_stop],
                    layer=layer,
                )
            )
            mqr4_bindings.extend(layer_bindings)
            weight_windows.update(local_weight_windows)
            kv_windows.update(local_kv_windows)
        else:
            _overlap_layer_projection_prefetch(layer_operations, layer)
        if window_repack is not None:
            relocated_weight, relocated_kv = _relocate_shared_tensors(
                layer_tensors, window_repack
            )
            weight_windows.update(relocated_weight)
            kv_windows.update(relocated_kv)
        weight_windows.update(
            _map_layer_arefs(
                layer_tensors, kv_ring_offset=kv_ring_offset,
                shared_repack=window_repack is not None,
                kv_windows=kv_windows,
                reusable_context=reusable_context,
            )
        )
        collisions = set(tensors) & set(layer_tensors)
        if collisions:
            raise Qwen25StaticFullTokenError(
                f"layer {layer} tensor collision: {sorted(collisions)[:3]}"
            )
        tensors.update(layer_tensors)
        operations.extend(layer_operations)

    _validate_l1_bytes(l1_bytes)
    effective_cross_layer_batches = (
        (4 if l1_bytes >= L1_BYTES_2M else 2)
        if cross_layer_q_prefetch_batches is None
        else cross_layer_q_prefetch_batches
    )
    if effective_cross_layer_batches not in (2, 4):
        raise Qwen25StaticFullTokenError(
            "cross-layer Q prefetch batches must be 2 or 4"
        )
    _overlap_cross_layer_q_prefetch(
        tensors, operations,
        prefetch_batches=effective_cross_layer_batches,
        l1_bytes=l1_bytes,
    )
    _merge_adjacent_parameter_dmas(tensors, operations)
    window_schedule_reordered = 0
    if optimize_window_schedule:
        from compiler.traditional.npu_task_cost import CostModel
        from compiler.traditional.npu_window_schedule import optimize_window
        from compiler.tvm_backend.npu_schedule_screen import build_tasks
        temp_doc = {
            "target": {"matrix_result_transport": "private_return"},
            "tensors": tensors,
            "operations": operations,
        }
        tasks = build_tasks(temp_doc, CostModel(), for_reorder=True)
        order, _search = optimize_window(tasks, window=8, issue_cycles=4)
        window_schedule_reordered = sum(i != j for i, j in enumerate(order))
        operations[:] = [operations[i] for i in order]
    _partition_reusable_event_pools(operations, "full.decoder")
    _refresh_context_loop_body_counts(operations, "full.decoder")

    tensors.update(
        {
            "full_final_norm_gamma_ddr": {
                "addr": (
                    int(final_layout["constants"])
                    if final_layout is not None else 0x180000
                ),
                "space": "ddr",
                "base_select": "work",
                "dtype": "int16",
                "region_bytes": vertical.QWEN25_HIDDEN * 2 + 128,
            },
            "full_final_norm_gamma_l1": {
                "addr": FINAL_NORM_GAMMA_L1,
                "space": "l1",
                "dtype": "int16",
                "region_bytes": vertical.QWEN25_HIDDEN * 2 + 128,
            },
            "full_final_norm_parameter_bytes_ddr": {
                "addr": (
                    int(final_layout["constants"])
                    if final_layout is not None else 0x180000
                ),
                "space": "ddr",
                "base_select": "work",
                "dtype": "int8",
                "region_bytes": vertical.QWEN25_HIDDEN * 2 + 128,
            },
            "full_final_norm_parameter_bytes_l1": {
                "addr": FINAL_NORM_GAMMA_L1,
                "space": "l1",
                "dtype": "int8",
                "region_bytes": vertical.QWEN25_HIDDEN * 2 + 128,
            },
            "full_final_norm_params_l1": {
                "addr": FINAL_NORM_PARAMS_L1,
                "space": "l1",
                "dtype": "int8",
                "region_bytes": 64,
            },
            "full_final_norm_state_l1": {
                "addr": FINAL_NORM_STATE_L1,
                "space": "l1",
                "dtype": "int8",
                "region_bytes": 64,
            },
            # Legacy non-MQR4 fallback aliases the same bytes as requant
            # parameters; the MQR4 fused path interprets them as M4TS state.
            "full_final_norm_requant_params_l1": {
                "addr": FINAL_NORM_STATE_L1,
                "space": "l1",
                "dtype": "int32",
                "region_bytes": 64,
            },
            "full_final_norm_int16_output_l1": {
                "addr": FINAL_NORM_INT16_OUTPUT_L1,
                "space": "l1",
                "dtype": "int16",
                "region_bytes": vertical.QWEN25_HIDDEN * 2,
            },
            "full_final_norm_output_l1": {
                "addr": FINAL_NORM_OUTPUT_L1,
                "space": "l1",
                "dtype": "int8",
            },
            "full_argmax_result_l1": {
                "addr": ARGMAX_RESULT_L1,
                "space": "l1",
                "dtype": "int32",
            },
        }
    )
    # Q25FUL1 historically aliases all parameter records through selector 5
    # (the field called ``tokenizer`` in the package header).  A reusable
    # Q25FUL2 image has a real constants section and reserves selector 5 for
    # the windowed KV ring, so keep these final-Norm records on selector 3.
    if not reusable_context:
        tensors["full_final_norm_gamma_ddr"]["base_select"] = "kv"
        tensors["full_final_norm_parameter_bytes_ddr"]["base_select"] = "kv"
    _append_ordered(
        operations,
        "full.final_norm.parameters",
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": "full_final_norm_parameter_bytes_ddr",
                "dst": "full_final_norm_parameter_bytes_l1",
            },
            "dma": {
                "shape": [vertical.QWEN25_HIDDEN * 2 + 128],
                "count": vertical.QWEN25_HIDDEN * 2 + 128,
            },
        },
    )
    if (
        mqr4_link is not None
        and "final_norm_descriptor_offset" in mqr4_link
        and "parameter_physical_base" in mqr4_link
    ):
        _append_ordered(
            operations,
            "full.final_norm.rms_a8",
            "complex",
            "RMS_A8",
            {
                "common": {
                    "src0": {
                        "addr": vertical.LAYER0_OUTPUT_L1,
                        "space": "l1", "dtype": "int16",
                        "region_bytes": vertical.QWEN25_HIDDEN * 2,
                    },
                    "src1": {
                        "addr": FINAL_NORM_GAMMA_L1,
                        "space": "l1", "dtype": "int16",
                        "region_bytes": vertical.QWEN25_HIDDEN * 2,
                    },
                    "src2": "full_final_norm_state_l1",
                    "quant_params": "full_final_norm_params_l1",
                    "dst": {
                        "addr": FINAL_NORM_OUTPUT_L1,
                        "space": "l1", "dtype": "int8",
                        "region_bytes": vertical.QWEN25_HIDDEN,
                    },
                },
                "complex": {
                    "rows": 1,
                    "length": vertical.QWEN25_HIDDEN,
                    "descriptor_addr": (
                        int(mqr4_link["parameter_physical_base"])
                        + int(mqr4_link["final_norm_descriptor_offset"])
                    ),
                },
            },
        )
    else:
        roles = ["reduce0_partial"] * 3 + ["reduce0_final"] + ["output_partial"] * 3 + ["output_final"]
        for phase, role in enumerate(roles):
            start = (phase % 4) * 256
            length = min(256, vertical.QWEN25_HIDDEN - start)
            _append_ordered(
                operations,
                f"full.final_norm.{phase}",
                "complex",
                "NORM",
                {
                    "common": {
                        "src0": {"addr": vertical.LAYER0_OUTPUT_L1 + start * 2, "space": "l1", "dtype": "int16"},
                        "src1": {"addr": FINAL_NORM_GAMMA_L1 + start * 2, "space": "l1", "dtype": "int16"},
                        "dst": {
                            "addr": FINAL_NORM_INT16_OUTPUT_L1 + start * 2,
                            "space": "l1",
                            "dtype": "int16",
                        },
                        "quant_params": "full_final_norm_params_l1",
                    },
                    "complex": {"rows": 1, "length": length, "function": "rmsnorm", "slice_role": role},
                },
            )
        for start in range(0, vertical.QWEN25_HIDDEN, 256):
            length = min(256, vertical.QWEN25_HIDDEN - start)
            _append_ordered(
                operations,
                f"full.final_norm.requant.{start}",
                "complex",
                "REQUANTIZE",
                {
                    "common": {
                        "src0": {
                            "addr": FINAL_NORM_INT16_OUTPUT_L1 + start * 2,
                            "space": "l1",
                            "dtype": "int16",
                        },
                        "dst": {
                            "addr": FINAL_NORM_OUTPUT_L1 + start,
                            "space": "l1",
                            "dtype": "int8",
                        },
                        "quant_params": "full_final_norm_requant_params_l1",
                    },
                    "complex": {"rows": 1, "length": length},
                },
            )

    lm_head = grouped[-1]
    if not lm_head:
        raise Qwen25StaticFullTokenError("composition has no LM-head segments")
    vocabulary = int(composition["linears"][-1]["n"])
    lm_head_output_dtype = str(composition["linears"][-1].get("output_dtype", "int8"))
    if lm_head_output_dtype not in ("int8", "int16"):
        raise Qwen25StaticFullTokenError("LM Head compact-C output must be INT8 or INT16")
    for segment_index, (segment, source_document) in enumerate(lm_head):
        column_start, column_end = (int(value) for value in segment["columns"])
        document = copy.deepcopy(source_document)
        expected_dma = None
        if segment_index == 0:
            expected_dma = str(document["operations"][0]["name"])
        # Every source segment describes its compact-C output relative to that
        # segment's own first tile.  Stream all vocabulary segments through
        # one L1 window so ARGMAX can consume each segment immediately.
        output_delta = LM_HEAD_WINDOW_L1 - vertical.Q_PROJ_OUTPUT_L1
        segment_tensors, segment_operations, _removed = vertical._prepare_projection(
            document,
            prefix=f"lm{segment_index}_",
            expected_activation_dma=expected_dma,
            output_delta=output_delta,
            weight_offset=int(segment["weight_image"]["offset"]),
            parameter_offset=int(segment["parameter_image"]["offset"]),
            activation_l1_addr=FINAL_NORM_OUTPUT_L1,
        )
        collisions = set(tensors) & set(segment_tensors)
        if collisions:
            raise Qwen25StaticFullTokenError(
                f"LM-head tensor collision: {sorted(collisions)[:3]}"
            )
        tensors.update(segment_tensors)
        if window_repack is not None:
            relocated_weight, relocated_kv = _relocate_shared_tensors(
                segment_tensors, window_repack
            )
            weight_windows.update(relocated_weight)
            kv_windows.update(relocated_kv)
        weight_windows.update(
            _map_layer_arefs(
                segment_tensors, kv_ring_offset=kv_ring_offset,
                shared_repack=window_repack is not None,
                kv_windows=kv_windows,
                reusable_context=reusable_context,
            )
        )
        for operation in segment_operations:
            old_name = str(operation["name"])
            operation["name"] = (
                f"full.lm_head.segment{segment_index}.{old_name}"
            )
            operation.pop("command_id", None)
        segment_names = {
            str(operation["name"]).removeprefix(
                f"full.lm_head.segment{segment_index}."
            ): str(operation["name"])
            for operation in segment_operations
        }
        for operation in segment_operations:
            dependencies: list[str] = []
            for dependency in operation.get("depends_on", []):
                dependency_name = str(dependency)
                if dependency_name in segment_names:
                    dependencies.append(segment_names[dependency_name])
                elif dependency_name.endswith("activation_dma"):
                    # The final-Norm output is already resident in L1 and an
                    # ordered segment boundary protects its lifetime.
                    continue
                else:
                    raise Qwen25StaticFullTokenError(
                        f"LM-head segment {segment_index} depends on missing "
                        f"producer {dependency_name}"
                    )
            if dependencies:
                operation["depends_on"] = dependencies
            else:
                operation.pop("depends_on", None)
            operation.pop("signal_event", None)
        _append_reusable_event_pool(
            segment_operations, f"full.lm_head.segment{segment_index}"
        )
        operations.extend(segment_operations)
        local_offset = 0
        while column_start + local_offset < column_end:
            length = min(256, column_end - column_start - local_offset)
            final = column_start + local_offset + length == vocabulary
            _append_ordered(
                operations,
                f"full.argmax.c{column_start + local_offset}",
                "complex",
                "ARGMAX",
                {
                    "common": {
                        "src0": {
                            "addr": LM_HEAD_WINDOW_L1 + (local_offset // 16) * 64,
                            "space": "l1",
                            "dtype": lm_head_output_dtype,
                        },
                        "dst": "full_argmax_result_l1",
                    },
                    "complex": {
                        "rows": 1,
                        "length": length,
                        "slice_role": "reduce0_final" if final else "reduce0_partial",
                        "matrix_tiled_c": True,
                    },
                },
            )
            local_offset += length

    _overlap_lm_head_segment_prefetch(operations, len(lm_head))
    _audit_windowed_arefs(tensors, weight_windows, kv_windows)
    operations = _insert_address_window_controls(
        operations, weight_windows, kv_windows
    )
    # Address-window controls are the final structural records inserted into
    # the graph.  They can land inside a reusable context loop, so bind the
    # encoded body length only after this pass.  Refreshing it earlier leaves
    # CONTEXT_LOOP_BEGIN one command short and makes the package validator
    # reject the otherwise valid compact image.
    _refresh_context_loop_body_counts(operations, "full.decoder.final")
    prefill_entry = None
    if reusable_context:
        from compiler.tvm_backend.npu_program_entrypoints import insert_prefill_barrier
        operations, prefill_entry = insert_prefill_barrier(
            operations, before_operation="full.final_norm.parameters", scope="full.prefill")
    _validate_copy_1d_element_spans(tensors, operations)
    for index, operation in enumerate(operations):
        operation["command_id"] = index % (npu_assembler.MAX_COMMAND_ID + 1)
    mqr4_operations = [
        operation for operation in operations
        if ".mqr4." in str(operation.get("name", ""))
        and str(operation.get("name", "")).startswith("full.layer")
    ]
    mqr4_gemm_command_count = sum(
        operation.get("opcode") in ("MQR4_GEMM", "MQR4_CONTINUE", "MQR4_INLINE")
        for operation in mqr4_operations
    )
    mqr4_full_command_count = sum(
        operation.get("opcode") == "MQR4_GEMM"
        for operation in mqr4_operations
    )
    mqr4_continue_command_count = sum(
        operation.get("opcode") == "MQR4_CONTINUE"
        for operation in mqr4_operations
    )
    mqr4_inline_command_count = sum(
        operation.get("opcode") == "MQR4_INLINE"
        for operation in mqr4_operations
    )
    dynamic_a8_command_count = sum(
        operation.get("opcode") in ("DYNAMIC_A8", "RMS_A8")
        for operation in mqr4_operations
    )
    rms_a8_command_count = sum(
        operation.get("opcode") == "RMS_A8"
        for operation in mqr4_operations
    )
    descriptor_count = sum(
        int(binding.get("descriptor_count", 0))
        for binding in mqr4_bindings
    )
    descriptor_bytes = sum(
        int(binding.get("descriptor_bytes", 0))
        for binding in mqr4_bindings
    )
    if mqr4_link is not None:
        binding_names = [
            str(binding.get("name", "")).rsplit(".", 1)[-1]
            for binding in mqr4_bindings
        ]
        expected_binding_names = list(MQR4_LAYER0_PROJECTIONS) * mqr4_layer_count
        binding_indices = [
            int(binding.get("linear_index", -1)) for binding in mqr4_bindings
        ]
        expected_mqr4_commands = sum(
            int(binding.get("mqr4_gemm_command_count", 0))
            for binding in mqr4_bindings
        )
        expected_mqr4_full_commands = sum(
            int(binding.get("mqr4_full_descriptor_command_count", 0))
            for binding in mqr4_bindings
        )
        expected_mqr4_continue_commands = sum(
            int(binding.get("mqr4_continue_command_count", 0))
            for binding in mqr4_bindings
        )
        expected_mqr4_inline_commands = sum(
            int(binding.get("mqr4_inline_command_count", 0))
            for binding in mqr4_bindings
        )
        expected_dynamic_commands = sum(
            int(binding.get("dynamic_a8_command_count", 0))
            for binding in mqr4_bindings
        )
        dynamic_reuse_bound = bool(mqr4_link.get("dynamic_a8_reuse_bound", False))
        expected_roles = [
            "owner", "consumer", "consumer", "owner",
            "owner", "consumer", "owner",
        ] * mqr4_layer_count
        actual_roles = [
            str(binding.get("dynamic_a8_role", ""))
            for binding in mqr4_bindings
        ]
        if (
            len(mqr4_bindings)
            != mqr4_layer_count * MQR4_LINEARS_PER_LAYER
            or binding_names != expected_binding_names
            or binding_indices != list(range(len(mqr4_bindings)))
            or mqr4_gemm_command_count != expected_mqr4_commands
            or mqr4_full_command_count != expected_mqr4_full_commands
            or mqr4_continue_command_count != expected_mqr4_continue_commands
            or mqr4_inline_command_count != expected_mqr4_inline_commands
            or dynamic_a8_command_count != expected_dynamic_commands
            or descriptor_bytes != descriptor_count * 256
            or descriptor_count != mqr4_full_command_count + dynamic_a8_command_count
            or (
                dynamic_reuse_bound
                and (
                    dynamic_a8_command_count != 4 * mqr4_layer_count
                    or actual_roles != expected_roles
                    or any(
                        int(binding.get("shared_codes_l1", -1))
                        != mqr4_v2_graph.L1_LAYOUT["codes"]
                        or int(binding.get("shared_state_snapshot_l1", -1))
                        != MQR4_SHARED_DYNAMIC_STATE_L1
                        for binding in mqr4_bindings
                    )
                )
            )
        ):
            raise Qwen25StaticFullTokenError(
                "decoder MQR4 binding/descriptor manifest is inconsistent"
            )
    if static_layouts is None:
        executable_bindings = [
            "layer_1_through_layer_23_nonlinear_parameter_records",
            "final_norm_parameter_record",
            "per_layer_rope_and_kv_index_constant_records",
        ]
        fail_closed_at = "layer_1_input_rmsnorm_static_parameters"
    elif mqr4_link is None:
        executable_bindings = ["full_24_layer_cmodel_numeric_validation"]
        fail_closed_at = executable_bindings[0]
    elif mqr4_layer_count < vertical.QWEN25_LAYERS:
        executable_bindings = [
            f"layer_{mqr4_layer_count}_through_layer_23_mqr4_v2_binding",
            "soc_external_descriptor_pointer_relocation",
            "full_24_layer_cmodel_numeric_validation",
        ]
        fail_closed_at = executable_bindings[0]
    elif not mqr4_real_binding:
        executable_bindings = [
            "all_decoder_mqr4_real_weight_profile_binding",
            "mixed_decoder_lm_head_weight_image_binding",
            "soc_external_descriptor_pointer_relocation",
            "full_24_layer_cmodel_numeric_validation",
        ]
        fail_closed_at = executable_bindings[0]
    elif not mixed_weight_binding:
        executable_bindings = [
            "mixed_decoder_lm_head_weight_image_binding",
            "soc_external_descriptor_pointer_relocation",
            "full_24_layer_cmodel_numeric_validation",
        ]
        fail_closed_at = executable_bindings[0]
    elif not descriptor_relocation_integrated:
        executable_bindings = [
            "soc_external_descriptor_pointer_relocation",
            "full_24_layer_cmodel_numeric_validation",
        ]
        fail_closed_at = executable_bindings[0]
    else:
        executable_bindings = ["full_24_layer_cmodel_numeric_validation"]
        fail_closed_at = executable_bindings[0]
    return {
        "schema_version": 1,
        "target": {
            "command_format": npu_assembler.COMMAND_FORMAT,
            "axi_addr_bits": 40,
            "relocatable_gaddr": True,
            "compiler_managed_command_id_reuse": True,
            # Current integrated Matrix uses its private partial-result bus.
            "matrix_result_transport": "private_return",
        },
        "tensors": tensors,
        "operations": operations,
        "metadata": {
            "format": FORMAT,
            "position": position,
            "model_layers": vertical.QWEN25_LAYERS,
            "composition_linear_count": len(composition["linears"]),
            "composition_segment_count": len(loaded),
            "batched_attention_qk": batch_qk_heads,
            "repacked_weight_bytes": repacked_weight_bytes,
            "repacked_parameter_bytes": repacked_parameter_bytes,
            "whole_token_executable": False,
            "structural_compile_only": True,
            "activation_replay": False,
            "oracle_activation_input": False,
            "runtime_cpu_tensor_math": False,
            "runtime_cpu_float_math": False,
            "runtime_cpu_large_tensor_bytes_per_token": 0,
            "fail_closed_at": fail_closed_at,
            "next_validation": "full_24_layer_cmodel_numeric_validation",
            "runtime_dynamic_scale": mqr4_link is not None,
            "attention_static_scales": attention_scales,
            "weight_window_schedule_executable": (
                mqr4_layer_count < vertical.QWEN25_LAYERS
                or mixed_weight_binding
            ),
            "kv_parameter_window_schedule_executable": (
                mqr4_layer_count < vertical.QWEN25_LAYERS
                or mixed_weight_binding
            ),
            "weight_window_switch_count": sum(
                operation.get("opcode") == "SET_WEIGHT_WINDOW"
                for operation in operations
            ),
            "kv_window_switch_count": sum(
                operation.get("opcode") == "SET_KV_WINDOW"
                for operation in operations
            ),
            "lm_head_streaming_argmax": True,
            "prefill_entry": prefill_entry,
            "l1_bytes": l1_bytes,
            "l1_upper_half_isolation": l1_bytes >= L1_BYTES_2M,
            "kv_history_pingpong_l1": (
                list(L1_2M_KV_HISTORY_PINGPONG) if l1_bytes >= L1_BYTES_2M else [0]
            ),
            "cross_layer_q_prefetch_batches": effective_cross_layer_batches,
            "window_schedule_reordered": window_schedule_reordered,
            "argmax_result_l1": ARGMAX_RESULT_L1,
            "real_npu_structure": {
                "composition_matrix_segments": len(loaded),
                "transformer_layers": vertical.QWEN25_LAYERS,
                "final_norm": True,
                "lm_head_segments": len(lm_head),
                "streaming_argmax_slices": sum(
                    operation["opcode"] == "ARGMAX"
                    for operation in operations
                ),
            },
            "main_graph_mqr4_v2": {
                "enabled": mqr4_link is not None,
                "layer_count": mqr4_layer_count,
                "linear_count": len(mqr4_bindings),
                "linears": mqr4_bindings,
                "operation_count": len(mqr4_operations),
                "mqr4_gemm_command_count": mqr4_gemm_command_count,
                "mqr4_full_descriptor_command_count": mqr4_full_command_count,
                "mqr4_continue_command_count": mqr4_continue_command_count,
                "mqr4_inline_command_count": mqr4_inline_command_count,
                "dynamic_a8_command_count": dynamic_a8_command_count,
                "rms_a8_command_count": rms_a8_command_count,
                "dynamic_a8_reuse_bound": (
                    bool(mqr4_link.get("dynamic_a8_reuse_bound", False))
                    if mqr4_link is not None else False
                ),
                "dynamic_a8_owner_count": dynamic_a8_command_count,
                "descriptor_count": descriptor_count,
                "additional_external_descriptors": (
                    mqr4_link.get("additional_external_descriptors", [])
                    if mqr4_link is not None else []
                ),
                "descriptor_bytes": descriptor_bytes,
                "real_weight_profile_binding": mqr4_real_binding,
                "mixed_decoder_lm_head_weight_image_binding": mixed_weight_binding,
                "soc_descriptor_relocation_integrated": (
                    descriptor_relocation_integrated
                ),
                "parameter_window_count": (
                    int(mqr4_link.get("parameter_window_count", 0))
                    if mqr4_link is not None else 0
                ),
                "nonlinear_l1_edges_bound": mqr4_link is not None,
                "descriptor_pointer_layout": (
                    "cmodel_full_token_physical"
                    if mqr4_real_binding else "unresolved_until_real_binding"
                ),
                "soc_descriptor_relocation_required": mqr4_link is not None,
                "scratch_l1_ranges": (
                    mqr4_link.get("scratch_l1_ranges", {})
                    if mqr4_link is not None else {}
                ),
                "output_scale_l1": mqr4_v2_graph.L1_LAYOUT["output_scale"],
                "output_scale_record_bytes": 16,
                "whole_token_capability": False,
            },
            "unresolved_executable_bindings": executable_bindings,
            "diagnostic_decode": "greedy_argmax",
            "release_sampling_required": {
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "repetition_penalty": 1.1,
                "seed": 42,
            },
            "release_sampling_executable": False,
        },
    }


def produce(
    checkpoint: Path,
    composition_dir: Path,
    calibration_path: Path,
    output_dir: Path,
    *,
    kv_capacity: int = DEFAULT_KV_CAPACITY,
    reusable_context: bool = False,
    reusable_attention_chunk_tokens: int = context_contract.KV_CHUNK_TOKENS,
    batch_qk_heads: bool = False,
    cross_layer_q_prefetch_batches: int | None = None,
    tokenizer_path: Path | None = None,
    l1_bytes: int = L1_BYTES,
    optimize_window_schedule: bool = False,
) -> dict[str, Any]:
    _validate_l1_bytes(l1_bytes)
    if not 1 <= kv_capacity <= vertical.QWEN25_HARDWARE_CONTEXT_MAX_TOKENS:
        raise Qwen25StaticFullTokenError(
            "KV capacity must be in 1..262144 tokens"
        )
    if reusable_context and kv_capacity & (kv_capacity - 1):
        raise Qwen25StaticFullTokenError(
            "reusable context capacity must be a power of two"
        )
    if reusable_context and (
        reusable_attention_chunk_tokens < 32
        or reusable_attention_chunk_tokens > context_contract.KV_CHUNK_TOKENS
        or reusable_attention_chunk_tokens & (reusable_attention_chunk_tokens - 1)
        or reusable_attention_chunk_tokens % 16
        or kv_capacity % reusable_attention_chunk_tokens
    ):
        raise Qwen25StaticFullTokenError(
            "reusable attention chunk must be a power of two in 32..128 "
            "and divide KV capacity"
        )
    composition, loaded = load_composition_documents(composition_dir)
    calibration = _read_json(calibration_path)
    # The reusable package layout needs the exact embedding artifact size
    # before the first structural compile (the command image length determines
    # all following shared-section offsets).  Quantize it once here and reuse
    # the bytes when writing the payload instead of referring to an
    # uninitialised local during the layout pass.
    with safe_open(checkpoint / "model.safetensors", framework="np") as handle:
        embedding = vertical._quantize_embedding_table(
            handle.get_tensor("model.embed_tokens.weight"),
            _calibration_scale(calibration, "model.embed_tokens.output"),
        )
    static_parameters, static_layouts, final_layout = _build_static_parameter_image(
        checkpoint,
        calibration,
        composition,
        logical_base=0,
        position=0,
        kv_capacity=kv_capacity,
        reusable_context=reusable_context,
    )
    preliminary_repack, _source_weights, _source_parameters = mixed_image.plan(
        composition_dir
    )
    embedding_bytes = len(embedding)
    mqr4_link = _layer0_mqr4_static_link(
        checkpoint,
        composition_dir,
        composition,
        repacked_weight_bytes=int(preliminary_repack["shared_image"]["size_bytes"]),
        static_parameter_bytes=len(static_parameters),
        embedding_bytes=embedding_bytes,
        layer_count=vertical.QWEN25_LAYERS,
        mixed_weight_plan=preliminary_repack,
        reusable_context=reusable_context,
    )
    lm_parameter_base = (int(mqr4_link["final_parameter_bytes"]) + 63) & ~63
    repack_plan, _source_weights, _source_parameters = mixed_image.plan(
        composition_dir, parameter_base_offset=lm_parameter_base
    )
    if repack_plan["shared_image"] != preliminary_repack["shared_image"]:
        raise Qwen25StaticFullTokenError(
            "LM-head parameter placement changed the weight image plan"
        )
    lm_parameter_end = int(repack_plan["shared_parameter_image"]["end_offset"])
    kv_file_offset = (lm_parameter_end + 63) & ~63
    # In a reusable Q25FUL2 image selector ``kv`` is rooted at the immutable
    # constants artifact.  The package places tokenizer bytes between
    # constants and the zero-filled initial KV artifact, then aligns the ring
    # to a 16 MiB window.  The exact package constants offset depends on the
    # command image size, so the graph is assembled once to determine that
    # layout and assembled again with the final ring offset below.
    kv_ring_offset = 0
    tokenizer_bytes_for_layout = len(b"QWEN25_HOST_TOKENIZER\0")
    if reusable_context and tokenizer_path is not None:
        tokenizer_candidate = (
            tokenizer_path / "tokenizer.json"
            if tokenizer_path.is_dir() else tokenizer_path
        )
        if not tokenizer_candidate.is_file():
            raise Qwen25StaticFullTokenError(
                f"cannot read reusable tokenizer artifact: {tokenizer_candidate}"
            )
        tokenizer_bytes_for_layout = tokenizer_candidate.stat().st_size
    if kv_capacity * KV_TOKEN_BYTES > GADDR_WINDOW_BYTES * 256:
        raise Qwen25StaticFullTokenError(
            "KV ring exceeds the 256-window KV address space"
        )
    document = build_structural_document(
        composition,
        loaded,
        calibration,
        window_repack=repack_plan,
        static_layouts=static_layouts,
        final_layout=final_layout,
        kv_ring_offset=kv_ring_offset,
        kv_capacity=kv_capacity,
        mqr4_decoder_link=mqr4_link,
        reusable_context=reusable_context,
        reusable_rope_table_offset=int(final_layout.get("rope_table", 0)),
        reusable_attention_chunk_tokens=reusable_attention_chunk_tokens,
        batch_qk_heads=batch_qk_heads,
        cross_layer_q_prefetch_batches=cross_layer_q_prefetch_batches,
        l1_bytes=l1_bytes,
        optimize_window_schedule=optimize_window_schedule,
    )
    compiled, command_image = npu_assembler.compile_document(document)
    if reusable_context:
        # Mirror build_reusable_context_package's layout using the first
        # command image length.  Ring alignment is absolute, hence subtract
        # the constants section start before passing the relative offset to
        # _map_layer_arefs.
        descriptor_offset = full_package.HEADER_BYTES
        command_offset = (
            descriptor_offset + full_package.REUSABLE_DESCRIPTOR_BYTES + 63
        ) & -64
        shared_offset = (command_offset + len(command_image) + 63) & -64
        embedding_offset = shared_offset
        weights_offset = (embedding_offset + len(embedding) + 63) & -64
        constants_offset = (
            weights_offset + int(mqr4_link["final_weight_bytes"]) + 63
        ) & -64
        tokenizer_offset = (constants_offset + kv_file_offset + 63) & -64
        # Q25FUL2 selector 5 is rooted at ``constants``.  Its AREF windows
        # therefore start at constants_offset, not at physical address zero;
        # align the KV ring in that relative coordinate system.
        constants_relative_end = tokenizer_offset + tokenizer_bytes_for_layout - constants_offset
        initial_kv_offset = constants_offset + (
            (constants_relative_end + full_package.GADDR_WINDOW_BYTES - 1)
            & -full_package.GADDR_WINDOW_BYTES
        )
        kv_ring_offset = initial_kv_offset - constants_offset
        if kv_ring_offset <= kv_file_offset:
            raise Qwen25StaticFullTokenError(
                "reusable KV ring must follow the immutable constants and tokenizer"
            )
        document = build_structural_document(
            composition,
            loaded,
            calibration,
            window_repack=repack_plan,
            static_layouts=static_layouts,
            final_layout=final_layout,
            kv_ring_offset=kv_ring_offset,
            kv_capacity=kv_capacity,
            mqr4_decoder_link=mqr4_link,
            reusable_context=reusable_context,
            reusable_rope_table_offset=int(final_layout.get("rope_table", 0)),
            reusable_attention_chunk_tokens=reusable_attention_chunk_tokens,
            batch_qk_heads=batch_qk_heads,
            cross_layer_q_prefetch_batches=cross_layer_q_prefetch_batches,
            l1_bytes=l1_bytes,
            optimize_window_schedule=optimize_window_schedule,
        )
        compiled, command_image = npu_assembler.compile_document(document)
    if mqr4_link is not None:
        final_norm_descriptor = next(
            (item.descriptor for item in compiled
             if item.name == "full.final_norm.rms_a8"),
            b"",
        )
        if len(final_norm_descriptor) != 256:
            raise Qwen25StaticFullTokenError(
                "fused final RMS_A8 descriptor was not assembled"
            )
        suffix = bytearray(mqr4_link["parameter_suffix"])
        descriptor_relative = (
            int(mqr4_link["final_norm_descriptor_offset"])
            - len(static_parameters)
        )
        if descriptor_relative < 0 or descriptor_relative + 256 > len(suffix):
            raise Qwen25StaticFullTokenError(
                "final RMS_A8 descriptor leaves the static parameter suffix"
            )
        suffix[descriptor_relative:descriptor_relative + 256] = final_norm_descriptor
        mqr4_link["parameter_suffix"] = bytes(suffix)
    if not reusable_context:
        try:
            relocation_check = mqr4_relocation.relocate_external_descriptors(
                command_image,
                document,
                source_parameter_base=int(mqr4_link["parameter_physical_base"]),
                source_parameter_bytes=kv_file_offset,
                target_parameter_base=int(mqr4_link["parameter_physical_base"]),
                target_parameter_bytes=kv_file_offset,
                axi_guard_base=0,
                axi_guard_bytes=(
                    int(mqr4_link["parameter_physical_base"]) + kv_file_offset
                ),
            )
        except mqr4_relocation.Qwen25Mqr4SocRelocationError as error:
            raise Qwen25StaticFullTokenError(
                f"MQR4 final descriptor relocation contract is invalid: {error}"
            ) from error
        if relocation_check.commands != command_image:
            raise Qwen25StaticFullTokenError(
                "identity descriptor relocation changed the command image"
            )
    document["metadata"]["main_graph_mqr4_v2"].update({
        "descriptor_source_parameter_base": int(
            mqr4_link["parameter_physical_base"]
        ),
        "descriptor_source_parameter_bytes": kv_file_offset,
        "descriptor_relocation_validated_commands": (
            relocation_check.relocated_commands if not reusable_context else 0
        ),
    })
    operation_names = [str(operation["name"]) for operation in document["operations"]]
    layer_checkpoint_indices = [
        operation_names.index(f"full.layer{layer}.ffn.residual.768")
        for layer in range(vertical.QWEN25_LAYERS)
    ]
    checkpoint_image = struct.pack(
        f"<{vertical.QWEN25_LAYERS}I", *layer_checkpoint_indices
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        "document": ("full-token.structure.npuasm.json", (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode()),
        "commands": ("full-token.structure.cmd128.bin", command_image),
        "static_parameters": ("full-token.static-parameters.bin", static_parameters),
        "embedding": ("full-token.embedding.i8.bin", embedding),
        "layer_checkpoints": ("full-token.layer-checkpoints.u32.bin", checkpoint_image),
    }
    artifacts: dict[str, Any] = {}
    for name, (filename, payload) in payloads.items():
        with tempfile.NamedTemporaryFile(dir=output_dir, delete=False) as temporary:
            temporary.write(payload)
            temporary_path = Path(temporary.name)
        os.replace(temporary_path, output_dir / filename)
        artifacts[name] = {"file": filename, "bytes": len(payload), "sha256": _sha256(payload)}
    repack_dir = output_dir / "mixed-weight-image"
    materialized_repack = mixed_image.repack(
        composition_dir,
        repack_dir,
        parameter_base_offset=lm_parameter_base,
    )
    repacked_weights = repack_dir / mixed_image.IMAGE_NAME
    if repacked_weights.stat().st_size != int(mqr4_link["final_weight_bytes"]):
        raise Qwen25StaticFullTokenError("mixed MQR4 weight image size mismatch")
    parameter_image = output_dir / "full-token.parameters-kv.bin"
    parameter_kv_bytes = kv_file_offset + kv_capacity * KV_TOKEN_BYTES
    source_image_end = int(mqr4_link["parameter_physical_base"]) + parameter_kv_bytes
    if source_image_end > (1 << 40):
        raise Qwen25StaticFullTokenError("full-token physical image exceeds 40-bit AXI")
    with parameter_image.open("wb") as output:
        output.write(static_parameters)
        output.write(mqr4_link["parameter_suffix"])
        lm_parameter_image = repack_dir / mixed_image.PARAMETER_IMAGE_NAME
        output.seek(
            int(materialized_repack["shared_parameter_image"]["base_offset"])
        )
        with lm_parameter_image.open("rb") as source:
            while block := source.read(8 * 1024 * 1024):
                output.write(block)
        output.seek(parameter_kv_bytes - 1)
        output.write(b"\0")
    for name, path in (
        ("weights", repacked_weights),
        ("parameters_kv", parameter_image),
    ):
        artifacts[name] = {
            "file": str(path.relative_to(output_dir)),
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
    reusable_package_result: dict[str, Any] | None = None
    if reusable_context:
        # Q25FUL2 uses selector 5 as one windowed address space rooted at the
        # constants artifact.  It contains the immutable parameter records,
        # tokenizer gap, and the runtime KV ring.  MQR4 descriptors therefore
        # still need a second relocation after the package layout is known;
        # the old Q25FUL1 identity relocation deliberately remains unchanged.
        package_base = 0x0000001000000000
        descriptor_offset = full_package.HEADER_BYTES
        command_offset = (descriptor_offset + full_package.REUSABLE_DESCRIPTOR_BYTES + 63) & -64
        shared_offset = (command_offset + len(command_image) + 63) & -64
        embedding_offset = shared_offset
        weights_offset = (embedding_offset + len(embedding) + 63) & -64
        constants_offset = (weights_offset + repacked_weights.stat().st_size + 63) & -64
        # ``full-token.parameters-kv.bin`` contains the immutable parameter
        # image followed by the runtime KV ring.  Q25FUL2 has a separate
        # ``initial_kv`` shared section, so selector 3 must stop at
        # ``kv_file_offset``; including the zero-filled ring here would both
        # duplicate hundreds of MiB and make descriptor relocation accept an
        # address range that the selector does not own.
        constants_bytes = kv_file_offset
        tokenizer_source: bytes
        if tokenizer_path is not None:
            candidate = tokenizer_path / "tokenizer.json" if tokenizer_path.is_dir() else tokenizer_path
            try:
                from compiler.tvm_backend.token_byte_table import compile_table
                raw_tokenizer = candidate.read_bytes()
                # Keep the reserved byte length stable, so no command/KV relocation changes.
                tokenizer_source = compile_table(
                    raw_tokenizer, int(composition["linears"][-1]["n"]),
                    pad_to=len(raw_tokenizer),
                )
            except OSError as error:
                raise Qwen25StaticFullTokenError(
                    f"cannot read reusable tokenizer artifact: {candidate}"
                ) from error
        else:
            # Tokenization is performed by the host UART frontend.  Keep a
            # small authenticated marker in the package so the shared-section
            # ABI remains complete without duplicating the model tokenizer.
            tokenizer_source = b"QWEN25_HOST_TOKENIZER\0"
        tokenizer_offset = (constants_offset + constants_bytes + 63) & -64
        initial_kv_offset = (tokenizer_offset + len(tokenizer_source) + 63) & -64
        initial_kv_bytes = kv_capacity * KV_TOKEN_BYTES
        total_bytes = initial_kv_offset + initial_kv_bytes
        try:
            relocation_check = mqr4_relocation.relocate_external_descriptors(
                command_image,
                document,
                source_parameter_base=int(mqr4_link["parameter_physical_base"]),
                source_parameter_bytes=kv_file_offset,
                target_parameter_base=package_base + constants_offset,
                target_parameter_bytes=constants_bytes,
                axi_guard_base=package_base,
                axi_guard_bytes=total_bytes,
            )
        except mqr4_relocation.Qwen25Mqr4SocRelocationError as error:
            raise Qwen25StaticFullTokenError(
                f"Q25FUL2 descriptor relocation contract is invalid: {error}"
            ) from error
        command_image = relocation_check.commands
        command_path = output_dir / "full-token.structure.q25ful2.cmd128.bin"
        command_path.write_bytes(command_image)
        artifacts["commands"] = {
            "file": command_path.name,
            "bytes": command_path.stat().st_size,
            "sha256": _sha256_file(command_path),
        }
        constants_path = output_dir / "full-token.constants.bin"
        with parameter_image.open("rb") as source, constants_path.open("wb") as target:
            remaining = constants_bytes
            while remaining:
                block = source.read(min(8 * 1024 * 1024, remaining))
                if not block:
                    raise Qwen25StaticFullTokenError("parameter image ended before constants section")
                target.write(block)
                remaining -= len(block)
        tokenizer_artifact = output_dir / "full-token.tokenizer.bin"
        tokenizer_artifact.write_bytes(tokenizer_source)
        initial_kv_path = output_dir / "full-token.initial-kv.bin"
        with initial_kv_path.open("wb") as initial_kv:
            initial_kv.seek(initial_kv_bytes - 1)
            initial_kv.write(b"\0")
        shared_artifacts = {
            "embedding": {"file": artifacts["embedding"]["file"], "bytes": len(embedding), "sha256": _sha256_file(output_dir / artifacts["embedding"]["file"])},
            "weights": {"file": str(repacked_weights.relative_to(output_dir)), "bytes": repacked_weights.stat().st_size, "sha256": _sha256_file(repacked_weights)},
            "constants": {"file": constants_path.name, "bytes": constants_path.stat().st_size, "sha256": _sha256_file(constants_path)},
            "tokenizer": {"file": tokenizer_artifact.name, "bytes": tokenizer_artifact.stat().st_size, "sha256": _sha256_file(tokenizer_artifact)},
            "initial_kv": {"file": initial_kv_path.name, "bytes": initial_kv_bytes, "sha256": _sha256_file(initial_kv_path)},
        }
        reusable_package_path = output_dir / "qwen25_static_full_q25ful2.bin"
        reusable_package_result = full_package.build_reusable_context_package(
            command_path,
            reusable_package_path,
            command_count=len(compiled),
            capacity_tokens=kv_capacity,
            shared_artifacts=shared_artifacts,
            scalar_interface={
                "input_token_l1": vertical.TOKEN_INDEX_L1,
                "output_token_l1": ARGMAX_RESULT_L1,
            },
            # The command graph is a structural full-model image and its
            # exact cycle count depends on the DDR/SoC implementation.  Keep
            # a large ABI bound so the runtime still catches a deadlock or a
            # runaway launch without rejecting a valid 32K decode token.
            max_cycles=1_000_000_000_000,
            prefill_command_count=int(document["metadata"]["prefill_entry"]["prefill_command_count"]),
        )
        artifacts["reusable_package"] = {
            "file": reusable_package_path.name,
            "bytes": reusable_package_path.stat().st_size,
            "sha256": _sha256_file(reusable_package_path),
            "format": "Q25FUL2",
        }
    used_l1_addresses: list[int] = []
    used_l1_region_ends: list[int] = []

    def collect_l1_bases(value: Any) -> None:
        if isinstance(value, Mapping):
            if value.get("space") == "l1" and isinstance(value.get("addr"), int):
                address = int(value["addr"])
                used_l1_addresses.append(address)
                region_bytes = value.get("region_bytes")
                if isinstance(region_bytes, int) and not isinstance(region_bytes, bool):
                    if region_bytes <= 0:
                        raise Qwen25StaticFullTokenError(
                            "L1 tensor region_bytes must be positive"
                        )
                    used_l1_region_ends.append(address + region_bytes)
            for child in value.values():
                collect_l1_bases(child)
        elif isinstance(value, list):
            for child in value:
                collect_l1_bases(child)

    # Tensor bindings cover named operands; operation fields cover literal
    # operand addresses introduced by attention, final Norm, and Argmax.
    collect_l1_bases(document["tensors"])
    for operation in document["operations"]:
        collect_l1_bases(operation["fields"])
    max_l1_address = max(used_l1_addresses, default=0)
    max_l1_region_end = max(used_l1_region_ends, default=max_l1_address + 1)
    if max_l1_address >= l1_bytes or max_l1_region_end > l1_bytes:
        raise Qwen25StaticFullTokenError(
            f"static position graph exceeds {l1_bytes // (1 << 20)} MiB L1BUF: "
            f"max descriptor base 0x{max_l1_address:x}, "
            f"max declared end 0x{max_l1_region_end:x}"
        )

    manifest = {
        "format": FORMAT,
        "whole_token_executable": False,
        "reusable_context": reusable_context,
        "release_sampling_executable": False,
        "structural_compile_only": True,
        "activation_replay": False,
        "runtime_cpu_tensor_math": False,
        "runtime_cpu_float_math": False,
        "runtime_cpu_large_tensor_bytes_per_token": 0,
        "fail_closed_at": document["metadata"]["fail_closed_at"],
        "command_count": len(compiled),
        "model_layers": vertical.QWEN25_LAYERS,
        "kv_capacity_tokens": kv_capacity,
        "context_export": {
            "mode": "reusable_ring" if reusable_context else "position_specialized",
            "position_independent": bool(reusable_context),
            "requested_context_tokens": kv_capacity,
            "kv_capacity_tokens": kv_capacity,
            "runtime_position_patch": bool(reusable_context),
        },
        "kv_token_stride_bytes": KV_TOKEN_BYTES,
        "kv_window_count": (
            (kv_capacity * KV_TOKEN_BYTES + GADDR_WINDOW_BYTES - 1)
            // GADDR_WINDOW_BYTES
        ),
        "l1_bytes": l1_bytes,
        "max_l1_descriptor_base": max_l1_address,
        "max_l1_declared_region_end": max_l1_region_end,
        "composition_linear_count": len(composition["linears"]),
        "composition_segment_count": len(loaded),
        "runtime_dynamic_scale": bool(document["metadata"]["runtime_dynamic_scale"]),
        "main_graph_mqr4_v2": document["metadata"]["main_graph_mqr4_v2"],
        "diagnostic_decode": "greedy_argmax",
        "release_sampling_required": document["metadata"]["release_sampling_required"],
        "layer_output_command_indices": layer_checkpoint_indices,
        "layer_output_l1": vertical.LAYER0_OUTPUT_L1,
        "argmax_result_l1": ARGMAX_RESULT_L1,
        "kv_ring_output_selector_offset": kv_ring_offset,
        "kv_ring_file_offset": kv_file_offset,
        "global_base_file_offsets": {
            "weight": 0,
            "work": 16 * GADDR_WINDOW_BYTES,
            "kv": 0,
            "output": kv_file_offset,
        },
        "weight_window_switch_count": document["metadata"][
            "weight_window_switch_count"
        ],
        "kv_window_switch_count": document["metadata"]["kv_window_switch_count"],
        "parameter_window_count": (
            (kv_file_offset + GADDR_WINDOW_BYTES - 1) // GADDR_WINDOW_BYTES
        ),
        "descriptor_relocation_validated_commands": (
            relocation_check.relocated_commands
        ),
        "mixed_weight_payload_bytes": materialized_repack["coverage"][
            "packed_payload_bytes"
        ],
        "mixed_weight_window_count": materialized_repack["shared_image"][
            "window_count"
        ],
        "mixed_lm_head_parameter_bytes": materialized_repack[
            "shared_parameter_image"
        ]["size_bytes"],
        "mixed_lm_head_parameter_base_offset": materialized_repack[
            "shared_parameter_image"
        ]["base_offset"],
        "weight_window_repack_manifest": str(
            Path("mixed-weight-image") / mixed_image.MANIFEST_NAME
        ),
        "calibration_sha256": calibration.get("calibration_sha256"),
        "artifacts": artifacts,
    }
    if reusable_package_result is not None:
        manifest["reusable_package"] = reusable_package_result
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--composition", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--kv-capacity",
        type=int,
        help="KV ring capacity in tokens (1..262144)",
    )
    parser.add_argument(
        "--context-tokens",
        type=int,
        help=(
            "alias for --kv-capacity; with --reusable-context the default "
            "is 32768 tokens"
        ),
    )
    parser.add_argument(
        "--reusable-context",
        action="store_true",
        help="emit a position-independent Q25FUL2 command graph",
    )
    parser.add_argument(
        "--attention-chunk-tokens",
        type=int,
        default=context_contract.KV_CHUNK_TOKENS,
        help=(
            "reusable Attention KV chunk size (32, 64, or 128); "
            "smaller chunks reduce padded short-prefix work"
        ),
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        help="optional tokenizer.json (or tokenizer directory) to embed in Q25FUL2",
    )
    parser.add_argument("--batch-qk-heads", action="store_true",
                        help="batch GQA query heads and pipeline Matrix/DMA/Complex scores")
    parser.add_argument(
        "--cross-layer-q-prefetch-batches", type=int, choices=(2, 4), default=None,
        help="next-layer Q weight batches prefetched across the previous layer tail (default: 2 for 1 MiB L1, 4 for 2 MiB L1)",
    )
    parser.add_argument(
        "--l1-bytes", type=int, choices=VALID_L1_BYTES, default=L1_BYTES,
        help="target L1 buffer capacity in bytes (1048576 for 1 MiB default, 2097152 for VU13P 2 MiB)",
    )
    parser.add_argument(
        "--optimize-window-schedule", action="store_true",
        help="apply bounded-window independent cross-engine reordering before event pool allocation",
    )
    args = parser.parse_args(argv)
    if args.kv_capacity is not None and args.context_tokens is not None:
        parser.error("--kv-capacity and --context-tokens cannot be used together")
    kv_capacity = args.context_tokens
    if kv_capacity is None:
        kv_capacity = args.kv_capacity
    if kv_capacity is None:
        kv_capacity = (
            DEFAULT_REUSABLE_KV_CAPACITY
            if args.reusable_context else DEFAULT_KV_CAPACITY
        )
    print(
        json.dumps(
            produce(
                args.checkpoint, args.composition, args.calibration, args.output,
                kv_capacity=kv_capacity,
                reusable_context=args.reusable_context,
                reusable_attention_chunk_tokens=args.attention_chunk_tokens,
                batch_qk_heads=args.batch_qk_heads,
                cross_layer_q_prefetch_batches=args.cross_layer_q_prefetch_batches,
                tokenizer_path=args.tokenizer,
                l1_bytes=args.l1_bytes,
                optimize_window_schedule=args.optimize_window_schedule,
            ),
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
