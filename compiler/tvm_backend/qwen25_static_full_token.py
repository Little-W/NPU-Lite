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

from safetensors import safe_open

from compiler.traditional import integer_requant, npu_assembler
from compiler.tvm_backend import qwen25_static_vertical_slice as vertical
from compiler.tvm_backend import qwen25_w4a8_calibration as calibration_api
from compiler.tvm_backend import qwen25_weight_window_repacker as window_repacker
from compiler.tvm_backend import qwen25_mqr4_v2_linear_graph as mqr4_v2_graph


FORMAT = "transformer_npu.qwen25_static_full_token_structure.v1"
QWEN25_LINEAR_COUNT = vertical.QWEN25_LAYERS * 7 + 1
ARGMAX_RESULT_L1 = 0xE0000
LM_HEAD_WINDOW_L1 = vertical.Q_PROJ_OUTPUT_L1
FINAL_NORM_GAMMA_L1 = vertical.NORM_GAMMA_L1
FINAL_NORM_PARAMS_L1 = vertical.WIDE_NORM_PARAMS_L1
FINAL_NORM_REQUANT_PARAMS_L1 = vertical.EMBEDDING_REQUANT_PARAMS_L1
FINAL_NORM_INT16_OUTPUT_L1 = vertical.EMBEDDING_L1
FINAL_NORM_OUTPUT_L1 = vertical.Q_PROJ_INPUT_L1
Q_REQUANT_PARAMS_L1 = vertical.ATTENTION_RESIDUAL_PARAMS_L1 + 0xC0
K_REQUANT_PARAMS_L1 = Q_REQUANT_PARAMS_L1 + 0x40
GADDR_WINDOW_BYTES = 1 << 24
L1_BYTES = 1 << 20
INT8_TO_INT16_SCALE = 127.0 / 32767.0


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
) -> dict[str, int]:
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
    windows: dict[str, int] = {}
    for name, tensor in tensors.items():
        selector = tensor.get("base_select")
        if tensor.get("space") != "ddr" or selector not in ranges or "_full_" in name:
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
            windows[name] = int(window)
    return windows


def _map_layer_arefs(
    tensors: Mapping[str, dict[str, Any]], *, kv_ring_offset: int,
    shared_repack: bool = False,
) -> dict[str, int]:
    weight_windows: dict[str, int] = {}
    for name, tensor in tensors.items():
        if tensor.get("space") != "ddr":
            continue
        if name.endswith("full_kv_ring_ddr"):
            tensor["base_select"] = "output"
            tensor["addr"] = kv_ring_offset
        elif "_full_" in name and tensor.get("base_select") == "work":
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
    result: list[dict[str, Any]] = []
    current_window = 0
    transitions = 0
    for operation in operations:
        required = {
            weight_windows[name]
            for name in _referenced_names(operation.get("fields", {}))
            if name in weight_windows
        }
        if len(required) > 1:
            raise Qwen25StaticFullTokenError(
                f"{operation['name']} references multiple weight windows"
            )
        if required:
            window = next(iter(required))
            if window != current_window:
                result.append(
                    {
                        "name": f"full.weight_window.{transitions}.w{window}",
                        "engine": "control",
                        "opcode": "SET_WEIGHT_WINDOW",
                        "fields": {"control": {"weight_window": window}},
                        "flags": {"ordered": True},
                    }
                )
                transitions += 1
                current_window = window
        result.append(operation)
    if current_window != 0:
        result.append(
            {
                "name": f"full.weight_window.{transitions}.restore_w0",
                "engine": "control",
                "opcode": "SET_WEIGHT_WINDOW",
                "fields": {"control": {"weight_window": 0}},
                "flags": {"ordered": True},
            }
        )
    return result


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
    kv_capacity: int = 1129,
) -> tuple[bytes, list[dict[str, Any]], dict[str, int]]:
    """Create every layer's compile-time Complex parameter records."""

    config = _read_json(checkpoint / "config.json")
    epsilon = float(config.get("rms_norm_eps", 0.0))
    theta = float(config.get("rope_theta", 0.0))
    if epsilon <= 0.0 or theta <= 0.0:
        raise Qwen25StaticFullTokenError("checkpoint RMSNorm/RoPE config is invalid")
    if kv_capacity <= 0:
        raise Qwen25StaticFullTokenError("KV capacity must be positive")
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
            # QREQUANT currently implements multipliers below one.  When the
            # measured static scale is marginally finer than the composition
            # output scale, choose the next coarser representable scale.  It
            # still covers the calibrated range and avoids runtime scaling.
            q_scale = max(
                static_attention["query_post_rope"], q_raw * 1.000001
            )
            k_scale = max(
                static_attention["key_post_rope"], k_raw * 1.000001
            )
            score_scale = static_attention["qk_score"]
            probability_scale = static_attention["softmax_probability"]
            context_scale = static_attention["pv_context"]
            for record in (
                integer_requant.prepare_qrequant_parameters(
                    q_scale * k_scale / math.sqrt(vertical.QWEN25_HEAD_DIM),
                    score_scale, 0, "int16",
                ),
                integer_requant.prepare_qsoftmax_parameters(
                    score_scale, 0, probability_scale, 0, "int16",
                ),
                integer_requant.prepare_qrequant_parameters(
                    probability_scale * v_raw, context_scale, 0, "int8",
                ),
            ):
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
            payload.extend(
                integer_requant.prepare_qrequant_parameters(
                    q_raw, q_scale, 0, "int16", input_dtype="int16"
                ).pack()
            )
            payload.extend(
                integer_requant.prepare_qrequant_parameters(
                    k_raw, k_scale, 0, "int16", input_dtype="int16"
                ).pack()
            )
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
                integer_requant.prepare_qactivation_parameters(
                    gate_scale, 0, silu_scale, 0, "int8",
                    record_magic=integer_requant.QACT_LUT_PARAMS_MAGIC,
                ),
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
            layouts.append(
                {
                    "constants": start,
                    "attention": attention_offset,
                    "qk_requant": attention_offset + 5 * 64,
                    "ffn": ffn_offset,
                    "query_post_rope_scale": q_scale,
                    "key_post_rope_scale": k_scale,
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
        final_output_wide_scale = final_output_scale * INT8_TO_INT16_SCALE
        payload.extend(
            integer_requant.prepare_qnorm_parameters(
                final_input_scale, 0, gamma_scale, 0,
                final_output_wide_scale, 0, "int16", epsilon=epsilon,
            ).pack()
        )
        payload.extend(
            integer_requant.prepare_qrequant_parameters(
                final_output_wide_scale, final_output_scale, 0, "int8",
                input_dtype="int16",
            ).pack()
        )
    return bytes(payload), layouts, {"constants": final_start}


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
        elif old_name == "full.embedding.gather":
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


def _overlap_cross_layer_q_prefetch(operations: list[dict[str, Any]]) -> None:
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
    for event_id in range(len(dependency_names)):
        operations.append(
            {
                "name": f"{scope}.event_rearm.{event_id}",
                "engine": "control",
                "opcode": "EVENT_REARM",
                "fields": {"control": {}},
                "flags": {"ordered": True},
                "signal_event": event_id,
            }
        )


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
        ordered = bool(operation.get("flags", {}).get("ordered"))
        if ordered:
            flush()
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
                    "src0": "full_qk_requant_params_ddr",
                    "dst": "full_q_requant_params_l1",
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
    kv_capacity: int = 1129,
) -> dict[str, Any]:
    """Build the complete topology while keeping unvalidated scales fail-closed."""

    if position < 0 or position >= kv_capacity:
        raise Qwen25StaticFullTokenError(
            "position must address a resident KV-ring slot"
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
        repacked_parameter_bytes = 0
    grouped = _segments_by_linear(composition, planned)
    if len(grouped) != QWEN25_LINEAR_COUNT:
        raise Qwen25StaticFullTokenError("composition must contain 169 Linears")
    tensors: dict[str, Any] = {}
    operations: list[dict[str, Any]] = []
    weight_windows: dict[str, int] = {}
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
        )
        if static_layouts is not None:
            _bind_qk_requant(
                layer_document, int(static_layouts[layer]["qk_requant"])
            )
        layer_tensors, layer_operations = _namespace_layer_document(
            layer_document, layer
        )
        _overlap_layer_projection_prefetch(layer_operations, layer)
        if window_repack is not None:
            weight_windows.update(
                _relocate_shared_tensors(layer_tensors, window_repack)
            )
        weight_windows.update(
            _map_layer_arefs(
                layer_tensors, kv_ring_offset=kv_ring_offset,
                shared_repack=window_repack is not None,
            )
        )
        collisions = set(tensors) & set(layer_tensors)
        if collisions:
            raise Qwen25StaticFullTokenError(
                f"layer {layer} tensor collision: {sorted(collisions)[:3]}"
            )
        tensors.update(layer_tensors)
        operations.extend(layer_operations)

    _overlap_cross_layer_q_prefetch(operations)
    _partition_reusable_event_pools(operations, "full.decoder")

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
            "full_final_norm_params_l1": {
                "addr": FINAL_NORM_PARAMS_L1,
                "space": "l1",
                "dtype": "int32",
            },
            "full_final_norm_requant_params_l1": {
                "addr": FINAL_NORM_REQUANT_PARAMS_L1,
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
    tensors["full_final_norm_gamma_ddr"]["base_select"] = "kv"
    _append_ordered(
        operations,
        "full.final_norm.parameters",
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": "full_final_norm_gamma_ddr",
                "dst": "full_final_norm_gamma_l1",
            },
            "dma": {
                "shape": [vertical.QWEN25_HIDDEN * 2 + 128],
                "count": vertical.QWEN25_HIDDEN * 2 + 128,
            },
        },
    )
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
            weight_windows.update(
                _relocate_shared_tensors(segment_tensors, window_repack)
            )
        weight_windows.update(
            _map_layer_arefs(
                segment_tensors, kv_ring_offset=kv_ring_offset,
                shared_repack=window_repack is not None,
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
                            "dtype": "int8",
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

    operations = _insert_weight_window_controls(operations, weight_windows)
    for index, operation in enumerate(operations):
        operation["command_id"] = index % (npu_assembler.MAX_COMMAND_ID + 1)
    executable_bindings = (
        ["full_24_layer_cmodel_numeric_validation"]
        if static_layouts is not None
        else [
            "layer_1_through_layer_23_nonlinear_parameter_records",
            "final_norm_parameter_record",
            "per_layer_rope_and_kv_index_constant_records",
        ]
    )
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
            "format": FORMAT,
            "position": position,
            "model_layers": vertical.QWEN25_LAYERS,
            "composition_linear_count": len(composition["linears"]),
            "composition_segment_count": len(loaded),
            "repacked_weight_bytes": repacked_weight_bytes,
            "repacked_parameter_bytes": repacked_parameter_bytes,
            "whole_token_executable": False,
            "structural_compile_only": True,
            "activation_replay": False,
            "oracle_activation_input": False,
            "runtime_cpu_tensor_math": False,
            "runtime_cpu_float_math": False,
            "runtime_cpu_large_tensor_bytes_per_token": 0,
            "fail_closed_at": (
                "full_24_layer_cmodel_numeric_validation"
                if static_layouts is not None
                else "layer_1_input_rmsnorm_static_parameters"
            ),
            "next_validation": "full_24_layer_cmodel_numeric_validation",
            "runtime_dynamic_scale": False,
            "attention_static_scales": attention_scales,
            "weight_window_schedule_executable": True,
            "lm_head_streaming_argmax": True,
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
) -> dict[str, Any]:
    composition, loaded = load_composition_documents(composition_dir)
    calibration = _read_json(calibration_path)
    repack_plan, _source_weights, _source_parameters = (
        window_repacker.plan_repack(composition_dir)
    )
    static_parameters, static_layouts, final_layout = _build_static_parameter_image(
        checkpoint,
        calibration,
        composition,
        logical_base=0,
        position=0,
    )
    kv_file_offset = (len(static_parameters) + 63) & ~63
    kv_ring_offset = 0
    if 1129 * 12288 > GADDR_WINDOW_BYTES:
        raise Qwen25StaticFullTokenError(
            "position-zero KV ring does not fit selector output"
        )
    document = build_structural_document(
        composition,
        loaded,
        calibration,
        window_repack=repack_plan,
        static_layouts=static_layouts,
        final_layout=final_layout,
        kv_ring_offset=kv_ring_offset,
    )
    compiled, command_image = npu_assembler.compile_document(document)
    mqr4_document, mqr4_commands, mqr4_descriptors = (
        mqr4_v2_graph.compile_decoder_linear_images(composition)
    )
    operation_names = [str(operation["name"]) for operation in document["operations"]]
    layer_checkpoint_indices = [
        operation_names.index(f"full.layer{layer}.ffn.residual.768")
        for layer in range(vertical.QWEN25_LAYERS)
    ]
    checkpoint_image = struct.pack(
        f"<{vertical.QWEN25_LAYERS}I", *layer_checkpoint_indices
    )
    with safe_open(checkpoint / "model.safetensors", framework="np") as handle:
        embedding = vertical._quantize_embedding_table(
            handle.get_tensor("model.embed_tokens.weight"),
            _calibration_scale(calibration, "model.embed_tokens.output"),
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        "document": ("full-token.structure.npuasm.json", (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode()),
        "commands": ("full-token.structure.cmd128.bin", command_image),
        "static_parameters": ("full-token.static-parameters.bin", static_parameters),
        "embedding": ("full-token.embedding.i8.bin", embedding),
        "layer_checkpoints": ("full-token.layer-checkpoints.u32.bin", checkpoint_image),
        "mqr4_v2_linear_commands": (
            "full-token.mqr4-v2-linear.cmd128.bin", mqr4_commands
        ),
        "mqr4_v2_linear_descriptors": (
            "full-token.mqr4-v2-linear.desc256.bin", mqr4_descriptors
        ),
        "mqr4_v2_linear_plan": (
            "full-token.mqr4-v2-linear.plan.json",
            (json.dumps(mqr4_document["metadata"], sort_keys=True,
                        separators=(",", ":")) + "\n").encode(),
        ),
    }
    artifacts: dict[str, Any] = {}
    for name, (filename, payload) in payloads.items():
        with tempfile.NamedTemporaryFile(dir=output_dir, delete=False) as temporary:
            temporary.write(payload)
            temporary_path = Path(temporary.name)
        os.replace(temporary_path, output_dir / filename)
        artifacts[name] = {"file": filename, "bytes": len(payload), "sha256": _sha256(payload)}
    repack_dir = output_dir / "weight-window-repack"
    materialized_repack = window_repacker.repack(composition_dir, repack_dir)
    repacked_weights = repack_dir / window_repacker.IMAGE_NAME
    parameter_image = output_dir / "full-token.parameters-kv.bin"
    parameter_kv_bytes = kv_file_offset + 1129 * 12288
    with parameter_image.open("wb") as output:
        output.write(static_parameters)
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
    used_l1_addresses: list[int] = []

    def collect_l1_bases(value: Any) -> None:
        if isinstance(value, Mapping):
            if value.get("space") == "l1" and isinstance(value.get("addr"), int):
                used_l1_addresses.append(int(value["addr"]))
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
    if max_l1_address >= L1_BYTES:
        raise Qwen25StaticFullTokenError(
            "static position graph exceeds 1 MiB L1BUF: "
            f"max descriptor base 0x{max_l1_address:x}"
        )

    manifest = {
        "format": FORMAT,
        "whole_token_executable": False,
        "release_sampling_executable": False,
        "structural_compile_only": True,
        "activation_replay": False,
        "runtime_cpu_tensor_math": False,
        "runtime_cpu_float_math": False,
        "runtime_cpu_large_tensor_bytes_per_token": 0,
        "fail_closed_at": document["metadata"]["fail_closed_at"],
        "command_count": len(compiled),
        "model_layers": vertical.QWEN25_LAYERS,
        "l1_bytes": L1_BYTES,
        "max_l1_descriptor_base": max_l1_address,
        "composition_linear_count": len(composition["linears"]),
        "composition_segment_count": len(loaded),
        "runtime_dynamic_scale": False,
        "execution_capabilities": {
            "contract": mqr4_v2_graph.CAPABILITY,
            "mqr4_v2_tile_local": True,
            "dynamic_a8_external_descriptor": True,
            "matrix_descriptor_version": 2,
            "required_command_fields": [48, 50],
            "mqr3_fallback": False,
            "l1_bytes": L1_BYTES,
            "direct_output_scratch_bytes": 64,
        },
        "mqr4_v2_linear_graph": {
            key: mqr4_document["metadata"][key]
            for key in (
                "layer_count", "linear_count", "command_count",
                "descriptor_count", "descriptor_ddr_base", "descriptor_bytes",
                "command_field_counts", "max_l1_end", "peak_linear_l1_bytes",
                "performance_baseline_only", "performance_target_validated",
                "required_performance_work",
            )
        },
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
        "weight_window_switch_count": len(
            materialized_repack["addressing"]["window_switches"]
        ),
        "weight_window_repack_manifest": str(
            Path("weight-window-repack") / window_repacker.MANIFEST_NAME
        ),
        "calibration_sha256": calibration.get("calibration_sha256"),
        "artifacts": artifacts,
    }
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
    args = parser.parse_args(argv)
    print(
        json.dumps(
            produce(
                args.checkpoint, args.composition, args.calibration, args.output
            ),
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
