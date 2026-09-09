#!/usr/bin/env python3
"""Export an auditable static decode plan from an LFM2 GGUF checkpoint.

This frontend is deliberately separate from the executable NPU code emitter.
It turns the source checkpoint into a complete, model-specific description of
the decoder topology, persistent state, external weight bindings, and native
Q4_0/Q6_K linear schedules.  The capability gates in the output prevent this
planning artifact from being mistaken for an executable whole-model package.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import struct
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_TRADITIONAL = _HERE.parent / "traditional"
if str(_TRADITIONAL) not in sys.path:
    sys.path.insert(0, str(_TRADITIONAL))

import lfm2_gguf
import integer_requant
import npu_assembler
import npu_model_compiler
import tvm_relax_backend

FORMAT_VERSION = 1
CALIBRATION_FORMAT = "lfm2_w4a8_static_calibration_v1"
DEFAULT_CONTEXT_LENGTH = 4096
ADDRESS_WINDOW_BYTES = 1 << 24
WEIGHT_BINDING_ALIGNMENT = 1 << 15
MAX_WEIGHT_WINDOWS = 16
L1_BYTES = 1 << 20
SHORTCONV_STATE_ROWS = 3
TOKENIZER_MAGIC = b"LFMTOK1\0"
TOKENIZER_HEADER_BYTES = 64
TOKENIZER_RECORD_BYTES = 16
TOKEN_FLAG_CONTROL = 1 << 0
TOKEN_FLAG_TERMINAL = 1 << 1
STREAMING_C_STEM = "lfm2_350m_decode_token_stream"
LINEAR_A_L1 = 0x00000
LINEAR_B_L1 = 0x10000
LINEAR_PARTIAL_L1 = 0x20000
LINEAR_SCALE_L1 = 0x30000
LINEAR_ACC_L1 = 0x40000
EMBED_INDEX_L1 = 0x00000
EMBED_RECORD_L1 = 0x00040
EMBED_CODE_I32_L1 = 0x01000
EMBED_ONES_L1 = 0x02000
EMBED_OUTPUT_L1 = 0x03000
EMBED_INT8_L1 = 0x05000
EMBED_REQUANT_PARAMS_L1 = 0x06000
FIRST_NORM_GAMMA_L1 = 0x06400
FIRST_NORM_PARAMS_L1 = 0x06800
FIRST_NORM_OUTPUT_L1 = 0x07000
FIRST_SHORTCONV_REQUANT_PARAMS_L1 = 0x4F000
FIRST_MIXER_REQUANT_PARAMS_L1 = 0x4F040
FIRST_SHORTCONV_CORE_L1 = 0x50000
FIRST_MIXER_RESIDUAL_FP32_L1 = 0x5B000
FIRST_FFN_PARAMS_L1 = 0x4E000
FIRST_FFN_GATE_INT8_L1 = 0x5C000
FIRST_FFN_SILU_INT8_L1 = 0x5D200
FIRST_FFN_UP_INT8_L1 = 0x5E400
FIRST_FFN_PRODUCT_I32_L1 = 0x5F600
FIRST_FFN_PRODUCT_INT8_L1 = 0x63E00
FIRST_FFN_RESIDUAL_FP32_L1 = 0x65000
SHORTCONV_STATE_L1_BASE = 0x80000
SHORTCONV_STATE_BYTES = 3 * 1024 * 4
LAYER_RESIDUAL_FP32_A_L1 = 0x68000
LAYER_RESIDUAL_FP32_B_L1 = 0x69000
LAYER_RESIDUAL_INT8_A_L1 = 0x6A000
LAYER_RESIDUAL_INT8_B_L1 = 0x6A400
LAYER_MIXER_FP32_L1 = 0x6B000
LAYER_MIXER_INT8_L1 = 0x6C000
KV_POSITION_L1 = 0x00000
KV_KEY_L1 = 0x01000
KV_VALUE_L1 = 0x02000
ATTN_MIXER_NORM_L1 = 0x05000
ATTN_Q_RAW_L1 = 0x50000
ATTN_K_RAW_L1 = 0x50400
ATTN_V_L1 = 0x50600
ATTN_Q_NORM_L1 = 0x50800
ATTN_K_NORM_L1 = 0x50C00
ATTN_Q_I16_L1 = 0x51000
ATTN_K_I16_L1 = 0x51800
ATTN_Q_ROPE_I16_L1 = 0x51C00
ATTN_K_ROPE_I16_L1 = 0x52400
ATTN_Q_ROPE_I8_L1 = 0x52800
ATTN_K_ROPE_I8_L1 = 0x52C00
ATTN_ROPE_COEFF_L1 = 0x52E00
ATTN_Q_GAMMA_L1 = 0x53000
ATTN_Q_NORM_PARAMS_L1 = 0x53040
ATTN_K_GAMMA_L1 = 0x53080
ATTN_K_NORM_PARAMS_L1 = 0x530C0
ATTN_MIXER_GAMMA_L1 = 0x53400
ATTN_MIXER_NORM_PARAMS_L1 = 0x53800
ATTN_STATIC_PARAMS_L1 = 0x53C00
ATTN_ROPE_RECORD_BYTES = 64 * 2
ATTN_KV_TILE_L1 = 0x54000
ATTN_HEAD_STAGE_L1 = 0x56000
ATTN_TRANSPOSE_L1 = 0x56400
ATTN_B_PANEL_L1 = 0x56800
ATTN_A_PANEL_0_L1 = 0x56C00
ATTN_A_PANEL_1_L1 = 0x56C80
ATTN_MATRIX_C_L1 = 0x56D00
ATTN_SCORE_I8_L1 = 0x56F00
ATTN_PROBABILITY_I8_L1 = 0x57000
ATTN_CONTEXT_I8_L1 = 0x57400
ATTN_LONG_MATRIX_C_L1 = 0x57800
ATTN_LONG_CONTEXT_ACC_L1 = 0x58000
ATTN_LONG_QUERY_A_PANELS_L1 = 0x59000
ATTN_LONG_PROBABILITY_A_PANELS_L1 = 0x5A000
ATTN_LONG_SCORE_I8_L1 = 0xA0000
ATTN_LONG_PROBABILITY_I8_L1 = 0xB0000
# The final token tail reuses only the released upper L1 arena.  Its 64K
# vocabulary logits occupy [0xC0000, 0x100000), while its result word begins
# immediately after the final ShortConv history at 0x9E000.
STATIC_DECODE_TAIL_NORM_GAMMA_L1 = 0x60400
STATIC_DECODE_TAIL_NORM_PARAMS_L1 = 0x60800
STATIC_DECODE_TAIL_NORM_OUTPUT_L1 = 0x60900
STATIC_DECODE_TAIL_COMPACT_A_L1 = 0x61000
STATIC_DECODE_TAIL_WEIGHT_L1 = 0x62000
STATIC_DECODE_TAIL_PARTIAL_L1 = 0x66000
STATIC_DECODE_TAIL_SCALE_L1 = 0x67000
# The final LM Head begins only after every backbone layer has completed, so
# this range reuses the released residual arena.  These are compiler-selected
# instruction addresses, not RTL cache-size parameters.  Two banks let DMA
# prefetch the next Q6 panel while Matrix/Complex consume the prior bank.
STATIC_DECODE_TAIL_PIPELINE_WEIGHT_L1 = (0x70000, 0x76000)
STATIC_DECODE_TAIL_PIPELINE_PARTIAL_L1 = (0x74000, 0x7A000)
STATIC_DECODE_TAIL_PIPELINE_SCALE_L1 = (0x75000, 0x7B000)
# The tail begins after the backbone drains, so it can share this arena with
# an explicitly scheduled Q4 backbone linear.  The ranges are compiler-owned
# instruction addresses, never RTL cache parameters.  They hold two 8 KiB
# Q4 weight panels plus their 2 KiB partial and scale panels without touching
# residual storage below 0x6C400 or persistent ShortConv state at 0x80000.
STATIC_DECODE_BACKBONE_PIPELINE_WEIGHT_L1 = STATIC_DECODE_TAIL_PIPELINE_WEIGHT_L1
STATIC_DECODE_BACKBONE_PIPELINE_PARTIAL_L1 = STATIC_DECODE_TAIL_PIPELINE_PARTIAL_L1
STATIC_DECODE_BACKBONE_PIPELINE_SCALE_L1 = STATIC_DECODE_TAIL_PIPELINE_SCALE_L1
STATIC_DECODE_BACKBONE_PIPELINE_EVENT_GROUP_SEGMENTS = 50
# An explicit EVENT_REARM barrier lets each bounded LM-head group reuse public
# Event IDs without CPU involvement.
# In scale-preload mode the single DMA engine transfers a panel's native
# scale records before its larger weight-code panel.  DIRECT_GEMM waits for
# the latter, so completion of the weight transfer also proves completion of
# the preceding scale transfer.  That removes one explicit Event producer per
# segment.  A Q6 LM-head panel has two reductions, therefore 64 segments use
# 254 Event IDs (0..253) and fit below the cmd128 255-ID sentinel.
STATIC_DECODE_LM_HEAD_PIPELINE_EVENT_GROUP_SEGMENTS = 64
STATIC_DECODE_LM_HEAD_PIPELINE_SCALE_PRELOAD = True
STATIC_DECODE_TAIL_LOGITS_L1 = 0xC0000
STATIC_DECODE_NEXT_TOKEN_L1 = 0x9E000
STATIC_DECODE_STATE_INIT_FORMAT = "lfm2_static_decode_state_init_cmd128_v1"


class LFM2FrontendError(ValueError):
    """The checkpoint cannot be represented by the static LFM2 frontend."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _binary32_scale(value: Any, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LFM2FrontendError(f"{location} must be a positive finite number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise LFM2FrontendError(f"{location} must be a positive finite number")
    try:
        result = struct.unpack("<f", struct.pack("<f", result))[0]
    except OverflowError as error:
        raise LFM2FrontendError(
            f"{location} is not representable as binary32"
        ) from error
    if not math.isfinite(result) or result <= 0.0:
        raise LFM2FrontendError(
            f"{location} is not representable as positive binary32"
        )
    return result


def _required_activation_scale_names(plan: Mapping[str, Any]) -> set[str]:
    operations: list[Mapping[str, Any]] = []
    initial = plan.get("initial_operations")
    layers = plan.get("layers")
    final = plan.get("final_operations")
    if not isinstance(initial, list) or not isinstance(layers, list) or not isinstance(final, list):
        raise LFM2FrontendError("export plan has no complete operator topology")
    operations.extend(initial)
    for layer in layers:
        if not isinstance(layer, Mapping) or not isinstance(layer.get("operations"), list):
            raise LFM2FrontendError("export plan layer has no operation topology")
        operations.extend(layer["operations"])
    operations.extend(final)
    names = {
        str(operation["name"])
        for operation in operations
        if operation.get("operator") != "Argmax"
    }
    if len(names) != len(operations) - 1:
        raise LFM2FrontendError("export plan operation names are not unique")
    return names


def _all_plan_operations(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for operation in plan["initial_operations"]:
        result.append(operation)
    for layer in plan["layers"]:
        for operation in layer["operations"]:
            result.append(operation)
    for operation in plan["final_operations"]:
        result.append(operation)
    return result


def _allocate_rmsnorm_static_parameters(plan: dict[str, Any]) -> dict[str, Any]:
    bindings = sorted(
        plan["external_constants"], key=lambda item: int(item["export_byte_offset"])
    )
    binding_by_name = {str(item["name"]): item for item in bindings}
    next_offset = {
        str(binding["name"]): (
            int(bindings[index + 1]["export_byte_offset"])
            if index + 1 < len(bindings)
            else int(plan["totals"]["external_weight_image_bytes"])
        )
        for index, binding in enumerate(bindings)
    }
    entries: dict[str, dict[str, Any]] = {}
    for operation in _all_plan_operations(plan):
        if operation["operator"] != "RMSNorm":
            continue
        weights = operation.get("weights")
        if not isinstance(weights, list) or len(weights) != 1:
            raise LFM2FrontendError("RMSNorm must bind exactly one gamma tensor")
        gamma_name = str(weights[0])
        binding = binding_by_name[gamma_name]
        shape = binding.get("shape")
        if not isinstance(shape, list) or len(shape) != 1:
            raise LFM2FrontendError("RMSNorm gamma binding must be rank one")
        gamma_bytes = int(shape[0])
        gamma_offset = _align_up(
            int(binding["export_byte_offset"]) + int(binding["export_bytes"]),
            64,
        )
        qnorm_offset = _align_up(gamma_offset + gamma_bytes, 64)
        end = qnorm_offset + 64
        entry = {
            "operation": str(operation["name"]),
            "gamma_tensor": gamma_name,
            "gamma_codes_global_byte_offset": gamma_offset,
            "gamma_codes_bytes": gamma_bytes,
            "qnorm_global_byte_offset": qnorm_offset,
            "qnorm_bytes": 64,
            "weight_window": gamma_offset // ADDRESS_WINDOW_BYTES,
            "gamma_codes_window_byte_offset": gamma_offset % ADDRESS_WINDOW_BYTES,
            "qnorm_window_byte_offset": qnorm_offset % ADDRESS_WINDOW_BYTES,
        }
        if operation["name"] == "layer_0_mixer_norm":
            embedding_offset = _align_up(end, 64)
            entry["embedding_requant_global_byte_offset"] = embedding_offset
            entry["embedding_requant_window_byte_offset"] = (
                embedding_offset % ADDRESS_WINDOW_BYTES
            )
            entry["embedding_requant_bytes"] = 64
            end = embedding_offset + 64
        if end > next_offset[gamma_name]:
            raise LFM2FrontendError(
                f"RMSNorm parameters for {operation['name']!r} do not fit "
                "the compiler-owned alignment gap"
            )
        if end // ADDRESS_WINDOW_BYTES != gamma_offset // ADDRESS_WINDOW_BYTES:
            raise LFM2FrontendError("RMSNorm parameters cross a weight window")
        entry["allocation_end"] = end
        entries[str(operation["name"])] = entry
    if len(entries) != 45:
        raise LFM2FrontendError(
            f"expected 45 LFM2 RMSNorm parameter records, got {len(entries)}"
        )
    result = {
        "format": "lfm2_rmsnorm_static_parameters_v1",
        "entries": entries,
        "entry_count": len(entries),
        "payload_bytes": sum(
            int(entry["gamma_codes_bytes"])
            + int(entry["qnorm_bytes"])
            + int(entry.get("embedding_requant_bytes", 0))
            for entry in entries.values()
        ),
        "occupies_existing_alignment_gaps": True,
        "runtime_cpu_copy_required": False,
    }
    plan["rmsnorm_static_parameters"] = result
    return result


def _binary32_product(left: float, right: float, name: str) -> float:
    product = float(left) * float(right)
    try:
        value = struct.unpack("<f", struct.pack("<f", product))[0]
    except OverflowError as error:
        raise LFM2FrontendError(f"{name} overflows binary32") from error
    if not math.isfinite(value) or value <= 0.0:
        raise LFM2FrontendError(f"{name} must be positive and finite")
    return value


def _allocate_shortconv_static_parameters(plan: dict[str, Any]) -> dict[str, Any]:
    bindings = sorted(
        plan["external_constants"], key=lambda item: int(item["export_byte_offset"])
    )
    binding_by_name = {str(item["name"]): item for item in bindings}
    next_offset = {
        str(binding["name"]): (
            int(bindings[index + 1]["export_byte_offset"])
            if index + 1 < len(bindings)
            else int(plan["totals"]["external_weight_image_bytes"])
        )
        for index, binding in enumerate(bindings)
    }
    activation_scales = plan["calibration"]["activation_scales"]
    linear_scales = plan["calibration"]["linear_input_scales"]
    entries: dict[str, dict[str, Any]] = {}
    for layer_index, layer in enumerate(plan["layers"]):
        if layer["kind"] != "shortconv":
            continue
        prefix = f"layer_{layer_index}_shortconv"
        tensor_name = f"blk.{layer_index}.shortconv.conv.weight"
        out_proj_name = f"blk.{layer_index}.shortconv.out_proj.weight"
        binding = binding_by_name[tensor_name]
        input_scale = _binary32_scale(
            activation_scales[f"{prefix}_in_proj"],
            f"activation_scales.{prefix}_in_proj",
        )
        conv_scale = _binary32_scale(
            activation_scales[f"{prefix}_conv_requantize"],
            f"activation_scales.{prefix}_conv_requantize",
        )
        output_scale = _binary32_scale(
            activation_scales[f"{prefix}_output_requantize"],
            f"activation_scales.{prefix}_output_requantize",
        )
        mixer_residual_scale = _binary32_scale(
            activation_scales[f"layer_{layer_index}_mixer_residual"],
            f"activation_scales.layer_{layer_index}_mixer_residual",
        )
        out_proj_scale = _binary32_scale(
            linear_scales[out_proj_name],
            f"linear_input_scales.{out_proj_name}",
        )
        if output_scale != out_proj_scale:
            raise LFM2FrontendError(
                f"layer {layer_index} ShortConv output scale does not match "
                "its out-proj input scale"
            )
        input_gate_scale = _binary32_product(
            input_scale, input_scale, f"layer {layer_index} input gate scale"
        )
        output_gate_scale = _binary32_product(
            input_scale, conv_scale, f"layer {layer_index} output gate scale"
        )
        parameter_offset = _align_up(
            int(binding["export_byte_offset"]) + int(binding["export_bytes"]),
            64,
        )
        in_proj_requant_offset = parameter_offset
        conv_requant_offset = in_proj_requant_offset + 64
        output_requant_offset = conv_requant_offset + 64
        mixer_residual_requant_offset = output_requant_offset + 64
        end = mixer_residual_requant_offset + 64
        if end > next_offset[tensor_name]:
            raise LFM2FrontendError(
                f"ShortConv parameters for layer {layer_index} do not fit "
                "the compiler-owned alignment gap"
            )
        first_window = int(binding["export_byte_offset"]) // ADDRESS_WINDOW_BYTES
        if (end - 1) // ADDRESS_WINDOW_BYTES != first_window:
            raise LFM2FrontendError("ShortConv parameters cross a weight window")
        entries[str(layer_index)] = {
            "layer": layer_index,
            "conv_tensor": tensor_name,
            "conv_global_byte_offset": int(binding["export_byte_offset"]),
            "conv_bytes": int(binding["export_bytes"]),
            "in_proj_requant_global_byte_offset": in_proj_requant_offset,
            "conv_requant_global_byte_offset": conv_requant_offset,
            "output_requant_global_byte_offset": output_requant_offset,
            "mixer_residual_requant_global_byte_offset": (
                mixer_residual_requant_offset
            ),
            "parameter_bytes": 256,
            "allocation_end": end,
            "weight_window": first_window,
            "conv_window_byte_offset": (
                int(binding["export_byte_offset"]) % ADDRESS_WINDOW_BYTES
            ),
            "in_proj_requant_window_byte_offset": (
                in_proj_requant_offset % ADDRESS_WINDOW_BYTES
            ),
            "conv_requant_window_byte_offset": (
                conv_requant_offset % ADDRESS_WINDOW_BYTES
            ),
            "output_requant_window_byte_offset": (
                output_requant_offset % ADDRESS_WINDOW_BYTES
            ),
            "mixer_residual_requant_window_byte_offset": (
                mixer_residual_requant_offset % ADDRESS_WINDOW_BYTES
            ),
            "in_proj_output_scale": input_scale,
            "input_gate_accumulator_scale": input_gate_scale,
            "conv_output_scale": conv_scale,
            "output_gate_accumulator_scale": output_gate_scale,
            "output_scale": output_scale,
            "mixer_residual_output_scale": mixer_residual_scale,
        }
    if len(entries) != 10:
        raise LFM2FrontendError(
            f"expected 10 LFM2 ShortConv parameter records, got {len(entries)}"
        )
    result = {
        "format": "lfm2_shortconv_static_parameters_v1",
        "entries": entries,
        "entry_count": len(entries),
        "transformed_conv_bytes": sum(
            int(entry["conv_bytes"]) for entry in entries.values()
        ),
        "additional_parameter_bytes": sum(
            int(entry["parameter_bytes"]) for entry in entries.values()
        ),
        "occupies_existing_alignment_gaps": True,
        "runtime_cpu_copy_required": False,
        "runtime_parameter_math": False,
    }
    plan["shortconv_static_parameters"] = result
    return result


def _allocate_ffn_static_parameters(plan: dict[str, Any]) -> dict[str, Any]:
    bindings = sorted(
        plan["external_constants"], key=lambda item: int(item["export_byte_offset"])
    )
    binding_by_name = {str(item["name"]): item for item in bindings}
    next_offset = {
        str(binding["name"]): (
            int(bindings[index + 1]["export_byte_offset"])
            if index + 1 < len(bindings)
            else int(plan["totals"]["external_weight_image_bytes"])
        )
        for index, binding in enumerate(bindings)
    }
    activation_scales = plan["calibration"]["activation_scales"]
    linear_scales = plan["calibration"]["linear_input_scales"]
    norm_entries = plan["rmsnorm_static_parameters"]["entries"]
    entries: dict[str, dict[str, Any]] = {}
    for layer_index in range(int(plan["model"]["layers"])):
        prefix = f"layer_{layer_index}_ffn"
        gamma_name = f"blk.{layer_index}.ffn_norm.weight"
        gate_name = f"blk.{layer_index}.ffn_gate.weight"
        up_name = f"blk.{layer_index}.ffn_up.weight"
        down_name = f"blk.{layer_index}.ffn_down.weight"
        norm_entry = norm_entries[f"layer_{layer_index}_ffn_norm"]
        norm_scale = _binary32_scale(
            activation_scales[f"{prefix}_norm"],
            f"activation_scales.{prefix}_norm",
        )
        for linear_name in (gate_name, up_name):
            if norm_scale != _binary32_scale(
                linear_scales[linear_name],
                f"linear_input_scales.{linear_name}",
            ):
                raise LFM2FrontendError(
                    f"layer {layer_index} FFN Norm scale does not match {linear_name}"
                )
        gate_scale = _binary32_scale(
            activation_scales[f"{prefix}_gate"],
            f"activation_scales.{prefix}_gate",
        )
        up_scale = _binary32_scale(
            activation_scales[f"{prefix}_up"],
            f"activation_scales.{prefix}_up",
        )
        silu_scale = _binary32_scale(
            activation_scales[f"{prefix}_silu"],
            f"activation_scales.{prefix}_silu",
        )
        multiply_scale = _binary32_scale(
            activation_scales[f"{prefix}_multiply"],
            f"activation_scales.{prefix}_multiply",
        )
        if multiply_scale != _binary32_scale(
            linear_scales[down_name], f"linear_input_scales.{down_name}"
        ):
            raise LFM2FrontendError(
                f"layer {layer_index} FFN product scale does not match down-proj"
            )
        residual_scale = _binary32_scale(
            activation_scales[f"{prefix}_residual"],
            f"activation_scales.{prefix}_residual",
        )
        product_accumulator_scale = _binary32_product(
            silu_scale, up_scale, f"layer {layer_index} FFN product scale"
        )
        parameter_offset = _align_up(int(norm_entry["allocation_end"]), 64)
        gate_requant_offset = parameter_offset
        up_requant_offset = gate_requant_offset + 64
        silu_offset = up_requant_offset + 64
        multiply_requant_offset = silu_offset + 64
        residual_requant_offset = multiply_requant_offset + 64
        end = residual_requant_offset + 64
        if end > next_offset[gamma_name]:
            raise LFM2FrontendError(
                f"FFN parameters for layer {layer_index} do not fit alignment gap"
            )
        first_window = int(binding_by_name[gamma_name]["export_byte_offset"]) // (
            ADDRESS_WINDOW_BYTES
        )
        if (end - 1) // ADDRESS_WINDOW_BYTES != first_window:
            raise LFM2FrontendError("FFN parameters cross a weight window")
        entries[str(layer_index)] = {
            "layer": layer_index,
            "gate_requant_global_byte_offset": gate_requant_offset,
            "up_requant_global_byte_offset": up_requant_offset,
            "silu_global_byte_offset": silu_offset,
            "multiply_requant_global_byte_offset": multiply_requant_offset,
            "residual_requant_global_byte_offset": residual_requant_offset,
            "gate_requant_window_byte_offset": gate_requant_offset
            % ADDRESS_WINDOW_BYTES,
            "up_requant_window_byte_offset": up_requant_offset
            % ADDRESS_WINDOW_BYTES,
            "silu_window_byte_offset": silu_offset % ADDRESS_WINDOW_BYTES,
            "multiply_requant_window_byte_offset": multiply_requant_offset
            % ADDRESS_WINDOW_BYTES,
            "residual_requant_window_byte_offset": residual_requant_offset
            % ADDRESS_WINDOW_BYTES,
            "parameter_bytes": 320,
            "allocation_end": end,
            "weight_window": first_window,
            "norm_output_scale": norm_scale,
            "gate_output_scale": gate_scale,
            "up_output_scale": up_scale,
            "silu_output_scale": silu_scale,
            "product_accumulator_scale": product_accumulator_scale,
            "multiply_output_scale": multiply_scale,
            "residual_output_scale": residual_scale,
        }
    result = {
        "format": "lfm2_ffn_static_parameters_v1",
        "entries": entries,
        "entry_count": len(entries),
        "additional_parameter_bytes": sum(
            int(entry["parameter_bytes"]) for entry in entries.values()
        ),
        "occupies_existing_alignment_gaps": True,
        "runtime_cpu_copy_required": False,
        "runtime_parameter_math": False,
    }
    plan["ffn_static_parameters"] = result
    return result


def _allocate_attention_static_parameters(plan: dict[str, Any]) -> dict[str, Any]:
    """Place all calibrated Attention scalar records in compiler-owned gaps."""

    bindings = sorted(
        plan["external_constants"], key=lambda item: int(item["export_byte_offset"])
    )
    binding_by_name = {str(item["name"]): item for item in bindings}
    next_offset = {
        str(binding["name"]): (
            int(bindings[index + 1]["export_byte_offset"])
            if index + 1 < len(bindings)
            else int(plan["totals"]["external_weight_image_bytes"])
        )
        for index, binding in enumerate(bindings)
    }
    activation_scales = plan["calibration"]["activation_scales"]
    linear_scales = plan["calibration"]["linear_input_scales"]
    norm_entries = plan["rmsnorm_static_parameters"]["entries"]
    parameter_names = (
        "query_requant",
        "key_requant",
        "value_requant",
        "score_requant",
        "softmax",
        "context_requant",
        "mixer_residual_requant",
    )
    entries: dict[str, dict[str, Any]] = {}
    for layer_index, layer in enumerate(plan["layers"]):
        if layer["kind"] != "attention":
            continue
        prefix = f"layer_{layer_index}"
        gamma_name = f"blk.{layer_index}.attn_norm.weight"
        q_name = f"blk.{layer_index}.attn_q.weight"
        k_name = f"blk.{layer_index}.attn_k.weight"
        v_name = f"blk.{layer_index}.attn_v.weight"
        output_name = f"blk.{layer_index}.attn_output.weight"
        mixer_scale = _binary32_scale(
            activation_scales[f"{prefix}_mixer_norm"],
            f"activation_scales.{prefix}_mixer_norm",
        )
        for linear_name in (q_name, k_name, v_name):
            if mixer_scale != _binary32_scale(
                linear_scales[linear_name],
                f"linear_input_scales.{linear_name}",
            ):
                raise LFM2FrontendError(
                    f"layer {layer_index} Attention mixer scale does not match "
                    f"{linear_name}"
                )
        query_projection_scale = _binary32_scale(
            activation_scales[f"{prefix}_query_projection"],
            f"activation_scales.{prefix}_query_projection",
        )
        key_projection_scale = _binary32_scale(
            activation_scales[f"{prefix}_key_projection"],
            f"activation_scales.{prefix}_key_projection",
        )
        value_projection_scale = _binary32_scale(
            activation_scales[f"{prefix}_value_projection"],
            f"activation_scales.{prefix}_value_projection",
        )
        query_norm_scale = _binary32_scale(
            activation_scales[f"{prefix}_query_norm"],
            f"activation_scales.{prefix}_query_norm",
        )
        key_norm_scale = _binary32_scale(
            activation_scales[f"{prefix}_key_norm"],
            f"activation_scales.{prefix}_key_norm",
        )
        query_rope_scale = _binary32_scale(
            activation_scales[f"{prefix}_query_rope"],
            f"activation_scales.{prefix}_query_rope",
        )
        key_rope_scale = _binary32_scale(
            activation_scales[f"{prefix}_key_rope"],
            f"activation_scales.{prefix}_key_rope",
        )
        score_scale = _binary32_scale(
            activation_scales[f"{prefix}_attention_scores"],
            f"activation_scales.{prefix}_attention_scores",
        )
        probability_scale = _binary32_scale(
            activation_scales[f"{prefix}_attention_softmax"],
            f"activation_scales.{prefix}_attention_softmax",
        )
        context_scale = _binary32_scale(
            activation_scales[f"{prefix}_attention_values"],
            f"activation_scales.{prefix}_attention_values",
        )
        if context_scale != _binary32_scale(
            linear_scales[output_name], f"linear_input_scales.{output_name}"
        ):
            raise LFM2FrontendError(
                f"layer {layer_index} Attention context scale does not match out-proj"
            )
        residual_scale = _binary32_scale(
            activation_scales[f"{prefix}_mixer_residual"],
            f"activation_scales.{prefix}_mixer_residual",
        )
        head_width = int(plan["model"]["hidden"]) // int(
            plan["model"]["attention_heads"]
        )
        score_accumulator_scale = _binary32_scale(
            query_rope_scale * key_rope_scale / math.sqrt(head_width),
            f"layer {layer_index} Attention score accumulator scale",
        )
        context_accumulator_scale = _binary32_product(
            probability_scale,
            value_projection_scale,
            f"layer {layer_index} Attention context accumulator scale",
        )
        parameter_offset = _align_up(
            int(norm_entries[f"{prefix}_mixer_norm"]["allocation_end"]), 64
        )
        offsets = {
            name: parameter_offset + index * 64
            for index, name in enumerate(parameter_names)
        }
        end = parameter_offset + len(parameter_names) * 64
        if end > next_offset[gamma_name]:
            raise LFM2FrontendError(
                f"Attention parameters for layer {layer_index} do not fit alignment gap"
            )
        window = int(binding_by_name[gamma_name]["export_byte_offset"]) // (
            ADDRESS_WINDOW_BYTES
        )
        if (end - 1) // ADDRESS_WINDOW_BYTES != window:
            raise LFM2FrontendError("Attention parameters cross a weight window")
        entry: dict[str, Any] = {
            "layer": layer_index,
            "weight_window": window,
            "parameter_bytes": len(parameter_names) * 64,
            "allocation_end": end,
            "mixer_norm_output_scale": mixer_scale,
            "query_projection_scale": query_projection_scale,
            "key_projection_scale": key_projection_scale,
            "value_projection_scale": value_projection_scale,
            "query_norm_scale": query_norm_scale,
            "key_norm_scale": key_norm_scale,
            "query_rope_scale": query_rope_scale,
            "key_rope_scale": key_rope_scale,
            "score_accumulator_scale": score_accumulator_scale,
            "score_output_scale": score_scale,
            "probability_scale": probability_scale,
            "context_accumulator_scale": context_accumulator_scale,
            "context_output_scale": context_scale,
            "mixer_residual_output_scale": residual_scale,
        }
        for name, offset in offsets.items():
            entry[f"{name}_global_byte_offset"] = offset
            entry[f"{name}_window_byte_offset"] = offset % ADDRESS_WINDOW_BYTES
        entries[str(layer_index)] = entry
    if len(entries) != 6:
        raise LFM2FrontendError(
            f"expected 6 LFM2 Attention parameter records, got {len(entries)}"
        )
    result = {
        "format": "lfm2_attention_static_parameters_v1",
        "entries": entries,
        "entry_count": len(entries),
        "additional_parameter_bytes": sum(
            int(entry["parameter_bytes"]) for entry in entries.values()
        ),
        "occupies_existing_alignment_gaps": True,
        "runtime_cpu_copy_required": False,
        "runtime_parameter_math": False,
    }
    plan["attention_static_parameters"] = result
    return result


def _allocate_rotary_coefficient_layout(plan: dict[str, Any]) -> dict[str, Any]:
    """Reserve layer-specific compile-time RoPE tables in the KV DDR region."""

    layout = plan["kv_cache_layout"]
    context = int(plan["target"]["context_length"])
    cursor = _align_up(int(layout["allocated_bytes"]), 64)
    entries: list[dict[str, Any]] = []
    for layer_index, layer in enumerate(plan["layers"]):
        if layer["kind"] != "attention":
            continue
        for kind in ("query", "key"):
            byte_count = context * ATTN_ROPE_RECORD_BYTES
            window_offset = cursor % ADDRESS_WINDOW_BYTES
            if window_offset and window_offset + byte_count > ADDRESS_WINDOW_BYTES:
                cursor = _align_up(cursor, ADDRESS_WINDOW_BYTES)
                window_offset = 0
            entries.append(
                {
                    "layer": layer_index,
                    "kind": kind,
                    "records": context,
                    "record_bytes": ATTN_ROPE_RECORD_BYTES,
                    "bytes": byte_count,
                    "gaddr_base_select": "kv",
                    "global_byte_offset": cursor,
                    "address_window": cursor // ADDRESS_WINDOW_BYTES,
                    "window_byte_offset": window_offset,
                }
            )
            cursor += byte_count
    rotary_bytes = sum(int(entry["bytes"]) for entry in entries)
    result = {
        "format": "lfm2_layer_specific_q15_rope_v1",
        "head_width": 64,
        "record_bytes": ATTN_ROPE_RECORD_BYTES,
        "entries": entries,
        "entry_count": len(entries),
        "bytes": rotary_bytes,
        "region_bytes": cursor,
        "runtime_position_bytes_per_token": 4,
        "runtime_trigonometry": False,
    }
    layout["rotary_entries"] = entries
    layout["rotary_bytes"] = rotary_bytes
    layout["region_bytes"] = cursor
    layout["required_address_windows"] = (
        0 if cursor == 0 else (cursor + ADDRESS_WINDOW_BYTES - 1) // ADDRESS_WINDOW_BYTES
    )
    plan["rotary_coefficient_layout"] = result
    plan["persistent_state"]["rotary_constant_bytes"] = rotary_bytes
    plan["persistent_state"]["kv_region_bytes"] = cursor
    return result


def apply_static_calibration_profile(
    plan: dict[str, Any], profile: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate and bind all compile-time W4A8 activation scales.

    A profile is accepted only when it covers every non-Argmax graph boundary
    and every native linear invocation.  This prevents an executable exporter
    from silently falling back to the former scale=1 assumption.
    """

    if profile.get("format") != CALIBRATION_FORMAT or profile.get(
        "format_version"
    ) != 1:
        raise LFM2FrontendError(
            f"calibration profile must use {CALIBRATION_FORMAT!r} version 1"
        )
    model = profile.get("model")
    if not isinstance(model, Mapping) or model.get("source_sha256") != plan[
        "model"
    ]["source_sha256"]:
        raise LFM2FrontendError("calibration profile model SHA256 does not match")
    activation_raw = profile.get("activation_scales")
    linear_raw = profile.get("linear_input_scales")
    if not isinstance(activation_raw, Mapping) or not isinstance(linear_raw, Mapping):
        raise LFM2FrontendError(
            "calibration profile requires activation_scales and linear_input_scales"
        )
    required_activations = _required_activation_scale_names(plan)
    required_linears = set(plan["linear_plans"])
    actual_activations = {str(name) for name in activation_raw}
    actual_linears = {str(name) for name in linear_raw}
    if actual_activations != required_activations:
        missing = sorted(required_activations - actual_activations)
        extra = sorted(actual_activations - required_activations)
        raise LFM2FrontendError(
            "calibration activation coverage mismatch: missing="
            + ",".join(missing[:4])
            + " extra="
            + ",".join(extra[:4])
        )
    if actual_linears != required_linears:
        missing = sorted(required_linears - actual_linears)
        extra = sorted(actual_linears - required_linears)
        raise LFM2FrontendError(
            "calibration linear coverage mismatch: missing="
            + ",".join(missing[:4])
            + " extra="
            + ",".join(extra[:4])
        )
    activation_scales = {
        name: _binary32_scale(activation_raw[name], f"activation_scales.{name}")
        for name in sorted(required_activations)
    }
    linear_scales = {
        name: _binary32_scale(linear_raw[name], f"linear_input_scales.{name}")
        for name in sorted(required_linears)
    }
    for name, scale in linear_scales.items():
        plan["linear_plans"][name]["activation_scale"] = scale
        plan["linear_plans"][name]["scale_application"] = (
            "fold_into_native_weight_scale_records_at_export"
        )
    tokens = profile.get("calibration_tokens")
    if not isinstance(tokens, list) or not tokens or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in tokens
    ):
        raise LFM2FrontendError(
            "calibration_tokens must be a non-empty array of token IDs"
        )
    bound = {
        "format": CALIBRATION_FORMAT,
        "profile_sha256": _canonical_sha256(profile),
        "activation_scales": activation_scales,
        "linear_input_scales": linear_scales,
        "activation_scale_count": len(activation_scales),
        "linear_input_scale_count": len(linear_scales),
        "calibration_token_count": len(tokens),
        "linear_scale_application": (
            "activation scale folded into each native weight scale record"
        ),
        "runtime_scale_estimation": False,
        "runtime_cpu_vector_math": False,
    }
    plan["calibration"] = bound
    plan["capability_gates"]["activation_calibration_bound"] = True
    plan["capability_gates"]["linear_activation_scales_bound"] = True
    plan["capability_gates"]["real_rmsnorm_kernel_available"] = True
    _allocate_rmsnorm_static_parameters(plan)
    plan["capability_gates"]["static_rmsnorm_parameter_layout_available"] = True
    _allocate_shortconv_static_parameters(plan)
    plan["capability_gates"]["static_shortconv_parameter_layout_available"] = True
    _allocate_ffn_static_parameters(plan)
    plan["capability_gates"]["static_ffn_parameter_layout_available"] = True
    _allocate_attention_static_parameters(plan)
    plan["capability_gates"]["static_attention_parameter_layout_available"] = True
    _allocate_rotary_coefficient_layout(plan)
    plan["capability_gates"]["static_rotary_coefficient_layout_available"] = True
    plan["capability_gates"]["attention_front_kernel_available"] = True
    plan["capability_gates"][
        "attention_short_context_core_kernel_available"
    ] = True
    plan["capability_gates"]["attention_context_core_kernel_available"] = True
    plan["capability_gates"]["attention_mixer_layer_kernel_available"] = True
    plan["capability_gates"]["attention_layer_kernel_available"] = True
    for layer in plan["layers"]:
        attention_front_names = {
            f"layer_{layer['index']}_{suffix}"
            for suffix in (
                "mixer_norm",
                "query_projection",
                "key_projection",
                "value_projection",
                "query_norm",
                "key_norm",
                "query_rope",
                "key_rope",
                "kv_append",
            )
        }
        for operation in layer["operations"]:
            if operation["operator"] == "RMSNorm":
                operation["lowering_status"] = (
                    "calibrated_real_gguf_kernel_builder_available"
                )
                operation["instruction_template"] = (
                    "build_real_rmsnorm_description"
                )
            if (
                layer["kind"] == "attention"
                and operation["name"] in attention_front_names
            ):
                operation["lowering_status"] = (
                    "executable_attention_front_cmd128_available"
                )
                operation["instruction_template"] = (
                    "build_attention_front_kernel_document"
                )
            if (
                layer["kind"] == "attention"
                and operation["operator"]
                in ("AttentionQK", "CausalSoftmax", "AttentionPV")
            ):
                operation["lowering_status"] = (
                    "executable_tiled_context_cmd128_available"
                )
                operation["instruction_template"] = (
                    "build_attention_context_core_kernel_document"
                )
    for operation in plan["final_operations"]:
        if operation["operator"] == "RMSNorm":
            operation["lowering_status"] = (
                "calibrated_real_gguf_kernel_builder_available"
            )
            operation["instruction_template"] = (
                "build_real_rmsnorm_description"
            )
    plan["integration_gaps"] = [
        gap
        for gap in plan["integration_gaps"]
        if gap
        not in (
            "bind complete static W4A8 activation calibration",
            "bind calibrated real RMSNorm kernels",
        )
    ]
    return bound


def load_static_calibration_profile(
    plan: dict[str, Any], path: str | Path
) -> dict[str, Any]:
    source = Path(path)
    try:
        profile = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise LFM2FrontendError(
            f"cannot read calibration profile {source}: {error}"
        ) from error
    if not isinstance(profile, Mapping):
        raise LFM2FrontendError("calibration profile root must be an object")
    bound = apply_static_calibration_profile(plan, profile)
    bound["source"] = str(source)
    bound["source_file_sha256"] = _sha256(source)
    return bound


def _byte_encoder() -> dict[int, str]:
    values = list(range(ord("!"), ord("~") + 1))
    values += list(range(ord("¡"), ord("¬") + 1))
    values += list(range(ord("®"), ord("ÿ") + 1))
    encoded = list(values)
    extra = 0
    for value in range(256):
        if value not in values:
            values.append(value)
            encoded.append(256 + extra)
            extra += 1
    return {value: chr(codepoint) for value, codepoint in zip(values, encoded)}


def build_tokenizer_image(
    model: lfm2_gguf.GGUFModel,
) -> tuple[bytes, dict[str, Any]]:
    """Build an O(1) token-to-byte table for immediate target UART output."""

    tokens = model.metadata.get("tokenizer.ggml.tokens")
    token_types = model.metadata.get("tokenizer.ggml.token_type")
    if not isinstance(tokens, list) or not all(
        isinstance(token, str) for token in tokens
    ):
        raise LFM2FrontendError("tokenizer.ggml.tokens must be a string array")
    if not isinstance(token_types, list) or len(token_types) != len(tokens):
        raise LFM2FrontendError(
            "tokenizer.ggml.token_type must match the token array"
        )
    eos_token = _metadata_int(
        model.metadata, "tokenizer.ggml.eos_token_id", minimum=0
    )
    if eos_token >= len(tokens):
        raise LFM2FrontendError("tokenizer EOS token is outside the vocabulary")

    decoder = {
        character: value for value, character in _byte_encoder().items()
    }
    records = bytearray()
    blob = bytearray()
    control_count = 0
    for token_id, (encoded, token_type_value) in enumerate(
        zip(tokens, token_types)
    ):
        if isinstance(token_type_value, bool) or not isinstance(
            token_type_value, int
        ):
            raise LFM2FrontendError("tokenizer token types must be integers")
        control = token_type_value == 3
        flags = TOKEN_FLAG_CONTROL if control else 0
        if token_id == eos_token:
            flags |= TOKEN_FLAG_TERMINAL
        if control:
            piece = b""
            control_count += 1
        else:
            try:
                piece = bytes(decoder[character] for character in encoded)
            except KeyError:
                # User-defined tokens are not necessarily ByteLevel encoded.
                # They retain their literal UTF-8 spelling in the output table.
                piece = encoded.encode("utf-8")
        offset = len(blob)
        blob.extend(piece)
        records.extend(struct.pack("<IIII", offset, len(piece), flags, 0))

    records_offset = TOKENIZER_HEADER_BYTES
    blob_offset = records_offset + len(records)
    header = struct.pack(
        "<8sIIIIQQQ16x",
        TOKENIZER_MAGIC,
        1,
        len(tokens),
        eos_token,
        TOKENIZER_RECORD_BYTES,
        records_offset,
        blob_offset,
        len(blob),
    )
    image = header + bytes(records) + bytes(blob)
    return image, {
        "format": "lfm2_token_to_utf8_v1",
        "vocab_size": len(tokens),
        "eos_token_id": eos_token,
        "control_token_count": control_count,
        "header_bytes": TOKENIZER_HEADER_BYTES,
        "record_bytes": TOKENIZER_RECORD_BYTES,
        "blob_bytes": len(blob),
        "image_bytes": len(image),
        "image_sha256": hashlib.sha256(image).hexdigest(),
    }


def build_streaming_output_header() -> bytes:
    """Emit the tiny model-specific ABI used by the bare-metal UART loop."""

    content = """\
#ifndef LFM2_350M_DECODE_TOKEN_STREAM_H
#define LFM2_350M_DECODE_TOKEN_STREAM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t (*lfm2_350m_decode_run_token_fn)(
    void *context, uint32_t input_token, uint32_t *output_token);
typedef int32_t (*lfm2_350m_decode_write_byte_fn)(
    void *context, uint8_t value);

enum {
    LFM2_350M_STREAM_OK = 0,
    LFM2_350M_STREAM_EINVAL = -1,
    LFM2_350M_STREAM_EFORMAT = -2,
    LFM2_350M_STREAM_EOUTPUT = -3
};

int32_t lfm2_350m_decode_generate_stream(
    void *model_context,
    lfm2_350m_decode_run_token_fn run_token,
    const uint8_t *tokenizer_image,
    size_t tokenizer_bytes,
    void *output_context,
    lfm2_350m_decode_write_byte_fn write_byte,
    uint32_t input_token,
    uint32_t maximum_new_tokens,
    uint32_t *generated_tokens);

#ifdef __cplusplus
}
#endif

#endif
"""
    return content.encode("ascii")


def build_streaming_output_source() -> bytes:
    """Emit a no-allocation loop that prints each token before the next run."""

    content = f"""\
#include \"{STREAMING_C_STEM}.h\"

#include <stddef.h>
#include <stdint.h>

#define LFM_TOKEN_HEADER_BYTES UINT32_C({TOKENIZER_HEADER_BYTES})
#define LFM_TOKEN_RECORD_BYTES UINT32_C({TOKENIZER_RECORD_BYTES})
#define LFM_TOKEN_FLAG_CONTROL UINT32_C({TOKEN_FLAG_CONTROL})
#define LFM_TOKEN_FLAG_TERMINAL UINT32_C({TOKEN_FLAG_TERMINAL})

static uint32_t lfm_token_u32(const uint8_t *source)
{{
    return (uint32_t)source[0] |
        ((uint32_t)source[1] << 8) |
        ((uint32_t)source[2] << 16) |
        ((uint32_t)source[3] << 24);
}}

static uint64_t lfm_token_u64(const uint8_t *source)
{{
    return (uint64_t)lfm_token_u32(source) |
        ((uint64_t)lfm_token_u32(source + 4) << 32);
}}

static int lfm_token_magic_valid(const uint8_t *image)
{{
    static const uint8_t magic[8] = {{
        UINT8_C(0x4c), UINT8_C(0x46), UINT8_C(0x4d), UINT8_C(0x54),
        UINT8_C(0x4f), UINT8_C(0x4b), UINT8_C(0x31), UINT8_C(0x00)
    }};
    uint32_t index;

    for (index = 0; index < 8u; ++index) {{
        if (image[index] != magic[index]) {{
            return 0;
        }}
    }}
    return 1;
}}

int32_t lfm2_350m_decode_generate_stream(
    void *model_context,
    lfm2_350m_decode_run_token_fn run_token,
    const uint8_t *tokenizer_image,
    size_t tokenizer_bytes,
    void *output_context,
    lfm2_350m_decode_write_byte_fn write_byte,
    uint32_t input_token,
    uint32_t maximum_new_tokens,
    uint32_t *generated_tokens)
{{
    uint32_t vocab_size;
    uint32_t record_bytes;
    uint64_t records_offset;
    uint64_t blob_offset;
    uint64_t blob_bytes;
    uint32_t count = 0;

    if (run_token == NULL || tokenizer_image == NULL || write_byte == NULL ||
        generated_tokens == NULL ||
        tokenizer_bytes < (size_t)LFM_TOKEN_HEADER_BYTES) {{
        return LFM2_350M_STREAM_EINVAL;
    }}
    *generated_tokens = 0;
    if (!lfm_token_magic_valid(tokenizer_image) ||
        lfm_token_u32(tokenizer_image + 8) != 1u) {{
        return LFM2_350M_STREAM_EFORMAT;
    }}
    vocab_size = lfm_token_u32(tokenizer_image + 12);
    record_bytes = lfm_token_u32(tokenizer_image + 20);
    records_offset = lfm_token_u64(tokenizer_image + 24);
    blob_offset = lfm_token_u64(tokenizer_image + 32);
    blob_bytes = lfm_token_u64(tokenizer_image + 40);
    if (vocab_size == 0u || record_bytes != LFM_TOKEN_RECORD_BYTES ||
        records_offset < LFM_TOKEN_HEADER_BYTES ||
        records_offset > tokenizer_bytes || blob_offset < records_offset ||
        blob_offset > tokenizer_bytes ||
        (uint64_t)vocab_size * record_bytes > blob_offset - records_offset ||
        blob_bytes > (uint64_t)tokenizer_bytes - blob_offset) {{
        return LFM2_350M_STREAM_EFORMAT;
    }}

    while (count < maximum_new_tokens) {{
        uint32_t output_token;
        const uint8_t *record;
        uint32_t offset;
        uint32_t bytes;
        uint32_t flags;
        uint32_t index;
        int32_t result = run_token(
            model_context, input_token, &output_token);

        if (result != 0) {{
            return result;
        }}
        if (output_token >= vocab_size) {{
            return LFM2_350M_STREAM_EOUTPUT;
        }}
        record = tokenizer_image + records_offset +
            (uint64_t)output_token * record_bytes;
        offset = lfm_token_u32(record);
        bytes = lfm_token_u32(record + 4);
        flags = lfm_token_u32(record + 8);
        if ((uint64_t)offset + bytes > blob_bytes) {{
            return LFM2_350M_STREAM_EFORMAT;
        }}
        if ((flags & LFM_TOKEN_FLAG_TERMINAL) != 0u) {{
            *generated_tokens = count;
            return LFM2_350M_STREAM_OK;
        }}
        if ((flags & LFM_TOKEN_FLAG_CONTROL) == 0u) {{
            const uint8_t *piece = tokenizer_image + blob_offset + offset;
            for (index = 0; index < bytes; ++index) {{
                if (write_byte(output_context, piece[index]) != 0) {{
                    return LFM2_350M_STREAM_EOUTPUT;
                }}
            }}
        }}
        ++count;
        *generated_tokens = count;
        input_token = output_token;
    }}
    return LFM2_350M_STREAM_OK;
}}
"""
    return content.encode("ascii")


def _metadata_int(
    metadata: Mapping[str, Any], name: str, *, minimum: int = 1
) -> int:
    value = metadata.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise LFM2FrontendError(
            f"metadata {name!r} must be an integer no smaller than {minimum}"
        )
    return value


def _tensor_map(
    model: lfm2_gguf.GGUFModel,
) -> dict[str, lfm2_gguf.GGUFTensor]:
    result: dict[str, lfm2_gguf.GGUFTensor] = {}
    for tensor in model.tensors:
        if tensor.name in result:
            raise LFM2FrontendError(f"duplicate GGUF tensor {tensor.name!r}")
        result[tensor.name] = tensor
    return result


def _require_tensor(
    tensors: Mapping[str, lfm2_gguf.GGUFTensor],
    consumed: set[str],
    name: str,
    dimensions: Sequence[int],
    ggml_type: int,
) -> lfm2_gguf.GGUFTensor:
    tensor = tensors.get(name)
    if tensor is None:
        raise LFM2FrontendError(f"required GGUF tensor {name!r} is missing")
    expected_dimensions = tuple(dimensions)
    if tensor.dimensions != expected_dimensions:
        raise LFM2FrontendError(
            f"tensor {name!r} has shape {tensor.dimensions}, "
            f"expected {expected_dimensions}"
        )
    if tensor.ggml_type != ggml_type:
        actual = lfm2_gguf.GGML_TYPE_NAMES.get(
            tensor.ggml_type, str(tensor.ggml_type)
        )
        expected = lfm2_gguf.GGML_TYPE_NAMES.get(ggml_type, str(ggml_type))
        raise LFM2FrontendError(
            f"tensor {name!r} uses {actual}, expected {expected}"
        )
    consumed.add(name)
    return tensor


def _operation(
    name: str,
    operator: str,
    engine: str,
    *,
    weights: Sequence[str] = (),
    state: Sequence[str] = (),
    lowering_status: str = "lowering_available_frontend_wiring_pending",
) -> dict[str, Any]:
    return {
        "name": name,
        "operator": operator,
        "engine": engine,
        "weights": list(weights),
        "state": list(state),
        "lowering_status": lowering_status,
    }


def _linear_plan(tensor: lfm2_gguf.GGUFTensor) -> dict[str, Any]:
    if len(tensor.dimensions) != 2:
        raise LFM2FrontendError(
            f"linear tensor {tensor.name!r} must have rank two"
        )
    k, n = tensor.dimensions
    n_tiles = (n + 15) // 16
    if tensor.ggml_type == lfm2_gguf.GGML_TYPE_Q4_0:
        segments = lfm2_gguf.plan_native_q4_w4a8_linear(k, n)
        quantization = "native_q4_0"
        matrix_mode = "w4a8_q4_block_partials"
        packed_weight_bytes = n_tiles * (k // 8) * 64
        packed_scale_bytes = n_tiles * (k // 32) * 64
        segment_rows = lambda segment: segment.partial_block_count
        reductions = lfm2_gguf.plan_native_q4_reduction_batches
    elif tensor.ggml_type == lfm2_gguf.GGML_TYPE_Q6_K:
        segments = lfm2_gguf.plan_native_q6_w6a8_linear(k, n)
        quantization = "native_q6_k"
        matrix_mode = "w6a8_q6_scale_group_partials"
        packed_weight_bytes = n_tiles * (k // 4) * 64
        packed_scale_bytes = n_tiles * (k // 16) * 64
        segment_rows = lambda segment: segment.partial_group_count
        reductions = lfm2_gguf.plan_native_q6_reduction_batches
    else:
        actual = lfm2_gguf.GGML_TYPE_NAMES.get(
            tensor.ggml_type, str(tensor.ggml_type)
        )
        raise LFM2FrontendError(
            f"linear tensor {tensor.name!r} uses unsupported {actual}"
        )

    reduction_counts = [len(reductions(segment)) for segment in segments]
    partial_rows = sum(segment_rows(segment) for segment in segments)
    return {
        "tensor": tensor.name,
        "shape_k_n": [k, n],
        "quantization": quantization,
        "matrix_mode": matrix_mode,
        "matrix_commands": len(segments),
        "reduce_commands": sum(reduction_counts),
        "partial_rows": partial_rows,
        "mac": k * n,
        "source_bytes": tensor.byte_count,
        "packed_weight_bytes": packed_weight_bytes,
        "packed_scale_bytes": packed_scale_bytes,
        "packed_total_bytes": packed_weight_bytes + packed_scale_bytes,
        "segments": [
            {
                "n_start": segment.n_start,
                "n_length": segment.n_length,
                "k_start": segment.k_start,
                "k_length": segment.k_length,
                "activation_byte_offset": segment.activation_byte_offset,
                "weight_byte_offset": segment.weight_byte_offset,
                "scale_byte_offset": segment.scale_byte_offset,
                "partial_rows": segment_rows(segment),
                "partial_bytes": segment.partial_bytes,
                "reduce_commands": reduction_count,
            }
            for segment, reduction_count in zip(segments, reduction_counts)
        ],
    }


def _weight_binding(
    model: lfm2_gguf.GGUFModel,
    tensor: lfm2_gguf.GGUFTensor,
    linear_plan: Mapping[str, Any] | None,
) -> dict[str, Any]:
    result = {
        "name": tensor.name,
        "shape": list(tensor.dimensions),
        "source_format": lfm2_gguf.GGML_TYPE_NAMES.get(
            tensor.ggml_type, str(tensor.ggml_type)
        ),
        "source_file_offset": model.data_offset + tensor.offset,
        "source_bytes": tensor.byte_count,
        "storage": "external_ddr_constant",
    }
    if linear_plan is None:
        result.update(
            {
                "export_format": "raw_f32",
                "export_bytes": tensor.byte_count,
                "payload_bytes": tensor.byte_count,
                "repack_required": False,
            }
        )
    else:
        result.update(
            {
                "export_format": linear_plan["matrix_mode"],
                "export_bytes": linear_plan["packed_total_bytes"],
                "payload_bytes": linear_plan["packed_total_bytes"],
                "repack_required": True,
                "packed_weight_bytes": linear_plan["packed_weight_bytes"],
                "packed_scale_bytes": linear_plan["packed_scale_bytes"],
            }
        )
    result["address_windows"] = 1
    return result


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _fold_binary32_scales(content: bytes, activation_scale: float) -> bytes:
    if len(content) % 4:
        raise LFM2FrontendError("native linear scale table is not word aligned")
    factor = _binary32_scale(activation_scale, "linear activation scale")
    result = bytearray(len(content))
    for offset in range(0, len(content), 4):
        weight_scale = struct.unpack_from("<f", content, offset)[0]
        combined = weight_scale * factor
        try:
            struct.pack_into("<f", result, offset, combined)
        except OverflowError as error:
            raise LFM2FrontendError(
                "combined native weight and activation scale overflows binary32"
            ) from error
    return bytes(result)


def _rmsnorm_static_parameter_payloads(
    source: str | Path,
    model: lfm2_gguf.GGUFModel,
    plan: dict[str, Any],
) -> list[tuple[int, bytes]]:
    static_parameters = plan.get("rmsnorm_static_parameters")
    if not isinstance(static_parameters, Mapping):
        return []
    activation_scales = plan["calibration"]["activation_scales"]
    epsilon = _binary32_scale(
        model.metadata.get("lfm2.attention.layer_norm_rms_epsilon"),
        "lfm2.attention.layer_norm_rms_epsilon",
    )
    result: list[tuple[int, bytes]] = []
    for operation_name, entry in static_parameters["entries"].items():
        operation, input_name, _rows = _rmsnorm_operation(plan, operation_name)
        gamma_name = str(operation["weights"][0])
        gamma_raw = lfm2_gguf.read_tensor_bytes(source, model, gamma_name)
        gamma, gamma_scale, gamma_error = _quantize_f32_symmetric_int8(
            gamma_raw
        )
        input_scale = _binary32_scale(
            activation_scales[input_name], f"activation_scales.{input_name}"
        )
        output_scale = _binary32_scale(
            activation_scales[operation_name],
            f"activation_scales.{operation_name}",
        )
        qnorm = integer_requant.prepare_qnorm_parameters(
            input_scale,
            0,
            gamma_scale,
            0,
            output_scale,
            0,
            "int8",
            epsilon=epsilon,
        ).pack()
        gamma_image = bytes(value & 0xFF for value in gamma)
        result.extend(
            [
                (int(entry["gamma_codes_global_byte_offset"]), gamma_image),
                (int(entry["qnorm_global_byte_offset"]), qnorm),
            ]
        )
        entry["input_scale"] = input_scale
        entry["gamma_scale"] = gamma_scale
        entry["output_scale"] = output_scale
        entry["epsilon"] = epsilon
        entry["gamma_max_abs_error"] = gamma_error
        entry["gamma_codes_sha256"] = hashlib.sha256(gamma_image).hexdigest()
        entry["qnorm_sha256"] = hashlib.sha256(qnorm).hexdigest()
        embedding_offset = entry.get("embedding_requant_global_byte_offset")
        if embedding_offset is not None:
            embedding_params = (
                integer_requant.prepare_qfp32_requant_parameters(
                    _binary32_scale(
                        activation_scales["token_embedding"],
                        "activation_scales.token_embedding",
                    ),
                    0,
                    "int8",
                ).pack()
            )
            result.append((int(embedding_offset), embedding_params))
            entry["embedding_requant_sha256"] = hashlib.sha256(
                embedding_params
            ).hexdigest()
    return result


def _shortconv_static_parameter_payloads(
    source: str | Path,
    model: lfm2_gguf.GGUFModel,
    plan: dict[str, Any],
) -> list[tuple[int, bytes]]:
    static_parameters = plan.get("shortconv_static_parameters")
    if not isinstance(static_parameters, Mapping):
        return []
    result: list[tuple[int, bytes]] = []
    for entry in static_parameters["entries"].values():
        tensor_name = str(entry["conv_tensor"])
        tensor = model.tensor(tensor_name)
        hidden = int(plan["model"]["hidden"])
        if tensor.dimensions != (SHORTCONV_STATE_ROWS, hidden):
            raise LFM2FrontendError(
                f"ShortConv tensor {tensor_name!r} changed shape"
            )
        raw = lfm2_gguf.read_tensor_bytes(source, model, tensor_name)
        source_values = struct.unpack(f"<{tensor.element_count}f", raw)
        input_gate_scale = float(entry["input_gate_accumulator_scale"])
        transformed = bytearray()
        for tile in range(hidden // 256):
            for tap in range(SHORTCONV_STATE_ROWS):
                for column in range(256):
                    channel = tile * 256 + column
                    value = source_values[channel * SHORTCONV_STATE_ROWS + tap]
                    transformed.extend(
                        struct.pack("<f", float(value) * input_gate_scale)
                    )
        if len(transformed) != int(entry["conv_bytes"]):
            raise LFM2FrontendError("transformed ShortConv size changed")
        in_proj_requant = integer_requant.prepare_qfp32_requant_parameters(
            float(entry["in_proj_output_scale"]), 0, "int8"
        ).pack()
        conv_requant = integer_requant.prepare_qfp32_requant_parameters(
            float(entry["conv_output_scale"]), 0, "int8"
        ).pack()
        output_requant = integer_requant.prepare_qrequant_parameters(
            float(entry["output_gate_accumulator_scale"]),
            float(entry["output_scale"]),
            0,
            "int8",
        ).pack()
        mixer_residual_requant = (
            integer_requant.prepare_qfp32_requant_parameters(
                float(entry["mixer_residual_output_scale"]), 0, "int8"
            ).pack()
        )
        entry["conv_sha256"] = hashlib.sha256(transformed).hexdigest()
        entry["in_proj_requant_sha256"] = hashlib.sha256(
            in_proj_requant
        ).hexdigest()
        entry["conv_requant_sha256"] = hashlib.sha256(conv_requant).hexdigest()
        entry["output_requant_sha256"] = hashlib.sha256(
            output_requant
        ).hexdigest()
        entry["mixer_residual_requant_sha256"] = hashlib.sha256(
            mixer_residual_requant
        ).hexdigest()
        result.extend(
            [
                (int(entry["conv_global_byte_offset"]), bytes(transformed)),
                (
                    int(entry["in_proj_requant_global_byte_offset"]),
                    in_proj_requant,
                ),
                (int(entry["conv_requant_global_byte_offset"]), conv_requant),
                (
                    int(entry["output_requant_global_byte_offset"]),
                    output_requant,
                ),
                (
                    int(entry["mixer_residual_requant_global_byte_offset"]),
                    mixer_residual_requant,
                ),
            ]
        )
    return result


def _ffn_static_parameter_payloads(
    plan: dict[str, Any],
) -> list[tuple[int, bytes]]:
    static_parameters = plan.get("ffn_static_parameters")
    if not isinstance(static_parameters, Mapping):
        return []
    result: list[tuple[int, bytes]] = []
    for entry in static_parameters["entries"].values():
        payloads = (
            (
                "gate_requant",
                integer_requant.prepare_qfp32_requant_parameters(
                    float(entry["gate_output_scale"]), 0, "int8"
                ).pack(),
            ),
            (
                "up_requant",
                integer_requant.prepare_qfp32_requant_parameters(
                    float(entry["up_output_scale"]), 0, "int8"
                ).pack(),
            ),
            (
                "silu",
                integer_requant.prepare_qactivation_parameters(
                    float(entry["gate_output_scale"]),
                    0,
                    float(entry["silu_output_scale"]),
                    0,
                    "int8",
                    record_magic=integer_requant.QACT_LUT_PARAMS_MAGIC,
                ).pack(),
            ),
            (
                "multiply_requant",
                integer_requant.prepare_qrequant_parameters(
                    float(entry["product_accumulator_scale"]),
                    float(entry["multiply_output_scale"]),
                    0,
                    "int8",
                ).pack(),
            ),
            (
                "residual_requant",
                integer_requant.prepare_qfp32_requant_parameters(
                    float(entry["residual_output_scale"]), 0, "int8"
                ).pack(),
            ),
        )
        for name, payload in payloads:
            entry[f"{name}_sha256"] = hashlib.sha256(payload).hexdigest()
            result.append((int(entry[f"{name}_global_byte_offset"]), payload))
    return result


def _attention_static_parameter_payloads(
    plan: dict[str, Any],
) -> list[tuple[int, bytes]]:
    static_parameters = plan.get("attention_static_parameters")
    if not isinstance(static_parameters, Mapping):
        return []
    result: list[tuple[int, bytes]] = []
    for entry in static_parameters["entries"].values():
        payloads = (
            (
                "query_requant",
                integer_requant.prepare_qfp32_requant_parameters(
                    float(entry["query_projection_scale"]), 0, "int8"
                ).pack(),
            ),
            (
                "key_requant",
                integer_requant.prepare_qfp32_requant_parameters(
                    float(entry["key_projection_scale"]), 0, "int8"
                ).pack(),
            ),
            (
                "value_requant",
                integer_requant.prepare_qfp32_requant_parameters(
                    float(entry["value_projection_scale"]), 0, "int8"
                ).pack(),
            ),
            (
                "score_requant",
                integer_requant.prepare_qrequant_parameters(
                    float(entry["score_accumulator_scale"]),
                    float(entry["score_output_scale"]),
                    0,
                    "int8",
                ).pack(),
            ),
            (
                "softmax",
                integer_requant.prepare_qsoftmax_parameters(
                    float(entry["score_output_scale"]),
                    0,
                    float(entry["probability_scale"]),
                    0,
                    "int8",
                ).pack(),
            ),
            (
                "context_requant",
                integer_requant.prepare_qrequant_parameters(
                    float(entry["context_accumulator_scale"]),
                    float(entry["context_output_scale"]),
                    0,
                    "int8",
                ).pack(),
            ),
            (
                "mixer_residual_requant",
                integer_requant.prepare_qfp32_requant_parameters(
                    float(entry["mixer_residual_output_scale"]), 0, "int8"
                ).pack(),
            ),
        )
        for name, payload in payloads:
            entry[f"{name}_sha256"] = hashlib.sha256(payload).hexdigest()
            result.append((int(entry[f"{name}_global_byte_offset"]), payload))
    return result


def _assign_weight_windows(
    bindings: Sequence[dict[str, Any]],
    linear_plans: Mapping[str, dict[str, Any]],
) -> tuple[int, int]:
    """Assign static external offsets and window-local refs to all weights."""

    cursor = 0
    for binding in bindings:
        cursor = _align_up(cursor, WEIGHT_BINDING_ALIGNMENT)
        plan = linear_plans.get(str(binding["name"]))
        if plan is None:
            byte_count = int(binding["payload_bytes"])
            if cursor % ADDRESS_WINDOW_BYTES + byte_count > ADDRESS_WINDOW_BYTES:
                cursor = _align_up(cursor, ADDRESS_WINDOW_BYTES)
            binding_start = cursor
            if byte_count > ADDRESS_WINDOW_BYTES:
                raise LFM2FrontendError(
                    f"raw constant {binding['name']!r} crosses a weight window"
                )
            cursor += byte_count
        else:
            binding_start = -1
            q4 = plan["quantization"] == "native_q4_0"
            for segment in plan["segments"]:
                k_length = int(segment["k_length"])
                matrix_bytes = k_length // (8 if q4 else 4) * 64
                scale_bytes = int(segment["partial_rows"]) * 64
                record_bytes = matrix_bytes + scale_bytes
                if record_bytes > ADDRESS_WINDOW_BYTES:
                    raise LFM2FrontendError(
                        f"{binding['name']!r} segment exceeds a weight window"
                    )
                if (
                    cursor % ADDRESS_WINDOW_BYTES + record_bytes
                    > ADDRESS_WINDOW_BYTES
                ):
                    cursor = _align_up(cursor, ADDRESS_WINDOW_BYTES)
                if binding_start < 0:
                    binding_start = cursor
                weight_global = cursor
                scale_global = cursor + matrix_bytes
                for label, absolute, span in (
                    ("weight", weight_global, matrix_bytes),
                    ("scale", scale_global, scale_bytes),
                ):
                    first = absolute // ADDRESS_WINDOW_BYTES
                    last = (absolute + span - 1) // ADDRESS_WINDOW_BYTES
                    if first != last:
                        raise LFM2FrontendError(
                            f"{binding['name']!r} segment {label} crosses "
                            "a 16 MiB weight window"
                        )
                    segment[f"{label}_global_byte_offset"] = absolute
                    segment[f"{label}_window"] = first
                    segment[f"{label}_window_byte_offset"] = (
                        absolute % ADDRESS_WINDOW_BYTES
                    )
                    segment[f"{label}_bytes"] = span
                cursor += record_bytes
            if binding_start < 0:
                raise LFM2FrontendError(
                    f"linear tensor {binding['name']!r} has no segments"
                )
            plan["export_byte_offset"] = binding_start
        binding["export_byte_offset"] = binding_start
        binding["export_bytes"] = cursor - binding_start
        binding["first_weight_window"] = binding_start // ADDRESS_WINDOW_BYTES
        binding["last_weight_window"] = (
            (cursor - 1) // ADDRESS_WINDOW_BYTES
        )
        binding["address_windows"] = (
            binding["last_weight_window"]
            - binding["first_weight_window"]
            + 1
        )
    windows = (cursor + ADDRESS_WINDOW_BYTES - 1) // ADDRESS_WINDOW_BYTES
    if windows > MAX_WEIGHT_WINDOWS:
        raise LFM2FrontendError(
            f"weight image requires {windows} windows, maximum is "
            f"{MAX_WEIGHT_WINDOWS}"
        )
    return cursor, windows


def _static_patch_integer(value: Any, location: str, *, minimum: int = 0) -> int:
    """Return an integer metadata field without accepting ``bool`` values."""

    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise LFM2FrontendError(f"{location} must be an integer >= {minimum}")
    return value


def _final_token_patch_gap(
    plan: Mapping[str, Any], expected_bytes: int
) -> tuple[int, int]:
    """Return the one compiler-owned Final Norm QNorm patch interval.

    The tail builder intentionally uses only the alignment gap between Final
    RMSNorm's existing static parameters and the next external constant.  The
    generic image writer recomputes that interval before accepting a payload,
    so a malformed tail document cannot overwrite a tensor or another static
    parameter record.
    """

    parameters = plan.get("rmsnorm_static_parameters")
    if not isinstance(parameters, Mapping):
        raise LFM2FrontendError(
            "Final-token static patch requires RMSNorm parameter allocation"
        )
    entries = parameters.get("entries")
    if not isinstance(entries, Mapping):
        raise LFM2FrontendError(
            "Final-token static patch has no RMSNorm parameter entries"
        )
    final_norm = entries.get("final_norm")
    if not isinstance(final_norm, Mapping):
        raise LFM2FrontendError(
            "Final-token static patch has no final_norm parameter entry"
        )
    allocation_end = _static_patch_integer(
        final_norm.get("allocation_end"),
        "final_norm.allocation_end",
        minimum=1,
    )
    explicit_offset = final_norm.get("lm_head_qnorm_global_byte_offset")
    patch_offset = (
        _static_patch_integer(
            explicit_offset,
            "final_norm.lm_head_qnorm_global_byte_offset",
        )
        if explicit_offset is not None
        else _align_up(allocation_end, 64)
    )
    if patch_offset % 64:
        raise LFM2FrontendError(
            "Final-token static QNorm patch offset must be 64-byte aligned"
        )
    gamma_name = final_norm.get("gamma_tensor")
    if not isinstance(gamma_name, str) or not gamma_name:
        raise LFM2FrontendError(
            "Final-token static patch final_norm.gamma_tensor is invalid"
        )
    bindings = plan.get("external_constants")
    if not isinstance(bindings, Sequence) or isinstance(bindings, (str, bytes)):
        raise LFM2FrontendError(
            "Final-token static patch requires external constant bindings"
        )
    ordered: list[Mapping[str, Any]] = []
    for index, binding in enumerate(bindings):
        if not isinstance(binding, Mapping):
            raise LFM2FrontendError(
                f"external_constants[{index}] must be an object"
            )
        _static_patch_integer(
            binding.get("export_byte_offset"),
            f"external_constants[{index}].export_byte_offset",
        )
        ordered.append(binding)
    ordered.sort(key=lambda binding: int(binding["export_byte_offset"]))
    gamma_index = next(
        (
            index
            for index, binding in enumerate(ordered)
            if binding.get("name") == gamma_name
        ),
        None,
    )
    if gamma_index is None:
        raise LFM2FrontendError(
            "Final-token static patch gamma tensor is not externally bound"
        )
    if gamma_index + 1 < len(ordered):
        patch_limit = _static_patch_integer(
            ordered[gamma_index + 1].get("export_byte_offset"),
            "next Final Norm external constant export_byte_offset",
        )
    else:
        patch_limit = expected_bytes
    if patch_offset < allocation_end or patch_offset + 64 > patch_limit:
        raise LFM2FrontendError(
            "Final-token static QNorm patch is outside its compiler-owned "
            "Final Norm alignment gap"
        )
    if patch_offset + 64 > expected_bytes:
        raise LFM2FrontendError(
            "Final-token static QNorm patch exceeds the external weight image"
        )
    return patch_offset, patch_limit


def _final_token_scale_mismatch(plan: Mapping[str, Any]) -> tuple[float, float]:
    """Return the calibrated Final RMSNorm and LM Head boundary scales."""

    calibration = plan.get("calibration")
    if not isinstance(calibration, Mapping):
        raise LFM2FrontendError(
            "Final-token static patch requires a calibration record"
        )
    activation_scales = calibration.get("activation_scales")
    linear_scales = calibration.get("linear_input_scales")
    if not isinstance(activation_scales, Mapping) or not isinstance(
        linear_scales, Mapping
    ):
        raise LFM2FrontendError(
            "Final-token static patch calibration has incomplete scale tables"
        )
    return (
        _binary32_scale(
            activation_scales.get("final_norm"),
            "activation_scales.final_norm",
        ),
        _binary32_scale(
            linear_scales.get("token_embd.weight"),
            "linear_input_scales.token_embd.weight",
        ),
    )


def _validate_final_token_runtime_metadata(
    metadata: Mapping[str, Any], location: str, *, require_tail: bool
) -> None:
    """Reject target-side bulk work while allowing scalar token handoff."""

    if require_tail and metadata.get("tail_executable") is not True:
        raise LFM2FrontendError(f"{location} is not an executable final tail")
    for field in (
        "intermediate_cpu_copy_bytes",
        "runtime_cpu_large_tensor_bytes_per_token",
    ):
        value = metadata.get(field)
        if value is not None and _static_patch_integer(
            value, f"{location}.{field}"
        ) != 0:
            raise LFM2FrontendError(
                f"{location} reports target CPU bulk data movement"
            )
    if (
        metadata.get("runtime_cpu_vector_math") is not None
        and metadata.get("runtime_cpu_vector_math") is not False
    ):
        raise LFM2FrontendError(f"{location} reports target CPU vector arithmetic")
    if (
        metadata.get("runtime_cpu_float_math") is not None
        and metadata.get("runtime_cpu_float_math") is not False
    ) or (
        metadata.get("runtime_cpu_floating_point_math") is not None
        and metadata.get("runtime_cpu_floating_point_math") is not False
    ):
        raise LFM2FrontendError(
            f"{location} reports target CPU floating-point arithmetic"
        )


def _canonical_patch_list(value: Any, location: str) -> tuple[str, list[Any]]:
    """Return a JSON-stable patch list for duplicate-source comparison."""

    if not isinstance(value, list):
        raise LFM2FrontendError(f"{location} must be a list")
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as error:
        raise LFM2FrontendError(
            f"{location} is not canonical JSON patch metadata"
        ) from error
    return encoded, value


def _program_final_token_patch_source(
    program_document: Mapping[str, Any],
) -> tuple[list[Any], dict[str, Any]]:
    """Extract one canonical tail patch list from a nested complete program.

    A dispatch manifest intentionally repeats the final-tail patch list in
    both its top-level metadata and its ``final_token_tail`` stage.  Those
    copies make the manifest independently auditable, but the common weight
    writer must apply one payload exactly once.  Identical copies collapse to
    one source; distinct copies are a hard error.
    """

    candidates: list[tuple[int, str, str, list[Any]]] = []
    visited: set[int] = set()

    def add_candidate(value: Any, location: str, priority: int) -> None:
        canonical, patches = _canonical_patch_list(value, location)
        candidates.append((priority, canonical, location, patches))

    def require_application(value: Mapping[str, Any], location: str) -> None:
        application = value.get(
            "static_weight_patch_application",
            value.get("tail_static_weight_patch_application"),
        )
        if application != "common_weight_exporter":
            raise LFM2FrontendError(
                f"{location} must use common_weight_exporter patch application"
            )

    def visit(value: Any, location: str) -> None:
        if isinstance(value, Mapping):
            value_id = id(value)
            if value_id in visited:
                return
            visited.add(value_id)
            metadata = value.get("metadata")
            if isinstance(metadata, Mapping):
                artifact_kind = metadata.get("artifact_kind")
                if artifact_kind == "lfm2_final_token_tail_cmd128":
                    if "static_weight_patches" not in metadata:
                        raise LFM2FrontendError(
                            f"{location}.metadata has no final-tail patches"
                        )
                    add_candidate(
                        metadata["static_weight_patches"],
                        f"{location}.metadata.static_weight_patches",
                        1,
                    )
                    _validate_final_token_runtime_metadata(
                        metadata,
                        f"{location}.metadata",
                        require_tail=True,
                    )
                elif (
                    artifact_kind == "lfm2_static_decode_token_cmd128"
                    and "static_weight_patches" in metadata
                ):
                    require_application(metadata, f"{location}.metadata")
                    add_candidate(
                        metadata["static_weight_patches"],
                        f"{location}.metadata.static_weight_patches",
                        0,
                    )
                if "tail_static_weight_patches" in metadata:
                    if metadata.get("tail_static_weight_patch_application") not in (
                        None,
                        "common_weight_exporter",
                    ):
                        raise LFM2FrontendError(
                            f"{location}.metadata has an invalid tail patch application"
                        )
                    add_candidate(
                        metadata["tail_static_weight_patches"],
                        f"{location}.metadata.tail_static_weight_patches",
                        2,
                    )
                    _validate_final_token_runtime_metadata(
                        metadata,
                        f"{location}.metadata",
                        require_tail=False,
                    )
            if value.get("stage") == "final_token_tail":
                if "static_weight_patches" not in value:
                    raise LFM2FrontendError(
                        f"{location} has no final-tail static_weight_patches"
                    )
                require_application(value, location)
                add_candidate(
                    value["static_weight_patches"],
                    f"{location}.static_weight_patches",
                    0,
                )
            for key, child in value.items():
                if key != "metadata":
                    visit(child, f"{location}.{key}")
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for index, child in enumerate(value):
                visit(child, f"{location}[{index}]")

    visit(program_document, "program_document")
    if not candidates:
        raise LFM2FrontendError(
            "complete program document has no final-token static_weight_patches"
        )
    canonical_values = {candidate[1] for candidate in candidates}
    if len(canonical_values) != 1:
        locations = ", ".join(candidate[2] for candidate in candidates)
        raise LFM2FrontendError(
            "complete program document carries mismatched final-token static "
            f"patch lists: {locations}"
        )
    selected = min(candidates, key=lambda candidate: candidate[0])
    root_metadata = program_document.get("metadata")
    source = {
        "source": "complete_program_document",
        "source_artifact_kind": (
            None
            if not isinstance(root_metadata, Mapping)
            else root_metadata.get("artifact_kind")
        ),
        "source_canonical_location": selected[2],
        "source_locations": [candidate[2] for candidate in candidates],
    }
    return selected[3], source


def _final_token_static_weight_patch_payloads(
    plan: dict[str, Any],
    expected_bytes: int,
    occupied_ranges: Sequence[tuple[int, bytes]],
    *,
    program_document: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, list[tuple[int, bytes]]]:
    """Build and validate Final Norm-to-LM Head export-time patch records.

    ``lfm2_final_token`` imports this frontend to reuse the native Q6 linear
    builder.  Import it only after this module is fully initialized and only
    for a calibration-bound export; this keeps the normal frontend import
    graph acyclic.  The returned records are written directly to the output
    stream below, never materialized as a target-side buffer or runtime copy.
    """

    gates = plan.get("capability_gates")
    if not isinstance(gates, dict):
        raise LFM2FrontendError("export plan has no mutable capability gates")
    if not gates.get("activation_calibration_bound", False):
        return None, []
    if not gates.get("static_rmsnorm_parameter_layout_available", False):
        raise LFM2FrontendError(
            "calibration-bound Final-token export requires static RMSNorm "
            "parameter allocation"
        )

    if program_document is None:
        # Do not move this import to module scope: lfm2_final_token imports
        # this frontend by design, and a module-scope import would create a
        # cycle.  An already composed complete program is authoritative and
        # takes the ``program_document`` branch below instead of being rebuilt
        # with default L1 addresses.
        import lfm2_final_token

        try:
            document = lfm2_final_token.build_final_token_kernel_document(plan)
        except lfm2_final_token.LFM2FinalTokenError as error:
            raise LFM2FrontendError(
                "cannot build calibrated Final-token tail for weight export: "
                f"{error}"
            ) from error
        if not isinstance(document, Mapping):
            raise LFM2FrontendError(
                "Final-token tail builder did not return a document"
            )
        metadata = document.get("metadata")
        if not isinstance(metadata, Mapping):
            raise LFM2FrontendError("Final-token tail document has no metadata")
        if metadata.get("artifact_kind") != "lfm2_final_token_tail_cmd128":
            raise LFM2FrontendError(
                "Final-token tail document has an unexpected kind"
            )
        _validate_final_token_runtime_metadata(
            metadata,
            "Final-token tail document.metadata",
            require_tail=True,
        )
        _static_patch_integer(
            metadata.get("command_count"), "Final-token command_count", minimum=1
        )
        patches_value = metadata.get("static_weight_patches")
        _canonical_patch_list(
            patches_value, "Final-token tail document.static_weight_patches"
        )
        metadata_final_scale = _binary32_scale(
            metadata.get("final_norm_calibration_scale"),
            "Final-token final_norm_calibration_scale",
        )
        metadata_lm_head_scale = _binary32_scale(
            metadata.get("lm_head_input_scale"),
            "Final-token lm_head_input_scale",
        )
        source = {
            "source": "direct_final_token_builder",
            "source_artifact_kind": str(metadata["artifact_kind"]),
            "source_locations": [
                "Final-token tail document.metadata.static_weight_patches"
            ],
            "tail_command_count": int(metadata["command_count"]),
        }
    else:
        if not isinstance(program_document, Mapping):
            raise LFM2FrontendError("program_document must be an object")
        patches_value, source = _program_final_token_patch_source(program_document)
        metadata_final_scale = None
        metadata_lm_head_scale = None

    final_norm_scale, lm_head_scale = _final_token_scale_mismatch(plan)
    if (
        metadata_final_scale is not None
        and metadata_final_scale != final_norm_scale
    ):
        raise LFM2FrontendError(
            "Final-token tail Final Norm scale disagrees with the bound plan"
        )
    if metadata_lm_head_scale is not None and metadata_lm_head_scale != lm_head_scale:
        raise LFM2FrontendError(
            "Final-token tail LM Head scale disagrees with the bound plan"
        )
    if len(patches_value) > 1:
        raise LFM2FrontendError(
            "Final-token tail may emit at most one Final Norm scale patch"
        )
    if bool(patches_value) != (final_norm_scale != lm_head_scale):
        raise LFM2FrontendError(
            "Final-token static patch presence does not match calibrated scales"
        )

    patch_offset = 0
    patch_limit = 0
    if patches_value:
        patch_offset, patch_limit = _final_token_patch_gap(plan, expected_bytes)
    occupied = [
        (offset, offset + len(payload))
        for offset, payload in occupied_ranges
        if payload
    ]
    payloads: list[tuple[int, bytes]] = []
    summary_patches: list[dict[str, Any]] = []
    for index, patch_value in enumerate(patches_value):
        if not isinstance(patch_value, Mapping):
            raise LFM2FrontendError(
                f"Final-token static_weight_patches[{index}] must be an object"
            )
        if patch_value.get("name") != "final_norm_to_lm_head_qnorm":
            raise LFM2FrontendError(
                "Final-token static patch has an unexpected name"
            )
        if patch_value.get("compile_time_only") is not True:
            raise LFM2FrontendError(
                "Final-token static patch must be compile-time only"
            )
        offset = _static_patch_integer(
            patch_value.get("global_byte_offset"),
            f"Final-token static_weight_patches[{index}].global_byte_offset",
        )
        byte_count = _static_patch_integer(
            patch_value.get("bytes"),
            f"Final-token static_weight_patches[{index}].bytes",
            minimum=1,
        )
        if offset != patch_offset or byte_count != 64:
            raise LFM2FrontendError(
                "Final-token static patch must be the 64-byte record in the "
                "reserved Final Norm alignment gap"
            )
        weight_window = _static_patch_integer(
            patch_value.get("weight_window"),
            f"Final-token static_weight_patches[{index}].weight_window",
        )
        window_offset = _static_patch_integer(
            patch_value.get("window_byte_offset"),
            f"Final-token static_weight_patches[{index}].window_byte_offset",
        )
        if (
            weight_window != offset // ADDRESS_WINDOW_BYTES
            or window_offset != offset % ADDRESS_WINDOW_BYTES
        ):
            raise LFM2FrontendError(
                "Final-token static patch window metadata does not match its "
                "global offset"
            )
        data_value = patch_value.get("data")
        if not isinstance(data_value, list) or any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
            or value > 0xFF
            for value in data_value
        ):
            raise LFM2FrontendError(
                "Final-token static patch data must be a list of byte values"
            )
        payload = bytes(data_value)
        if len(payload) != byte_count:
            raise LFM2FrontendError(
                "Final-token static patch byte count does not match its data"
            )
        expected_sha256 = hashlib.sha256(payload).hexdigest()
        if patch_value.get("sha256") != expected_sha256:
            raise LFM2FrontendError(
                "Final-token static patch checksum does not match its data"
            )
        if offset + byte_count > patch_limit or offset + byte_count > expected_bytes:
            raise LFM2FrontendError(
                "Final-token static patch exceeds its reserved export range"
            )
        if any(offset < end and start < offset + byte_count for start, end in occupied):
            raise LFM2FrontendError(
                "Final-token static patch overlaps another static parameter payload"
            )
        occupied.append((offset, offset + byte_count))
        payloads.append((offset, payload))
        summary_patches.append(
            {
                "name": str(patch_value["name"]),
                "global_byte_offset": offset,
                "weight_window": weight_window,
                "window_byte_offset": window_offset,
                "bytes": byte_count,
                "sha256": expected_sha256,
                "compile_time_only": True,
            }
        )

    summary = {
        "format": "lfm2_final_token_static_weight_patches_v1",
        "tail_artifact_kind": "lfm2_final_token_tail_cmd128",
        **source,
        "patch_count": len(summary_patches),
        "patch_bytes": sum(int(item["bytes"]) for item in summary_patches),
        "patches": summary_patches,
        "compile_time_only": True,
        "runtime_cpu_copy_required": False,
        "runtime_cpu_vector_math": False,
        "runtime_cpu_float_math": False,
    }
    plan["final_token_static_weight_patches"] = summary
    gates["final_token_tail_kernel_available"] = True
    gates["final_token_static_weight_patches_bound"] = True
    return summary, payloads


def write_external_weight_image(
    source: str | Path,
    model: lfm2_gguf.GGUFModel,
    plan: dict[str, Any],
    output: str | Path,
    *,
    progress: Callable[[int, int, str], None] | None = None,
    program_document: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the compiler-planned resident weight image without a CPU copy.

    ``program_document`` optionally supplies an already-composed complete
    decode program or dispatch manifest.  Its Final-token patch list is then
    authoritative, which prevents this generic writer from rebuilding a tail
    with unrelated default L1 allocations.  Repeated manifest copies must be
    byte-for-byte identical and are still written only once.
    """

    source_path = Path(source)
    destination = Path(output)
    temporary = destination.with_name(destination.name + ".tmp")
    tensor_map = _tensor_map(model)
    expected_bytes = int(plan["totals"]["external_weight_image_bytes"])
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Generate all small compiler-owned parameter records before streaming the
    # large tensor image.  In particular, RMSNorm emission records Final Norm's
    # quantized gamma scale in the plan; the Final-token builder then derives
    # the exact QNorm record needed by the native Q6_K LM Head.  No 265 MiB
    # bytearray is formed here or in the generated target program.
    rmsnorm_payloads = _rmsnorm_static_parameter_payloads(
        source_path, model, plan
    )
    shortconv_payloads = _shortconv_static_parameter_payloads(
        source_path, model, plan
    )
    ffn_payloads = _ffn_static_parameter_payloads(plan)
    attention_payloads = _attention_static_parameter_payloads(plan)
    static_parameter_payloads = (
        rmsnorm_payloads
        + shortconv_payloads
        + ffn_payloads
        + attention_payloads
    )
    final_token_patch_summary, final_token_patch_payloads = (
        _final_token_static_weight_patch_payloads(
            plan,
            expected_bytes,
            static_parameter_payloads,
            program_document=program_document,
        )
    )
    try:
        with temporary.open("wb") as stream:
            stream.truncate(expected_bytes)
            bindings = plan["external_constants"]
            for index, binding in enumerate(bindings, start=1):
                name = str(binding["name"])
                tensor = tensor_map[name]
                raw = lfm2_gguf.read_tensor_bytes(source_path, model, name)
                export_format = str(binding["export_format"])
                if export_format == "raw_f32":
                    if len(raw) != int(binding["payload_bytes"]):
                        raise LFM2FrontendError(
                            f"raw external weight {name!r} changed size"
                        )
                    stream.seek(int(binding["export_byte_offset"]))
                    stream.write(raw)
                elif export_format == "w4a8_q4_block_partials":
                    k, n = tensor.dimensions
                    packed = lfm2_gguf.pack_q4_0_direct_w4a8(raw, k, n)
                    activation_scale = float(
                        plan["linear_plans"][name].get("activation_scale", 1.0)
                    )
                    for segment in plan["linear_plans"][name]["segments"]:
                        weight_offset = int(segment["weight_byte_offset"])
                        weight_bytes = int(segment["weight_bytes"])
                        scale_offset = int(segment["scale_byte_offset"])
                        scale_bytes = int(segment["scale_bytes"])
                        stream.seek(int(segment["weight_global_byte_offset"]))
                        stream.write(
                            packed.weight_bytes[
                                weight_offset : weight_offset + weight_bytes
                            ]
                        )
                        stream.seek(int(segment["scale_global_byte_offset"]))
                        stream.write(
                            _fold_binary32_scales(
                                packed.scale_bytes[
                                    scale_offset : scale_offset + scale_bytes
                                ],
                                activation_scale,
                            )
                        )
                elif export_format == "w6a8_q6_scale_group_partials":
                    k, n = tensor.dimensions
                    packed = lfm2_gguf.pack_q6_k_direct_w6a8(raw, k, n)
                    activation_scale = float(
                        plan["linear_plans"][name].get("activation_scale", 1.0)
                    )
                    for segment in plan["linear_plans"][name]["segments"]:
                        weight_offset = int(segment["weight_byte_offset"])
                        weight_bytes = int(segment["weight_bytes"])
                        scale_offset = int(segment["scale_byte_offset"])
                        scale_bytes = int(segment["scale_bytes"])
                        stream.seek(int(segment["weight_global_byte_offset"]))
                        stream.write(
                            packed.weight_bytes[
                                weight_offset : weight_offset + weight_bytes
                            ]
                        )
                        stream.seek(int(segment["scale_global_byte_offset"]))
                        stream.write(
                            _fold_binary32_scales(
                                packed.scale_bytes[
                                    scale_offset : scale_offset + scale_bytes
                                ],
                                activation_scale,
                            )
                        )
                else:
                    raise LFM2FrontendError(
                        f"unsupported external weight format {export_format!r}"
                    )
                packed_bytes = (
                    len(raw)
                    if export_format == "raw_f32"
                    else len(packed.weight_bytes) + len(packed.scale_bytes)
                )
                if packed_bytes != int(binding["payload_bytes"]):
                    raise LFM2FrontendError(
                        f"external weight {name!r} produced {packed_bytes} bytes, "
                        f"expected {binding['payload_bytes']}"
                    )
                if progress is not None:
                    progress(index, len(bindings), name)
            for offset, payload in static_parameter_payloads:
                stream.seek(offset)
                stream.write(payload)
            for offset, payload in final_token_patch_payloads:
                stream.seek(offset)
                stream.write(payload)
            stream.flush()
        if temporary.stat().st_size != expected_bytes:
            raise LFM2FrontendError("external weight image size changed while writing")
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    artifact = {
        "format": "lfm2_npu_resident_weights_v1",
        "file": destination.name,
        "bytes": expected_bytes,
        "sha256": _sha256(destination),
        "alignment": WEIGHT_BINDING_ALIGNMENT,
        "window_bytes": ADDRESS_WINDOW_BYTES,
        "window_count": int(plan["totals"]["weight_window_count"]),
        "linear_activation_scales_folded": bool(
            plan.get("capability_gates", {}).get(
                "linear_activation_scales_bound", False
            )
        ),
        "rmsnorm_static_parameters_written": isinstance(
            plan.get("rmsnorm_static_parameters"), Mapping
        ),
        "shortconv_static_parameters_written": isinstance(
            plan.get("shortconv_static_parameters"), Mapping
        ),
        "ffn_static_parameters_written": isinstance(
            plan.get("ffn_static_parameters"), Mapping
        ),
        "attention_static_parameters_written": isinstance(
            plan.get("attention_static_parameters"), Mapping
        ),
        "final_token_static_weight_patches_written": (
            final_token_patch_summary is not None
        ),
        "final_token_static_weight_patch_count": (
            0
            if final_token_patch_summary is None
            else int(final_token_patch_summary["patch_count"])
        ),
        "final_token_static_weight_patch_bytes": (
            0
            if final_token_patch_summary is None
            else int(final_token_patch_summary["patch_bytes"])
        ),
        "cpu_runtime_copy_required": False,
    }
    plan["external_weight_artifact"] = artifact
    plan["capability_gates"]["external_constant_codegen_connected"] = True
    if final_token_patch_summary is not None:
        patch_artifact = {
            "format": str(final_token_patch_summary["format"]),
            "weight_artifact": destination.name,
            "patch_count": int(final_token_patch_summary["patch_count"]),
            "patch_bytes": int(final_token_patch_summary["patch_bytes"]),
            "patches": list(final_token_patch_summary["patches"]),
            "compile_time_only": True,
            "runtime_cpu_copy_required": False,
            "runtime_cpu_vector_math": False,
            "runtime_cpu_float_math": False,
        }
        plan["final_token_static_weight_patch_artifact"] = patch_artifact
        plan["capability_gates"]["final_token_static_weight_patches_written"] = (
            True
        )
    resolved_integration_gaps = {
        "stream native packed weights into external DDR artifacts without CPU copies"
    }
    if final_token_patch_summary is not None:
        resolved_integration_gaps.add(
            "write calibrated Final Norm-to-LM Head static QNorm patch into external weight image"
        )
    plan["integration_gaps"] = [
        gap
        for gap in plan["integration_gaps"]
        if gap not in resolved_integration_gaps
    ]
    return artifact


def build_rotary_coefficient_record(
    plan: Mapping[str, Any], layer_index: int, kind: str, position: int
) -> bytes:
    """Build one split-half INT16 Q1.15 RoPE record with scale conversion."""

    if kind not in ("query", "key"):
        raise LFM2FrontendError("RoPE coefficient kind must be query or key")
    context = int(plan["target"]["context_length"])
    if (
        not isinstance(position, int)
        or isinstance(position, bool)
        or position < 0
        or position >= context
    ):
        raise LFM2FrontendError("RoPE position is outside the compiled context")
    parameters = plan.get("attention_static_parameters")
    if not isinstance(parameters, Mapping):
        raise LFM2FrontendError("RoPE coefficients require calibrated Attention parameters")
    entry = parameters["entries"].get(str(layer_index))
    if not isinstance(entry, Mapping):
        raise LFM2FrontendError(f"layer {layer_index} has no Attention parameters")
    head_width = int(plan["model"]["hidden"]) // int(
        plan["model"]["attention_heads"]
    )
    if head_width != 64:
        raise LFM2FrontendError("LFM2 RoPE coefficient ABI currently requires head width 64")
    source_scale = float(entry[f"{kind}_norm_scale"])
    destination_scale = float(entry[f"{kind}_rope_scale"])
    scale_ratio = source_scale / destination_scale
    rope_base = _binary32_scale(
        plan["model"].get("rope_freq_base"), "model.rope_freq_base"
    )

    def q15(value: float) -> int:
        return max(-32768, min(32767, int(round(value * 32768.0))))

    cosine: list[int] = []
    sine: list[int] = []
    for pair in range(head_width // 2):
        frequency = rope_base ** (-(2.0 * pair) / head_width)
        angle = float(position) * frequency
        cosine.append(q15(math.cos(angle) * scale_ratio))
        sine.append(q15(math.sin(angle) * scale_ratio))
    return struct.pack(f"<{head_width}h", *(cosine + sine))


def write_kv_initialization_image(
    plan: dict[str, Any], output: str | Path
) -> dict[str, Any]:
    """Emit zeroed KV caches followed by all compile-time RoPE tables."""

    layout = plan.get("rotary_coefficient_layout")
    if not isinstance(layout, Mapping):
        raise LFM2FrontendError(
            "KV initialization image requires a calibrated RoPE layout"
        )
    destination = Path(output)
    temporary = destination.with_name(destination.name + ".tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temporary.open("wb") as stream:
            stream.truncate(int(layout["region_bytes"]))
            for entry in layout["entries"]:
                stream.seek(int(entry["global_byte_offset"]))
                layer_index = int(entry["layer"])
                kind = str(entry["kind"])
                for position in range(int(entry["records"])):
                    stream.write(
                        build_rotary_coefficient_record(
                            plan, layer_index, kind, position
                        )
                    )
            stream.flush()
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    artifact = {
        "format": "lfm2_kv_zero_and_q15_rope_v1",
        "file": destination.name,
        "bytes": destination.stat().st_size,
        "sha256": _sha256(destination),
        "kv_cache_bytes": int(plan["kv_cache_layout"]["allocated_bytes"]),
        "rotary_coefficient_bytes": int(layout["bytes"]),
        "runtime_trigonometry": False,
        "cpu_runtime_copy_required": False,
    }
    plan["kv_initialization_artifact"] = artifact
    plan["capability_gates"]["kv_initialization_codegen_connected"] = True
    return artifact


def write_native_q6_embedding_image(
    source: str | Path,
    model: lfm2_gguf.GGUFModel,
    plan: dict[str, Any],
    output: str | Path,
) -> dict[str, Any]:
    """Write the token-indexed Q6 embedding view into its DDR input region."""

    embedding = plan.get("embedding_lookup")
    if not isinstance(embedding, Mapping):
        raise LFM2FrontendError("export plan has no native Q6 embedding lookup")
    tensor_name = str(embedding["tensor"])
    tensor = model.tensor(tensor_name)
    if tensor.ggml_type != lfm2_gguf.GGML_TYPE_Q6_K:
        raise LFM2FrontendError("embedding lookup requires a native Q6_K tensor")
    raw = lfm2_gguf.read_tensor_bytes(source, model, tensor_name)
    k, n = tensor.dimensions
    packed = lfm2_gguf.pack_q6_k_embedding_rows(raw, k, n)
    expected_bytes = int(embedding["image_bytes"])
    if len(packed.image) != expected_bytes:
        raise LFM2FrontendError(
            f"embedding image produced {len(packed.image)} bytes, "
            f"expected {expected_bytes}"
        )

    destination = Path(output)
    temporary = destination.with_name(destination.name + ".tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        temporary.write_bytes(packed.image)
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    artifact = {
        "format": "lfm2_native_q6_embedding_rows_v1",
        "file": destination.name,
        "bytes": expected_bytes,
        "sha256": _sha256(destination),
        "record_bytes": packed.row_bytes,
        "record_count": packed.n,
        "gaddr_base_select": "input",
        "cpu_runtime_copy_required": False,
        "cpu_runtime_index_bytes_per_token": 4,
    }
    plan["embedding_lookup"]["artifact"] = artifact
    plan["capability_gates"]["native_embedding_image_codegen_connected"] = True
    plan["integration_gaps"] = [
        gap
        for gap in plan["integration_gaps"]
        if gap != "emit native Q6 embedding input-region artifact"
    ]
    return artifact


def build_native_linear_kernel_document(
    plan: Mapping[str, Any],
    tensor_name: str,
    *,
    initial_weight_window: int = 0,
    restore_weight_window: bool = True,
    activation_l1_addr: int = LINEAR_A_L1,
    weight_l1_addr: int = LINEAR_B_L1,
    partial_l1_addr: int = LINEAR_PARTIAL_L1,
    scale_l1_addr: int = LINEAR_SCALE_L1,
    accumulator_l1_addr: int = LINEAR_ACC_L1,
    pipeline_segment_count: int = 0,
    pipeline_weight_l1_addrs: Sequence[int] | None = None,
    pipeline_partial_l1_addrs: Sequence[int] | None = None,
    pipeline_scale_l1_addrs: Sequence[int] | None = None,
    pipeline_event_group_segments: int | None = None,
    pipeline_scale_preload: bool = False,
) -> dict[str, Any]:
    """Lower one real native-Q4/Q6 M=1 linear plan to executable cmd128 IR.

    All L1 bases are compiler-selected instruction addresses.  They are
    parameters of this builder rather than hardware configuration constants,
    allowing a whole-model scheduler to connect producer and consumer buffers
    without a target CPU copy.
    """

    linear_plans = plan.get("linear_plans")
    if not isinstance(linear_plans, Mapping) or tensor_name not in linear_plans:
        raise LFM2FrontendError(f"linear tensor {tensor_name!r} is not in the plan")
    linear = linear_plans[tensor_name]
    k, n = (int(value) for value in linear["shape_k_n"])
    quantization = str(linear["quantization"])
    if quantization == "native_q4_0":
        source_segments = lfm2_gguf.plan_native_q4_w4a8_linear(k, n)
        reduction_planner = lfm2_gguf.plan_native_q4_reduction_batches
        b_dtype = "int4"
    elif quantization == "native_q6_k":
        source_segments = lfm2_gguf.plan_native_q6_w6a8_linear(k, n)
        reduction_planner = lfm2_gguf.plan_native_q6_reduction_batches
        b_dtype = "int8"
    else:
        raise LFM2FrontendError(
            f"linear tensor {tensor_name!r} has unsupported {quantization!r}"
        )
    exported_segments = linear["segments"]
    if len(source_segments) != len(exported_segments):
        raise LFM2FrontendError(
            f"linear tensor {tensor_name!r} changed segment count"
        )

    accumulator_elements = ((n + 15) // 16) * 16
    if (
        not isinstance(pipeline_segment_count, int)
        or isinstance(pipeline_segment_count, bool)
        or pipeline_segment_count < 0
        or pipeline_segment_count > len(exported_segments)
    ):
        raise LFM2FrontendError(
            "linear pipeline_segment_count must be within the segment count"
        )

    pipeline_enabled = pipeline_segment_count > 0
    if not isinstance(pipeline_scale_preload, bool):
        raise LFM2FrontendError("linear pipeline_scale_preload must be boolean")
    if pipeline_scale_preload and not pipeline_enabled:
        raise LFM2FrontendError(
            "linear pipeline_scale_preload requires a nonzero pipeline_segment_count"
        )
    pipeline_addresses: dict[str, tuple[int, int]] = {}
    if pipeline_enabled:
        raw_pipeline_addresses = {
            "weight": pipeline_weight_l1_addrs,
            "partial": pipeline_partial_l1_addrs,
            "scale": pipeline_scale_l1_addrs,
        }
        for name, raw_addresses in raw_pipeline_addresses.items():
            if (
                not isinstance(raw_addresses, Sequence)
                or isinstance(raw_addresses, (str, bytes))
                or len(raw_addresses) != 2
            ):
                raise LFM2FrontendError(
                    "linear pipelined "
                    f"{name} workspace must provide exactly two L1 addresses"
                )
            addresses = tuple(raw_addresses)
            if any(
                not isinstance(address, int) or isinstance(address, bool)
                for address in addresses
            ):
                raise LFM2FrontendError(
                    f"linear pipelined {name} workspace addresses must be integers"
                )
            pipeline_addresses[name] = (int(addresses[0]), int(addresses[1]))
        if pipeline_addresses["weight"][0] == pipeline_addresses["weight"][1]:
            raise LFM2FrontendError(
                "linear pipelined weight workspace banks must be distinct"
            )
        if pipeline_addresses["partial"][0] == pipeline_addresses["partial"][1]:
            raise LFM2FrontendError(
                "linear pipelined partial workspace banks must be distinct"
            )
        if pipeline_addresses["scale"][0] == pipeline_addresses["scale"][1]:
            raise LFM2FrontendError(
                "linear pipelined scale workspace banks must be distinct"
            )

        # Every producer used by a dependency consumes one event ID in cmd128.
        # The first two segments of an event group do not need a bank-release
        # dependency; all later segments wait for the final reduction in the
        # matching bank.  Supplying a group size makes the builder append a
        # hardware EVENT_REARM barrier after each group, so the same IDs can
        # be reused by a long static program without CPU intervention.
        reduction_counts = [
            len(reduction_planner(segment))
            for segment in source_segments[:pipeline_segment_count]
        ]
        if any(count < 1 for count in reduction_counts):
            raise LFM2FrontendError("linear pipelined segment has no reductions")
        if pipeline_event_group_segments is None:
            pipeline_event_group_size = pipeline_segment_count
            pipeline_uses_event_rearm = False
        elif (
            not isinstance(pipeline_event_group_segments, int)
            or isinstance(pipeline_event_group_segments, bool)
            or pipeline_event_group_segments < 1
            or pipeline_event_group_segments > pipeline_segment_count
        ):
            raise LFM2FrontendError(
                "linear pipeline_event_group_segments must be within the "
                "pipelined segment range"
            )
        else:
            pipeline_event_group_size = pipeline_event_group_segments
            pipeline_uses_event_rearm = True

        def group_event_count(start: int, end: int) -> int:
            group_segments = end - start
            # Each Matrix consumes a weight-DMA Event.  In the conventional
            # order its first reduction also consumes a scale-DMA Event.  In
            # scale-preload mode the single DMA engine starts scale before
            # weight for each segment; Matrix waits for the latter, which
            # transitively proves the former has completed.  Every
            # non-final reduction is consumed by the next reduction; the
            # final reduction is consumed only when the same ping-pong bank
            # is reused inside this group.
            return (
                group_segments * (1 if pipeline_scale_preload else 2)
                + sum(reduction_counts[start:end])
                + max(0, group_segments - 2)
            )

        pipeline_event_count = max(
            group_event_count(start, min(start + pipeline_event_group_size,
                                         pipeline_segment_count))
            for start in range(0, pipeline_segment_count, pipeline_event_group_size)
        )
        if pipeline_event_count > npu_assembler.MAX_EVENT_ID + 1:
            raise LFM2FrontendError(
                "linear pipelined event group exceeds the cmd128 event-ID "
                "budget; reduce pipeline_event_group_segments"
            )
    else:
        if any(
            value is not None
            for value in (
                pipeline_weight_l1_addrs,
                pipeline_partial_l1_addrs,
                pipeline_scale_l1_addrs,
            )
        ):
            raise LFM2FrontendError(
                "linear pipeline workspace requires a nonzero pipeline_segment_count"
            )
        pipeline_event_count = 0
        pipeline_event_group_size = 0
        pipeline_uses_event_rearm = False

    workspace_ranges = [
        ("activation", activation_l1_addr, k),
        (
            "weight",
            weight_l1_addr,
            max(int(segment["weight_bytes"]) for segment in exported_segments),
        ),
        (
            "partial",
            partial_l1_addr,
            max(int(segment["partial_bytes"]) for segment in exported_segments),
        ),
        (
            "scale",
            scale_l1_addr,
            max(int(segment["scale_bytes"]) for segment in exported_segments),
        ),
        ("accumulator", accumulator_l1_addr, accumulator_elements * 4),
    ]
    if pipeline_enabled:
        max_weight_bytes = max(
            int(segment["weight_bytes"])
            for segment in exported_segments[:pipeline_segment_count]
        )
        max_partial_bytes = max(
            int(segment["partial_bytes"])
            for segment in exported_segments[:pipeline_segment_count]
        )
        max_scale_bytes = max(
            int(segment["scale_bytes"])
            for segment in exported_segments[:pipeline_segment_count]
        )
        for bank in range(2):
            workspace_ranges.extend(
                (
                    (
                        f"pipeline_weight_{bank}",
                        pipeline_addresses["weight"][bank],
                        max_weight_bytes,
                    ),
                    (
                        f"pipeline_partial_{bank}",
                        pipeline_addresses["partial"][bank],
                        max_partial_bytes,
                    ),
                    (
                        f"pipeline_scale_{bank}",
                        pipeline_addresses["scale"][bank],
                        max_scale_bytes,
                    ),
                )
            )
    for name, address, byte_count in workspace_ranges:
        if (
            not isinstance(address, int)
            or isinstance(address, bool)
            or address < 0
            or address % 16
        ):
            raise LFM2FrontendError(
                f"linear {name} L1 address must be a non-negative 16-byte "
                "aligned integer"
            )
        if byte_count < 1 or address > L1_BYTES - byte_count:
            raise LFM2FrontendError(
                f"linear {name} L1 range exceeds the {L1_BYTES}-byte L1"
            )
    sorted_ranges = sorted(workspace_ranges, key=lambda item: item[1])
    for left, right in zip(sorted_ranges, sorted_ranges[1:]):
        if left[1] + left[2] > right[1]:
            raise LFM2FrontendError(
                f"linear L1 ranges {left[0]!r} and {right[0]!r} overlap"
            )

    tensors = {
        "linear_b": {"addr": weight_l1_addr, "space": "l1", "dtype": b_dtype},
        "linear_b_bytes": {
            "addr": weight_l1_addr,
            "space": "l1",
            "dtype": "int8",
        },
        "linear_partial": {
            "addr": partial_l1_addr,
            "space": "l1",
            "dtype": "int32",
        },
        "linear_scale": {
            "addr": scale_l1_addr,
            "space": "l1",
            "dtype": "int32",
        },
        "linear_acc": {
            "addr": accumulator_l1_addr,
            "space": "l1",
            "dtype": "int32",
        },
    }
    if pipeline_enabled:
        for bank in range(2):
            tensors.update(
                {
                    f"linear_pipeline_b_{bank}": {
                        "addr": pipeline_addresses["weight"][bank],
                        "space": "l1",
                        "dtype": b_dtype,
                    },
                    f"linear_pipeline_b_bytes_{bank}": {
                        "addr": pipeline_addresses["weight"][bank],
                        "space": "l1",
                        "dtype": "int8",
                    },
                    f"linear_pipeline_partial_{bank}": {
                        "addr": pipeline_addresses["partial"][bank],
                        "space": "l1",
                        "dtype": "int32",
                    },
                    f"linear_pipeline_scale_{bank}": {
                        "addr": pipeline_addresses["scale"][bank],
                        "space": "l1",
                        "dtype": "int32",
                    },
                }
            )
    operations: list[dict[str, Any]] = []

    def append(
        engine: str,
        opcode: str,
        fields: dict[str, Any],
        *,
        ordered: bool = False,
        depends_on: Sequence[str] = (),
    ) -> str:
        index = len(operations)
        operation: dict[str, Any] = {
            "name": f"{tensor_name}.linear.{index}",
            "command_id": index % (npu_assembler.MAX_COMMAND_ID + 1),
            "engine": engine,
            "opcode": opcode,
            "fields": fields,
        }
        if ordered:
            operation["flags"] = {"ordered": True}
        if depends_on:
            operation["depends_on"] = list(depends_on)
        operations.append(operation)
        return str(operation["name"])

    append(
        "dma",
        "FILL",
        {
            "common": {"dst": "linear_acc", "dst_dtype": "int32"},
            "dma": {
                "shape": [accumulator_elements],
                "count": accumulator_elements,
                "fill_value": 0,
            },
        },
        ordered=True,
    )
    current_window = initial_weight_window
    pipeline_bank_release: list[str | None] = [None, None]
    pipeline_group_operation_start = len(operations)
    pipeline_group_segment_count = 0
    pipeline_rearm_command_count = 0

    def finalize_pipeline_event_group() -> None:
        """Assign stable IDs then free them through a sequencer barrier.

        The static-program sequencer drains older tasks before it admits an
        EVENT_REARM command.  Thus every dependent consumer in this group is
        terminal when its producer ID is rearmed, and the next group resolves
        the same numeric IDs in the next generation.  Direct CModel runners
        must mirror that admission boundary.
        """

        nonlocal pipeline_group_operation_start
        nonlocal pipeline_group_segment_count
        nonlocal pipeline_rearm_command_count
        if pipeline_group_segment_count == 0:
            return
        group_operations = operations[pipeline_group_operation_start:]
        group_names = {
            str(operation["name"]): operation for operation in group_operations
        }
        dependency_names: list[str] = []
        for operation in group_operations:
            for dependency in operation.get("depends_on", []):
                if dependency not in group_names:
                    raise AssertionError(
                        "pipelined event group has a cross-group dependency"
                    )
                if dependency not in dependency_names:
                    dependency_names.append(dependency)
        if len(dependency_names) > npu_assembler.MAX_EVENT_ID + 1:
            raise AssertionError("pipelined event group exceeded its validated budget")
        for event_id, dependency in enumerate(dependency_names):
            group_names[dependency]["signal_event"] = event_id
        for event_id in range(len(dependency_names)):
            rearm_name = append(
                "control",
                "EVENT_REARM",
                {"control": {}},
                ordered=True,
            )
            if rearm_name != operations[-1]["name"]:
                raise AssertionError("unexpected EVENT_REARM operation name")
            operations[-1]["signal_event"] = event_id
        pipeline_rearm_command_count += len(dependency_names)
        pipeline_group_operation_start = len(operations)
        pipeline_group_segment_count = 0
        pipeline_bank_release[:] = [None, None]

    for segment_index, (exported, source_segment) in enumerate(
        zip(exported_segments, source_segments)
    ):
        weight_window = int(exported["weight_window"])
        scale_window = int(exported["scale_window"])
        if weight_window != scale_window:
            raise LFM2FrontendError(
                f"linear tensor {tensor_name!r} has a cross-window segment"
            )
        segment_pipelined = segment_index < pipeline_segment_count
        if (
            pipeline_uses_event_rearm
            and pipeline_group_segment_count > 0
            and (
                not segment_pipelined
                or pipeline_group_segment_count >= pipeline_event_group_size
                or weight_window != current_window
            )
        ):
            finalize_pipeline_event_group()
        if weight_window != current_window:
            append(
                "control",
                "SET_WEIGHT_WINDOW",
                {"control": {"weight_window": weight_window}},
                ordered=True,
            )
            current_window = weight_window

        if segment_pipelined and segment_index > 0 and weight_window != int(
            exported_segments[segment_index - 1]["weight_window"]
        ):
            if not pipeline_uses_event_rearm:
                raise LFM2FrontendError(
                    "linear pipelined prefix crosses a weight-window transition"
                )
        pipeline_bank = segment_index % 2
        reuse_dependency: tuple[str, ...] = ()
        if segment_pipelined and pipeline_bank_release[pipeline_bank] is not None:
            reuse_dependency = (pipeline_bank_release[pipeline_bank],)
        if segment_pipelined:
            weight_tensor = f"linear_pipeline_b_{pipeline_bank}"
            weight_byte_tensor = f"linear_pipeline_b_bytes_{pipeline_bank}"
            partial_tensor = f"linear_pipeline_partial_{pipeline_bank}"
            scale_tensor = f"linear_pipeline_scale_{pipeline_bank}"
            selected_weight_l1_addr = pipeline_addresses["weight"][pipeline_bank]
            selected_partial_l1_addr = pipeline_addresses["partial"][pipeline_bank]
            selected_scale_l1_addr = pipeline_addresses["scale"][pipeline_bank]
        else:
            weight_tensor = "linear_b"
            weight_byte_tensor = "linear_b_bytes"
            partial_tensor = "linear_partial"
            scale_tensor = "linear_scale"
            selected_weight_l1_addr = weight_l1_addr
            selected_partial_l1_addr = partial_l1_addr
            selected_scale_l1_addr = scale_l1_addr

        weight_bytes = int(exported["weight_bytes"])
        scale_bytes = int(exported["scale_bytes"])
        global_weight = {
            "addr": int(exported["weight_window_byte_offset"]),
            "space": "ddr",
            "base_select": "weight",
            "dtype": "int8",
        }
        global_scale = {
            "addr": int(exported["scale_window_byte_offset"]),
            "space": "ddr",
            "base_select": "weight",
            "dtype": "int32",
        }
        def append_weight_load() -> str:
            return append(
                "dma",
                "COPY_1D",
                {
                    "common": {"src0": global_weight, "dst": weight_byte_tensor},
                    "dma": {"shape": [weight_bytes], "count": weight_bytes},
                },
                ordered=not segment_pipelined,
                depends_on=reuse_dependency,
            )

        def append_scale_load() -> str:
            return append(
                "dma",
                "COPY_1D",
                {
                    "common": {"src0": global_scale, "dst": scale_tensor},
                    "dma": {
                        "shape": [scale_bytes // 4],
                        "count": scale_bytes // 4,
                    },
                },
                ordered=not segment_pipelined,
                depends_on=reuse_dependency,
            )

        # The DMA scheduler selects the oldest ready task for its one
        # execution port.  Issuing scale before weight makes a Matrix wait on
        # weight an implicit completion dependency for scale as well.  This
        # is intentionally restricted to the two-bank dependency schedule;
        # ordered replay retains its historic byte-for-byte command order.
        if segment_pipelined and pipeline_scale_preload:
            scale_load = append_scale_load()
            weight_load = append_weight_load()
        else:
            weight_load = append_weight_load()
            scale_load = append_scale_load()
        matrix_fields = {
            "m": 1,
            "n": int(exported["n_length"]),
            "k": int(exported["k_length"]),
            "compact_a": True,
            "compact_c": True,
        }
        if quantization == "native_q4_0":
            matrix_fields["q4_block_partials"] = True
        else:
            matrix_fields["b_q6"] = True
        activation = {
            "addr": activation_l1_addr
            + int(exported["activation_byte_offset"]),
            "space": "l1",
            "dtype": "int8",
        }
        matrix = append(
            "matrix",
            "DIRECT_GEMM",
            {
                "common": {
                    "src0": activation,
                    "src1": weight_tensor,
                    "dst": partial_tensor,
                },
                "matrix": matrix_fields,
            },
            ordered=not segment_pipelined,
            depends_on=(weight_load,) if segment_pipelined else (),
        )
        final_reduction: str | None = None
        for reduction in reduction_planner(source_segment):
            relative_scale_offset = (
                int(reduction.scale_byte_offset)
                - int(source_segment.scale_byte_offset)
            )
            reduction_dependencies: tuple[str, ...]
            if segment_pipelined:
                if final_reduction is None:
                    reduction_dependencies = (
                        (matrix,)
                        if pipeline_scale_preload
                        else (matrix, scale_load)
                    )
                else:
                    reduction_dependencies = (final_reduction,)
            else:
                reduction_dependencies = ()
            final_reduction = append(
                "complex",
                "FP32_REDUCE_MAC",
                {
                    "common": {
                        "src0": {
                            "addr": selected_partial_l1_addr
                            + int(reduction.partial_byte_offset),
                            "space": "l1",
                            "dtype": "int32",
                        },
                        "src1": {
                            "addr": selected_scale_l1_addr + relative_scale_offset,
                            "space": "l1",
                            "dtype": "int32",
                        },
                        "dst": {
                            "addr": accumulator_l1_addr
                            + int(exported["n_start"]) * 4,
                            "space": "l1",
                            "dtype": "int32",
                        },
                    },
                    "complex": {
                        "rows": int(reduction.rows),
                        "length": int(exported["n_length"]),
                    },
                },
                ordered=not segment_pipelined,
                depends_on=reduction_dependencies,
            )
        if segment_pipelined:
            if final_reduction is None:
                raise AssertionError("pipelined linear segment has no reduction")
            pipeline_bank_release[pipeline_bank] = final_reduction
            pipeline_group_segment_count += 1
    if pipeline_uses_event_rearm:
        finalize_pipeline_event_group()
    if restore_weight_window and current_window != 0:
        append(
            "control",
            "SET_WEIGHT_WINDOW",
            {"control": {"weight_window": 0}},
            ordered=True,
        )

    return {
        "schema_version": 1,
        "target": {
            "command_format": npu_assembler.COMMAND_FORMAT,
            "relocatable_gaddr": True,
            "compiler_managed_command_id_reuse": True,
        },
        "tensors": tensors,
        "operations": operations,
        "metadata": {
            "artifact_kind": "native_linear_kernel_cmd128",
            "tensor": tensor_name,
            "shape_k_n": [k, n],
            "quantization": quantization,
            "activation_l1_addr": activation_l1_addr,
            "weight_l1_addr": weight_l1_addr,
            "partial_l1_addr": partial_l1_addr,
            "scale_l1_addr": scale_l1_addr,
            "accumulator_l1_addr": accumulator_l1_addr,
            "accumulator_elements": accumulator_elements,
            "activation_scale": float(linear.get("activation_scale", 1.0)),
            "scale_application": str(
                linear.get("scale_application", "unscaled_integer_activation")
            ),
            "initial_weight_window": initial_weight_window,
            "final_weight_window": 0 if restore_weight_window else current_window,
            "dependency_scheduled": pipeline_enabled,
            "pipeline_segment_count": pipeline_segment_count,
            "pipeline_bank_count": 2 if pipeline_enabled else 0,
            "pipeline_dependency_event_count": pipeline_event_count,
            "pipeline_event_group_segments": (
                pipeline_event_group_size if pipeline_uses_event_rearm else None
            ),
            "pipeline_scale_preload": pipeline_scale_preload,
            "pipeline_event_rearm_command_count": pipeline_rearm_command_count,
            "pipeline_workspace": (
                {
                    "weight_l1_addrs": list(pipeline_addresses["weight"]),
                    "partial_l1_addrs": list(pipeline_addresses["partial"]),
                    "scale_l1_addrs": list(pipeline_addresses["scale"]),
                    "reuse_dependency": "final_reduction_of_two_segments_prior",
                    "scale_preload": pipeline_scale_preload,
                }
                if pipeline_enabled
                else None
            ),
        },
    }


def _linear_tensor_use_order(plan: Mapping[str, Any]) -> list[str]:
    layers = plan.get("layers")
    final_operations = plan.get("final_operations")
    if not isinstance(layers, Sequence) or isinstance(layers, (str, bytes)):
        raise LFM2FrontendError("export plan has no layer topology")
    if not isinstance(final_operations, Sequence) or isinstance(
        final_operations, (str, bytes)
    ):
        raise LFM2FrontendError("export plan has no final operation topology")
    order: list[str] = []
    for layer in layers:
        if not isinstance(layer, Mapping):
            raise LFM2FrontendError("export plan layer must be an object")
        operations = layer.get("operations")
        if not isinstance(operations, Sequence) or isinstance(
            operations, (str, bytes)
        ):
            raise LFM2FrontendError("export plan layer has no operations")
        for operation in operations:
            if not isinstance(operation, Mapping):
                raise LFM2FrontendError("export plan operation must be an object")
            if operation.get("operator") not in (
                "NativeQ4Linear",
                "NativeQ6Linear",
            ):
                continue
            weights = operation.get("weights")
            if not isinstance(weights, list) or len(weights) != 1:
                raise LFM2FrontendError(
                    "native linear operation must bind exactly one weight"
                )
            order.append(str(weights[0]))
    for operation in final_operations:
        if not isinstance(operation, Mapping):
            raise LFM2FrontendError("final operation must be an object")
        if operation.get("operator") not in (
            "NativeQ4Linear",
            "NativeQ6Linear",
        ):
            continue
        weights = operation.get("weights")
        if not isinstance(weights, list) or len(weights) != 1:
            raise LFM2FrontendError(
                "native final linear operation must bind exactly one weight"
            )
        order.append(str(weights[0]))
    return order


def build_linear_backbone_kernel_document(
    plan: Mapping[str, Any],
    *,
    activation_l1_addr: int = LINEAR_A_L1,
    weight_l1_addr: int = LINEAR_B_L1,
    partial_l1_addr: int = LINEAR_PARTIAL_L1,
    scale_l1_addr: int = LINEAR_SCALE_L1,
    accumulator_l1_addr: int = LINEAR_ACC_L1,
) -> dict[str, Any]:
    """Concatenate every real LFM linear schedule into one cmd128 stream.

    This is a structural whole-program milestone.  It proves command-count,
    command-ID reuse and window traversal for all model linears, while the
    metadata deliberately prevents treating the stream as a complete token:
    producer operators must still populate the shared activation buffer and
    consume each accumulator before the following linear clears it.
    """

    tensor_names = _linear_tensor_use_order(plan)
    if not tensor_names:
        raise LFM2FrontendError("export plan contains no native linear operations")
    operations: list[dict[str, Any]] = []
    current_window = 0

    def materialize(value: Any, tensors: Mapping[str, Any]) -> Any:
        if isinstance(value, str) and value in tensors:
            return dict(tensors[value])
        if isinstance(value, dict):
            return {key: materialize(item, tensors) for key, item in value.items()}
        if isinstance(value, list):
            return [materialize(item, tensors) for item in value]
        return value

    for tensor_name in tensor_names:
        document = build_native_linear_kernel_document(
            plan,
            tensor_name,
            initial_weight_window=current_window,
            restore_weight_window=False,
            activation_l1_addr=activation_l1_addr,
            weight_l1_addr=weight_l1_addr,
            partial_l1_addr=partial_l1_addr,
            scale_l1_addr=scale_l1_addr,
            accumulator_l1_addr=accumulator_l1_addr,
        )
        tensors = document["tensors"]
        for source_operation in document["operations"]:
            operation = materialize(source_operation, tensors)
            operation["command_id"] = len(operations) % (
                npu_assembler.MAX_COMMAND_ID + 1
            )
            operations.append(operation)
        current_window = int(document["metadata"]["final_weight_window"])
    if current_window != 0:
        operations.append(
            {
                "name": "lfm2.linear_backbone.restore_weight_window",
                "command_id": len(operations)
                % (npu_assembler.MAX_COMMAND_ID + 1),
                "engine": "control",
                "opcode": "SET_WEIGHT_WINDOW",
                "fields": {"control": {"weight_window": 0}},
            }
        )
    return {
        "schema_version": 1,
        "target": {
            "command_format": npu_assembler.COMMAND_FORMAT,
            "relocatable_gaddr": True,
            "compiler_managed_command_id_reuse": True,
        },
        "tensors": {},
        "operations": operations,
        "metadata": {
            "artifact_kind": "lfm2_linear_backbone_cmd128",
            "linear_invocations": len(tensor_names),
            "linear_tensors": tensor_names,
            "command_count": len(operations),
            "initial_weight_window": 0,
            "final_weight_window": 0,
            "single_sequencer_launch_compatible": True,
            "whole_token_executable": False,
            "missing_contract": (
                "activation producers, accumulator consumers and non-linear "
                "operators are not yet inserted"
            ),
        },
    }


def write_linear_backbone_image(
    plan: dict[str, Any], output: str | Path
) -> dict[str, Any]:
    """Assemble and persist the single-launch real-linear command stream."""

    document = build_linear_backbone_kernel_document(plan)
    operations, image = npu_assembler.compile_document(document)
    destination = Path(output)
    temporary = destination.with_name(destination.name + ".tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        temporary.write_bytes(image)
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    window_commands = sum(
        operation.engine == "control" and operation.engine_opcode == 0x05
        for operation in operations
    )
    artifact = {
        "format": "lfm2_linear_backbone_cmd128_v1",
        "file": destination.name,
        "commands": len(operations),
        "bytes": len(image),
        "sha256": hashlib.sha256(image).hexdigest(),
        "linear_invocations": int(document["metadata"]["linear_invocations"]),
        "weight_window_commands": window_commands,
        "single_sequencer_launch_compatible": True,
        "whole_token_executable": False,
        "runtime_cpu_copy_required": False,
    }
    plan["linear_backbone_artifact"] = artifact
    plan["capability_gates"]["linear_backbone_program_emitted"] = True
    return artifact



def build_native_q6_embedding_kernel_document(
    plan: Mapping[str, Any],
    *,
    quantize_output: bool = False,
) -> dict[str, Any]:
    """Lower the tied native-Q6 embedding lookup to executable cmd128 IR.

    Runtime software writes only one UINT32 token ID at ``EMBED_INDEX_L1``.
    GATHER_ND selects the complete fixed-size record from the compiler-created
    input-region image. DMA performs signed INT8-to-INT32 expansion and the
    shared Complex FP32_MAC pipelines apply the native subgroup scales.
    """

    embedding = plan.get("embedding_lookup")
    if not isinstance(embedding, Mapping):
        raise LFM2FrontendError("export plan has no native Q6 embedding lookup")
    hidden = int(embedding["hidden"])
    if hidden <= 0 or hidden % 16 or hidden > 4096:
        raise LFM2FrontendError(
            "native Q6 embedding hidden size must be divisible by 16 and <= 4096"
        )
    row_bytes = int(embedding["record_bytes"])
    scale_offset = int(embedding["scale_byte_offset"])
    scale_groups = hidden // 16
    if row_bytes > 4096 or scale_offset != hidden:
        raise LFM2FrontendError("native Q6 embedding record does not fit GATHER_ND")

    tensors = {
        "embedding_index": {
            "addr": EMBED_INDEX_L1,
            "space": "l1",
            "dtype": "int32",
        },
        "embedding_record": {
            "addr": EMBED_RECORD_L1,
            "space": "l1",
            "dtype": "int8",
        },
        "embedding_codes_i32": {
            "addr": EMBED_CODE_I32_L1,
            "space": "l1",
            "dtype": "int32",
        },
        "embedding_ones": {
            "addr": EMBED_ONES_L1,
            "space": "l1",
            "dtype": "int32",
        },
        "embedding_output": {
            "addr": EMBED_OUTPUT_L1,
            "space": "l1",
            "dtype": "int32",
        },
    }
    embedding_parameter: Mapping[str, Any] | None = None
    if quantize_output:
        parameters = plan.get("rmsnorm_static_parameters")
        if not isinstance(parameters, Mapping):
            raise LFM2FrontendError(
                "quantized embedding output requires calibrated static parameters"
            )
        candidate = parameters["entries"].get("layer_0_mixer_norm")
        if not isinstance(candidate, Mapping) or "embedding_requant_window_byte_offset" not in candidate:
            raise LFM2FrontendError(
                "quantized embedding output has no static parameter allocation"
            )
        if int(candidate["weight_window"]) != 0:
            raise LFM2FrontendError(
                "embedding requantization parameters must reside in weight window zero"
            )
        embedding_parameter = candidate
        tensors.update(
            {
                "embedding_int8": {
                    "addr": EMBED_INT8_L1,
                    "space": "l1",
                    "dtype": "int8",
                },
                "embedding_requant_params": {
                    "addr": EMBED_REQUANT_PARAMS_L1,
                    "space": "l1",
                    "dtype": "int32",
                },
            }
        )
    operations: list[dict[str, Any]] = []

    def append(engine: str, opcode: str, fields: dict[str, Any]) -> None:
        index = len(operations)
        operations.append(
            {
                "name": f"token_embd.weight.embedding.{index}",
                "command_id": index,
                "engine": engine,
                "opcode": opcode,
                "fields": fields,
                "flags": {"ordered": True},
            }
        )

    append(
        "dma",
        "GATHER_ND",
        {
            "common": {
                "src0": {
                    "addr": 0,
                    "space": "ddr",
                    "base_select": "input",
                    "dtype": "int8",
                },
                "aux0": "embedding_index",
                "dst": "embedding_record",
            },
            "dma": {"block_count": 1, "block_bytes": row_bytes},
        },
    )
    append(
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": "embedding_record",
                "dst": "embedding_codes_i32",
            },
            "dma": {"shape": [hidden], "count": hidden},
        },
    )
    append(
        "dma",
        "FILL",
        {
            "common": {"dst": "embedding_ones", "dst_dtype": "int32"},
            "dma": {"shape": [16], "count": 16, "fill_value": 0x3F800000},
        },
    )
    append(
        "dma",
        "FILL",
        {
            "common": {"dst": "embedding_output", "dst_dtype": "int32"},
            "dma": {"shape": [hidden], "count": hidden, "fill_value": 0},
        },
    )
    for group_start in range(0, scale_groups, 32):
        rows = min(32, scale_groups - group_start)
        element_start = group_start * 16
        append(
            "complex",
            "FP32_MAC",
            {
                "common": {
                    "src0": {
                        "addr": EMBED_CODE_I32_L1 + element_start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "src1": "embedding_ones",
                    "src2": {
                        "addr": (
                            EMBED_RECORD_L1
                            + scale_offset
                            + group_start * 16
                        ),
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "dst": {
                        "addr": EMBED_OUTPUT_L1 + element_start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                },
                "complex": {
                    "rows": rows,
                    "length": 16,
                    "src0_i32": True,
                    "src1_broadcast": "feature",
                },
            },
        )

    if embedding_parameter is not None:
        append(
            "dma",
            "COPY_1D",
            {
                "common": {
                    "src0": {
                        "addr": int(
                            embedding_parameter[
                                "embedding_requant_window_byte_offset"
                            ]
                        ),
                        "space": "ddr",
                        "base_select": "weight",
                        "dtype": "int32",
                    },
                    "dst": "embedding_requant_params",
                },
                "dma": {"shape": [16], "count": 16},
            },
        )
        for start in range(0, hidden, 256):
            length = min(256, hidden - start)
            append(
                "complex",
                "FP32_REQUANTIZE",
                {
                    "common": {
                        "src0": {
                            "addr": EMBED_OUTPUT_L1 + start * 4,
                            "space": "l1",
                            "dtype": "int32",
                        },
                        "dst": {
                            "addr": EMBED_INT8_L1 + start,
                            "space": "l1",
                            "dtype": "int8",
                        },
                        "quant_params": "embedding_requant_params",
                    },
                    "complex": {"rows": 1, "length": length},
                },
            )

    return {
        "schema_version": 1,
        "target": {
            "command_format": npu_assembler.COMMAND_FORMAT,
            "relocatable_gaddr": True,
            "compiler_managed_command_id_reuse": True,
        },
        "tensors": tensors,
        "operations": operations,
        "metadata": {
            "artifact_kind": "native_q6_embedding_kernel_cmd128",
            "tensor": str(embedding["tensor"]),
            "token_id_l1_addr": EMBED_INDEX_L1,
            "output_l1_addr": EMBED_OUTPUT_L1,
            "output_elements": hidden,
            "quantized_output": bool(quantize_output),
            "quantized_output_l1_addr": (
                EMBED_INT8_L1 if quantize_output else None
            ),
            "record_bytes": row_bytes,
            "runtime_cpu_bytes_per_token": 4,
            "runtime_cpu_vector_math": False,
        },
    }


def build_embedding_first_norm_kernel_document(
    plan: Mapping[str, Any],
) -> dict[str, Any]:
    """Connect native Q6 embedding, INT8 conversion and layer-0 RMSNorm."""

    document = build_native_q6_embedding_kernel_document(
        plan, quantize_output=True
    )
    parameters = plan.get("rmsnorm_static_parameters")
    if not isinstance(parameters, Mapping):
        raise LFM2FrontendError("first Norm program requires static parameters")
    entry = parameters["entries"].get("layer_0_mixer_norm")
    if not isinstance(entry, Mapping) or int(entry["weight_window"]) != 0:
        raise LFM2FrontendError(
            "first Norm static parameters must reside in weight window zero"
        )
    gamma_bytes = int(entry["gamma_codes_bytes"])
    if (
        gamma_bytes != int(plan["model"]["hidden"])
        or int(entry["qnorm_global_byte_offset"])
        != int(entry["gamma_codes_global_byte_offset"]) + gamma_bytes
    ):
        raise LFM2FrontendError("first Norm static parameter layout is not contiguous")
    tensors = document["tensors"]
    tensors.update(
        {
            "first_norm_gamma": {
                "addr": FIRST_NORM_GAMMA_L1,
                "space": "l1",
                "dtype": "int8",
            },
            "first_norm_params": {
                "addr": FIRST_NORM_PARAMS_L1,
                "space": "l1",
                "dtype": "int32",
            },
            "first_norm_output": {
                "addr": FIRST_NORM_OUTPUT_L1,
                "space": "l1",
                "dtype": "int8",
            },
        }
    )
    operations = document["operations"]

    def append(engine: str, opcode: str, fields: dict[str, Any]) -> None:
        index = len(operations)
        operations.append(
            {
                "name": f"embedding_first_norm.{index}",
                "command_id": index,
                "engine": engine,
                "opcode": opcode,
                "fields": fields,
                "flags": {"ordered": True},
            }
        )

    append(
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": {
                    "addr": int(entry["gamma_codes_window_byte_offset"]),
                    "space": "ddr",
                    "base_select": "weight",
                    "dtype": "int8",
                },
                "dst": "first_norm_gamma",
            },
            "dma": {"shape": [gamma_bytes + 64], "count": gamma_bytes + 64},
        },
    )
    phases = [
        "reduce0_partial",
        "reduce0_partial",
        "reduce0_partial",
        "reduce0_final",
        "output_partial",
        "output_partial",
        "output_partial",
        "output_final",
    ]
    for phase_index, slice_role in enumerate(phases):
        start = (phase_index % 4) * 256
        append(
            "complex",
            "NORM",
            {
                "common": {
                    "src0": {
                        "addr": EMBED_INT8_L1 + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "src1": {
                        "addr": FIRST_NORM_GAMMA_L1 + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "dst": {
                        "addr": FIRST_NORM_OUTPUT_L1 + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "quant_params": "first_norm_params",
                },
                "complex": {
                    "rows": 1,
                    "length": 256,
                    "function": "rmsnorm",
                    "slice_role": slice_role,
                },
            },
        )
    document["metadata"] = {
        "artifact_kind": "lfm2_embedding_first_norm_cmd128",
        "token_id_l1_addr": EMBED_INDEX_L1,
        "output_l1_addr": FIRST_NORM_OUTPUT_L1,
        "output_elements": gamma_bytes,
        "output_dtype": "int8",
        "command_count": len(operations),
        "runtime_cpu_bytes_per_token": 4,
        "runtime_cpu_vector_math": False,
        "weight_window": 0,
    }
    return document


def build_embedding_first_shortconv_in_proj_kernel_document(
    plan: Mapping[str, Any],
    *,
    weight_l1_addr: int = LINEAR_B_L1,
    partial_l1_addr: int = LINEAR_PARTIAL_L1,
    scale_l1_addr: int = LINEAR_SCALE_L1,
    accumulator_l1_addr: int = LINEAR_ACC_L1,
) -> dict[str, Any]:
    """Connect token lookup through the first real ShortConv projection.

    The producer and consumer share the compiler-selected
    ``FIRST_NORM_OUTPUT_L1`` allocation.  Runtime software therefore writes
    only the scalar token ID; it never reads, requantizes, or copies the
    1,024-element activation between the Complex and Matrix engines.
    """

    tensor_name = "blk.0.shortconv.in_proj.weight"
    calibration = plan.get("calibration")
    linear_plans = plan.get("linear_plans")
    if not isinstance(calibration, Mapping) or not isinstance(
        linear_plans, Mapping
    ):
        raise LFM2FrontendError(
            "first ShortConv projection requires a calibrated linear plan"
        )
    activation_scales = calibration.get("activation_scales")
    linear = linear_plans.get(tensor_name)
    if not isinstance(activation_scales, Mapping) or not isinstance(
        linear, Mapping
    ):
        raise LFM2FrontendError(
            "first ShortConv projection has no bound producer scale"
        )
    producer_scale = _binary32_scale(
        activation_scales.get("layer_0_mixer_norm"),
        "activation_scales.layer_0_mixer_norm",
    )
    consumer_scale = _binary32_scale(
        linear.get("activation_scale"),
        f"linear_input_scales.{tensor_name}",
    )
    if producer_scale != consumer_scale:
        raise LFM2FrontendError(
            "first ShortConv projection input scale does not match the "
            "layer-0 mixer Norm output scale"
        )

    document = build_embedding_first_norm_kernel_document(plan)
    linear_document = build_native_linear_kernel_document(
        plan,
        tensor_name,
        activation_l1_addr=FIRST_NORM_OUTPUT_L1,
        weight_l1_addr=weight_l1_addr,
        partial_l1_addr=partial_l1_addr,
        scale_l1_addr=scale_l1_addr,
        accumulator_l1_addr=accumulator_l1_addr,
    )
    collisions = set(document["tensors"]) & set(linear_document["tensors"])
    if collisions:
        raise AssertionError(
            "composed first-layer program has duplicate tensors: "
            + ", ".join(sorted(collisions))
        )
    document["tensors"].update(linear_document["tensors"])
    document["operations"].extend(linear_document["operations"])
    for index, operation in enumerate(document["operations"]):
        operation["command_id"] = index % (npu_assembler.MAX_COMMAND_ID + 1)

    document["metadata"] = {
        "artifact_kind": "lfm2_embedding_first_shortconv_in_proj_cmd128",
        "token_id_l1_addr": EMBED_INDEX_L1,
        "norm_output_l1_addr": FIRST_NORM_OUTPUT_L1,
        "output_l1_addr": accumulator_l1_addr,
        "output_elements": int(linear["shape_k_n"][1]),
        "output_dtype": "fp32_bits",
        "command_count": len(document["operations"]),
        "runtime_cpu_bytes_per_token": 4,
        "runtime_cpu_vector_math": False,
        "intermediate_cpu_copy_bytes": 0,
        "producer_scale": producer_scale,
        "consumer_scale": consumer_scale,
        "weight_window": int(linear_document["metadata"]["final_weight_window"]),
        "whole_token_executable": False,
    }
    return document


def write_embedding_first_shortconv_in_proj_image(
    plan: dict[str, Any], output: str | Path
) -> dict[str, Any]:
    """Persist the first connected LFM2 entry chain as cmd128."""

    document = build_embedding_first_shortconv_in_proj_kernel_document(plan)
    operations, image = npu_assembler.compile_document(document)
    destination = Path(output)
    temporary = destination.with_name(destination.name + ".tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        temporary.write_bytes(image)
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    artifact = {
        "format": "lfm2_embedding_first_shortconv_in_proj_cmd128_v1",
        "file": destination.name,
        "commands": len(operations),
        "bytes": len(image),
        "sha256": hashlib.sha256(image).hexdigest(),
        "runtime_cpu_bytes_per_token": 4,
        "intermediate_cpu_copy_bytes": 0,
        "runtime_cpu_vector_math": False,
        "whole_token_executable": False,
    }
    plan["first_layer_entry_artifact"] = artifact
    plan["capability_gates"]["first_layer_entry_program_emitted"] = True
    return artifact


def build_real_shortconv_core_description(
    source: str | Path,
    plan: Mapping[str, Any],
    layer_index: int,
    *,
    input_gate_accumulator_scale: float = 1.0,
    conv_output_scale: float = 1.0,
    gated_accumulator_scale: float = 0.5,
    output_scale: float = 1.0,
) -> dict[str, Any]:
    """Build a model-specific Relax description for one ShortConv core.

    GGUF stores the three taps adjacent for every channel.  The existing
    ``FP32_REDUCE_MAC`` path consumes four 256-channel tiles with three
    contiguous history rows per tile, so this function performs the required
    transpose at compile time.  Runtime software never rearranges weights.
    """

    for name, value in (
        ("input_gate_accumulator_scale", input_gate_accumulator_scale),
        ("conv_output_scale", conv_output_scale),
        ("gated_accumulator_scale", gated_accumulator_scale),
        ("output_scale", output_scale),
    ):
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise LFM2FrontendError(f"{name} must be positive and finite")
    layers = plan.get("layers")
    if not isinstance(layers, Sequence) or isinstance(layers, (str, bytes)):
        raise LFM2FrontendError("export plan has no layer topology")
    if not isinstance(layer_index, int) or isinstance(layer_index, bool):
        raise LFM2FrontendError("ShortConv layer index must be an integer")
    if layer_index < 0 or layer_index >= len(layers):
        raise LFM2FrontendError("ShortConv layer index is outside the model")
    layer = layers[layer_index]
    if not isinstance(layer, Mapping) or layer.get("kind") != "shortconv":
        raise LFM2FrontendError(f"layer {layer_index} is not a ShortConv layer")

    hidden = int(plan["model"]["hidden"])
    tile_width = 256
    if hidden % tile_width:
        raise LFM2FrontendError(
            "ShortConv hidden size must divide into 256-wide tiles"
        )
    tiles = hidden // tile_width
    tensor_name = f"blk.{layer_index}.shortconv.conv.weight"
    model = lfm2_gguf.read_gguf(source)
    tensor = model.tensor(tensor_name)
    if tensor.ggml_type != lfm2_gguf.GGML_TYPE_F32 or tensor.dimensions != (
        SHORTCONV_STATE_ROWS,
        hidden,
    ):
        raise LFM2FrontendError(
            f"ShortConv tensor {tensor_name!r} must be F32[3,{hidden}]"
        )
    raw = lfm2_gguf.read_tensor_bytes(source, model, tensor_name)
    source_words = struct.unpack(f"<{tensor.element_count}I", raw)
    reordered_words: list[int] = []
    for tile in range(tiles):
        for tap in range(SHORTCONV_STATE_ROWS):
            for column in range(tile_width):
                channel = tile * tile_width + column
                word = source_words[channel * SHORTCONV_STATE_ROWS + tap]
                value = struct.unpack("<f", struct.pack("<I", word))[0]
                scaled = value * float(input_gate_accumulator_scale)
                if not math.isfinite(scaled):
                    raise LFM2FrontendError(
                        "scaled ShortConv coefficient is not finite"
                    )
                scaled_word = struct.unpack("<i", struct.pack("<f", scaled))[0]
                reordered_words.append(
                    scaled_word
                )

    def tensor_spec(name: str, shape: list[int], dtype: str) -> dict[str, Any]:
        return {"name": name, "shape": shape, "dtype": dtype}

    tiled = [tiles, tile_width]
    state_shape = [tiles, SHORTCONV_STATE_ROWS, tile_width]
    return {
        "schema_version": 1,
        "attrs": {
            "Codegen": "transformer_npu",
            "global_symbol": f"lfm2_shortconv_layer_{layer_index}_core",
        },
        "inputs": [
            tensor_spec("state", state_shape, "int32"),
            tensor_spec("b_gate", tiled, "int8"),
            tensor_spec("c_gate", tiled, "int8"),
            tensor_spec("x_gate", tiled, "int8"),
        ],
        "constants": [
            {
                **tensor_spec("conv_scales", state_shape, "int32"),
                "data": reordered_words,
            }
        ],
        "nodes": [
            {
                "name": "input_gate_mul",
                "op": "relax.multiply",
                "inputs": ["b_gate", "x_gate"],
                "outputs": [tensor_spec("new_values", tiled, "int32")],
            },
            {
                "name": "update_state",
                "op": "transformer_npu.shortconv_state_update",
                "inputs": ["state", "new_values"],
                "outputs": [tensor_spec("next_state", state_shape, "int32")],
            },
            {
                "name": "depthwise_conv",
                "op": "transformer_npu.fp32_reduce_mac",
                "inputs": ["next_state", "conv_scales"],
                "outputs": [tensor_spec("conv_fp32", tiled, "int32")],
            },
            {
                "name": "quantize_conv",
                "op": "transformer_npu.fp32_requantize",
                "inputs": ["conv_fp32"],
                "outputs": [tensor_spec("conv_int8", tiled, "int8")],
                "attrs": {
                    "output_scale": float(conv_output_scale),
                    "output_zero_point": 0,
                },
            },
            {
                "name": "output_gate_mul",
                "op": "relax.multiply",
                "inputs": ["c_gate", "conv_int8"],
                "outputs": [tensor_spec("gated_output", tiled, "int32")],
            },
            {
                "name": "quantize_output",
                "op": "transformer_npu.requantize",
                "inputs": ["gated_output"],
                "outputs": [tensor_spec("output_int8", tiled, "int8")],
                "attrs": {
                    "accumulator_scale": float(gated_accumulator_scale),
                    "output_scale": float(output_scale),
                    "output_zero_point": 0,
                },
            },
        ],
        "outputs": ["next_state", "conv_fp32", "output_int8"],
        "metadata": {
            "source_tensor": tensor_name,
            "source_layout": "channel_major_three_adjacent_taps",
            "npu_layout": "tile_history_row_channel",
            "runtime_weight_reorder": False,
            "input_gate_accumulator_scale": float(
                input_gate_accumulator_scale
            ),
        },
    }


def _relocate_l1_value(value: Any, delta: int) -> Any:
    if isinstance(value, dict):
        result = {
            key: _relocate_l1_value(item, delta) for key, item in value.items()
        }
        if result.get("space") == "l1" and isinstance(result.get("addr"), int):
            result["addr"] += delta
        return result
    if isinstance(value, list):
        return [_relocate_l1_value(item, delta) for item in value]
    return value


def build_embedding_first_shortconv_core_kernel_document(
    plan: Mapping[str, Any],
    *,
    core_l1_base: int = FIRST_SHORTCONV_CORE_L1,
    requant_params_l1_addr: int = FIRST_SHORTCONV_REQUANT_PARAMS_L1,
) -> dict[str, Any]:
    """Connect the first projection to a persistent, entirely NPU ShortConv."""

    static_parameters = plan.get("shortconv_static_parameters")
    if not isinstance(static_parameters, Mapping):
        raise LFM2FrontendError(
            "first ShortConv core requires static calibrated parameters"
        )
    entry = static_parameters["entries"].get("0")
    if not isinstance(entry, Mapping) or int(entry["weight_window"]) != 0:
        raise LFM2FrontendError(
            "first ShortConv parameters must reside in weight window zero"
        )
    description = build_real_shortconv_core_description(
        str(plan["model"]["source"]),
        plan,
        0,
        input_gate_accumulator_scale=float(
            entry["input_gate_accumulator_scale"]
        ),
        conv_output_scale=float(entry["conv_output_scale"]),
        gated_accumulator_scale=float(
            entry["output_gate_accumulator_scale"]
        ),
        output_scale=float(entry["output_scale"]),
    )
    core = tvm_relax_backend.compile_relax_function(
        description,
        npu_model_compiler.TargetConfig(),
        source_name="lfm2_layer0_shortconv_core.json",
    )
    original_base = int(core.runtime["l1_base"])
    if (
        not isinstance(core_l1_base, int)
        or isinstance(core_l1_base, bool)
        or core_l1_base % 256
        or core_l1_base < 0
    ):
        raise LFM2FrontendError(
            "first ShortConv core L1 base must be 256-byte aligned"
        )
    delta = core_l1_base - original_base
    relocated_end = int(core.runtime["l1_allocation_end"]) + delta
    if delta < 0 or relocated_end > L1_BYTES:
        raise LFM2FrontendError("first ShortConv core exceeds L1 capacity")
    if (
        not isinstance(requant_params_l1_addr, int)
        or isinstance(requant_params_l1_addr, bool)
        or requant_params_l1_addr % 16
        or requant_params_l1_addr < 0
        or requant_params_l1_addr + 64 > core_l1_base
    ):
        raise LFM2FrontendError(
            "first ShortConv requant parameter address overlaps its core"
        )

    document = build_embedding_first_shortconv_in_proj_kernel_document(plan)
    core_tensors = copy.deepcopy(core.low_ir["tensors"])
    for tensor in core_tensors.values():
        tensor["addr"] = int(tensor["addr"]) + delta
    collisions = set(document["tensors"]) & set(core_tensors)
    if collisions:
        raise AssertionError(
            "composed ShortConv core has duplicate tensors: "
            + ", ".join(sorted(collisions))
        )
    document["tensors"].update(core_tensors)
    document["tensors"]["first_shortconv_in_proj_requant_params"] = {
        "addr": requant_params_l1_addr,
        "space": "l1",
        "dtype": "int32",
    }
    operations = document["operations"]

    def append(engine: str, opcode: str, fields: dict[str, Any]) -> None:
        operations.append(
            {
                "name": f"layer0.shortconv_link.{len(operations)}",
                "command_id": 0,
                "engine": engine,
                "opcode": opcode,
                "fields": fields,
                "flags": {"ordered": True},
            }
        )

    append(
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": {
                    "addr": int(entry["in_proj_requant_window_byte_offset"]),
                    "space": "ddr",
                    "base_select": "weight",
                    "dtype": "int32",
                },
                "dst": "first_shortconv_in_proj_requant_params",
            },
            "dma": {"shape": [16], "count": 16},
        },
    )
    gate_names = ("b_gate", "c_gate", "x_gate")
    for gate_index, gate_name in enumerate(gate_names):
        destination = int(core_tensors[gate_name]["addr"])
        for tile in range(4):
            append(
                "complex",
                "FP32_REQUANTIZE",
                {
                    "common": {
                        "src0": {
                            "addr": LINEAR_ACC_L1
                            + gate_index * 1024 * 4
                            + tile * 256 * 4,
                            "space": "l1",
                            "dtype": "int32",
                        },
                        "dst": {
                            "addr": destination + tile * 256,
                            "space": "l1",
                            "dtype": "int8",
                        },
                        "quant_params": "first_shortconv_in_proj_requant_params",
                    },
                    "complex": {"rows": 1, "length": 256},
                },
            )

    constant_offsets = {
        "conv_scales": int(entry["conv_window_byte_offset"]),
        "__qfp32_requant_params_0": int(
            entry["conv_requant_window_byte_offset"]
        ),
        "__qrequant_params_1": int(
            entry["output_requant_window_byte_offset"]
        ),
    }
    for source_operation in core.low_ir["operations"]:
        name = str(source_operation["name"])
        if name.startswith("__load_input_") or name.startswith("__store_output_"):
            continue
        operation = _relocate_l1_value(copy.deepcopy(source_operation), delta)
        operation["name"] = f"layer0.shortconv_core.{name}"
        operation.pop("wait_events", None)
        operation.pop("signal_event", None)
        operation["flags"] = {"ordered": True}
        if name.startswith("__load_constant_"):
            constant_name = str(operation.get("planning", {}).get("constant_name"))
            if constant_name not in constant_offsets:
                raise LFM2FrontendError(
                    f"unmapped first ShortConv constant {constant_name!r}"
                )
            operation["fields"]["common"]["src0"]["addr"] = (
                constant_offsets[constant_name]
            )
            operation["fields"]["common"]["src0"]["base_select"] = "weight"
        operations.append(operation)

    state_addr = int(core_tensors["state"]["addr"])
    next_state_addr = int(core_tensors["next_state"]["addr"])
    append(
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": {
                    "addr": next_state_addr,
                    "space": "l1",
                    "dtype": "int32",
                },
                "dst": {
                    "addr": state_addr,
                    "space": "l1",
                    "dtype": "int32",
                },
            },
            "dma": {"shape": [3 * 1024], "count": 3 * 1024},
        },
    )
    for index, operation in enumerate(operations):
        operation["command_id"] = index % (npu_assembler.MAX_COMMAND_ID + 1)

    document["metadata"] = {
        "artifact_kind": "lfm2_embedding_first_shortconv_core_cmd128",
        "token_id_l1_addr": EMBED_INDEX_L1,
        "in_proj_output_l1_addr": LINEAR_ACC_L1,
        "shortconv_output_l1_addr": int(core_tensors["output_int8"]["addr"]),
        "shortconv_state_l1_addr": state_addr,
        "shortconv_state_bytes": 3 * 1024 * 4,
        "shortconv_l1_allocation_end": relocated_end,
        "shortconv_state_initialization": "zero_once_before_first_token",
        "shortconv_state_persistence": "l1_across_run_token_calls",
        "command_count": len(operations),
        "runtime_cpu_bytes_per_token": 4,
        "intermediate_cpu_copy_bytes": 0,
        "runtime_cpu_vector_math": False,
        "weight_window": 0,
        "whole_token_executable": False,
    }
    return document


def write_embedding_first_shortconv_core_image(
    plan: dict[str, Any], output: str | Path
) -> dict[str, Any]:
    """Persist token lookup through the first stateful ShortConv core."""

    document = build_embedding_first_shortconv_core_kernel_document(plan)
    operations, image = npu_assembler.compile_document(document)
    destination = Path(output)
    temporary = destination.with_name(destination.name + ".tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        temporary.write_bytes(image)
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    metadata = document["metadata"]
    artifact = {
        "format": "lfm2_embedding_first_shortconv_core_cmd128_v1",
        "file": destination.name,
        "commands": len(operations),
        "bytes": len(image),
        "sha256": hashlib.sha256(image).hexdigest(),
        "runtime_cpu_bytes_per_token": int(
            metadata["runtime_cpu_bytes_per_token"]
        ),
        "intermediate_cpu_copy_bytes": int(
            metadata["intermediate_cpu_copy_bytes"]
        ),
        "runtime_cpu_vector_math": bool(metadata["runtime_cpu_vector_math"]),
        "shortconv_output_l1_addr": int(metadata["shortconv_output_l1_addr"]),
        "shortconv_state_l1_addr": int(metadata["shortconv_state_l1_addr"]),
        "shortconv_state_bytes": int(metadata["shortconv_state_bytes"]),
        "whole_token_executable": False,
    }
    plan["first_shortconv_core_artifact"] = artifact
    plan["capability_gates"]["first_shortconv_core_program_emitted"] = True
    return artifact


def build_embedding_first_shortconv_mixer_kernel_document(
    plan: Mapping[str, Any],
    *,
    residual_fp32_l1_addr: int = FIRST_MIXER_RESIDUAL_FP32_L1,
    residual_int8_l1_addr: int = FIRST_NORM_OUTPUT_L1,
    requant_params_l1_addr: int = FIRST_MIXER_REQUANT_PARAMS_L1,
) -> dict[str, Any]:
    """Connect the first ShortConv out-projection and mixer residual."""

    static_parameters = plan.get("shortconv_static_parameters")
    if not isinstance(static_parameters, Mapping):
        raise LFM2FrontendError("first mixer requires static ShortConv parameters")
    entry = static_parameters["entries"].get("0")
    if not isinstance(entry, Mapping) or int(entry["weight_window"]) != 0:
        raise LFM2FrontendError("first mixer parameters must use weight window zero")
    for name, address, alignment, size in (
        ("residual_fp32_l1_addr", residual_fp32_l1_addr, 16, 1024 * 4),
        ("residual_int8_l1_addr", residual_int8_l1_addr, 16, 1024),
        ("requant_params_l1_addr", requant_params_l1_addr, 16, 64),
    ):
        if (
            not isinstance(address, int)
            or isinstance(address, bool)
            or address < 0
            or address % alignment
            or address + size > L1_BYTES
        ):
            raise LFM2FrontendError(f"{name} is outside aligned L1 storage")

    document = build_embedding_first_shortconv_core_kernel_document(plan)
    core_output_addr = int(document["metadata"]["shortconv_output_l1_addr"])
    core_allocation_end = int(
        document["metadata"]["shortconv_l1_allocation_end"]
    )
    if residual_fp32_l1_addr < core_allocation_end:
        raise LFM2FrontendError("first mixer residual overlaps ShortConv storage")
    out_proj_name = "blk.0.shortconv.out_proj.weight"
    out_proj = build_native_linear_kernel_document(
        plan,
        out_proj_name,
        initial_weight_window=0,
        restore_weight_window=False,
        activation_l1_addr=core_output_addr,
        accumulator_l1_addr=LINEAR_ACC_L1,
    )
    if int(out_proj["metadata"]["final_weight_window"]) != 0:
        raise LFM2FrontendError("first ShortConv out-proj must finish in window zero")
    for name, tensor in out_proj["tensors"].items():
        if name in document["tensors"] and document["tensors"][name] != tensor:
            raise AssertionError(f"first mixer tensor {name!r} changed allocation")
        document["tensors"][name] = tensor
    document["tensors"].update(
        {
            "first_mixer_residual_fp32": {
                "addr": residual_fp32_l1_addr,
                "space": "l1",
                "dtype": "int32",
            },
            "first_mixer_residual_int8": {
                "addr": residual_int8_l1_addr,
                "space": "l1",
                "dtype": "int8",
            },
            "first_mixer_requant_params": {
                "addr": requant_params_l1_addr,
                "space": "l1",
                "dtype": "int32",
            },
        }
    )
    operations = document["operations"]
    operations.extend(copy.deepcopy(out_proj["operations"]))

    def append(engine: str, opcode: str, fields: dict[str, Any]) -> None:
        operations.append(
            {
                "name": f"layer0.mixer_link.{len(operations)}",
                "command_id": 0,
                "engine": engine,
                "opcode": opcode,
                "fields": fields,
                "flags": {"ordered": True},
            }
        )

    append(
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": {
                    "addr": int(
                        entry["mixer_residual_requant_window_byte_offset"]
                    ),
                    "space": "ddr",
                    "base_select": "weight",
                    "dtype": "int32",
                },
                "dst": "first_mixer_requant_params",
            },
            "dma": {"shape": [16], "count": 16},
        },
    )
    for tile in range(4):
        append(
            "complex",
            "FP32_ADD",
            {
                "common": {
                    "src0": {
                        "addr": EMBED_OUTPUT_L1 + tile * 256 * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "src1": {
                        "addr": LINEAR_ACC_L1 + tile * 256 * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "dst": {
                        "addr": residual_fp32_l1_addr + tile * 256 * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                },
                "complex": {"rows": 1, "length": 256},
            },
        )
    for tile in range(4):
        append(
            "complex",
            "FP32_REQUANTIZE",
            {
                "common": {
                    "src0": {
                        "addr": residual_fp32_l1_addr + tile * 256 * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "dst": {
                        "addr": residual_int8_l1_addr + tile * 256,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "quant_params": "first_mixer_requant_params",
                },
                "complex": {"rows": 1, "length": 256},
            },
        )
    for index, operation in enumerate(operations):
        operation["command_id"] = index % (npu_assembler.MAX_COMMAND_ID + 1)

    document["metadata"] = {
        "artifact_kind": "lfm2_embedding_first_shortconv_mixer_cmd128",
        "token_id_l1_addr": EMBED_INDEX_L1,
        "shortconv_state_l1_addr": int(
            document["tensors"]["state"]["addr"]
        ),
        "shortconv_state_bytes": 3 * 1024 * 4,
        "mixer_residual_fp32_l1_addr": residual_fp32_l1_addr,
        "mixer_residual_int8_l1_addr": residual_int8_l1_addr,
        "mixer_residual_int8_scale": float(
            entry["mixer_residual_output_scale"]
        ),
        "command_count": len(operations),
        "runtime_cpu_bytes_per_token": 4,
        "intermediate_cpu_copy_bytes": 0,
        "runtime_cpu_vector_math": False,
        "weight_window": 0,
        "whole_token_executable": False,
    }
    return document


def write_embedding_first_shortconv_mixer_image(
    plan: dict[str, Any], output: str | Path
) -> dict[str, Any]:
    """Persist token lookup through the first mixer residual."""

    document = build_embedding_first_shortconv_mixer_kernel_document(plan)
    operations, image = npu_assembler.compile_document(document)
    destination = Path(output)
    temporary = destination.with_name(destination.name + ".tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        temporary.write_bytes(image)
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    metadata = document["metadata"]
    artifact = {
        "format": "lfm2_embedding_first_shortconv_mixer_cmd128_v1",
        "file": destination.name,
        "commands": len(operations),
        "bytes": len(image),
        "sha256": hashlib.sha256(image).hexdigest(),
        "runtime_cpu_bytes_per_token": 4,
        "intermediate_cpu_copy_bytes": 0,
        "runtime_cpu_vector_math": False,
        "mixer_residual_fp32_l1_addr": int(
            metadata["mixer_residual_fp32_l1_addr"]
        ),
        "mixer_residual_int8_l1_addr": int(
            metadata["mixer_residual_int8_l1_addr"]
        ),
        "whole_token_executable": False,
    }
    plan["first_shortconv_mixer_artifact"] = artifact
    plan["capability_gates"]["first_shortconv_mixer_program_emitted"] = True
    return artifact


def build_embedding_first_ffn_norm_kernel_document(
    plan: Mapping[str, Any],
    *,
    output_l1_addr: int = EMBED_INT8_L1,
) -> dict[str, Any]:
    """Connect the first mixer residual directly to the first FFN Norm."""

    static_parameters = plan.get("rmsnorm_static_parameters")
    if not isinstance(static_parameters, Mapping):
        raise LFM2FrontendError("first FFN Norm requires static RMSNorm parameters")
    entry = static_parameters["entries"].get("layer_0_ffn_norm")
    if not isinstance(entry, Mapping) or int(entry["weight_window"]) != 0:
        raise LFM2FrontendError("first FFN Norm parameters must use window zero")
    description = build_real_rmsnorm_description(
        str(plan["model"]["source"]), plan, "layer_0_ffn_norm"
    )
    metadata = description["metadata"]
    if list(metadata["shape"]) != [1, 1024]:
        raise LFM2FrontendError("first FFN Norm must have shape [1,1024]")
    if (
        not isinstance(output_l1_addr, int)
        or isinstance(output_l1_addr, bool)
        or output_l1_addr < 0
        or output_l1_addr % 16
        or output_l1_addr + 1024 > L1_BYTES
    ):
        raise LFM2FrontendError("first FFN Norm output is outside aligned L1")

    document = build_embedding_first_shortconv_mixer_kernel_document(plan)
    input_l1_addr = int(document["metadata"]["mixer_residual_int8_l1_addr"])
    if float(metadata["input_scale"]) != float(
        document["metadata"]["mixer_residual_int8_scale"]
    ):
        raise LFM2FrontendError("first FFN Norm input scale does not match mixer")
    document["tensors"].update(
        {
            "first_ffn_norm_gamma": {
                "addr": FIRST_NORM_GAMMA_L1,
                "space": "l1",
                "dtype": "int8",
            },
            "first_ffn_norm_params": {
                "addr": FIRST_NORM_PARAMS_L1,
                "space": "l1",
                "dtype": "int32",
            },
            "first_ffn_norm_output": {
                "addr": output_l1_addr,
                "space": "l1",
                "dtype": "int8",
            },
        }
    )
    operations = document["operations"]

    def append(engine: str, opcode: str, fields: dict[str, Any]) -> None:
        operations.append(
            {
                "name": f"layer0.ffn_norm_link.{len(operations)}",
                "command_id": 0,
                "engine": engine,
                "opcode": opcode,
                "fields": fields,
                "flags": {"ordered": True},
            }
        )

    append(
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": {
                    "addr": int(entry["gamma_codes_window_byte_offset"]),
                    "space": "ddr",
                    "base_select": "weight",
                    "dtype": "int8",
                },
                "dst": "first_ffn_norm_gamma",
            },
            "dma": {"shape": [1024], "count": 1024},
        },
    )
    append(
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": {
                    "addr": int(entry["qnorm_window_byte_offset"]),
                    "space": "ddr",
                    "base_select": "weight",
                    "dtype": "int32",
                },
                "dst": "first_ffn_norm_params",
            },
            "dma": {"shape": [16], "count": 16},
        },
    )
    phases = (
        "reduce0_partial",
        "reduce0_partial",
        "reduce0_partial",
        "reduce0_final",
        "output_partial",
        "output_partial",
        "output_partial",
        "output_final",
    )
    for phase_index, slice_role in enumerate(phases):
        start = (phase_index % 4) * 256
        append(
            "complex",
            "NORM",
            {
                "common": {
                    "src0": {
                        "addr": input_l1_addr + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "src1": {
                        "addr": FIRST_NORM_GAMMA_L1 + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "dst": {
                        "addr": output_l1_addr + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "quant_params": "first_ffn_norm_params",
                },
                "complex": {
                    "rows": 1,
                    "length": 256,
                    "function": "rmsnorm",
                    "slice_role": slice_role,
                },
            },
        )
    for index, operation in enumerate(operations):
        operation["command_id"] = index % (npu_assembler.MAX_COMMAND_ID + 1)
    document["metadata"] = {
        "artifact_kind": "lfm2_embedding_first_ffn_norm_cmd128",
        "token_id_l1_addr": EMBED_INDEX_L1,
        "shortconv_state_l1_addr": int(document["tensors"]["state"]["addr"]),
        "shortconv_state_bytes": 3 * 1024 * 4,
        "mixer_residual_fp32_l1_addr": FIRST_MIXER_RESIDUAL_FP32_L1,
        "ffn_norm_output_l1_addr": output_l1_addr,
        "ffn_norm_output_scale": float(metadata["output_scale"]),
        "command_count": len(operations),
        "runtime_cpu_bytes_per_token": 4,
        "intermediate_cpu_copy_bytes": 0,
        "runtime_cpu_vector_math": False,
        "weight_window": 0,
        "whole_token_executable": False,
    }
    return document


def write_embedding_first_ffn_norm_image(
    plan: dict[str, Any], output: str | Path
) -> dict[str, Any]:
    """Persist token lookup through the first FFN normalization."""

    document = build_embedding_first_ffn_norm_kernel_document(plan)
    operations, image = npu_assembler.compile_document(document)
    destination = Path(output)
    temporary = destination.with_name(destination.name + ".tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        temporary.write_bytes(image)
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    metadata = document["metadata"]
    artifact = {
        "format": "lfm2_embedding_first_ffn_norm_cmd128_v1",
        "file": destination.name,
        "commands": len(operations),
        "bytes": len(image),
        "sha256": hashlib.sha256(image).hexdigest(),
        "runtime_cpu_bytes_per_token": 4,
        "intermediate_cpu_copy_bytes": 0,
        "runtime_cpu_vector_math": False,
        "ffn_norm_output_l1_addr": int(metadata["ffn_norm_output_l1_addr"]),
        "whole_token_executable": False,
    }
    plan["first_ffn_norm_artifact"] = artifact
    plan["capability_gates"]["first_ffn_norm_program_emitted"] = True
    return artifact


def build_embedding_first_complete_layer_kernel_document(
    plan: Mapping[str, Any],
) -> dict[str, Any]:
    """Connect the complete first ShortConv mixer and SwiGLU FFN layer."""

    static_parameters = plan.get("ffn_static_parameters")
    if not isinstance(static_parameters, Mapping):
        raise LFM2FrontendError("first complete layer requires static FFN parameters")
    entry = static_parameters["entries"].get("0")
    if not isinstance(entry, Mapping) or int(entry["weight_window"]) != 0:
        raise LFM2FrontendError("first FFN parameters must use weight window zero")
    document = build_embedding_first_ffn_norm_kernel_document(plan)
    norm_output_addr = int(document["metadata"]["ffn_norm_output_l1_addr"])
    if float(document["metadata"]["ffn_norm_output_scale"]) != float(
        entry["norm_output_scale"]
    ):
        raise LFM2FrontendError("first FFN Norm output scale changed")
    parameter_names = (
        "gate_requant",
        "up_requant",
        "silu",
        "multiply_requant",
        "residual_requant",
    )
    parameter_l1 = {
        name: FIRST_FFN_PARAMS_L1 + index * 64
        for index, name in enumerate(parameter_names)
    }
    document["tensors"].update(
        {
            **{
                f"first_ffn_{name}_params": {
                    "addr": parameter_l1[name],
                    "space": "l1",
                    "dtype": "int32",
                }
                for name in parameter_names
            },
            "first_ffn_gate_int8": {
                "addr": FIRST_FFN_GATE_INT8_L1,
                "space": "l1",
                "dtype": "int8",
            },
            "first_ffn_silu_int8": {
                "addr": FIRST_FFN_SILU_INT8_L1,
                "space": "l1",
                "dtype": "int8",
            },
            "first_ffn_up_int8": {
                "addr": FIRST_FFN_UP_INT8_L1,
                "space": "l1",
                "dtype": "int8",
            },
            "first_ffn_product_i32": {
                "addr": FIRST_FFN_PRODUCT_I32_L1,
                "space": "l1",
                "dtype": "int32",
            },
            "first_ffn_product_int8": {
                "addr": FIRST_FFN_PRODUCT_INT8_L1,
                "space": "l1",
                "dtype": "int8",
            },
            "first_ffn_residual_fp32": {
                "addr": FIRST_FFN_RESIDUAL_FP32_L1,
                "space": "l1",
                "dtype": "int32",
            },
        }
    )
    operations = document["operations"]

    def append(engine: str, opcode: str, fields: dict[str, Any]) -> None:
        operations.append(
            {
                "name": f"layer0.ffn_link.{len(operations)}",
                "command_id": 0,
                "engine": engine,
                "opcode": opcode,
                "fields": fields,
                "flags": {"ordered": True},
            }
        )

    for name in parameter_names:
        append(
            "dma",
            "COPY_1D",
            {
                "common": {
                    "src0": {
                        "addr": int(entry[f"{name}_window_byte_offset"]),
                        "space": "ddr",
                        "base_select": "weight",
                        "dtype": "int32",
                    },
                    "dst": f"first_ffn_{name}_params",
                },
                "dma": {"shape": [16], "count": 16},
            },
        )

    def append_linear(tensor_name: str, activation_addr: int) -> None:
        linear = build_native_linear_kernel_document(
            plan,
            tensor_name,
            initial_weight_window=0,
            restore_weight_window=False,
            activation_l1_addr=activation_addr,
            accumulator_l1_addr=LINEAR_ACC_L1,
        )
        if int(linear["metadata"]["final_weight_window"]) != 0:
            raise LFM2FrontendError(
                f"first layer linear {tensor_name!r} leaves weight window zero"
            )
        for name, tensor in linear["tensors"].items():
            if name in document["tensors"] and document["tensors"][name] != tensor:
                raise AssertionError(f"first FFN tensor {name!r} changed allocation")
            document["tensors"][name] = tensor
        operations.extend(copy.deepcopy(linear["operations"]))

    def append_fp32_requant(destination: int, params: str, elements: int) -> None:
        for start in range(0, elements, 256):
            length = min(256, elements - start)
            append(
                "complex",
                "FP32_REQUANTIZE",
                {
                    "common": {
                        "src0": {
                            "addr": LINEAR_ACC_L1 + start * 4,
                            "space": "l1",
                            "dtype": "int32",
                        },
                        "dst": {
                            "addr": destination + start,
                            "space": "l1",
                            "dtype": "int8",
                        },
                        "quant_params": params,
                    },
                    "complex": {"rows": 1, "length": length},
                },
            )

    append_linear("blk.0.ffn_gate.weight", norm_output_addr)
    append_fp32_requant(
        FIRST_FFN_GATE_INT8_L1, "first_ffn_gate_requant_params", 4608
    )
    for start in range(0, 4608, 256):
        append(
            "complex",
            "ACT",
            {
                "common": {
                    "src0": {
                        "addr": FIRST_FFN_GATE_INT8_L1 + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "dst": {
                        "addr": FIRST_FFN_SILU_INT8_L1 + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "quant_params": "first_ffn_silu_params",
                },
                "complex": {"rows": 1, "length": 256, "function": "silu"},
            },
        )

    append_linear("blk.0.ffn_up.weight", norm_output_addr)
    append_fp32_requant(
        FIRST_FFN_UP_INT8_L1, "first_ffn_up_requant_params", 4608
    )
    for start in range(0, 4608, 32):
        append(
            "vector",
            "MUL",
            {
                "common": {
                    "src0": {
                        "addr": FIRST_FFN_SILU_INT8_L1 + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "src1": {
                        "addr": FIRST_FFN_UP_INT8_L1 + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "dst": {
                        "addr": FIRST_FFN_PRODUCT_I32_L1 + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "saturate_enable": True,
                    "scale_mode": "per_tensor",
                },
                "vector": {
                    "rows": 1,
                    "length": 32,
                    "valid_length": 32,
                    "src2_scale_bits": 0,
                },
            },
        )
    for start in range(0, 4608, 256):
        append(
            "complex",
            "REQUANTIZE",
            {
                "common": {
                    "src0": {
                        "addr": FIRST_FFN_PRODUCT_I32_L1 + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "dst": {
                        "addr": FIRST_FFN_PRODUCT_INT8_L1 + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "quant_params": "first_ffn_multiply_requant_params",
                },
                "complex": {"rows": 1, "length": 256},
            },
        )

    append_linear("blk.0.ffn_down.weight", FIRST_FFN_PRODUCT_INT8_L1)
    for start in range(0, 1024, 256):
        append(
            "complex",
            "FP32_ADD",
            {
                "common": {
                    "src0": {
                        "addr": FIRST_MIXER_RESIDUAL_FP32_L1 + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "src1": {
                        "addr": LINEAR_ACC_L1 + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "dst": {
                        "addr": FIRST_FFN_RESIDUAL_FP32_L1 + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                },
                "complex": {"rows": 1, "length": 256},
            },
        )
    for start in range(0, 1024, 256):
        append(
            "complex",
            "FP32_REQUANTIZE",
            {
                "common": {
                    "src0": {
                        "addr": FIRST_FFN_RESIDUAL_FP32_L1 + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "dst": {
                        "addr": FIRST_NORM_OUTPUT_L1 + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "quant_params": "first_ffn_residual_requant_params",
                },
                "complex": {"rows": 1, "length": 256},
            },
        )
    for index, operation in enumerate(operations):
        operation["command_id"] = index % (npu_assembler.MAX_COMMAND_ID + 1)
    document["metadata"] = {
        "artifact_kind": "lfm2_embedding_first_complete_layer_cmd128",
        "token_id_l1_addr": EMBED_INDEX_L1,
        "shortconv_state_l1_addr": int(document["tensors"]["state"]["addr"]),
        "shortconv_state_bytes": 3 * 1024 * 4,
        "layer_residual_fp32_l1_addr": FIRST_FFN_RESIDUAL_FP32_L1,
        "layer_residual_int8_l1_addr": FIRST_NORM_OUTPUT_L1,
        "layer_residual_int8_scale": float(entry["residual_output_scale"]),
        "command_count": len(operations),
        "runtime_cpu_bytes_per_token": 4,
        "intermediate_cpu_copy_bytes": 0,
        "runtime_cpu_vector_math": False,
        "weight_window": 0,
        "whole_token_executable": False,
    }
    return document


def write_embedding_first_complete_layer_image(
    plan: dict[str, Any], output: str | Path
) -> dict[str, Any]:
    """Persist token lookup through the first complete Transformer layer."""

    document = build_embedding_first_complete_layer_kernel_document(plan)
    operations, image = npu_assembler.compile_document(document)
    destination = Path(output)
    temporary = destination.with_name(destination.name + ".tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        temporary.write_bytes(image)
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    metadata = document["metadata"]
    artifact = {
        "format": "lfm2_embedding_first_complete_layer_cmd128_v1",
        "file": destination.name,
        "commands": len(operations),
        "bytes": len(image),
        "sha256": hashlib.sha256(image).hexdigest(),
        "runtime_cpu_bytes_per_token": 4,
        "intermediate_cpu_copy_bytes": 0,
        "runtime_cpu_vector_math": False,
        "layer_residual_fp32_l1_addr": int(
            metadata["layer_residual_fp32_l1_addr"]
        ),
        "layer_residual_int8_l1_addr": int(
            metadata["layer_residual_int8_l1_addr"]
        ),
        "whole_token_executable": False,
    }
    plan["first_complete_layer_artifact"] = artifact
    plan["capability_gates"]["first_complete_layer_program_emitted"] = True
    return artifact


def build_ffn_layer_kernel_document(
    plan: Mapping[str, Any],
    layer_index: int,
    *,
    input_residual_fp32_l1_addr: int,
    input_residual_int8_l1_addr: int,
    output_residual_fp32_l1_addr: int,
    output_residual_int8_l1_addr: int,
    initial_weight_window: int = 0,
    restore_weight_window: bool = False,
    norm_output_l1_addr: int = EMBED_INT8_L1,
    norm_gamma_l1_addr: int = FIRST_NORM_GAMMA_L1,
    norm_params_l1_addr: int = FIRST_NORM_PARAMS_L1,
    ffn_params_l1_addr: int = FIRST_FFN_PARAMS_L1,
    gate_int8_l1_addr: int = FIRST_FFN_GATE_INT8_L1,
    silu_int8_l1_addr: int = FIRST_FFN_SILU_INT8_L1,
    up_int8_l1_addr: int = FIRST_FFN_UP_INT8_L1,
    product_i32_l1_addr: int = FIRST_FFN_PRODUCT_I32_L1,
    product_int8_l1_addr: int = FIRST_FFN_PRODUCT_INT8_L1,
    linear_pipelines: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Lower one calibrated SwiGLU FFN with inputs and outputs resident in L1.

    ``linear_pipelines`` is a compile-time schedule choice keyed by ``gate``,
    ``up`` or ``down``.  A selected linear uses the native two-bank DMA /
    Matrix / reduction dependency graph.  The surrounding FFN operations
    retain ordered entry and exit barriers, so its scratch allocation cannot
    overlap another stage.
    """

    layers = plan.get("layers")
    rms_parameters = plan.get("rmsnorm_static_parameters")
    ffn_parameters = plan.get("ffn_static_parameters")
    if not isinstance(layers, Sequence) or isinstance(layers, (str, bytes)):
        raise LFM2FrontendError("FFN lowering requires model layer topology")
    if (
        not isinstance(layer_index, int)
        or isinstance(layer_index, bool)
        or layer_index < 0
        or layer_index >= len(layers)
    ):
        raise LFM2FrontendError("FFN layer index is outside the model")
    if not isinstance(rms_parameters, Mapping) or not isinstance(
        ffn_parameters, Mapping
    ):
        raise LFM2FrontendError("FFN lowering requires calibrated static parameters")
    if linear_pipelines is None:
        pipeline_by_role: dict[str, Mapping[str, Any]] = {}
    elif not isinstance(linear_pipelines, Mapping):
        raise LFM2FrontendError("FFN linear_pipelines must be an object")
    else:
        pipeline_by_role = {}
        for role, options in linear_pipelines.items():
            if role not in {"gate", "up", "down"}:
                raise LFM2FrontendError(
                    f"FFN linear pipeline has unsupported role {role!r}"
                )
            if not isinstance(options, Mapping):
                raise LFM2FrontendError(
                    f"FFN {role} linear pipeline options must be an object"
                )
            pipeline_by_role[str(role)] = options
    norm_name = f"layer_{layer_index}_ffn_norm"
    norm_entry = rms_parameters["entries"].get(norm_name)
    ffn_entry = ffn_parameters["entries"].get(str(layer_index))
    if not isinstance(norm_entry, Mapping) or not isinstance(ffn_entry, Mapping):
        raise LFM2FrontendError(f"layer {layer_index} has no static FFN parameters")
    norm_description = build_real_rmsnorm_description(
        str(plan["model"]["source"]), plan, norm_name
    )
    norm_metadata = norm_description["metadata"]
    if list(norm_metadata["shape"]) != [1, 1024]:
        raise LFM2FrontendError(f"layer {layer_index} FFN Norm must be [1,1024]")
    if float(norm_metadata["output_scale"]) != float(
        ffn_entry["norm_output_scale"]
    ):
        raise LFM2FrontendError(f"layer {layer_index} FFN Norm output scale changed")
    if float(norm_metadata["input_scale"]) != float(
        plan["calibration"]["activation_scales"][
            f"layer_{layer_index}_mixer_residual"
        ]
    ):
        raise LFM2FrontendError(f"layer {layer_index} FFN Norm input scale changed")
    for name, address, size, alignment in (
        ("input_residual_fp32_l1_addr", input_residual_fp32_l1_addr, 4096, 16),
        ("input_residual_int8_l1_addr", input_residual_int8_l1_addr, 1024, 16),
        ("output_residual_fp32_l1_addr", output_residual_fp32_l1_addr, 4096, 16),
        ("output_residual_int8_l1_addr", output_residual_int8_l1_addr, 1024, 16),
        ("norm_output_l1_addr", norm_output_l1_addr, 1024, 16),
        ("norm_gamma_l1_addr", norm_gamma_l1_addr, 1024, 16),
        ("norm_params_l1_addr", norm_params_l1_addr, 64, 16),
        ("ffn_params_l1_addr", ffn_params_l1_addr, 320, 16),
        ("gate_int8_l1_addr", gate_int8_l1_addr, 4608, 16),
        ("silu_int8_l1_addr", silu_int8_l1_addr, 4608, 16),
        ("up_int8_l1_addr", up_int8_l1_addr, 4608, 16),
        ("product_i32_l1_addr", product_i32_l1_addr, 4608 * 4, 16),
        ("product_int8_l1_addr", product_int8_l1_addr, 4608, 16),
    ):
        if (
            not isinstance(address, int)
            or isinstance(address, bool)
            or address < 0
            or address % alignment
            or address + size > L1_BYTES
        ):
            raise LFM2FrontendError(f"{name} is outside aligned L1 storage")
    if (
        not isinstance(initial_weight_window, int)
        or isinstance(initial_weight_window, bool)
        or initial_weight_window < 0
        or initial_weight_window >= MAX_WEIGHT_WINDOWS
    ):
        raise LFM2FrontendError("initial FFN weight window is outside 0..15")

    prefix = f"layer{layer_index}.ffn"
    tensor_prefix = f"layer_{layer_index}_ffn"
    parameter_names = (
        "gate_requant",
        "up_requant",
        "silu",
        "multiply_requant",
        "residual_requant",
    )
    parameter_l1 = {
        name: ffn_params_l1_addr + index * 64
        for index, name in enumerate(parameter_names)
    }
    tensors: dict[str, dict[str, Any]] = {
        f"{tensor_prefix}_input_residual_fp32": {
            "addr": input_residual_fp32_l1_addr,
            "space": "l1",
            "dtype": "int32",
        },
        f"{tensor_prefix}_input_residual_int8": {
            "addr": input_residual_int8_l1_addr,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_norm_gamma": {
            "addr": norm_gamma_l1_addr,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_norm_params": {
            "addr": norm_params_l1_addr,
            "space": "l1",
            "dtype": "int32",
        },
        f"{tensor_prefix}_norm_output": {
            "addr": norm_output_l1_addr,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_gate_int8": {
            "addr": gate_int8_l1_addr,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_silu_int8": {
            "addr": silu_int8_l1_addr,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_up_int8": {
            "addr": up_int8_l1_addr,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_product_i32": {
            "addr": product_i32_l1_addr,
            "space": "l1",
            "dtype": "int32",
        },
        f"{tensor_prefix}_product_int8": {
            "addr": product_int8_l1_addr,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_output_residual_fp32": {
            "addr": output_residual_fp32_l1_addr,
            "space": "l1",
            "dtype": "int32",
        },
        f"{tensor_prefix}_output_residual_int8": {
            "addr": output_residual_int8_l1_addr,
            "space": "l1",
            "dtype": "int8",
        },
    }
    for name in parameter_names:
        tensors[f"{tensor_prefix}_{name}_params"] = {
            "addr": parameter_l1[name],
            "space": "l1",
            "dtype": "int32",
        }
    operations: list[dict[str, Any]] = []
    current_window = initial_weight_window
    pipelined_roles: list[str] = []
    pipeline_metadata: dict[str, dict[str, Any]] = {}

    def append(engine: str, opcode: str, fields: dict[str, Any]) -> None:
        operations.append(
            {
                "name": f"{prefix}.{len(operations)}",
                "command_id": 0,
                "engine": engine,
                "opcode": opcode,
                "fields": fields,
                "flags": {"ordered": True},
            }
        )

    def select_window(window: int) -> None:
        nonlocal current_window
        if window == current_window:
            return
        append(
            "control",
            "SET_WEIGHT_WINDOW",
            {"control": {"weight_window": window}},
        )
        current_window = window

    select_window(int(norm_entry["weight_window"]))
    append(
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": {
                    "addr": int(norm_entry["gamma_codes_window_byte_offset"]),
                    "space": "ddr",
                    "base_select": "weight",
                    "dtype": "int8",
                },
                "dst": f"{tensor_prefix}_norm_gamma",
            },
            "dma": {"shape": [1024], "count": 1024},
        },
    )
    append(
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": {
                    "addr": int(norm_entry["qnorm_window_byte_offset"]),
                    "space": "ddr",
                    "base_select": "weight",
                    "dtype": "int32",
                },
                "dst": f"{tensor_prefix}_norm_params",
            },
            "dma": {"shape": [16], "count": 16},
        },
    )
    phases = (
        "reduce0_partial",
        "reduce0_partial",
        "reduce0_partial",
        "reduce0_final",
        "output_partial",
        "output_partial",
        "output_partial",
        "output_final",
    )
    for phase_index, slice_role in enumerate(phases):
        start = (phase_index % 4) * 256
        append(
            "complex",
            "NORM",
            {
                "common": {
                    "src0": {
                        "addr": input_residual_int8_l1_addr + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "src1": {
                        "addr": norm_gamma_l1_addr + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "dst": {
                        "addr": norm_output_l1_addr + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "quant_params": f"{tensor_prefix}_norm_params",
                },
                "complex": {
                    "rows": 1,
                    "length": 256,
                    "function": "rmsnorm",
                    "slice_role": slice_role,
                },
            },
        )

    select_window(int(ffn_entry["weight_window"]))
    for name in parameter_names:
        append(
            "dma",
            "COPY_1D",
            {
                "common": {
                    "src0": {
                        "addr": int(ffn_entry[f"{name}_window_byte_offset"]),
                        "space": "ddr",
                        "base_select": "weight",
                        "dtype": "int32",
                    },
                    "dst": f"{tensor_prefix}_{name}_params",
                },
                "dma": {"shape": [16], "count": 16},
            },
        )

    def append_linear(
        role: str, tensor_name: str, activation_addr: int
    ) -> None:
        nonlocal current_window
        options = pipeline_by_role.get(role)
        if options is None:
            pipeline_kwargs: dict[str, Any] = {}
        else:
            required = (
                "segment_count",
                "weight_l1_addrs",
                "partial_l1_addrs",
                "scale_l1_addrs",
                "event_group_segments",
            )
            missing = [name for name in required if name not in options]
            if missing:
                raise LFM2FrontendError(
                    f"FFN {role} linear pipeline is missing {', '.join(missing)}"
                )
            pipeline_kwargs = {
                "pipeline_segment_count": options["segment_count"],
                "pipeline_weight_l1_addrs": options["weight_l1_addrs"],
                "pipeline_partial_l1_addrs": options["partial_l1_addrs"],
                "pipeline_scale_l1_addrs": options["scale_l1_addrs"],
                "pipeline_event_group_segments": options[
                    "event_group_segments"
                ],
            }
        linear = build_native_linear_kernel_document(
            plan,
            tensor_name,
            initial_weight_window=current_window,
            restore_weight_window=False,
            activation_l1_addr=activation_addr,
            accumulator_l1_addr=LINEAR_ACC_L1,
            **pipeline_kwargs,
        )
        for name, tensor in linear["tensors"].items():
            if name in tensors and tensors[name] != tensor:
                raise AssertionError(f"layer {layer_index} FFN tensor {name!r} changed")
            tensors[name] = tensor
        operations.extend(copy.deepcopy(linear["operations"]))
        current_window = int(linear["metadata"]["final_weight_window"])
        if options is not None:
            if not bool(linear["metadata"]["dependency_scheduled"]):
                raise AssertionError("FFN pipeline did not enable dependencies")
            pipelined_roles.append(role)
            pipeline_metadata[role] = {
                "segment_count": int(linear["metadata"]["pipeline_segment_count"]),
                "bank_count": int(linear["metadata"]["pipeline_bank_count"]),
                "dependency_event_count": int(
                    linear["metadata"]["pipeline_dependency_event_count"]
                ),
                "event_group_segments": linear["metadata"][
                    "pipeline_event_group_segments"
                ],
                "event_rearm_command_count": int(
                    linear["metadata"]["pipeline_event_rearm_command_count"]
                ),
                "workspace": copy.deepcopy(linear["metadata"]["pipeline_workspace"]),
            }

    def append_fp32_requant(destination: int, params: str, elements: int) -> None:
        for start in range(0, elements, 256):
            length = min(256, elements - start)
            append(
                "complex",
                "FP32_REQUANTIZE",
                {
                    "common": {
                        "src0": {
                            "addr": LINEAR_ACC_L1 + start * 4,
                            "space": "l1",
                            "dtype": "int32",
                        },
                        "dst": {
                            "addr": destination + start,
                            "space": "l1",
                            "dtype": "int8",
                        },
                        "quant_params": params,
                    },
                    "complex": {"rows": 1, "length": length},
                },
            )

    append_linear(
        "gate", f"blk.{layer_index}.ffn_gate.weight", norm_output_l1_addr
    )
    append_fp32_requant(
        gate_int8_l1_addr, f"{tensor_prefix}_gate_requant_params", 4608
    )
    for start in range(0, 4608, 256):
        append(
            "complex",
            "ACT",
            {
                "common": {
                    "src0": {
                        "addr": gate_int8_l1_addr + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "dst": {
                        "addr": silu_int8_l1_addr + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "quant_params": f"{tensor_prefix}_silu_params",
                },
                "complex": {"rows": 1, "length": 256, "function": "silu"},
            },
        )
    append_linear(
        "up", f"blk.{layer_index}.ffn_up.weight", norm_output_l1_addr
    )
    append_fp32_requant(
        up_int8_l1_addr, f"{tensor_prefix}_up_requant_params", 4608
    )
    for start in range(0, 4608, 32):
        append(
            "vector",
            "MUL",
            {
                "common": {
                    "src0": {
                        "addr": silu_int8_l1_addr + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "src1": {
                        "addr": up_int8_l1_addr + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "dst": {
                        "addr": product_i32_l1_addr + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "saturate_enable": True,
                    "scale_mode": "per_tensor",
                },
                "vector": {
                    "rows": 1,
                    "length": 32,
                    "valid_length": 32,
                    "src2_scale_bits": 0,
                },
            },
        )
    for start in range(0, 4608, 256):
        append(
            "complex",
            "REQUANTIZE",
            {
                "common": {
                    "src0": {
                        "addr": product_i32_l1_addr + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "dst": {
                        "addr": product_int8_l1_addr + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "quant_params": f"{tensor_prefix}_multiply_requant_params",
                },
                "complex": {"rows": 1, "length": 256},
            },
        )
    append_linear(
        "down", f"blk.{layer_index}.ffn_down.weight", product_int8_l1_addr
    )
    for start in range(0, 1024, 256):
        append(
            "complex",
            "FP32_ADD",
            {
                "common": {
                    "src0": {
                        "addr": input_residual_fp32_l1_addr + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "src1": {
                        "addr": LINEAR_ACC_L1 + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "dst": {
                        "addr": output_residual_fp32_l1_addr + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                },
                "complex": {"rows": 1, "length": 256},
            },
        )
    for start in range(0, 1024, 256):
        append(
            "complex",
            "FP32_REQUANTIZE",
            {
                "common": {
                    "src0": {
                        "addr": output_residual_fp32_l1_addr + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "dst": {
                        "addr": output_residual_int8_l1_addr + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "quant_params": f"{tensor_prefix}_residual_requant_params",
                },
                "complex": {"rows": 1, "length": 256},
            },
        )
    if restore_weight_window:
        select_window(initial_weight_window)
    for index, operation in enumerate(operations):
        operation["command_id"] = index % (npu_assembler.MAX_COMMAND_ID + 1)
    return {
        "schema_version": 1,
        "target": {
            "command_format": npu_assembler.COMMAND_FORMAT,
            "relocatable_gaddr": True,
            "compiler_managed_command_id_reuse": True,
        },
        "tensors": tensors,
        "operations": operations,
        "metadata": {
            "artifact_kind": "lfm2_ffn_layer_kernel_cmd128",
            "layer": layer_index,
            "input_residual_fp32_l1_addr": input_residual_fp32_l1_addr,
            "input_residual_int8_l1_addr": input_residual_int8_l1_addr,
            "output_residual_fp32_l1_addr": output_residual_fp32_l1_addr,
            "output_residual_int8_l1_addr": output_residual_int8_l1_addr,
            "output_residual_int8_scale": float(
                ffn_entry["residual_output_scale"]
            ),
            "initial_weight_window": initial_weight_window,
            "final_weight_window": current_window,
            "dependency_scheduled": bool(pipelined_roles),
            "linear_pipeline_roles": pipelined_roles,
            "linear_pipelines": pipeline_metadata,
            "command_count": len(operations),
            "runtime_cpu_bytes_per_token": 0,
            "intermediate_cpu_copy_bytes": 0,
            "runtime_cpu_vector_math": False,
        },
    }


def build_attention_front_kernel_document(
    plan: Mapping[str, Any],
    layer_index: int,
    *,
    input_residual_int8_l1_addr: int,
    position_l1_addr: int = KV_POSITION_L1,
    initial_weight_window: int = 0,
    restore_weight_window: bool = False,
) -> dict[str, Any]:
    """Lower Attention normalization, QKV, RoPE and persistent KV append."""

    layers = plan.get("layers")
    attention_parameters = plan.get("attention_static_parameters")
    rms_parameters = plan.get("rmsnorm_static_parameters")
    rotary_layout = plan.get("rotary_coefficient_layout")
    if (
        not isinstance(layers, Sequence)
        or isinstance(layers, (str, bytes))
        or not isinstance(layer_index, int)
        or isinstance(layer_index, bool)
        or layer_index < 0
        or layer_index >= len(layers)
        or layers[layer_index].get("kind") != "attention"
    ):
        raise LFM2FrontendError("Attention front requires an Attention layer index")
    if not isinstance(attention_parameters, Mapping) or not isinstance(
        rms_parameters, Mapping
    ) or not isinstance(rotary_layout, Mapping):
        raise LFM2FrontendError(
            "Attention front requires calibrated parameters and RoPE layout"
        )
    entry = attention_parameters["entries"].get(str(layer_index))
    if not isinstance(entry, Mapping):
        raise LFM2FrontendError(f"layer {layer_index} has no Attention parameters")
    if (
        not isinstance(initial_weight_window, int)
        or isinstance(initial_weight_window, bool)
        or initial_weight_window < 0
        or initial_weight_window >= MAX_WEIGHT_WINDOWS
    ):
        raise LFM2FrontendError("initial Attention weight window is outside 0..15")
    if (
        not isinstance(input_residual_int8_l1_addr, int)
        or isinstance(input_residual_int8_l1_addr, bool)
        or input_residual_int8_l1_addr < 0
        or input_residual_int8_l1_addr % 16
        or input_residual_int8_l1_addr + 1024 > L1_BYTES
    ):
        raise LFM2FrontendError("Attention input residual is outside aligned L1")
    if (
        not isinstance(position_l1_addr, int)
        or isinstance(position_l1_addr, bool)
        or position_l1_addr < 0
        or position_l1_addr % 16
        or position_l1_addr + 4 > L1_BYTES
    ):
        raise LFM2FrontendError("Attention position is outside aligned L1")

    prefix = f"layer{layer_index}.attention_front"
    tensor_prefix = f"layer_{layer_index}_attention"
    tensors: dict[str, dict[str, Any]] = {
        f"{tensor_prefix}_input": {
            "addr": input_residual_int8_l1_addr,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_mixer_norm": {
            "addr": ATTN_MIXER_NORM_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_query_raw": {
            "addr": ATTN_Q_RAW_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_key_raw": {
            "addr": ATTN_K_RAW_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_value": {
            "addr": ATTN_V_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_query_norm": {
            "addr": ATTN_Q_NORM_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_key_norm": {
            "addr": ATTN_K_NORM_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_query_i16": {
            "addr": ATTN_Q_I16_L1,
            "space": "l1",
            "dtype": "int16",
        },
        f"{tensor_prefix}_key_i16": {
            "addr": ATTN_K_I16_L1,
            "space": "l1",
            "dtype": "int16",
        },
        f"{tensor_prefix}_query_rope_i16": {
            "addr": ATTN_Q_ROPE_I16_L1,
            "space": "l1",
            "dtype": "int16",
        },
        f"{tensor_prefix}_key_rope_i16": {
            "addr": ATTN_K_ROPE_I16_L1,
            "space": "l1",
            "dtype": "int16",
        },
        f"{tensor_prefix}_query_rope": {
            "addr": ATTN_Q_ROPE_I8_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_key_rope": {
            "addr": ATTN_K_ROPE_I8_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_rope_coeff": {
            "addr": ATTN_ROPE_COEFF_L1,
            "space": "l1",
            "dtype": "int16",
        },
        f"{tensor_prefix}_position": {
            "addr": position_l1_addr,
            "space": "l1",
            "dtype": "int32",
        },
        f"{tensor_prefix}_mixer_gamma": {
            "addr": ATTN_MIXER_GAMMA_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_mixer_norm_params": {
            "addr": ATTN_MIXER_NORM_PARAMS_L1,
            "space": "l1",
            "dtype": "int32",
        },
        f"{tensor_prefix}_query_gamma": {
            "addr": ATTN_Q_GAMMA_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_query_norm_params": {
            "addr": ATTN_Q_NORM_PARAMS_L1,
            "space": "l1",
            "dtype": "int32",
        },
        f"{tensor_prefix}_key_gamma": {
            "addr": ATTN_K_GAMMA_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_key_norm_params": {
            "addr": ATTN_K_NORM_PARAMS_L1,
            "space": "l1",
            "dtype": "int32",
        },
    }
    parameter_names = ("query_requant", "key_requant", "value_requant")
    for index, name in enumerate(parameter_names):
        tensors[f"{tensor_prefix}_{name}_params"] = {
            "addr": ATTN_STATIC_PARAMS_L1 + index * 64,
            "space": "l1",
            "dtype": "int32",
        }
    operations: list[dict[str, Any]] = []
    current_weight_window = initial_weight_window
    current_kv_window = 0

    def append(engine: str, opcode: str, fields: dict[str, Any]) -> None:
        operations.append(
            {
                "name": f"{prefix}.{len(operations)}",
                "command_id": 0,
                "engine": engine,
                "opcode": opcode,
                "fields": fields,
                "flags": {"ordered": True},
            }
        )

    def select_weight(window: int) -> None:
        nonlocal current_weight_window
        if window != current_weight_window:
            append(
                "control",
                "SET_WEIGHT_WINDOW",
                {"control": {"weight_window": window}},
            )
            current_weight_window = window

    def select_kv(window: int) -> None:
        nonlocal current_kv_window
        if window != current_kv_window:
            append(
                "control", "SET_KV_WINDOW", {"control": {"kv_window": window}}
            )
            current_kv_window = window

    def load_weight_bytes(
        window: int, offset: int, destination: str, byte_count: int, dtype: str
    ) -> None:
        select_weight(window)
        append(
            "dma",
            "COPY_1D",
            {
                "common": {
                    "src0": {
                        "addr": offset,
                        "space": "ddr",
                        "base_select": "weight",
                        "dtype": dtype,
                    },
                    "dst": destination,
                },
                "dma": {"shape": [byte_count], "count": byte_count},
            },
        )

    norm_entries = rms_parameters["entries"]
    mixer_norm = norm_entries[f"layer_{layer_index}_mixer_norm"]
    load_weight_bytes(
        int(mixer_norm["weight_window"]),
        int(mixer_norm["gamma_codes_window_byte_offset"]),
        f"{tensor_prefix}_mixer_gamma",
        1024,
        "int8",
    )
    load_weight_bytes(
        int(mixer_norm["weight_window"]),
        int(mixer_norm["qnorm_window_byte_offset"]),
        f"{tensor_prefix}_mixer_norm_params",
        16,
        "int32",
    )
    phases = (
        "reduce0_partial",
        "reduce0_partial",
        "reduce0_partial",
        "reduce0_final",
        "output_partial",
        "output_partial",
        "output_partial",
        "output_final",
    )
    for phase_index, slice_role in enumerate(phases):
        start = (phase_index % 4) * 256
        append(
            "complex",
            "NORM",
            {
                "common": {
                    "src0": {
                        "addr": input_residual_int8_l1_addr + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "src1": {
                        "addr": ATTN_MIXER_GAMMA_L1 + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "dst": {
                        "addr": ATTN_MIXER_NORM_L1 + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "quant_params": f"{tensor_prefix}_mixer_norm_params",
                },
                "complex": {
                    "rows": 1,
                    "length": 256,
                    "function": "rmsnorm",
                    "slice_role": slice_role,
                },
            },
        )

    for name in parameter_names:
        load_weight_bytes(
            int(entry["weight_window"]),
            int(entry[f"{name}_window_byte_offset"]),
            f"{tensor_prefix}_{name}_params",
            16,
            "int32",
        )

    def append_linear(tensor_name: str, output_addr: int, elements: int, params: str) -> None:
        nonlocal current_weight_window
        linear = build_native_linear_kernel_document(
            plan,
            tensor_name,
            initial_weight_window=current_weight_window,
            restore_weight_window=False,
            activation_l1_addr=ATTN_MIXER_NORM_L1,
            accumulator_l1_addr=LINEAR_ACC_L1,
        )
        for name, tensor in linear["tensors"].items():
            if name in tensors and tensors[name] != tensor:
                raise AssertionError(
                    f"layer {layer_index} Attention tensor {name!r} changed"
                )
            tensors[name] = tensor
        operations.extend(copy.deepcopy(linear["operations"]))
        current_weight_window = int(linear["metadata"]["final_weight_window"])
        for start in range(0, elements, 256):
            length = min(256, elements - start)
            append(
                "complex",
                "FP32_REQUANTIZE",
                {
                    "common": {
                        "src0": {
                            "addr": LINEAR_ACC_L1 + start * 4,
                            "space": "l1",
                            "dtype": "int32",
                        },
                        "dst": {
                            "addr": output_addr + start,
                            "space": "l1",
                            "dtype": "int8",
                        },
                        "quant_params": params,
                    },
                    "complex": {"rows": 1, "length": length},
                },
            )

    append_linear(
        f"blk.{layer_index}.attn_q.weight",
        ATTN_Q_RAW_L1,
        1024,
        f"{tensor_prefix}_query_requant_params",
    )
    append_linear(
        f"blk.{layer_index}.attn_k.weight",
        ATTN_K_RAW_L1,
        512,
        f"{tensor_prefix}_key_requant_params",
    )
    append_linear(
        f"blk.{layer_index}.attn_v.weight",
        ATTN_V_L1,
        512,
        f"{tensor_prefix}_value_requant_params",
    )

    for kind, raw_addr, output_addr, gamma_addr, params_addr, rows in (
        (
            "query",
            ATTN_Q_RAW_L1,
            ATTN_Q_NORM_L1,
            ATTN_Q_GAMMA_L1,
            ATTN_Q_NORM_PARAMS_L1,
            16,
        ),
        (
            "key",
            ATTN_K_RAW_L1,
            ATTN_K_NORM_L1,
            ATTN_K_GAMMA_L1,
            ATTN_K_NORM_PARAMS_L1,
            8,
        ),
    ):
        norm = norm_entries[f"layer_{layer_index}_{kind}_norm"]
        load_weight_bytes(
            int(norm["weight_window"]),
            int(norm["gamma_codes_window_byte_offset"]),
            f"{tensor_prefix}_{kind}_gamma",
            64,
            "int8",
        )
        load_weight_bytes(
            int(norm["weight_window"]),
            int(norm["qnorm_window_byte_offset"]),
            f"{tensor_prefix}_{kind}_norm_params",
            16,
            "int32",
        )
        append(
            "complex",
            "NORM",
            {
                "common": {
                    "src0": {
                        "addr": raw_addr,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "src1": {
                        "addr": gamma_addr,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "dst": {
                        "addr": output_addr,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "quant_params": f"{tensor_prefix}_{kind}_norm_params",
                },
                "complex": {
                    "rows": rows,
                    "length": 64,
                    "function": "rmsnorm",
                },
            },
        )

    rotary_entries = {
        (int(item["layer"]), str(item["kind"])): item
        for item in rotary_layout["entries"]
    }
    for kind, rows, norm_addr, i16_addr, rope_i16_addr, rope_i8_addr in (
        (
            "query",
            16,
            ATTN_Q_NORM_L1,
            ATTN_Q_I16_L1,
            ATTN_Q_ROPE_I16_L1,
            ATTN_Q_ROPE_I8_L1,
        ),
        (
            "key",
            8,
            ATTN_K_NORM_L1,
            ATTN_K_I16_L1,
            ATTN_K_ROPE_I16_L1,
            ATTN_K_ROPE_I8_L1,
        ),
    ):
        rotary = rotary_entries[(layer_index, kind)]
        select_kv(int(rotary["address_window"]))
        append(
            "dma",
            "GATHER_ND",
            {
                "common": {
                    "src0": {
                        "addr": int(rotary["window_byte_offset"]),
                        "space": "ddr",
                        "base_select": "kv",
                        "dtype": "int16",
                    },
                    "aux0": f"{tensor_prefix}_position",
                    "dst": f"{tensor_prefix}_rope_coeff",
                },
                "dma": {
                    "block_count": 1,
                    "block_bytes": ATTN_ROPE_RECORD_BYTES,
                },
            },
        )
        append(
            "dma",
            "COPY_1D",
            {
                "common": {
                    "src0": {
                        "addr": norm_addr,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "dst": {
                        "addr": i16_addr,
                        "space": "l1",
                        "dtype": "int16",
                    },
                },
                "dma": {"shape": [rows * 64], "count": rows * 64},
            },
        )
        for head in range(rows):
            append(
                "complex",
                "ROPE",
                {
                    "common": {
                        "src0": {
                            "addr": i16_addr + head * 128,
                            "space": "l1",
                            "dtype": "int16",
                        },
                        "src1": f"{tensor_prefix}_rope_coeff",
                        "dst": {
                            "addr": rope_i16_addr + head * 128,
                            "space": "l1",
                            "dtype": "int16",
                        },
                    },
                    "complex": {"rows": 1, "length": 64},
                },
            )
        append(
            "dma",
            "COPY_1D",
            {
                "common": {
                    "src0": {
                        "addr": rope_i16_addr,
                        "space": "l1",
                        "dtype": "int16",
                    },
                    "dst": {
                        "addr": rope_i8_addr,
                        "space": "l1",
                        "dtype": "int8",
                    },
                },
                "dma": {"shape": [rows * 64], "count": rows * 64},
            },
        )

    select_kv(0)
    scatter = build_kv_scatter_kernel_document(
        plan,
        layer_index,
        position_l1_addr=position_l1_addr,
        key_l1_addr=ATTN_K_ROPE_I8_L1,
        value_l1_addr=ATTN_V_L1,
    )
    for name, tensor in scatter["tensors"].items():
        if name in tensors and tensors[name] != tensor:
            raise AssertionError(
                f"layer {layer_index} KV tensor {name!r} changed"
            )
        tensors[name] = tensor
    operations.extend(copy.deepcopy(scatter["operations"]))
    current_kv_window = 0
    if restore_weight_window:
        select_weight(initial_weight_window)
    for index, operation in enumerate(operations):
        operation["command_id"] = index % (npu_assembler.MAX_COMMAND_ID + 1)
    return {
        "schema_version": 1,
        "target": {
            "command_format": npu_assembler.COMMAND_FORMAT,
            "relocatable_gaddr": True,
            "compiler_managed_command_id_reuse": True,
        },
        "tensors": tensors,
        "operations": operations,
        "metadata": {
            "artifact_kind": "lfm2_attention_front_kernel_cmd128",
            "layer": layer_index,
            "input_residual_int8_l1_addr": input_residual_int8_l1_addr,
            "position_l1_addr": position_l1_addr,
            "query_l1_addr": ATTN_Q_ROPE_I8_L1,
            "key_l1_addr": ATTN_K_ROPE_I8_L1,
            "value_l1_addr": ATTN_V_L1,
            "initial_weight_window": initial_weight_window,
            "final_weight_window": current_weight_window,
            "final_kv_window": current_kv_window,
            "command_count": len(operations),
            "shared_runtime_position_bytes_per_token": 4,
            "runtime_cpu_bytes_per_token": 0,
            "intermediate_cpu_copy_bytes": 0,
            "runtime_cpu_vector_math": False,
            "runtime_trigonometry": False,
        },
    }


def build_attention_short_context_core_kernel_document(
    plan: Mapping[str, Any],
    layer_index: int,
    *,
    valid_tokens: int,
    initial_weight_window: int = 0,
    initial_kv_window: int = 0,
    restore_weight_window: bool = False,
    restore_kv_window: bool = True,
) -> dict[str, Any]:
    """Lower GQA QK, quantized Softmax and PV for up to 16 valid tokens.

    This short-context kernel is an executable stepping stone toward the tiled
    2K/4K implementation.  ``valid_tokens`` is fixed by the compiler, so the
    causal decode row only reads the populated KV prefix and requires no mask
    or target-CPU length loop.
    """

    layers = plan.get("layers")
    parameters = plan.get("attention_static_parameters")
    layout = plan.get("kv_cache_layout")
    if (
        not isinstance(layers, Sequence)
        or isinstance(layers, (str, bytes))
        or not isinstance(layer_index, int)
        or isinstance(layer_index, bool)
        or layer_index < 0
        or layer_index >= len(layers)
        or layers[layer_index].get("kind") != "attention"
    ):
        raise LFM2FrontendError("Attention core requires an Attention layer index")
    if (
        not isinstance(valid_tokens, int)
        or isinstance(valid_tokens, bool)
        or valid_tokens < 1
        or valid_tokens > 16
    ):
        raise LFM2FrontendError(
            "short-context Attention core requires valid_tokens in 1..16"
        )
    if not isinstance(parameters, Mapping) or not isinstance(layout, Mapping):
        raise LFM2FrontendError(
            "Attention core requires calibrated parameters and a KV layout"
        )
    entry = parameters.get("entries", {}).get(str(layer_index))
    if not isinstance(entry, Mapping):
        raise LFM2FrontendError(f"layer {layer_index} has no Attention parameters")
    if any(
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 0
        or value >= MAX_WEIGHT_WINDOWS
        for value in (initial_weight_window, initial_kv_window)
    ):
        raise LFM2FrontendError("initial Attention address window is outside 0..15")
    kv_entries = {
        str(item["cache_kind"]): item
        for item in layout.get("entries", [])
        if int(item["layer"]) == layer_index
    }
    if set(kv_entries) != {"key", "value"}:
        raise LFM2FrontendError(
            f"layer {layer_index} does not have one key and one value cache"
        )
    if any(int(item["record_bytes"]) != 512 for item in kv_entries.values()):
        raise LFM2FrontendError("LFM2 GQA core requires 512-byte KV records")
    if valid_tokens > int(kv_entries["key"]["records"]):
        raise LFM2FrontendError("valid_tokens exceeds the compiled KV context")

    prefix = f"layer{layer_index}.attention_core_t{valid_tokens}"
    tensor_prefix = f"layer_{layer_index}_attention_core"
    tensors: dict[str, dict[str, Any]] = {
        f"{tensor_prefix}_query": {
            "addr": ATTN_Q_ROPE_I8_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_kv_tile": {
            "addr": ATTN_KV_TILE_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_head_stage": {
            "addr": ATTN_HEAD_STAGE_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_transpose": {
            "addr": ATTN_TRANSPOSE_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_b_panel": {
            "addr": ATTN_B_PANEL_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_matrix_c": {
            "addr": ATTN_MATRIX_C_L1,
            "space": "l1",
            "dtype": "int32",
        },
        f"{tensor_prefix}_scores": {
            "addr": ATTN_SCORE_I8_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_probabilities": {
            "addr": ATTN_PROBABILITY_I8_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_context": {
            "addr": ATTN_CONTEXT_I8_L1,
            "space": "l1",
            "dtype": "int8",
        },
    }
    for index, name in enumerate(("score_requant", "softmax", "context_requant")):
        tensors[f"{tensor_prefix}_{name}_params"] = {
            "addr": ATTN_STATIC_PARAMS_L1 + (index + 3) * 64,
            "space": "l1",
            "dtype": "int32",
        }

    operations: list[dict[str, Any]] = []
    current_weight_window = initial_weight_window
    current_kv_window = initial_kv_window

    def append(engine: str, opcode: str, fields: dict[str, Any]) -> None:
        operations.append(
            {
                "name": f"{prefix}.{len(operations)}",
                "command_id": 0,
                "engine": engine,
                "opcode": opcode,
                "fields": fields,
                "flags": {"ordered": True},
            }
        )

    def select_weight(window: int) -> None:
        nonlocal current_weight_window
        if window != current_weight_window:
            append(
                "control",
                "SET_WEIGHT_WINDOW",
                {"control": {"weight_window": window}},
            )
            current_weight_window = window

    def select_kv(window: int) -> None:
        nonlocal current_kv_window
        if window != current_kv_window:
            append(
                "control", "SET_KV_WINDOW", {"control": {"kv_window": window}}
            )
            current_kv_window = window

    parameter_window = int(entry["weight_window"])
    select_weight(parameter_window)
    for name in ("score_requant", "softmax", "context_requant"):
        append(
            "dma",
            "COPY_1D",
            {
                "common": {
                    "src0": {
                        "addr": int(entry[f"{name}_window_byte_offset"]),
                        "space": "ddr",
                        "base_select": "weight",
                        "dtype": "int32",
                    },
                    "dst": f"{tensor_prefix}_{name}_params",
                },
                "dma": {"shape": [16], "count": 16},
            },
        )

    def copy_kv_prefix(kind: str) -> None:
        cache = kv_entries[kind]
        select_kv(int(cache["address_window"]))
        append(
            "dma",
            "COPY_1D",
            {
                "common": {
                    "src0": {
                        "addr": int(cache["window_byte_offset"]),
                        "space": "ddr",
                        "base_select": "kv",
                        "dtype": "int8",
                    },
                    "dst": f"{tensor_prefix}_kv_tile",
                },
                "dma": {
                    "shape": [valid_tokens * 512],
                    "count": valid_tokens * 512,
                },
            },
        )

    def pack_probability_a(query_head: int, destination: int) -> None:
        source = ATTN_PROBABILITY_I8_L1 + query_head * 16
        full_groups = valid_tokens // 4
        remainder = valid_tokens % 4
        if full_groups:
            append(
                "dma",
                "SPLIT",
                {
                    "common": {
                        "src0": {
                            "addr": source,
                            "space": "l1",
                            "dtype": "int8",
                        },
                        "dst": {
                            "addr": destination,
                            "space": "l1",
                            "dtype": "int8",
                        },
                    },
                    "dma": {
                        "segment_count": full_groups,
                        "segment_bytes": 4,
                        "segment_stride": 8,
                    },
                },
            )
        if remainder:
            append(
                "dma",
                "COPY_1D",
                {
                    "common": {
                        "src0": {
                            "addr": source + full_groups * 4,
                            "space": "l1",
                            "dtype": "int8",
                        },
                        "dst": {
                            "addr": destination + full_groups * 8,
                            "space": "l1",
                            "dtype": "int8",
                        },
                    },
                    "dma": {"shape": [remainder], "count": remainder},
                },
            )

    copy_kv_prefix("key")
    for kv_head in range(8):
        append(
            "dma",
            "PACK",
            {
                "common": {
                    "src0": {
                        "addr": ATTN_KV_TILE_L1 + kv_head * 64,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "dst": f"{tensor_prefix}_head_stage",
                },
                "dma": {
                    "segment_count": valid_tokens,
                    "segment_bytes": 64,
                    "segment_stride": 512,
                },
            },
        )
        append(
            "dma",
            "TRANSPOSE_2D",
            {
                "common": {
                    "src0": f"{tensor_prefix}_head_stage",
                    "dst": f"{tensor_prefix}_transpose",
                },
                "dma": {"shape": [valid_tokens, 64]},
            },
        )
        append(
            "dma",
            "SPLIT",
            {
                "common": {
                    "src0": f"{tensor_prefix}_transpose",
                    "dst": f"{tensor_prefix}_b_panel",
                },
                "dma": {
                    "segment_count": 64,
                    "segment_bytes": valid_tokens,
                    "segment_stride": 16,
                },
            },
        )
        for query_subhead in range(2):
            query_head = kv_head * 2 + query_subhead
            a_panel = (
                ATTN_A_PANEL_0_L1
                if query_subhead == 0
                else ATTN_A_PANEL_1_L1
            )
            append(
                "dma",
                "SPLIT",
                {
                    "common": {
                        "src0": {
                            "addr": ATTN_Q_ROPE_I8_L1 + query_head * 64,
                            "space": "l1",
                            "dtype": "int8",
                        },
                        "dst": {
                            "addr": a_panel,
                            "space": "l1",
                            "dtype": "int8",
                        },
                    },
                    "dma": {
                        "segment_count": 16,
                        "segment_bytes": 4,
                        "segment_stride": 8,
                    },
                },
            )
            append(
                "matrix",
                "DIRECT_GEMM",
                {
                    "common": {
                        "src0": {
                            "addr": a_panel,
                            "space": "l1",
                            "dtype": "int8",
                        },
                        "src1": f"{tensor_prefix}_b_panel",
                        "dst": f"{tensor_prefix}_matrix_c",
                    },
                    "matrix": {
                        "m": 1,
                        "n": valid_tokens,
                        "k": 64,
                        "requant_shift": 0,
                        "accumulate_c": False,
                        "compact_a": True,
                        "compact_c": True,
                        "final_output": True,
                        "overflow_mode": "saturate",
                    },
                },
            )
            append(
                "complex",
                "REQUANTIZE",
                {
                    "common": {
                        "src0": f"{tensor_prefix}_matrix_c",
                        "dst": {
                            "addr": ATTN_SCORE_I8_L1 + query_head * 16,
                            "space": "l1",
                            "dtype": "int8",
                        },
                        "quant_params": f"{tensor_prefix}_score_requant_params",
                    },
                    "complex": {"rows": 1, "length": valid_tokens},
                },
            )

    for query_head in range(16):
        append(
            "complex",
            "SOFTMAX",
            {
                "common": {
                    "src0": {
                        "addr": ATTN_SCORE_I8_L1 + query_head * 16,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "dst": {
                        "addr": ATTN_PROBABILITY_I8_L1 + query_head * 16,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "quant_params": f"{tensor_prefix}_softmax_params",
                },
                "complex": {
                    "rows": 1,
                    "length": valid_tokens,
                    "valid_length": valid_tokens,
                    "function": "softmax",
                    "mask_mode": "none",
                },
            },
        )

    copy_kv_prefix("value")
    for kv_head in range(8):
        append(
            "dma",
            "PACK",
            {
                "common": {
                    "src0": {
                        "addr": ATTN_KV_TILE_L1 + kv_head * 64,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "dst": f"{tensor_prefix}_head_stage",
                },
                "dma": {
                    "segment_count": valid_tokens,
                    "segment_bytes": 64,
                    "segment_stride": 512,
                },
            },
        )
        for query_subhead, a_panel in enumerate(
            (ATTN_A_PANEL_0_L1, ATTN_A_PANEL_1_L1)
        ):
            pack_probability_a(kv_head * 2 + query_subhead, a_panel)
        for output_start in range(0, 64, 16):
            append(
                "dma",
                "PACK",
                {
                    "common": {
                        "src0": {
                            "addr": ATTN_HEAD_STAGE_L1 + output_start,
                            "space": "l1",
                            "dtype": "int8",
                        },
                        "dst": f"{tensor_prefix}_b_panel",
                    },
                    "dma": {
                        "segment_count": valid_tokens,
                        "segment_bytes": 16,
                        "segment_stride": 64,
                    },
                },
            )
            for query_subhead, a_panel in enumerate(
                (ATTN_A_PANEL_0_L1, ATTN_A_PANEL_1_L1)
            ):
                append(
                    "matrix",
                    "DIRECT_GEMM",
                    {
                        "common": {
                            "src0": {
                                "addr": a_panel,
                                "space": "l1",
                                "dtype": "int8",
                            },
                            "src1": f"{tensor_prefix}_b_panel",
                            "dst": {
                                "addr": (
                                    ATTN_MATRIX_C_L1
                                    + query_subhead * 256
                                    + output_start * 4
                                ),
                                "space": "l1",
                                "dtype": "int32",
                            },
                        },
                        "matrix": {
                            "m": 1,
                            "n": 16,
                            "k": valid_tokens,
                            "requant_shift": 0,
                            "accumulate_c": False,
                            "compact_a": True,
                            "compact_c": True,
                            "final_output": True,
                            "overflow_mode": "saturate",
                        },
                    },
                )
        for query_subhead, source_addr in enumerate(
            (ATTN_MATRIX_C_L1, ATTN_MATRIX_C_L1 + 256)
        ):
            query_head = kv_head * 2 + query_subhead
            append(
                "complex",
                "REQUANTIZE",
                {
                    "common": {
                        "src0": {
                            "addr": source_addr,
                            "space": "l1",
                            "dtype": "int32",
                        },
                        "dst": {
                            "addr": ATTN_CONTEXT_I8_L1 + query_head * 64,
                            "space": "l1",
                            "dtype": "int8",
                        },
                        "quant_params": f"{tensor_prefix}_context_requant_params",
                    },
                    "complex": {"rows": 1, "length": 64},
                },
            )

    if restore_kv_window:
        select_kv(initial_kv_window)
    if restore_weight_window:
        select_weight(initial_weight_window)
    for index, operation in enumerate(operations):
        operation["command_id"] = index % (npu_assembler.MAX_COMMAND_ID + 1)
    return {
        "schema_version": 1,
        "target": {
            "command_format": npu_assembler.COMMAND_FORMAT,
            "relocatable_gaddr": True,
            "compiler_managed_command_id_reuse": True,
        },
        "tensors": tensors,
        "operations": operations,
        "metadata": {
            "artifact_kind": "lfm2_attention_short_context_core_cmd128",
            "layer": layer_index,
            "valid_tokens": valid_tokens,
            "query_heads": 16,
            "kv_heads": 8,
            "head_width": 64,
            "gqa_query_heads_per_kv_head": 2,
            "context_l1_addr": ATTN_CONTEXT_I8_L1,
            "context_output_scale": float(entry["context_output_scale"]),
            "initial_weight_window": initial_weight_window,
            "final_weight_window": current_weight_window,
            "initial_kv_window": initial_kv_window,
            "final_kv_window": current_kv_window,
            "command_count": len(operations),
            "runtime_cpu_bytes_per_token": 0,
            "runtime_cpu_vector_math": False,
            "causal_mask_materialization": False,
            "fixed_valid_prefix": True,
            "short_context_only": True,
        },
    }


def build_attention_context_core_kernel_document(
    plan: Mapping[str, Any],
    layer_index: int,
    *,
    valid_tokens: int,
    initial_weight_window: int = 0,
    initial_kv_window: int = 0,
    restore_weight_window: bool = False,
    restore_kv_window: bool = True,
) -> dict[str, Any]:
    """Lower tiled GQA QK, sliced Softmax, and accumulating PV.

    ``valid_tokens`` is a compile-time decode-prefix length.  K/V records are
    fetched in contiguous 16-token tiles, then rearranged inside L1.  This
    preserves full-width DDR bursts while keeping Direct GEMM at its native
    1x16 decode shape.  Score and probability rows are padded to a 16-byte
    stride so every sliced-Complex command starts at an encodable L1 address.
    """

    layers = plan.get("layers")
    parameters = plan.get("attention_static_parameters")
    layout = plan.get("kv_cache_layout")
    if (
        not isinstance(layers, Sequence)
        or isinstance(layers, (str, bytes))
        or not isinstance(layer_index, int)
        or isinstance(layer_index, bool)
        or layer_index < 0
        or layer_index >= len(layers)
        or layers[layer_index].get("kind") != "attention"
    ):
        raise LFM2FrontendError("Attention core requires an Attention layer index")
    compiled_context = int(plan.get("target", {}).get("context_length", 0))
    if (
        not isinstance(valid_tokens, int)
        or isinstance(valid_tokens, bool)
        or valid_tokens < 1
        or valid_tokens > compiled_context
        or valid_tokens > 4096
    ):
        raise LFM2FrontendError(
            "tiled Attention core requires valid_tokens within the compiled "
            "context and hardware limit 1..4096"
        )
    if not isinstance(parameters, Mapping) or not isinstance(layout, Mapping):
        raise LFM2FrontendError(
            "Attention core requires calibrated parameters and a KV layout"
        )
    entry = parameters.get("entries", {}).get(str(layer_index))
    if not isinstance(entry, Mapping):
        raise LFM2FrontendError(f"layer {layer_index} has no Attention parameters")
    if any(
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 0
        or value >= MAX_WEIGHT_WINDOWS
        for value in (initial_weight_window, initial_kv_window)
    ):
        raise LFM2FrontendError("initial Attention address window is outside 0..15")
    kv_entries = {
        str(item["cache_kind"]): item
        for item in layout.get("entries", [])
        if int(item["layer"]) == layer_index
    }
    if set(kv_entries) != {"key", "value"}:
        raise LFM2FrontendError(
            f"layer {layer_index} does not have one key and one value cache"
        )
    if any(int(item["record_bytes"]) != 512 for item in kv_entries.values()):
        raise LFM2FrontendError("LFM2 GQA core requires 512-byte KV records")
    if valid_tokens > int(kv_entries["key"]["records"]):
        raise LFM2FrontendError("valid_tokens exceeds the compiled KV context")

    row_stride = _align_up(valid_tokens, 16)
    score_bytes = 16 * row_stride
    probability_bytes = 16 * row_stride
    if (
        ATTN_LONG_SCORE_I8_L1 + score_bytes > ATTN_LONG_PROBABILITY_I8_L1
        or ATTN_LONG_PROBABILITY_I8_L1 + probability_bytes > L1_BYTES
    ):
        raise LFM2FrontendError("tiled Attention score/probability storage exceeds L1")

    prefix = f"layer{layer_index}.attention_core_tiled_t{valid_tokens}"
    tensor_prefix = f"layer_{layer_index}_attention_core_tiled"
    tensors: dict[str, dict[str, Any]] = {
        f"{tensor_prefix}_query": {
            "addr": ATTN_Q_ROPE_I8_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_kv_tile": {
            "addr": ATTN_KV_TILE_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_head_stage": {
            "addr": ATTN_HEAD_STAGE_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_transpose": {
            "addr": ATTN_TRANSPOSE_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_b_panel": {
            "addr": ATTN_B_PANEL_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_matrix_c": {
            "addr": ATTN_LONG_MATRIX_C_L1,
            "space": "l1",
            "dtype": "int32",
        },
        f"{tensor_prefix}_context_accumulators": {
            "addr": ATTN_LONG_CONTEXT_ACC_L1,
            "space": "l1",
            "dtype": "int32",
        },
        f"{tensor_prefix}_query_a_panels": {
            "addr": ATTN_LONG_QUERY_A_PANELS_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_probability_a_panels": {
            "addr": ATTN_LONG_PROBABILITY_A_PANELS_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_scores": {
            "addr": ATTN_LONG_SCORE_I8_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_probabilities": {
            "addr": ATTN_LONG_PROBABILITY_I8_L1,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_context": {
            "addr": ATTN_CONTEXT_I8_L1,
            "space": "l1",
            "dtype": "int8",
        },
    }
    for index, name in enumerate(("score_requant", "softmax", "context_requant")):
        tensors[f"{tensor_prefix}_{name}_params"] = {
            "addr": ATTN_STATIC_PARAMS_L1 + (index + 3) * 64,
            "space": "l1",
            "dtype": "int32",
        }

    operations: list[dict[str, Any]] = []
    current_weight_window = initial_weight_window
    current_kv_window = initial_kv_window

    def append(engine: str, opcode: str, fields: dict[str, Any]) -> None:
        operations.append(
            {
                "name": f"{prefix}.{len(operations)}",
                "command_id": 0,
                "engine": engine,
                "opcode": opcode,
                "fields": fields,
                "flags": {"ordered": True},
            }
        )

    def select_weight(window: int) -> None:
        nonlocal current_weight_window
        if window != current_weight_window:
            append(
                "control",
                "SET_WEIGHT_WINDOW",
                {"control": {"weight_window": window}},
            )
            current_weight_window = window

    def select_kv(window: int) -> None:
        nonlocal current_kv_window
        if window != current_kv_window:
            append(
                "control", "SET_KV_WINDOW", {"control": {"kv_window": window}}
            )
            current_kv_window = window

    parameter_window = int(entry["weight_window"])
    select_weight(parameter_window)
    for name in ("score_requant", "softmax", "context_requant"):
        append(
            "dma",
            "COPY_1D",
            {
                "common": {
                    "src0": {
                        "addr": int(entry[f"{name}_window_byte_offset"]),
                        "space": "ddr",
                        "base_select": "weight",
                        "dtype": "int32",
                    },
                    "dst": f"{tensor_prefix}_{name}_params",
                },
                "dma": {"shape": [16], "count": 16},
            },
        )

    def copy_kv_tile(kind: str, token_start: int, token_count: int) -> None:
        cache = kv_entries[kind]
        select_kv(int(cache["address_window"]))
        append(
            "dma",
            "COPY_1D",
            {
                "common": {
                    "src0": {
                        "addr": int(cache["window_byte_offset"])
                        + token_start * 512,
                        "space": "ddr",
                        "base_select": "kv",
                        "dtype": "int8",
                    },
                    "dst": f"{tensor_prefix}_kv_tile",
                },
                "dma": {
                    "shape": [token_count * 512],
                    "count": token_count * 512,
                },
            },
        )

    def pack_head_from_kv(kv_head: int, token_count: int) -> None:
        append(
            "dma",
            "PACK",
            {
                "common": {
                    "src0": {
                        "addr": ATTN_KV_TILE_L1 + kv_head * 64,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "dst": f"{tensor_prefix}_head_stage",
                },
                "dma": {
                    "segment_count": token_count,
                    "segment_bytes": 64,
                    "segment_stride": 512,
                },
            },
        )

    def pack_compact_a(source: int, destination: int, count: int) -> None:
        full_groups = count // 4
        remainder = count % 4
        if full_groups:
            append(
                "dma",
                "SPLIT",
                {
                    "common": {
                        "src0": {"addr": source, "space": "l1", "dtype": "int8"},
                        "dst": {
                            "addr": destination,
                            "space": "l1",
                            "dtype": "int8",
                        },
                    },
                    "dma": {
                        "segment_count": full_groups,
                        "segment_bytes": 4,
                        "segment_stride": 8,
                    },
                },
            )
        if remainder:
            append(
                "dma",
                "COPY_1D",
                {
                    "common": {
                        "src0": {
                            "addr": source + full_groups * 4,
                            "space": "l1",
                            "dtype": "int8",
                        },
                        "dst": {
                            "addr": destination + full_groups * 8,
                            "space": "l1",
                            "dtype": "int8",
                        },
                    },
                    "dma": {"shape": [remainder], "count": remainder},
                },
            )

    for query_head in range(16):
        pack_compact_a(
            ATTN_Q_ROPE_I8_L1 + query_head * 64,
            ATTN_LONG_QUERY_A_PANELS_L1 + query_head * 128,
            64,
        )

    tile_ranges = [
        (start, min(16, valid_tokens - start))
        for start in range(0, valid_tokens, 16)
    ]
    for token_start, token_count in tile_ranges:
        copy_kv_tile("key", token_start, token_count)
        for kv_head in range(8):
            pack_head_from_kv(kv_head, token_count)
            append(
                "dma",
                "TRANSPOSE_2D",
                {
                    "common": {
                        "src0": f"{tensor_prefix}_head_stage",
                        "dst": f"{tensor_prefix}_transpose",
                    },
                    "dma": {"shape": [token_count, 64]},
                },
            )
            append(
                "dma",
                "SPLIT",
                {
                    "common": {
                        "src0": f"{tensor_prefix}_transpose",
                        "dst": f"{tensor_prefix}_b_panel",
                    },
                    "dma": {
                        "segment_count": 64,
                        "segment_bytes": token_count,
                        "segment_stride": 16,
                    },
                },
            )
            for query_subhead in range(2):
                query_head = kv_head * 2 + query_subhead
                append(
                    "matrix",
                    "DIRECT_GEMM",
                    {
                        "common": {
                            "src0": {
                                "addr": ATTN_LONG_QUERY_A_PANELS_L1
                                + query_head * 128,
                                "space": "l1",
                                "dtype": "int8",
                            },
                            "src1": f"{tensor_prefix}_b_panel",
                            "dst": f"{tensor_prefix}_matrix_c",
                        },
                        "matrix": {
                            "m": 1,
                            "n": token_count,
                            "k": 64,
                            "requant_shift": 0,
                            "accumulate_c": False,
                            "compact_a": True,
                            "compact_c": True,
                            "final_output": True,
                            "overflow_mode": "saturate",
                        },
                    },
                )
                append(
                    "complex",
                    "REQUANTIZE",
                    {
                        "common": {
                            "src0": f"{tensor_prefix}_matrix_c",
                            "dst": {
                                "addr": ATTN_LONG_SCORE_I8_L1
                                + query_head * row_stride
                                + token_start,
                                "space": "l1",
                                "dtype": "int8",
                            },
                            "quant_params": f"{tensor_prefix}_score_requant_params",
                        },
                        "complex": {"rows": 1, "length": token_count},
                    },
                )

    softmax_chunks = [
        (start, min(256, valid_tokens - start))
        for start in range(0, valid_tokens, 256)
    ]
    for query_head in range(16):
        phases = ("single",) if len(softmax_chunks) == 1 else (
            "reduce0",
            "reduce1",
            "output",
        )
        for phase in phases:
            for chunk_index, (start, count) in enumerate(softmax_chunks):
                if phase == "single":
                    slice_role = "single"
                else:
                    slice_role = (
                        f"{phase}_"
                        f"{'final' if chunk_index + 1 == len(softmax_chunks) else 'partial'}"
                    )
                append(
                    "complex",
                    "SOFTMAX",
                    {
                        "common": {
                            "src0": {
                                "addr": ATTN_LONG_SCORE_I8_L1
                                + query_head * row_stride
                                + start,
                                "space": "l1",
                                "dtype": "int8",
                            },
                            "dst": {
                                "addr": ATTN_LONG_PROBABILITY_I8_L1
                                + query_head * row_stride
                                + start,
                                "space": "l1",
                                "dtype": "int8",
                            },
                            "quant_params": f"{tensor_prefix}_softmax_params",
                        },
                        "complex": {
                            "rows": 1,
                            "length": count,
                            "valid_length": count,
                            "function": "softmax",
                            "mask_mode": "none",
                            "slice_role": slice_role,
                        },
                    },
                )

    for tile_index, (token_start, token_count) in enumerate(tile_ranges):
        copy_kv_tile("value", token_start, token_count)
        for query_head in range(16):
            pack_compact_a(
                ATTN_LONG_PROBABILITY_I8_L1
                + query_head * row_stride
                + token_start,
                ATTN_LONG_PROBABILITY_A_PANELS_L1 + query_head * 128,
                token_count,
            )
        for kv_head in range(8):
            pack_head_from_kv(kv_head, token_count)
            for output_start in range(0, 64, 16):
                append(
                    "dma",
                    "PACK",
                    {
                        "common": {
                            "src0": {
                                "addr": ATTN_HEAD_STAGE_L1 + output_start,
                                "space": "l1",
                                "dtype": "int8",
                            },
                            "dst": f"{tensor_prefix}_b_panel",
                        },
                        "dma": {
                            "segment_count": token_count,
                            "segment_bytes": 16,
                            "segment_stride": 64,
                        },
                    },
                )
                for query_subhead in range(2):
                    query_head = kv_head * 2 + query_subhead
                    append(
                        "matrix",
                        "DIRECT_GEMM",
                        {
                            "common": {
                                "src0": {
                                    "addr": ATTN_LONG_PROBABILITY_A_PANELS_L1
                                    + query_head * 128,
                                    "space": "l1",
                                    "dtype": "int8",
                                },
                                "src1": f"{tensor_prefix}_b_panel",
                                "dst": {
                                    "addr": ATTN_LONG_CONTEXT_ACC_L1
                                    + query_head * 256
                                    + output_start * 4,
                                    "space": "l1",
                                    "dtype": "int32",
                                },
                            },
                            "matrix": {
                                "m": 1,
                                "n": 16,
                                "k": token_count,
                                "requant_shift": 0,
                                "accumulate_c": tile_index != 0,
                                "compact_a": True,
                                "compact_c": True,
                                "final_output": True,
                                "overflow_mode": "saturate",
                            },
                        },
                    )

    for query_head in range(16):
        append(
            "complex",
            "REQUANTIZE",
            {
                "common": {
                    "src0": {
                        "addr": ATTN_LONG_CONTEXT_ACC_L1 + query_head * 256,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "dst": {
                        "addr": ATTN_CONTEXT_I8_L1 + query_head * 64,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "quant_params": f"{tensor_prefix}_context_requant_params",
                },
                "complex": {"rows": 1, "length": 64},
            },
        )

    if restore_kv_window:
        select_kv(initial_kv_window)
    if restore_weight_window:
        select_weight(initial_weight_window)
    for index, operation in enumerate(operations):
        operation["command_id"] = index % (npu_assembler.MAX_COMMAND_ID + 1)
    return {
        "schema_version": 1,
        "target": {
            "command_format": npu_assembler.COMMAND_FORMAT,
            "relocatable_gaddr": True,
            "compiler_managed_command_id_reuse": True,
        },
        "tensors": tensors,
        "operations": operations,
        "metadata": {
            "artifact_kind": "lfm2_attention_tiled_context_core_cmd128",
            "layer": layer_index,
            "valid_tokens": valid_tokens,
            "token_tile": 16,
            "softmax_slice": 256,
            "score_row_stride": row_stride,
            "query_heads": 16,
            "kv_heads": 8,
            "head_width": 64,
            "gqa_query_heads_per_kv_head": 2,
            "context_l1_addr": ATTN_CONTEXT_I8_L1,
            "context_output_scale": float(entry["context_output_scale"]),
            "initial_weight_window": initial_weight_window,
            "final_weight_window": current_weight_window,
            "initial_kv_window": initial_kv_window,
            "final_kv_window": current_kv_window,
            "command_count": len(operations),
            "runtime_cpu_bytes_per_token": 0,
            "runtime_cpu_vector_math": False,
            "causal_mask_materialization": False,
            "fixed_valid_prefix": True,
            "long_context_tiling": True,
            "pv_accumulates_across_tiles": len(tile_ranges) > 1,
        },
    }


def build_attention_mixer_layer_kernel_document(
    plan: Mapping[str, Any],
    layer_index: int,
    *,
    valid_tokens: int,
    input_residual_fp32_l1_addr: int,
    input_residual_int8_l1_addr: int,
    output_residual_fp32_l1_addr: int,
    output_residual_int8_l1_addr: int,
    position_l1_addr: int = KV_POSITION_L1,
    initial_weight_window: int = 0,
    restore_weight_window: bool = False,
) -> dict[str, Any]:
    """Compose one complete Attention mixer through its residual output.

    The caller selects this static program variant with ``valid_tokens`` equal
    to the decode position plus one.  The scalar position itself remains an
    L1-resident DMA index for RoPE/KV append; the CPU only chooses a prebuilt
    command image and writes that four-byte position value.
    """

    layers = plan.get("layers")
    attention_parameters = plan.get("attention_static_parameters")
    if (
        not isinstance(layers, Sequence)
        or isinstance(layers, (str, bytes))
        or not isinstance(layer_index, int)
        or isinstance(layer_index, bool)
        or layer_index < 0
        or layer_index >= len(layers)
        or layers[layer_index].get("kind") != "attention"
    ):
        raise LFM2FrontendError("Attention mixer requires an Attention layer")
    if not isinstance(attention_parameters, Mapping):
        raise LFM2FrontendError(
            "Attention mixer requires calibrated static parameters"
        )
    entry = attention_parameters.get("entries", {}).get(str(layer_index))
    if not isinstance(entry, Mapping):
        raise LFM2FrontendError(f"layer {layer_index} has no Attention parameters")
    residual_ranges: list[tuple[str, int, int]] = []
    for name, address, size in (
        ("input_residual_fp32_l1_addr", input_residual_fp32_l1_addr, 4096),
        ("input_residual_int8_l1_addr", input_residual_int8_l1_addr, 1024),
        ("output_residual_fp32_l1_addr", output_residual_fp32_l1_addr, 4096),
        ("output_residual_int8_l1_addr", output_residual_int8_l1_addr, 1024),
    ):
        if (
            not isinstance(address, int)
            or isinstance(address, bool)
            or address < 0
            or address % 16
            or address + size > L1_BYTES
        ):
            raise LFM2FrontendError(f"{name} is outside aligned L1 storage")
        if not (
            address + size <= ATTN_LONG_SCORE_I8_L1
            or address >= ATTN_LONG_PROBABILITY_I8_L1 + 16 * 4096
        ):
            raise LFM2FrontendError(
                f"{name} overlaps the reserved long Attention score/probability arena"
            )
        residual_ranges.append((name, address, address + size))
    residual_ranges.sort(key=lambda item: item[1])
    for left, right in zip(residual_ranges, residual_ranges[1:]):
        if left[2] > right[1]:
            raise LFM2FrontendError(
                f"Attention residual L1 ranges {left[0]!r} and {right[0]!r} overlap"
            )
    if (
        not isinstance(initial_weight_window, int)
        or isinstance(initial_weight_window, bool)
        or initial_weight_window < 0
        or initial_weight_window >= MAX_WEIGHT_WINDOWS
    ):
        raise LFM2FrontendError("initial Attention weight window is outside 0..15")

    front = build_attention_front_kernel_document(
        plan,
        layer_index,
        input_residual_int8_l1_addr=input_residual_int8_l1_addr,
        position_l1_addr=position_l1_addr,
        initial_weight_window=initial_weight_window,
        restore_weight_window=False,
    )
    core = build_attention_context_core_kernel_document(
        plan,
        layer_index,
        valid_tokens=valid_tokens,
        initial_weight_window=int(front["metadata"]["final_weight_window"]),
        initial_kv_window=int(front["metadata"]["final_kv_window"]),
        restore_weight_window=False,
        restore_kv_window=True,
    )
    output_linear = build_native_linear_kernel_document(
        plan,
        f"blk.{layer_index}.attn_output.weight",
        initial_weight_window=int(core["metadata"]["final_weight_window"]),
        restore_weight_window=False,
        activation_l1_addr=ATTN_CONTEXT_I8_L1,
        accumulator_l1_addr=LINEAR_ACC_L1,
    )

    prefix = f"layer{layer_index}.attention_mixer"
    tensor_prefix = f"layer_{layer_index}_attention_mixer"
    tensors: dict[str, dict[str, Any]] = {}
    operations: list[dict[str, Any]] = []

    def merge(document: Mapping[str, Any]) -> None:
        for name, tensor in document["tensors"].items():
            if name in tensors and tensors[name] != tensor:
                raise AssertionError(
                    f"layer {layer_index} Attention tensor {name!r} changed allocation"
                )
            tensors[name] = copy.deepcopy(tensor)
        operations.extend(copy.deepcopy(document["operations"]))

    merge(front)
    merge(core)
    merge(output_linear)
    tensors[f"{tensor_prefix}_input_residual_fp32"] = {
        "addr": input_residual_fp32_l1_addr,
        "space": "l1",
        "dtype": "int32",
    }
    tensors[f"{tensor_prefix}_output_residual_fp32"] = {
        "addr": output_residual_fp32_l1_addr,
        "space": "l1",
        "dtype": "int32",
    }
    tensors[f"{tensor_prefix}_output_residual_int8"] = {
        "addr": output_residual_int8_l1_addr,
        "space": "l1",
        "dtype": "int8",
    }
    tensors[f"{tensor_prefix}_residual_requant_params"] = {
        "addr": ATTN_STATIC_PARAMS_L1 + 6 * 64,
        "space": "l1",
        "dtype": "int32",
    }
    current_weight_window = int(output_linear["metadata"]["final_weight_window"])

    def append(engine: str, opcode: str, fields: dict[str, Any]) -> None:
        operations.append(
            {
                "name": f"{prefix}.{len(operations)}",
                "command_id": 0,
                "engine": engine,
                "opcode": opcode,
                "fields": fields,
                "flags": {"ordered": True},
            }
        )

    def select_weight(window: int) -> None:
        nonlocal current_weight_window
        if window != current_weight_window:
            append(
                "control",
                "SET_WEIGHT_WINDOW",
                {"control": {"weight_window": window}},
            )
            current_weight_window = window

    select_weight(int(entry["weight_window"]))
    append(
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": {
                    "addr": int(entry["mixer_residual_requant_window_byte_offset"]),
                    "space": "ddr",
                    "base_select": "weight",
                    "dtype": "int32",
                },
                "dst": f"{tensor_prefix}_residual_requant_params",
            },
            "dma": {"shape": [16], "count": 16},
        },
    )
    for start in range(0, 1024, 256):
        append(
            "complex",
            "FP32_ADD",
            {
                "common": {
                    "src0": {
                        "addr": input_residual_fp32_l1_addr + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "src1": {
                        "addr": LINEAR_ACC_L1 + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "dst": {
                        "addr": output_residual_fp32_l1_addr + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                },
                "complex": {"rows": 1, "length": 256},
            },
        )
    for start in range(0, 1024, 256):
        append(
            "complex",
            "FP32_REQUANTIZE",
            {
                "common": {
                    "src0": {
                        "addr": output_residual_fp32_l1_addr + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "dst": {
                        "addr": output_residual_int8_l1_addr + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "quant_params": f"{tensor_prefix}_residual_requant_params",
                },
                "complex": {"rows": 1, "length": 256},
            },
        )
    if restore_weight_window:
        select_weight(initial_weight_window)
    for index, operation in enumerate(operations):
        operation["command_id"] = index % (npu_assembler.MAX_COMMAND_ID + 1)
    return {
        "schema_version": 1,
        "target": {
            "command_format": npu_assembler.COMMAND_FORMAT,
            "relocatable_gaddr": True,
            "compiler_managed_command_id_reuse": True,
        },
        "tensors": tensors,
        "operations": operations,
        "metadata": {
            "artifact_kind": "lfm2_attention_mixer_layer_cmd128",
            "layer": layer_index,
            "valid_tokens": valid_tokens,
            "position_contract": "runtime_position_equals_valid_tokens_minus_one",
            "input_residual_fp32_l1_addr": input_residual_fp32_l1_addr,
            "input_residual_int8_l1_addr": input_residual_int8_l1_addr,
            "output_residual_fp32_l1_addr": output_residual_fp32_l1_addr,
            "output_residual_int8_l1_addr": output_residual_int8_l1_addr,
            "output_residual_int8_scale": float(
                entry["mixer_residual_output_scale"]
            ),
            "initial_weight_window": initial_weight_window,
            "final_weight_window": current_weight_window,
            "final_kv_window": int(core["metadata"]["final_kv_window"]),
            "command_count": len(operations),
            "runtime_cpu_bytes_per_token": 0,
            "intermediate_cpu_copy_bytes": 0,
            "runtime_cpu_vector_math": False,
        },
    }


def build_attention_layer_kernel_document(
    plan: Mapping[str, Any],
    layer_index: int,
    *,
    valid_tokens: int,
    input_residual_fp32_l1_addr: int,
    input_residual_int8_l1_addr: int,
    output_residual_fp32_l1_addr: int,
    output_residual_int8_l1_addr: int,
    position_l1_addr: int = KV_POSITION_L1,
    initial_weight_window: int = 0,
    restore_weight_window: bool = False,
    mixer_residual_fp32_l1_addr: int = LAYER_MIXER_FP32_L1,
    mixer_residual_int8_l1_addr: int = LAYER_MIXER_INT8_L1,
    ffn_linear_pipelines: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compose a full Attention mixer and its same-layer SwiGLU FFN."""

    mixer = build_attention_mixer_layer_kernel_document(
        plan,
        layer_index,
        valid_tokens=valid_tokens,
        input_residual_fp32_l1_addr=input_residual_fp32_l1_addr,
        input_residual_int8_l1_addr=input_residual_int8_l1_addr,
        output_residual_fp32_l1_addr=mixer_residual_fp32_l1_addr,
        output_residual_int8_l1_addr=mixer_residual_int8_l1_addr,
        position_l1_addr=position_l1_addr,
        initial_weight_window=initial_weight_window,
        restore_weight_window=False,
    )
    ffn = build_ffn_layer_kernel_document(
        plan,
        layer_index,
        input_residual_fp32_l1_addr=mixer_residual_fp32_l1_addr,
        input_residual_int8_l1_addr=mixer_residual_int8_l1_addr,
        output_residual_fp32_l1_addr=output_residual_fp32_l1_addr,
        output_residual_int8_l1_addr=output_residual_int8_l1_addr,
        initial_weight_window=int(mixer["metadata"]["final_weight_window"]),
        restore_weight_window=False,
        linear_pipelines=ffn_linear_pipelines,
    )
    expected_ffn_input_scale = float(
        plan["calibration"]["activation_scales"][
            f"layer_{layer_index}_mixer_residual"
        ]
    )
    if float(mixer["metadata"]["output_residual_int8_scale"]) != (
        expected_ffn_input_scale
    ):
        raise LFM2FrontendError(
            f"layer {layer_index} Attention mixer scale does not match FFN input"
        )
    tensors = copy.deepcopy(mixer["tensors"])
    for name, tensor in ffn["tensors"].items():
        if name in tensors and tensors[name] != tensor:
            raise AssertionError(
                f"layer {layer_index} Attention tensor {name!r} changed allocation"
            )
        tensors[name] = copy.deepcopy(tensor)
    operations = copy.deepcopy(mixer["operations"])
    operations.extend(copy.deepcopy(ffn["operations"]))
    final_weight_window = int(ffn["metadata"]["final_weight_window"])
    if restore_weight_window and final_weight_window != initial_weight_window:
        operations.append(
            {
                "name": f"layer{layer_index}.restore_weight_window",
                "command_id": 0,
                "engine": "control",
                "opcode": "SET_WEIGHT_WINDOW",
                "fields": {
                    "control": {"weight_window": initial_weight_window}
                },
                "flags": {"ordered": True},
            }
        )
        final_weight_window = initial_weight_window
    for index, operation in enumerate(operations):
        operation["command_id"] = index % (npu_assembler.MAX_COMMAND_ID + 1)
    return {
        "schema_version": 1,
        "target": {
            "command_format": npu_assembler.COMMAND_FORMAT,
            "relocatable_gaddr": True,
            "compiler_managed_command_id_reuse": True,
        },
        "tensors": tensors,
        "operations": operations,
        "metadata": {
            "artifact_kind": "lfm2_complete_attention_layer_kernel_cmd128",
            "layer": layer_index,
            "valid_tokens": valid_tokens,
            "position_contract": "runtime_position_equals_valid_tokens_minus_one",
            "input_residual_fp32_l1_addr": input_residual_fp32_l1_addr,
            "input_residual_int8_l1_addr": input_residual_int8_l1_addr,
            "mixer_residual_fp32_l1_addr": mixer_residual_fp32_l1_addr,
            "mixer_residual_int8_l1_addr": mixer_residual_int8_l1_addr,
            "output_residual_fp32_l1_addr": output_residual_fp32_l1_addr,
            "output_residual_int8_l1_addr": output_residual_int8_l1_addr,
            "output_residual_int8_scale": float(
                ffn["metadata"]["output_residual_int8_scale"]
            ),
            "initial_weight_window": initial_weight_window,
            "final_weight_window": final_weight_window,
            "final_kv_window": int(mixer["metadata"]["final_kv_window"]),
            "dependency_scheduled": bool(
                ffn["metadata"].get("dependency_scheduled", False)
            ),
            "ffn_linear_pipeline_roles": copy.deepcopy(
                ffn["metadata"].get("linear_pipeline_roles", [])
            ),
            "ffn_linear_pipelines": copy.deepcopy(
                ffn["metadata"].get("linear_pipelines", {})
            ),
            "command_count": len(operations),
            "runtime_cpu_bytes_per_token": 0,
            "intermediate_cpu_copy_bytes": 0,
            "runtime_cpu_vector_math": False,
        },
    }


def build_shortconv_mixer_layer_kernel_document(
    plan: Mapping[str, Any],
    layer_index: int,
    *,
    input_residual_fp32_l1_addr: int,
    input_residual_int8_l1_addr: int,
    output_residual_fp32_l1_addr: int,
    output_residual_int8_l1_addr: int,
    persistent_state_l1_addr: int,
    initial_weight_window: int = 0,
    restore_weight_window: bool = False,
    norm_output_l1_addr: int = FIRST_NORM_OUTPUT_L1,
    norm_gamma_l1_addr: int = FIRST_NORM_GAMMA_L1,
    norm_params_l1_addr: int = FIRST_NORM_PARAMS_L1,
    core_l1_base: int = FIRST_SHORTCONV_CORE_L1,
    core_params_l1_addr: int = FIRST_SHORTCONV_REQUANT_PARAMS_L1,
    residual_params_l1_addr: int = FIRST_MIXER_REQUANT_PARAMS_L1,
) -> dict[str, Any]:
    """Lower one calibrated ShortConv mixer with persistent L1 state."""

    layers = plan.get("layers")
    rms_parameters = plan.get("rmsnorm_static_parameters")
    shortconv_parameters = plan.get("shortconv_static_parameters")
    if not isinstance(layers, Sequence) or isinstance(layers, (str, bytes)):
        raise LFM2FrontendError("ShortConv lowering requires model layer topology")
    if (
        not isinstance(layer_index, int)
        or isinstance(layer_index, bool)
        or layer_index < 0
        or layer_index >= len(layers)
        or layers[layer_index].get("kind") != "shortconv"
    ):
        raise LFM2FrontendError("ShortConv layer index does not name a ShortConv layer")
    if not isinstance(rms_parameters, Mapping) or not isinstance(
        shortconv_parameters, Mapping
    ):
        raise LFM2FrontendError(
            "ShortConv lowering requires calibrated static parameters"
        )
    norm_name = f"layer_{layer_index}_mixer_norm"
    norm_entry = rms_parameters["entries"].get(norm_name)
    shortconv_entry = shortconv_parameters["entries"].get(str(layer_index))
    if not isinstance(norm_entry, Mapping) or not isinstance(
        shortconv_entry, Mapping
    ):
        raise LFM2FrontendError(
            f"layer {layer_index} has no static ShortConv parameters"
        )
    norm_description = build_real_rmsnorm_description(
        str(plan["model"]["source"]), plan, norm_name
    )
    norm_metadata = norm_description["metadata"]
    if list(norm_metadata["shape"]) != [1, 1024]:
        raise LFM2FrontendError(
            f"layer {layer_index} mixer Norm must have shape [1,1024]"
        )
    if float(norm_metadata["output_scale"]) != float(
        plan["linear_plans"][f"blk.{layer_index}.shortconv.in_proj.weight"][
            "activation_scale"
        ]
    ):
        raise LFM2FrontendError(
            f"layer {layer_index} mixer Norm scale does not match in-proj"
        )
    for name, address, size, alignment in (
        ("input_residual_fp32_l1_addr", input_residual_fp32_l1_addr, 4096, 16),
        ("input_residual_int8_l1_addr", input_residual_int8_l1_addr, 1024, 16),
        ("output_residual_fp32_l1_addr", output_residual_fp32_l1_addr, 4096, 16),
        ("output_residual_int8_l1_addr", output_residual_int8_l1_addr, 1024, 16),
        ("persistent_state_l1_addr", persistent_state_l1_addr, SHORTCONV_STATE_BYTES, 256),
        ("norm_output_l1_addr", norm_output_l1_addr, 1024, 16),
        ("norm_gamma_l1_addr", norm_gamma_l1_addr, 1024, 16),
        ("norm_params_l1_addr", norm_params_l1_addr, 64, 16),
        ("core_l1_base", core_l1_base, 1, 256),
        ("core_params_l1_addr", core_params_l1_addr, 64, 16),
        ("residual_params_l1_addr", residual_params_l1_addr, 64, 16),
    ):
        if (
            not isinstance(address, int)
            or isinstance(address, bool)
            or address < 0
            or address % alignment
            or address + size > L1_BYTES
        ):
            raise LFM2FrontendError(f"{name} is outside aligned L1 storage")
    if (
        not isinstance(initial_weight_window, int)
        or isinstance(initial_weight_window, bool)
        or initial_weight_window < 0
        or initial_weight_window >= MAX_WEIGHT_WINDOWS
    ):
        raise LFM2FrontendError("initial mixer weight window is outside 0..15")

    prefix = f"layer{layer_index}.shortconv_mixer"
    tensor_prefix = f"layer_{layer_index}_shortconv_mixer"
    tensors: dict[str, dict[str, Any]] = {
        f"{tensor_prefix}_input_residual_fp32": {
            "addr": input_residual_fp32_l1_addr,
            "space": "l1",
            "dtype": "int32",
        },
        f"{tensor_prefix}_input_residual_int8": {
            "addr": input_residual_int8_l1_addr,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_norm_gamma": {
            "addr": norm_gamma_l1_addr,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_norm_params": {
            "addr": norm_params_l1_addr,
            "space": "l1",
            "dtype": "int32",
        },
        f"{tensor_prefix}_norm_output": {
            "addr": norm_output_l1_addr,
            "space": "l1",
            "dtype": "int8",
        },
        f"{tensor_prefix}_in_proj_requant_params": {
            "addr": core_params_l1_addr,
            "space": "l1",
            "dtype": "int32",
        },
        f"{tensor_prefix}_residual_requant_params": {
            "addr": residual_params_l1_addr,
            "space": "l1",
            "dtype": "int32",
        },
        f"layer_{layer_index}_shortconv_state": {
            "addr": persistent_state_l1_addr,
            "space": "l1",
            "dtype": "int32",
            "region_bytes": SHORTCONV_STATE_BYTES,
        },
        f"{tensor_prefix}_output_residual_fp32": {
            "addr": output_residual_fp32_l1_addr,
            "space": "l1",
            "dtype": "int32",
        },
        f"{tensor_prefix}_output_residual_int8": {
            "addr": output_residual_int8_l1_addr,
            "space": "l1",
            "dtype": "int8",
        },
    }
    operations: list[dict[str, Any]] = []
    current_window = initial_weight_window

    def append(engine: str, opcode: str, fields: dict[str, Any]) -> None:
        operations.append(
            {
                "name": f"{prefix}.{len(operations)}",
                "command_id": 0,
                "engine": engine,
                "opcode": opcode,
                "fields": fields,
                "flags": {"ordered": True},
            }
        )

    def select_window(window: int) -> None:
        nonlocal current_window
        if window == current_window:
            return
        append(
            "control",
            "SET_WEIGHT_WINDOW",
            {"control": {"weight_window": window}},
        )
        current_window = window

    select_window(int(norm_entry["weight_window"]))
    append(
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": {
                    "addr": int(norm_entry["gamma_codes_window_byte_offset"]),
                    "space": "ddr",
                    "base_select": "weight",
                    "dtype": "int8",
                },
                "dst": f"{tensor_prefix}_norm_gamma",
            },
            "dma": {"shape": [1024], "count": 1024},
        },
    )
    append(
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": {
                    "addr": int(norm_entry["qnorm_window_byte_offset"]),
                    "space": "ddr",
                    "base_select": "weight",
                    "dtype": "int32",
                },
                "dst": f"{tensor_prefix}_norm_params",
            },
            "dma": {"shape": [16], "count": 16},
        },
    )
    phases = (
        "reduce0_partial",
        "reduce0_partial",
        "reduce0_partial",
        "reduce0_final",
        "output_partial",
        "output_partial",
        "output_partial",
        "output_final",
    )
    for phase_index, slice_role in enumerate(phases):
        start = (phase_index % 4) * 256
        append(
            "complex",
            "NORM",
            {
                "common": {
                    "src0": {
                        "addr": input_residual_int8_l1_addr + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "src1": {
                        "addr": norm_gamma_l1_addr + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "dst": {
                        "addr": norm_output_l1_addr + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "quant_params": f"{tensor_prefix}_norm_params",
                },
                "complex": {
                    "rows": 1,
                    "length": 256,
                    "function": "rmsnorm",
                    "slice_role": slice_role,
                },
            },
        )

    def append_linear(tensor_name: str, activation_addr: int) -> None:
        nonlocal current_window
        linear = build_native_linear_kernel_document(
            plan,
            tensor_name,
            initial_weight_window=current_window,
            restore_weight_window=False,
            activation_l1_addr=activation_addr,
            accumulator_l1_addr=LINEAR_ACC_L1,
        )
        for name, tensor in linear["tensors"].items():
            if name in tensors and tensors[name] != tensor:
                raise AssertionError(
                    f"layer {layer_index} ShortConv tensor {name!r} changed"
                )
            tensors[name] = tensor
        operations.extend(copy.deepcopy(linear["operations"]))
        current_window = int(linear["metadata"]["final_weight_window"])

    append_linear(
        f"blk.{layer_index}.shortconv.in_proj.weight", norm_output_l1_addr
    )
    select_window(int(shortconv_entry["weight_window"]))
    append(
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": {
                    "addr": int(
                        shortconv_entry["in_proj_requant_window_byte_offset"]
                    ),
                    "space": "ddr",
                    "base_select": "weight",
                    "dtype": "int32",
                },
                "dst": f"{tensor_prefix}_in_proj_requant_params",
            },
            "dma": {"shape": [16], "count": 16},
        },
    )

    core_description = build_real_shortconv_core_description(
        str(plan["model"]["source"]),
        plan,
        layer_index,
        input_gate_accumulator_scale=float(
            shortconv_entry["input_gate_accumulator_scale"]
        ),
        conv_output_scale=float(shortconv_entry["conv_output_scale"]),
        gated_accumulator_scale=float(
            shortconv_entry["output_gate_accumulator_scale"]
        ),
        output_scale=float(shortconv_entry["output_scale"]),
    )
    core = tvm_relax_backend.compile_relax_function(
        core_description,
        npu_model_compiler.TargetConfig(),
        source_name=f"lfm2_layer{layer_index}_shortconv_core.json",
    )
    original_base = int(core.runtime["l1_base"])
    delta = core_l1_base - original_base
    relocated_end = int(core.runtime["l1_allocation_end"]) + delta
    if delta < 0 or relocated_end > L1_BYTES:
        raise LFM2FrontendError(
            f"layer {layer_index} ShortConv core exceeds L1 capacity"
        )
    if not (
        persistent_state_l1_addr + SHORTCONV_STATE_BYTES <= core_l1_base
        or persistent_state_l1_addr >= relocated_end
    ):
        raise LFM2FrontendError(
            f"layer {layer_index} persistent ShortConv state overlaps scratch"
        )
    core_tensors = copy.deepcopy(core.low_ir["tensors"])
    original_state_addr = int(core_tensors["state"]["addr"])
    for tensor in core_tensors.values():
        tensor["addr"] = int(tensor["addr"]) + delta
    scratch_state_addr = original_state_addr + delta
    core_tensors.pop("state")
    for name, tensor in core_tensors.items():
        if name in tensors and tensors[name] != tensor:
            raise AssertionError(
                f"layer {layer_index} ShortConv core tensor {name!r} changed"
            )
        tensors[name] = tensor

    gate_names = ("b_gate", "c_gate", "x_gate")
    for gate_index, gate_name in enumerate(gate_names):
        destination = int(core_tensors[gate_name]["addr"])
        for tile in range(4):
            append(
                "complex",
                "FP32_REQUANTIZE",
                {
                    "common": {
                        "src0": {
                            "addr": LINEAR_ACC_L1
                            + gate_index * 1024 * 4
                            + tile * 256 * 4,
                            "space": "l1",
                            "dtype": "int32",
                        },
                        "dst": {
                            "addr": destination + tile * 256,
                            "space": "l1",
                            "dtype": "int8",
                        },
                        "quant_params": f"{tensor_prefix}_in_proj_requant_params",
                    },
                    "complex": {"rows": 1, "length": 256},
                },
            )

    constant_offsets = {
        "conv_scales": int(shortconv_entry["conv_window_byte_offset"]),
        "__qfp32_requant_params_0": int(
            shortconv_entry["conv_requant_window_byte_offset"]
        ),
        "__qrequant_params_1": int(
            shortconv_entry["output_requant_window_byte_offset"]
        ),
    }
    for source_operation in core.low_ir["operations"]:
        name = str(source_operation["name"])
        if name.startswith("__load_input_") or name.startswith("__store_output_"):
            continue
        operation = _relocate_l1_value(copy.deepcopy(source_operation), delta)
        operation["name"] = f"{prefix}.core.{name}"
        operation.pop("wait_events", None)
        operation.pop("signal_event", None)
        operation["flags"] = {"ordered": True}
        if name.startswith("__load_constant_"):
            constant_name = str(operation.get("planning", {}).get("constant_name"))
            if constant_name not in constant_offsets:
                raise LFM2FrontendError(
                    f"unmapped layer {layer_index} ShortConv constant "
                    f"{constant_name!r}"
                )
            operation["fields"]["common"]["src0"]["addr"] = (
                constant_offsets[constant_name]
            )
            operation["fields"]["common"]["src0"]["base_select"] = "weight"
        elif name.startswith("update_state_tile_"):
            source = operation["fields"]["common"].get("src0")
            if (
                isinstance(source, dict)
                and source.get("space") == "l1"
                and scratch_state_addr
                <= int(source["addr"])
                < scratch_state_addr + SHORTCONV_STATE_BYTES
            ):
                source["addr"] = (
                    persistent_state_l1_addr
                    + int(source["addr"])
                    - scratch_state_addr
                )
        operations.append(operation)

    next_state_addr = int(core_tensors["next_state"]["addr"])
    append(
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": {
                    "addr": next_state_addr,
                    "space": "l1",
                    "dtype": "int32",
                },
                "dst": {
                    "addr": persistent_state_l1_addr,
                    "space": "l1",
                    "dtype": "int32",
                },
            },
            "dma": {
                "shape": [SHORTCONV_STATE_BYTES // 4],
                "count": SHORTCONV_STATE_BYTES // 4,
            },
        },
    )

    core_output_addr = int(core_tensors["output_int8"]["addr"])
    append_linear(
        f"blk.{layer_index}.shortconv.out_proj.weight", core_output_addr
    )
    select_window(int(shortconv_entry["weight_window"]))
    append(
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": {
                    "addr": int(
                        shortconv_entry[
                            "mixer_residual_requant_window_byte_offset"
                        ]
                    ),
                    "space": "ddr",
                    "base_select": "weight",
                    "dtype": "int32",
                },
                "dst": f"{tensor_prefix}_residual_requant_params",
            },
            "dma": {"shape": [16], "count": 16},
        },
    )
    for start in range(0, 1024, 256):
        append(
            "complex",
            "FP32_ADD",
            {
                "common": {
                    "src0": {
                        "addr": input_residual_fp32_l1_addr + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "src1": {
                        "addr": LINEAR_ACC_L1 + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "dst": {
                        "addr": output_residual_fp32_l1_addr + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                },
                "complex": {"rows": 1, "length": 256},
            },
        )
    for start in range(0, 1024, 256):
        append(
            "complex",
            "FP32_REQUANTIZE",
            {
                "common": {
                    "src0": {
                        "addr": output_residual_fp32_l1_addr + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "dst": {
                        "addr": output_residual_int8_l1_addr + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "quant_params": f"{tensor_prefix}_residual_requant_params",
                },
                "complex": {"rows": 1, "length": 256},
            },
        )
    if restore_weight_window:
        select_window(initial_weight_window)
    for index, operation in enumerate(operations):
        operation["command_id"] = index % (npu_assembler.MAX_COMMAND_ID + 1)
    return {
        "schema_version": 1,
        "target": {
            "command_format": npu_assembler.COMMAND_FORMAT,
            "relocatable_gaddr": True,
            "compiler_managed_command_id_reuse": True,
        },
        "tensors": tensors,
        "operations": operations,
        "metadata": {
            "artifact_kind": "lfm2_shortconv_mixer_layer_kernel_cmd128",
            "layer": layer_index,
            "input_residual_fp32_l1_addr": input_residual_fp32_l1_addr,
            "input_residual_int8_l1_addr": input_residual_int8_l1_addr,
            "output_residual_fp32_l1_addr": output_residual_fp32_l1_addr,
            "output_residual_int8_l1_addr": output_residual_int8_l1_addr,
            "output_residual_int8_scale": float(
                shortconv_entry["mixer_residual_output_scale"]
            ),
            "persistent_state_l1_addr": persistent_state_l1_addr,
            "persistent_state_bytes": SHORTCONV_STATE_BYTES,
            "initial_weight_window": initial_weight_window,
            "final_weight_window": current_window,
            "command_count": len(operations),
            "runtime_cpu_bytes_per_token": 0,
            "intermediate_cpu_copy_bytes": 0,
            "runtime_cpu_vector_math": False,
        },
    }


def build_shortconv_layer_kernel_document(
    plan: Mapping[str, Any],
    layer_index: int,
    *,
    input_residual_fp32_l1_addr: int,
    input_residual_int8_l1_addr: int,
    output_residual_fp32_l1_addr: int,
    output_residual_int8_l1_addr: int,
    persistent_state_l1_addr: int,
    initial_weight_window: int = 0,
    restore_weight_window: bool = False,
    mixer_residual_fp32_l1_addr: int = LAYER_MIXER_FP32_L1,
    mixer_residual_int8_l1_addr: int = LAYER_MIXER_INT8_L1,
    ffn_linear_pipelines: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compose one complete ShortConv mixer and SwiGLU FFN layer."""

    mixer = build_shortconv_mixer_layer_kernel_document(
        plan,
        layer_index,
        input_residual_fp32_l1_addr=input_residual_fp32_l1_addr,
        input_residual_int8_l1_addr=input_residual_int8_l1_addr,
        output_residual_fp32_l1_addr=mixer_residual_fp32_l1_addr,
        output_residual_int8_l1_addr=mixer_residual_int8_l1_addr,
        persistent_state_l1_addr=persistent_state_l1_addr,
        initial_weight_window=initial_weight_window,
        restore_weight_window=False,
    )
    ffn = build_ffn_layer_kernel_document(
        plan,
        layer_index,
        input_residual_fp32_l1_addr=mixer_residual_fp32_l1_addr,
        input_residual_int8_l1_addr=mixer_residual_int8_l1_addr,
        output_residual_fp32_l1_addr=output_residual_fp32_l1_addr,
        output_residual_int8_l1_addr=output_residual_int8_l1_addr,
        initial_weight_window=int(mixer["metadata"]["final_weight_window"]),
        restore_weight_window=False,
        linear_pipelines=ffn_linear_pipelines,
    )
    expected_ffn_input_scale = float(
        plan["calibration"]["activation_scales"][
            f"layer_{layer_index}_mixer_residual"
        ]
    )
    if float(mixer["metadata"]["output_residual_int8_scale"]) != (
        expected_ffn_input_scale
    ):
        raise LFM2FrontendError(
            f"layer {layer_index} mixer output scale does not match FFN input"
        )
    tensors = copy.deepcopy(mixer["tensors"])
    for name, tensor in ffn["tensors"].items():
        if name in tensors and tensors[name] != tensor:
            raise AssertionError(
                f"layer {layer_index} composed tensor {name!r} changed allocation"
            )
        tensors[name] = copy.deepcopy(tensor)
    operations = copy.deepcopy(mixer["operations"])
    operations.extend(copy.deepcopy(ffn["operations"]))
    final_window = int(ffn["metadata"]["final_weight_window"])
    if restore_weight_window and final_window != initial_weight_window:
        operations.append(
            {
                "name": f"layer{layer_index}.restore_weight_window",
                "command_id": 0,
                "engine": "control",
                "opcode": "SET_WEIGHT_WINDOW",
                "fields": {
                    "control": {"weight_window": initial_weight_window}
                },
                "flags": {"ordered": True},
            }
        )
        final_window = initial_weight_window
    for index, operation in enumerate(operations):
        operation["command_id"] = index % (npu_assembler.MAX_COMMAND_ID + 1)
    return {
        "schema_version": 1,
        "target": {
            "command_format": npu_assembler.COMMAND_FORMAT,
            "relocatable_gaddr": True,
            "compiler_managed_command_id_reuse": True,
        },
        "tensors": tensors,
        "operations": operations,
        "metadata": {
            "artifact_kind": "lfm2_complete_shortconv_layer_kernel_cmd128",
            "layer": layer_index,
            "input_residual_fp32_l1_addr": input_residual_fp32_l1_addr,
            "input_residual_int8_l1_addr": input_residual_int8_l1_addr,
            "mixer_residual_fp32_l1_addr": mixer_residual_fp32_l1_addr,
            "mixer_residual_int8_l1_addr": mixer_residual_int8_l1_addr,
            "output_residual_fp32_l1_addr": output_residual_fp32_l1_addr,
            "output_residual_int8_l1_addr": output_residual_int8_l1_addr,
            "output_residual_int8_scale": float(
                ffn["metadata"]["output_residual_int8_scale"]
            ),
            "persistent_state_l1_addr": persistent_state_l1_addr,
            "persistent_state_bytes": SHORTCONV_STATE_BYTES,
            "initial_weight_window": initial_weight_window,
            "final_weight_window": final_window,
            "dependency_scheduled": bool(
                ffn["metadata"].get("dependency_scheduled", False)
            ),
            "ffn_linear_pipeline_roles": copy.deepcopy(
                ffn["metadata"].get("linear_pipeline_roles", [])
            ),
            "ffn_linear_pipelines": copy.deepcopy(
                ffn["metadata"].get("linear_pipelines", {})
            ),
            "command_count": len(operations),
            "runtime_cpu_bytes_per_token": 0,
            "intermediate_cpu_copy_bytes": 0,
            "runtime_cpu_vector_math": False,
            "whole_token_executable": False,
        },
    }


def build_static_decode_position_kernel_document(
    plan: Mapping[str, Any],
    *,
    position: int,
    position_l1_addr: int = KV_POSITION_L1,
) -> dict[str, Any]:
    """Emit the one-word static position handoff after embedding lookup.

    ``EMBED_INDEX_L1`` and ``KV_POSITION_L1`` intentionally alias.  The host
    writes only the four-byte next-token ID before launch; after GATHER_ND has
    consumed it, this DMA FILL writes the compile-time position used by RoPE
    and KV append.  No host write is needed between the embedding and any
    Attention layer.
    """

    target = plan.get("target")
    if not isinstance(target, Mapping):
        raise LFM2FrontendError("static decode position requires target metadata")
    context_length = int(target.get("context_length", 0))
    if (
        not isinstance(position, int)
        or isinstance(position, bool)
        or position < 0
        or position >= context_length
        or position > 4095
    ):
        raise LFM2FrontendError("decode position is outside the compiled context")
    if (
        not isinstance(position_l1_addr, int)
        or isinstance(position_l1_addr, bool)
        or position_l1_addr < 0
        or position_l1_addr % 16
        or position_l1_addr + 4 > L1_BYTES
    ):
        raise LFM2FrontendError("static decode position slot is outside aligned L1")
    return {
        "schema_version": 1,
        "target": {
            "command_format": npu_assembler.COMMAND_FORMAT,
            "relocatable_gaddr": True,
            "compiler_managed_command_id_reuse": True,
        },
        "tensors": {
            "decode_position": {
                "addr": position_l1_addr,
                "space": "l1",
                "dtype": "int32",
            }
        },
        "operations": [
            {
                "name": "decode.position.fill",
                "command_id": 0,
                "engine": "dma",
                "opcode": "FILL",
                "fields": {
                    "common": {"dst": "decode_position", "dst_dtype": "int32"},
                    "dma": {"shape": [1], "count": 1, "fill_value": position},
                },
                "flags": {"ordered": True},
            }
        ],
        "metadata": {
            "artifact_kind": "lfm2_static_decode_position_cmd128",
            "position": position,
            "position_l1_addr": position_l1_addr,
            "command_count": 1,
            "runtime_cpu_bytes_per_token": 0,
            "intermediate_cpu_copy_bytes": 0,
            "runtime_cpu_vector_math": False,
        },
    }


def _static_decode_shortconv_state_init_contract(
    shortconv_states: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate the compiler-owned ShortConv ranges for one NPU init launch.

    The state initializer deliberately emits one DMA FILL for each manifest
    range instead of coalescing adjacent ranges.  The current ten ranges are
    contiguous, but preserving those boundaries makes the command image safe
    if a future L1 allocator leaves a hole for another persistent object: no
    initializer command may silently clear memory that the manifest did not
    identify as ShortConv history.
    """

    if not isinstance(shortconv_states, Sequence) or isinstance(
        shortconv_states, (str, bytes)
    ):
        raise LFM2FrontendError(
            "static decode state initialization requires ShortConv state ranges"
        )
    if len(shortconv_states) == 0:
        raise LFM2FrontendError(
            "static decode state initialization has no ShortConv state ranges"
        )

    ranges: list[dict[str, Any]] = []
    previous_end = 0
    for index, state in enumerate(shortconv_states):
        if not isinstance(state, Mapping):
            raise LFM2FrontendError(
                "static decode ShortConv state range is not an object"
            )
        l1_addr = state.get("l1_addr")
        byte_count = state.get("bytes")
        if (
            not isinstance(l1_addr, int)
            or isinstance(l1_addr, bool)
            or not isinstance(byte_count, int)
            or isinstance(byte_count, bool)
            or l1_addr < 0
            or byte_count <= 0
            or l1_addr % 16
            or byte_count > (1 << 20) - 1
            or l1_addr > L1_BYTES - byte_count
        ):
            raise LFM2FrontendError(
                "static decode ShortConv state range is outside aligned L1"
            )
        if index > 0 and l1_addr < previous_end:
            raise LFM2FrontendError(
                "static decode ShortConv state ranges overlap or are unordered"
            )
        previous_end = l1_addr + byte_count
        layer = state.get("layer")
        ordinal = state.get("ordinal")
        if (
            not isinstance(layer, int)
            or isinstance(layer, bool)
            or layer < 0
            or not isinstance(ordinal, int)
            or isinstance(ordinal, bool)
            or ordinal < 0
        ):
            raise LFM2FrontendError(
                "static decode ShortConv state has invalid layer metadata"
            )
        ranges.append(
            {
                "layer": layer,
                "ordinal": ordinal,
                "l1_addr": l1_addr,
                "bytes": byte_count,
                "end_l1_addr": l1_addr + byte_count,
            }
        )

    return {
        "artifact_kind": "lfm2_static_decode_state_init_cmd128",
        "format": STATIC_DECODE_STATE_INIT_FORMAT,
        "executor": "npu_dma_fill",
        "launch_phase": "before_first_run_token",
        "execution_frequency": "once_per_decode_session_before_first_run_token",
        "reinitialize_only_after": "decode_session_state_reset",
        "must_not_run_between_tokens": True,
        "shortconv_state_persists_across_run_token_calls": True,
        "runtime_cpu_memset": False,
        "runtime_host_l1_bulk_window": False,
        "runtime_cpu_bulk_copy_bytes": 0,
        "range_count": len(ranges),
        "cleared_bytes": sum(int(item["bytes"]) for item in ranges),
        "ranges": ranges,
    }


def _static_decode_state_init_artifact_reference(
    plan: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the stable state-init handoff consumed by a SoC packager.

    ``build_static_decode_dispatch_manifest`` can be called before an output
    filename is chosen, so its reference deliberately permits an unemitted
    image.  Once ``write_static_decode_state_init_image`` has run, later
    manifest/token writers copy the concrete file, byte count and digest into
    this same shape.  The required bit remains true in both cases.
    """

    existing = plan.get("static_decode_state_init_artifact")
    reference: dict[str, Any] = {
        "artifact_kind": "lfm2_static_decode_state_init_cmd128",
        "format": STATIC_DECODE_STATE_INIT_FORMAT,
        "required": True,
        "emitted": False,
        "file": None,
        "command_count": None,
        "bytes": None,
        "command_bytes": None,
        "sha256": None,
    }
    if existing is None:
        return reference
    if not isinstance(existing, Mapping):
        raise LFM2FrontendError("static decode state init artifact is not an object")
    if (
        existing.get("artifact_kind")
        != "lfm2_static_decode_state_init_cmd128"
        or existing.get("format") != STATIC_DECODE_STATE_INIT_FORMAT
    ):
        raise LFM2FrontendError("static decode state init artifact has wrong format")
    for field in ("file", "sha256"):
        if not isinstance(existing.get(field), str) or not existing[field]:
            raise LFM2FrontendError(
                f"static decode state init artifact has invalid {field}"
            )
    for field in ("command_count", "bytes", "command_bytes"):
        if (
            not isinstance(existing.get(field), int)
            or isinstance(existing[field], bool)
            or int(existing[field]) <= 0
        ):
            raise LFM2FrontendError(
                f"static decode state init artifact has invalid {field}"
            )
    reference.update(
        {
            "emitted": True,
            "file": str(existing["file"]),
            "command_count": int(existing["command_count"]),
            "bytes": int(existing["bytes"]),
            "command_bytes": int(existing["command_bytes"]),
            "sha256": str(existing["sha256"]),
        }
    )
    return reference


def _static_decode_state_init_manifest(
    plan: Mapping[str, Any] | None,
    *,
    position: int,
    position_l1_addr: int,
    dispatch_manifest: Mapping[str, Any] | None,
) -> Mapping[str, Any]:
    """Return an existing dispatch manifest or materialize one for its ranges."""

    if dispatch_manifest is not None:
        if not isinstance(dispatch_manifest, Mapping):
            raise LFM2FrontendError(
                "static decode state initialization manifest is not an object"
            )
        return dispatch_manifest
    if plan is None or not isinstance(plan, Mapping):
        raise LFM2FrontendError(
            "static decode state initialization requires a plan or dispatch manifest"
        )
    return build_static_decode_dispatch_manifest(
        plan,
        position=position,
        position_l1_addr=position_l1_addr,
    )


def build_static_decode_state_init_kernel_document(
    plan: Mapping[str, Any] | None = None,
    *,
    position: int = 0,
    position_l1_addr: int = KV_POSITION_L1,
    dispatch_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the NPU-only, one-time L1 ShortConv state zeroing program.

    A decode token image intentionally excludes this document: putting it at
    the head of every token would erase the history required by ShortConv.
    Deployment launches this compact DMA-only image exactly once before the
    first ``run_token`` of a fresh decode session, then preserves the L1 state
    across all later token programs.  The optional dispatch manifest lets a
    packager reuse the exact compiler-selected ranges without rebuilding a
    complete fixed-position token document.
    """

    manifest = _static_decode_state_init_manifest(
        plan,
        position=position,
        position_l1_addr=position_l1_addr,
        dispatch_manifest=dispatch_manifest,
    )
    persistent_state = manifest.get("persistent_state")
    if not isinstance(persistent_state, Mapping):
        raise LFM2FrontendError(
            "static decode state initialization manifest lacks persistent state"
        )
    shortconv_states = persistent_state.get("shortconv")
    if not isinstance(shortconv_states, Sequence) or isinstance(
        shortconv_states, (str, bytes)
    ):
        raise LFM2FrontendError(
            "static decode state initialization manifest lacks ShortConv ranges"
        )
    contract = _static_decode_shortconv_state_init_contract(shortconv_states)
    tensors: dict[str, dict[str, Any]] = {}
    operations: list[dict[str, Any]] = []
    for index, state_range in enumerate(contract["ranges"]):
        tensor_name = f"shortconv_state_{int(state_range['ordinal'])}"
        # A duplicate ordinal would otherwise alias a tensor and make a
        # malformed manifest appear to clear fewer ranges than it records.
        if tensor_name in tensors:
            raise LFM2FrontendError(
                "static decode ShortConv state ordinals are not unique"
            )
        tensors[tensor_name] = {
            "addr": int(state_range["l1_addr"]),
            "space": "l1",
            "dtype": "int8",
        }
        operations.append(
            {
                "name": (
                    "decode.state_init."
                    f"shortconv_layer_{int(state_range['layer'])}"
                ),
                "command_id": index % (npu_assembler.MAX_COMMAND_ID + 1),
                "engine": "dma",
                "opcode": "FILL",
                "fields": {
                    "common": {"dst": tensor_name, "dst_dtype": "int8"},
                    "dma": {
                        "shape": [int(state_range["bytes"])],
                        "count": int(state_range["bytes"]),
                        "fill_value": 0,
                    },
                },
                "flags": {"ordered": True},
            }
        )

    decode = manifest.get("decode")
    manifest_position = (
        int(decode["position"])
        if isinstance(decode, Mapping)
        and isinstance(decode.get("position"), int)
        and not isinstance(decode.get("position"), bool)
        else position
    )
    metadata = copy.deepcopy(contract)
    metadata.update(
        {
            "artifact_kind": "lfm2_static_decode_state_init_cmd128",
            "command_count": len(operations),
            "dma_fill_commands": len(operations),
            "source_manifest_position": manifest_position,
            "state_initializer_is_outside_token_program": True,
            "shortconv_l1_state_init_required": True,
            "runtime_cpu_bytes_per_token": 0,
            "runtime_cpu_vector_math": False,
            "runtime_cpu_floating_point_math": False,
            "runtime_cpu_float_math": False,
            "intermediate_cpu_copy_bytes": 0,
            "whole_token_executable": False,
        }
    )
    return {
        "schema_version": 1,
        "target": {
            "command_format": npu_assembler.COMMAND_FORMAT,
            "relocatable_gaddr": True,
            "compiler_managed_command_id_reuse": True,
        },
        "tensors": tensors,
        "operations": operations,
        "metadata": metadata,
    }


def write_static_decode_state_init_image(
    plan: dict[str, Any],
    output: str | Path,
    *,
    position: int = 0,
    position_l1_addr: int = KV_POSITION_L1,
    dispatch_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble and atomically persist the one-time ShortConv state image."""

    document = build_static_decode_state_init_kernel_document(
        plan,
        position=position,
        position_l1_addr=position_l1_addr,
        dispatch_manifest=dispatch_manifest,
    )
    operations, image = npu_assembler.compile_document(document)
    destination = Path(output)
    temporary = destination.with_name(destination.name + ".tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        temporary.write_bytes(image)
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    metadata = document["metadata"]
    artifact = {
        "format": STATIC_DECODE_STATE_INIT_FORMAT,
        "artifact_kind": "lfm2_static_decode_state_init_cmd128",
        "file": destination.name,
        "commands": len(operations),
        "command_count": len(operations),
        "bytes": len(image),
        "command_bytes": len(image),
        "sha256": hashlib.sha256(image).hexdigest(),
        "dma_fill_commands": int(metadata["dma_fill_commands"]),
        "cleared_bytes": int(metadata["cleared_bytes"]),
        "ranges": copy.deepcopy(metadata["ranges"]),
        "launch_phase": metadata["launch_phase"],
        "execution_frequency": metadata["execution_frequency"],
        "reinitialize_only_after": metadata["reinitialize_only_after"],
        "must_not_run_between_tokens": bool(metadata["must_not_run_between_tokens"]),
        "shortconv_state_persists_across_run_token_calls": bool(
            metadata["shortconv_state_persists_across_run_token_calls"]
        ),
        "runtime_cpu_memset": False,
        "runtime_host_l1_bulk_window": False,
        "runtime_cpu_bulk_copy_bytes": 0,
        "source_manifest_position": int(metadata["source_manifest_position"]),
        "state_initializer_is_outside_token_program": True,
        "shortconv_l1_state_init_required": True,
    }
    plan["static_decode_state_init_artifact"] = artifact
    plan.setdefault("capability_gates", {})[
        "static_decode_state_init_image_emitted"
    ] = True
    return artifact


def _decode_residual_buffer(
    name: str, fp32_l1_addr: int, int8_l1_addr: int
) -> dict[str, Any]:
    return {
        "name": name,
        "fp32_l1_addr": fp32_l1_addr,
        "fp32_bytes": 4096,
        "int8_l1_addr": int8_l1_addr,
        "int8_bytes": 1024,
    }


def _merge_static_decode_documents(
    programs: Sequence[tuple[str, Mapping[str, Any]]],
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Merge independently generated layer programs into one cmd128 image.

    Most legacy stage builders intentionally carry ``ordered`` because their
    L1 scratch is single-buffered.  A stage may instead opt into an explicit
    dependency schedule by setting ``metadata.dependency_scheduled``.  Such a
    stage must put every non-ordered data hazard in ``depends_on``; this
    merger preserves those flags and remaps operation-name dependencies along
    with tensor names.
    """

    tensors: dict[str, dict[str, Any]] = {}
    operations: list[dict[str, Any]] = []

    def rename(value: Any, remap: Mapping[str, str]) -> Any:
        if isinstance(value, str):
            return remap.get(value, value)
        if isinstance(value, list):
            return [rename(item, remap) for item in value]
        if isinstance(value, dict):
            return {key: rename(item, remap) for key, item in value.items()}
        return value

    for stage_name, source in programs:
        source_tensors = source.get("tensors")
        source_operations = source.get("operations")
        source_metadata = source.get("metadata", {})
        if not isinstance(source_tensors, Mapping) or not isinstance(
            source_operations, Sequence
        ):
            raise LFM2FrontendError(
                f"static decode stage {stage_name!r} is not a kernel document"
            )
        if not isinstance(source_metadata, Mapping):
            raise LFM2FrontendError(
                f"static decode stage {stage_name!r} has invalid metadata"
            )
        dependency_scheduled = source_metadata.get("dependency_scheduled", False)
        if not isinstance(dependency_scheduled, bool):
            raise LFM2FrontendError(
                f"static decode stage {stage_name!r} dependency_scheduled is not boolean"
            )
        remap: dict[str, str] = {}
        for name, descriptor in source_tensors.items():
            if not isinstance(name, str) or not isinstance(descriptor, Mapping):
                raise LFM2FrontendError(
                    f"static decode stage {stage_name!r} has invalid tensors"
                )
            copied = copy.deepcopy(dict(descriptor))
            target_name = name
            if target_name in tensors and tensors[target_name] != copied:
                target_name = f"{stage_name}__{name}"
                while target_name in tensors:
                    target_name = "_" + target_name
            remap[name] = target_name
            if target_name not in tensors:
                tensors[target_name] = copied
        operation_remap: dict[str, str] = {}
        for source_operation in source_operations:
            if not isinstance(source_operation, Mapping):
                raise LFM2FrontendError(
                    f"static decode stage {stage_name!r} has invalid operations"
                )
            source_name = source_operation.get("name")
            if not isinstance(source_name, str) or not source_name:
                raise LFM2FrontendError(
                    f"static decode stage {stage_name!r} has unnamed operation"
                )
            if source_name in operation_remap:
                raise LFM2FrontendError(
                    f"static decode stage {stage_name!r} repeats operation "
                    f"{source_name!r}"
                )
            operation_remap[source_name] = f"{stage_name}.{source_name}"
        for source_operation in source_operations:
            if not isinstance(source_operation, Mapping):
                raise LFM2FrontendError(
                    f"static decode stage {stage_name!r} has invalid operations"
                )
            operation = rename(copy.deepcopy(dict(source_operation)), remap)
            source_name = str(source_operation["name"])
            dependencies = operation.get("depends_on", [])
            if not isinstance(dependencies, Sequence) or isinstance(
                dependencies, (str, bytes)
            ):
                raise LFM2FrontendError(
                    f"static decode stage {stage_name!r} operation "
                    f"{source_name!r} has invalid dependencies"
                )
            if dependencies:
                remapped_dependencies: list[str] = []
                for dependency in dependencies:
                    if not isinstance(dependency, str) or dependency not in operation_remap:
                        raise LFM2FrontendError(
                            f"static decode stage {stage_name!r} operation "
                            f"{source_name!r} has nonlocal dependency"
                        )
                    remapped_dependencies.append(operation_remap[dependency])
                operation["depends_on"] = remapped_dependencies
            operation["name"] = operation_remap[source_name]
            flags = operation.get("flags")
            if not isinstance(flags, dict):
                flags = {}
                operation["flags"] = flags
            if not dependency_scheduled:
                flags["ordered"] = True
            operation["command_id"] = len(operations) % (
                npu_assembler.MAX_COMMAND_ID + 1
            )
            operations.append(operation)
    return {
        "schema_version": 1,
        "target": {
            "command_format": npu_assembler.COMMAND_FORMAT,
            "relocatable_gaddr": True,
            "compiler_managed_command_id_reuse": True,
        },
        "tensors": tensors,
        "operations": operations,
        "metadata": dict(metadata),
    }


def _static_decode_weight_restore_document(window: int) -> dict[str, Any]:
    """Emit the one optional end-of-token weight-window restore."""

    if (
        not isinstance(window, int)
        or isinstance(window, bool)
        or window < 0
        or window >= MAX_WEIGHT_WINDOWS
    ):
        raise LFM2FrontendError("static decode restore window is outside 0..15")
    return {
        "schema_version": 1,
        "target": {
            "command_format": npu_assembler.COMMAND_FORMAT,
            "relocatable_gaddr": True,
            "compiler_managed_command_id_reuse": True,
        },
        "tensors": {},
        "operations": [
            {
                "name": "decode.restore_weight_window",
                "command_id": 0,
                "engine": "control",
                "opcode": "SET_WEIGHT_WINDOW",
                "fields": {"control": {"weight_window": window}},
                "flags": {"ordered": True},
            }
        ],
        "metadata": {
            "artifact_kind": "lfm2_static_decode_weight_restore_cmd128",
            "final_weight_window": window,
            "command_count": 1,
        },
    }


def _static_decode_backbone_pipeline_layers(
    value: Sequence[int] | None,
) -> tuple[int, ...]:
    """Validate the compile-time layer set for backbone panel pipelining."""

    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise LFM2FrontendError(
            "static decode backbone_ffn_pipeline_layers must be a sequence"
        )
    layers: list[int] = []
    for layer_index in value:
        if (
            not isinstance(layer_index, int)
            or isinstance(layer_index, bool)
            or layer_index < 0
            or layer_index >= 16
        ):
            raise LFM2FrontendError(
                "static decode backbone pipeline layer must be in 0..15"
            )
        if layer_index in layers:
            raise LFM2FrontendError(
                "static decode backbone pipeline layers must be unique"
            )
        layers.append(layer_index)
    return tuple(layers)


def _static_decode_ffn_gate_pipeline(
    plan: Mapping[str, Any], layer_index: int
) -> dict[str, dict[str, Any]]:
    """Return the first safe backbone dependency schedule.

    FFN gate panels are native Q4 1024x4608 linears with 8 KiB weights,
    2 KiB partials and 2 KiB scales.  The two temporary banks occupy the
    compiler-owned region below persistent ShortConv state.  The function
    derives segment count from the exported plan instead of fixing it in RTL.
    """

    tensor_name = f"blk.{layer_index}.ffn_gate.weight"
    linear_plans = plan.get("linear_plans")
    if not isinstance(linear_plans, Mapping):
        raise LFM2FrontendError("static decode lacks native linear plans")
    linear = linear_plans.get(tensor_name)
    if not isinstance(linear, Mapping):
        raise LFM2FrontendError(
            f"static decode lacks {tensor_name} for pipeline scheduling"
        )
    segments = linear.get("segments")
    if not isinstance(segments, Sequence) or isinstance(segments, (str, bytes)):
        raise LFM2FrontendError(
            f"static decode {tensor_name} has invalid segments"
        )
    if len(segments) < 1:
        raise LFM2FrontendError(
            f"static decode {tensor_name} has no pipeline segments"
        )
    return {
        "gate": {
            "segment_count": len(segments),
            "weight_l1_addrs": list(STATIC_DECODE_BACKBONE_PIPELINE_WEIGHT_L1),
            "partial_l1_addrs": list(STATIC_DECODE_BACKBONE_PIPELINE_PARTIAL_L1),
            "scale_l1_addrs": list(STATIC_DECODE_BACKBONE_PIPELINE_SCALE_L1),
            "event_group_segments": (
                STATIC_DECODE_BACKBONE_PIPELINE_EVENT_GROUP_SEGMENTS
            ),
        }
    }


def build_static_decode_dispatch_manifest(
    plan: Mapping[str, Any],
    *,
    position: int,
    position_l1_addr: int = KV_POSITION_L1,
    restore_final_weight_window: bool = False,
    include_documents: bool = False,
    backbone_ffn_pipeline_layers: Sequence[int] | None = None,
    lm_head_pipeline_segment_count: int | None = None,
) -> dict[str, Any]:
    """Compose a full, position-specialized 16-layer decode backbone.

    Every layer receives the previous layer's real final weight window and is
    built with ``restore_weight_window=False``.  This preserves the compiler's
    cross-window schedule without inserting sixteen artificial control
    barriers.  The final RMSNorm/Q6_K LM Head/Argmax tail receives the final
    layer's window and optionally restores window zero after Argmax.

    This produces one fixed-position variant only.  It is not a claim that all
    4,096 prefix lengths can be pre-stored for a deployed long conversation;
    the manifest records that limitation explicitly for the runtime planner.
    ``backbone_ffn_pipeline_layers`` is an optional compile-time experiment:
    each selected layer pipelines its Q4 FFN gate panels inside a documented
    transient L1 region while ordered barriers isolate the stage boundary.
    ``lm_head_pipeline_segment_count`` selects how many Q6 LM Head panels use
    dependency scheduling.  ``None`` preserves the deployed default of all
    panels.  ``0`` keeps the same dataflow but emits a fully ordered tail,
    which is useful when an ordered reference artifact must be replayed.
    """

    layers = plan.get("layers")
    target = plan.get("target")
    calibration = plan.get("calibration")
    if (
        not isinstance(layers, Sequence)
        or isinstance(layers, (str, bytes))
        or not isinstance(target, Mapping)
        or not isinstance(calibration, Mapping)
    ):
        raise LFM2FrontendError(
            "static decode dispatch requires calibrated model topology"
        )
    if len(layers) != 16:
        raise LFM2FrontendError("LFM2 static decode requires exactly 16 layers")
    context_length = int(target.get("context_length", 0))
    if (
        not isinstance(position, int)
        or isinstance(position, bool)
        or position < 0
        or position >= context_length
        or context_length < 1
        or context_length > 4096
    ):
        raise LFM2FrontendError("decode position is outside the compiled context")
    if not isinstance(restore_final_weight_window, bool) or not isinstance(
        include_documents, bool
    ):
        raise LFM2FrontendError("static decode options must be booleans")
    pipeline_layers = set(
        _static_decode_backbone_pipeline_layers(backbone_ffn_pipeline_layers)
    )
    expected_shortconv = [0, 1, 3, 4, 6, 7, 9, 11, 13, 15]
    expected_attention = [2, 5, 8, 10, 12, 14]
    shortconv_indices = [
        index for index, layer in enumerate(layers) if layer.get("kind") == "shortconv"
    ]
    attention_indices = [
        index for index, layer in enumerate(layers) if layer.get("kind") == "attention"
    ]
    if shortconv_indices != expected_shortconv or attention_indices != expected_attention:
        raise LFM2FrontendError("static decode topology differs from LFM2-350M")
    if not callable(globals().get("build_attention_layer_kernel_document")):
        raise LFM2FrontendError(
            "static decode requires build_attention_layer_kernel_document"
        )

    embedding = build_native_q6_embedding_kernel_document(plan, quantize_output=True)
    position_document = build_static_decode_position_kernel_document(
        plan, position=position, position_l1_addr=position_l1_addr
    )
    embedding_residual = _decode_residual_buffer(
        "embedding", EMBED_OUTPUT_L1, EMBED_INT8_L1
    )
    residual_a = _decode_residual_buffer(
        "residual_a", LAYER_RESIDUAL_FP32_A_L1, LAYER_RESIDUAL_INT8_A_L1
    )
    residual_b = _decode_residual_buffer(
        "residual_b", LAYER_RESIDUAL_FP32_B_L1, LAYER_RESIDUAL_INT8_B_L1
    )
    programs: list[tuple[str, Mapping[str, Any]]] = [
        ("embedding", embedding),
        ("position", position_document),
    ]
    stages: list[dict[str, Any]] = [
        {
            "stage": "embedding",
            "kind": "embedding",
            "command_count": len(embedding["operations"]),
            "output_residual": copy.deepcopy(embedding_residual),
            **({"document": embedding} if include_documents else {}),
        },
        {
            "stage": "position",
            "kind": "static_position_fill",
            "position": position,
            "position_l1_addr": position_l1_addr,
            "command_count": 1,
            **({"document": position_document} if include_documents else {}),
        },
    ]
    current_residual = embedding_residual
    current_weight_window = 0
    shortconv_states: list[dict[str, Any]] = []
    attention_states: list[dict[str, Any]] = []
    kv_entries = plan.get("kv_cache_layout", {}).get("entries", [])
    if not isinstance(kv_entries, Sequence) or isinstance(kv_entries, (str, bytes)):
        raise LFM2FrontendError("static decode requires a KV cache layout")

    for layer_index, layer in enumerate(layers):
        if int(layer.get("index", -1)) != layer_index:
            raise LFM2FrontendError("static decode layer indices are noncanonical")
        output_residual = residual_a if layer_index % 2 == 0 else residual_b
        initial_window = current_weight_window
        ffn_linear_pipelines = (
            _static_decode_ffn_gate_pipeline(plan, layer_index)
            if layer_index in pipeline_layers
            else None
        )
        state: dict[str, Any]
        if layer["kind"] == "shortconv":
            ordinal = len(shortconv_states)
            state_addr = SHORTCONV_STATE_L1_BASE + ordinal * SHORTCONV_STATE_BYTES
            if state_addr + SHORTCONV_STATE_BYTES > ATTN_LONG_SCORE_I8_L1:
                raise LFM2FrontendError("ShortConv state overlaps Attention scratch")
            state = {
                "layer": layer_index,
                "ordinal": ordinal,
                "l1_addr": state_addr,
                "bytes": SHORTCONV_STATE_BYTES,
                "initialization": "zero_once_before_first_decode_token",
                "persistence": "l1_across_run_token_calls",
            }
            document = build_shortconv_layer_kernel_document(
                plan,
                layer_index,
                input_residual_fp32_l1_addr=int(current_residual["fp32_l1_addr"]),
                input_residual_int8_l1_addr=int(current_residual["int8_l1_addr"]),
                output_residual_fp32_l1_addr=int(output_residual["fp32_l1_addr"]),
                output_residual_int8_l1_addr=int(output_residual["int8_l1_addr"]),
                persistent_state_l1_addr=state_addr,
                initial_weight_window=initial_window,
                restore_weight_window=False,
                ffn_linear_pipelines=ffn_linear_pipelines,
            )
            shortconv_states.append(state)
        else:
            layer_kv_entries = [
                copy.deepcopy(item)
                for item in kv_entries
                if isinstance(item, Mapping) and int(item.get("layer", -1)) == layer_index
            ]
            if {str(item.get("cache_kind")) for item in layer_kv_entries} != {
                "key",
                "value",
            }:
                raise LFM2FrontendError(
                    f"Attention layer {layer_index} lacks key/value state"
                )
            state = {
                "layer": layer_index,
                "valid_tokens": position + 1,
                "position_l1_addr": position_l1_addr,
                "kv_entries": layer_kv_entries,
                "persistence": "ddr_across_run_token_calls",
            }
            document = build_attention_layer_kernel_document(
                plan,
                layer_index,
                valid_tokens=position + 1,
                input_residual_fp32_l1_addr=int(current_residual["fp32_l1_addr"]),
                input_residual_int8_l1_addr=int(current_residual["int8_l1_addr"]),
                output_residual_fp32_l1_addr=int(output_residual["fp32_l1_addr"]),
                output_residual_int8_l1_addr=int(output_residual["int8_l1_addr"]),
                position_l1_addr=position_l1_addr,
                initial_weight_window=initial_window,
                restore_weight_window=False,
                ffn_linear_pipelines=ffn_linear_pipelines,
            )
            attention_states.append(state)
        final_window = int(document["metadata"].get("final_weight_window", -1))
        if final_window < 0 or final_window >= MAX_WEIGHT_WINDOWS:
            raise LFM2FrontendError(
                f"layer {layer_index} has an invalid final weight window"
            )
        stage = {
            "stage": f"layer_{layer_index}",
            "layer": layer_index,
            "kind": str(layer["kind"]),
            "input_residual": copy.deepcopy(current_residual),
            "output_residual": copy.deepcopy(output_residual),
            "persistent_state": state,
            "initial_weight_window": initial_window,
            "final_weight_window": final_window,
            "restore_weight_window": False,
            "dependency_scheduled": bool(
                document["metadata"].get("dependency_scheduled", False)
            ),
            "ffn_linear_pipeline_roles": copy.deepcopy(
                document["metadata"].get("ffn_linear_pipeline_roles", [])
            ),
            "ffn_linear_pipelines": copy.deepcopy(
                document["metadata"].get("ffn_linear_pipelines", {})
            ),
            "command_count": len(document["operations"]),
            "dispatch_runnable": True,
            **({"document": document} if include_documents else {}),
        }
        stages.append(stage)
        programs.append((f"layer_{layer_index}", document))
        current_residual = output_residual
        current_weight_window = final_window

    if len(shortconv_states) != 10 or len(attention_states) != 6:
        raise AssertionError("static decode state accounting changed")
    state_initialization = _static_decode_shortconv_state_init_contract(
        shortconv_states
    )
    state_init_artifact_reference = _static_decode_state_init_artifact_reference(
        plan
    )
    backbone_final_window = current_weight_window
    # The tail owns only the released low scratch arena.  Keep every address
    # here, rather than inheriting the final-tail defaults implicitly: the
    # complete-token allocator must make its non-overlap contract auditable.
    lm_head_segment_capacity = len(
        plan["linear_plans"]["token_embd.weight"]["segments"]
    )
    if lm_head_segment_capacity < 1:
        raise LFM2FrontendError("static decode LM Head has no pipeline segments")
    if lm_head_pipeline_segment_count is None:
        lm_head_pipeline_segments = lm_head_segment_capacity
    elif (
        not isinstance(lm_head_pipeline_segment_count, int)
        or isinstance(lm_head_pipeline_segment_count, bool)
        or lm_head_pipeline_segment_count < 0
        or lm_head_pipeline_segment_count > lm_head_segment_capacity
    ):
        raise LFM2FrontendError(
            "static decode lm_head_pipeline_segment_count is outside the "
            "LM Head segment range"
        )
    else:
        lm_head_pipeline_segments = int(lm_head_pipeline_segment_count)
    lm_head_pipeline_enabled = lm_head_pipeline_segments > 0
    tail_l1_layout = {
        "scratch_range": {"start": 0x60000, "end": 0x68000},
        "pipeline_range": (
            {"start": 0x70000, "end": 0x7C000}
            if lm_head_pipeline_enabled
            else None
        ),
        "pipeline_range_lifetime": (
            "released_backbone_residual_arena_after_final_layer"
            if lm_head_pipeline_enabled
            else None
        ),
        "final_residual_l1_addr": int(current_residual["int8_l1_addr"]),
        "norm_gamma_l1_addr": STATIC_DECODE_TAIL_NORM_GAMMA_L1,
        "norm_params_l1_addr": STATIC_DECODE_TAIL_NORM_PARAMS_L1,
        "norm_output_l1_addr": STATIC_DECODE_TAIL_NORM_OUTPUT_L1,
        "compact_a_l1_addr": STATIC_DECODE_TAIL_COMPACT_A_L1,
        "weight_l1_addr": STATIC_DECODE_TAIL_WEIGHT_L1,
        "partial_l1_addr": STATIC_DECODE_TAIL_PARTIAL_L1,
        "scale_l1_addr": STATIC_DECODE_TAIL_SCALE_L1,
        "pipeline_weight_l1_addrs": (
            list(STATIC_DECODE_TAIL_PIPELINE_WEIGHT_L1)
            if lm_head_pipeline_enabled
            else None
        ),
        "pipeline_partial_l1_addrs": (
            list(STATIC_DECODE_TAIL_PIPELINE_PARTIAL_L1)
            if lm_head_pipeline_enabled
            else None
        ),
        "pipeline_scale_l1_addrs": (
            list(STATIC_DECODE_TAIL_PIPELINE_SCALE_L1)
            if lm_head_pipeline_enabled
            else None
        ),
        "pipeline_segment_count": lm_head_pipeline_segments,
        "pipeline_event_group_segments": (
            STATIC_DECODE_LM_HEAD_PIPELINE_EVENT_GROUP_SEGMENTS
            if lm_head_pipeline_enabled
            else None
        ),
        "pipeline_scale_preload": (
            STATIC_DECODE_LM_HEAD_PIPELINE_SCALE_PRELOAD
            if lm_head_pipeline_enabled
            else False
        ),
        "logits_l1_addr": STATIC_DECODE_TAIL_LOGITS_L1,
        "next_token_l1_addr": STATIC_DECODE_NEXT_TOKEN_L1,
    }
    try:
        import lfm2_final_token
    except ImportError as error:
        raise LFM2FrontendError(
            "static decode requires the lfm2_final_token tail builder"
        ) from error
    try:
        tail = lfm2_final_token.build_final_token_kernel_document(
            plan,
            final_residual_l1_addr=tail_l1_layout["final_residual_l1_addr"],
            norm_gamma_l1_addr=tail_l1_layout["norm_gamma_l1_addr"],
            norm_params_l1_addr=tail_l1_layout["norm_params_l1_addr"],
            norm_output_l1_addr=tail_l1_layout["norm_output_l1_addr"],
            compact_a_l1_addr=tail_l1_layout["compact_a_l1_addr"],
            weight_l1_addr=tail_l1_layout["weight_l1_addr"],
            partial_l1_addr=tail_l1_layout["partial_l1_addr"],
            scale_l1_addr=tail_l1_layout["scale_l1_addr"],
            logits_l1_addr=tail_l1_layout["logits_l1_addr"],
            next_token_l1_addr=tail_l1_layout["next_token_l1_addr"],
            initial_weight_window=current_weight_window,
            restore_weight_window=False,
            lm_head_pipeline_segment_count=tail_l1_layout["pipeline_segment_count"],
            lm_head_pipeline_weight_l1_addrs=tail_l1_layout[
                "pipeline_weight_l1_addrs"
            ],
            lm_head_pipeline_partial_l1_addrs=tail_l1_layout[
                "pipeline_partial_l1_addrs"
            ],
            lm_head_pipeline_scale_l1_addrs=tail_l1_layout[
                "pipeline_scale_l1_addrs"
            ],
            lm_head_pipeline_event_group_segments=tail_l1_layout[
                "pipeline_event_group_segments"
            ],
            lm_head_pipeline_scale_preload=tail_l1_layout[
                "pipeline_scale_preload"
            ],
        )
    except lfm2_final_token.LFM2FinalTokenError as error:
        raise LFM2FrontendError(f"static decode final token tail failed: {error}") from error
    tail_metadata = tail["metadata"]
    next_token_l1_addr = int(tail_metadata["next_token_l1_addr"])
    if next_token_l1_addr != STATIC_DECODE_NEXT_TOKEN_L1:
        raise AssertionError("static decode tail moved its next-token result")
    static_weight_patches = tail_metadata.get("static_weight_patches")
    if not isinstance(static_weight_patches, list):
        raise LFM2FrontendError("static decode final tail has invalid weight patches")
    natural_final_window = int(tail_metadata["final_weight_window"])
    if natural_final_window < 0 or natural_final_window >= MAX_WEIGHT_WINDOWS:
        raise LFM2FrontendError("static decode final tail has invalid weight window")
    tail_stage = {
        "stage": "final_token_tail",
        "kind": "final_rmsnorm_q6_lm_head_argmax",
        "input_residual": copy.deepcopy(current_residual),
        "initial_weight_window": backbone_final_window,
        "final_weight_window": natural_final_window,
        "restore_weight_window": False,
        "logits_l1_addr": int(tail_metadata["lm_head_logits_l1_addr"]),
        "next_token_l1_addr": next_token_l1_addr,
        "l1_layout": copy.deepcopy(tail_l1_layout),
        "lm_head_pipeline_segment_count": int(
            tail_metadata["lm_head_pipeline_segment_count"]
        ),
        "lm_head_pipeline_dependency_event_count": int(
            tail_metadata["lm_head_pipeline_dependency_event_count"]
        ),
        "lm_head_pipeline_event_group_segments": tail_metadata[
            "lm_head_pipeline_event_group_segments"
        ],
        "lm_head_pipeline_scale_preload": bool(
            tail_metadata["lm_head_pipeline_scale_preload"]
        ),
        "lm_head_pipeline_event_rearm_command_count": int(
            tail_metadata["lm_head_pipeline_event_rearm_command_count"]
        ),
        "lm_head_pipeline_workspace": copy.deepcopy(
            tail_metadata["lm_head_pipeline_workspace"]
        ),
        "static_weight_patches": copy.deepcopy(static_weight_patches),
        "static_weight_patch_application": "common_weight_exporter",
        "command_count": len(tail["operations"]),
        "dispatch_runnable": True,
        **({"document": tail} if include_documents else {}),
    }
    stages.append(tail_stage)
    programs.append(("final_token_tail", tail))
    current_weight_window = natural_final_window
    if restore_final_weight_window and current_weight_window != 0:
        restore_document = _static_decode_weight_restore_document(0)
        stages.append(
            {
                "stage": "final_weight_window_restore",
                "kind": "weight_window_restore",
                "initial_weight_window": current_weight_window,
                "final_weight_window": 0,
                "restore_weight_window": True,
                "command_count": 1,
                "dispatch_runnable": True,
                **({"document": restore_document} if include_documents else {}),
            }
        )
        programs.append(("final_weight_window_restore", restore_document))
        current_weight_window = 0

    return {
        "format": "lfm2_static_decode_dispatch_v1",
        "schema_version": 1,
        "model": {
            "layers": 16,
            "hidden": int(plan["model"]["hidden"]),
            "context_length": context_length,
        },
        "decode": {
            "position": position,
            "valid_tokens": position + 1,
            "position_materialization": "static_dma_fill_after_embedding",
            "state_initialization_required_before_first_run_token": True,
            "state_initialization_execution_frequency": (
                "once_per_decode_session_before_first_run_token"
            ),
            "causal_mask_materialization": False,
            "variant_strategy": "single_fixed_position",
            "full_context_variant_count": context_length,
            "persistent_long_context_deployment_ready": False,
            "future_strategy": "dynamic_length_or_finite_bucket_variants",
        },
        "residual_buffers": [embedding_residual, residual_a, residual_b],
        "residual_ping_pong": [
            {
                "layer": stage["layer"],
                "input": stage["input_residual"]["name"],
                "output": stage["output_residual"]["name"],
            }
            for stage in stages
            if "layer" in stage
        ],
        "persistent_state": {
            "shortconv": shortconv_states,
            "shortconv_total_bytes": sum(int(item["bytes"]) for item in shortconv_states),
            "shortconv_initialization": copy.deepcopy(state_initialization),
            "shortconv_l1_state_init_required": True,
            "shortconv_l1_state_init_artifact": copy.deepcopy(
                state_init_artifact_reference
            ),
            "attention": attention_states,
            "attention_kv_total_bytes": int(plan["persistent_state"]["kv_bytes"]),
        },
        "weight_window_chain": [
            {
                "stage": stage["stage"],
                "layer": stage.get("layer"),
                "initial": stage["initial_weight_window"],
                "final": stage["final_weight_window"],
            }
            for stage in stages
            if "initial_weight_window" in stage
        ],
        "weight_window_contract": {
            "initial_window": 0,
            "inter_layer_restore": False,
            "backbone_final_window": backbone_final_window,
            "natural_final_window": natural_final_window,
            "final_restore_requested": restore_final_weight_window,
            "effective_final_window": current_weight_window,
            "host_weight_window_reprogramming": False,
        },
        "dispatch_programs": [
            {
                "stage": stage_name,
                "command_count": len(document["operations"]),
                **({"document": document} if include_documents else {}),
            }
            for stage_name, document in programs
        ],
        "stages": stages,
        "metadata": {
            "artifact_kind": "lfm2_static_decode_dispatch_manifest",
            "complete_backbone_available": True,
            "command_count": sum(len(document["operations"]) for _name, document in programs),
            "backbone_ffn_pipeline_layers": sorted(pipeline_layers),
            "backbone_ffn_pipeline_l1_layout": (
                {
                    "weight_l1_addrs": list(
                        STATIC_DECODE_BACKBONE_PIPELINE_WEIGHT_L1
                    ),
                    "partial_l1_addrs": list(
                        STATIC_DECODE_BACKBONE_PIPELINE_PARTIAL_L1
                    ),
                    "scale_l1_addrs": list(
                        STATIC_DECODE_BACKBONE_PIPELINE_SCALE_L1
                    ),
                    "event_group_segments": (
                        STATIC_DECODE_BACKBONE_PIPELINE_EVENT_GROUP_SEGMENTS
                    ),
                    "lifetime": "one_backbone_layer_between_ordered_boundaries",
                }
                if pipeline_layers
                else None
            ),
            "final_backbone_residual": copy.deepcopy(current_residual),
            "input_token_l1_address": EMBED_INDEX_L1,
            "next_token_l1_addr": next_token_l1_addr,
            "output_token_l1_address": next_token_l1_addr,
            "next_token_bytes": 4,
            "tail_l1_layout": copy.deepcopy(tail_l1_layout),
            "lm_head_pipeline_enabled": lm_head_pipeline_enabled,
            "lm_head_pipeline_segment_count": int(
                tail_metadata["lm_head_pipeline_segment_count"]
            ),
            "lm_head_pipeline_dependency_event_count": int(
                tail_metadata["lm_head_pipeline_dependency_event_count"]
            ),
            "lm_head_pipeline_event_group_segments": tail_metadata[
                "lm_head_pipeline_event_group_segments"
            ],
            "lm_head_pipeline_scale_preload": bool(
                tail_metadata["lm_head_pipeline_scale_preload"]
            ),
            "lm_head_pipeline_event_rearm_command_count": int(
                tail_metadata["lm_head_pipeline_event_rearm_command_count"]
            ),
            "tail_static_weight_patches": copy.deepcopy(static_weight_patches),
            "tail_static_weight_patch_application": "common_weight_exporter",
            "state_initialization": copy.deepcopy(state_initialization),
            "state_initializer_is_outside_token_program": True,
            "shortconv_l1_state_init_required": True,
            "shortconv_l1_state_init_artifact": copy.deepcopy(
                state_init_artifact_reference
            ),
            "runtime_cpu_bytes_per_token": 8,
            "runtime_cpu_scalar_payload_bytes_per_token": 8,
            "runtime_cpu_scalar_token_bytes_per_token": 4,
            "runtime_cpu_large_tensor_bytes_per_token": 0,
            "intermediate_cpu_copy_bytes": 0,
            "runtime_cpu_vector_math": False,
            "runtime_cpu_floating_point_math": False,
            "runtime_cpu_float_math": False,
            "runtime_position_write_bytes_per_token": 0,
            "runtime_cpu_scalar_result_bytes_per_token": 4,
            "host_l1_scalar_interface": {
                "input_token_l1_addr": EMBED_INDEX_L1,
                "input_token_bytes": 4,
                "next_token_l1_addr": next_token_l1_addr,
                "next_token_bytes": 4,
                "aperture_contract": "host_l1_window_after_sequencer_completion",
            },
            "whole_token_executable": True,
            "fixed_position_variant_only": True,
            "fixed_position": True,
            "persistent_long_context_deployment_ready": False,
            "backbone_only": False,
        },
    }


def build_static_decode_token_kernel_document(
    plan: Mapping[str, Any],
    *,
    position: int,
    position_l1_addr: int = KV_POSITION_L1,
    restore_final_weight_window: bool = False,
    backbone_ffn_pipeline_layers: Sequence[int] | None = None,
    lm_head_pipeline_segment_count: int | None = None,
) -> dict[str, Any]:
    """Merge one fixed-position full decode token into ordered cmd128 IR."""

    manifest = build_static_decode_dispatch_manifest(
        plan,
        position=position,
        position_l1_addr=position_l1_addr,
        restore_final_weight_window=restore_final_weight_window,
        include_documents=True,
        backbone_ffn_pipeline_layers=backbone_ffn_pipeline_layers,
        lm_head_pipeline_segment_count=lm_head_pipeline_segment_count,
    )
    programs: list[tuple[str, Mapping[str, Any]]] = []
    for item in manifest["dispatch_programs"]:
        document = item.get("document")
        if not isinstance(document, Mapping):
            raise AssertionError("decode dispatch lost a kernel document")
        programs.append((str(item["stage"]), document))
    metadata = copy.deepcopy(manifest["metadata"])
    metadata.update(
        {
            "artifact_kind": "lfm2_static_decode_token_cmd128",
            "position": position,
            "valid_tokens": position + 1,
            "layer_count": 16,
            "command_count": sum(len(document["operations"]) for _name, document in programs),
            "natural_final_weight_window": manifest["weight_window_contract"]["natural_final_window"],
            "effective_final_weight_window": manifest["weight_window_contract"]["effective_final_window"],
            # A standalone cmd128 image has no nested tail stage for an
            # exporter to inspect.  This is its one canonical flattened
            # patch list; the dispatch manifest keeps the canonical list on
            # the final_token_tail stage instead.
            "static_weight_patches": copy.deepcopy(
                manifest["metadata"]["tail_static_weight_patches"]
            ),
            "static_weight_patch_application": "common_weight_exporter",
            "static_weight_patch_source": (
                "manifest.stages[stage=final_token_tail]."
                "static_weight_patches"
            ),
            "fixed_position_token_executable": True,
        }
    )
    return _merge_static_decode_documents(programs, metadata)


def write_static_decode_token_image(
    plan: dict[str, Any],
    output: str | Path,
    *,
    position: int,
    position_l1_addr: int = KV_POSITION_L1,
    restore_final_weight_window: bool = False,
    backbone_ffn_pipeline_layers: Sequence[int] | None = None,
    lm_head_pipeline_segment_count: int | None = None,
) -> dict[str, Any]:
    """Assemble and atomically persist one fixed-position token cmd128 image.

    This writer emits only the NPU instruction image.  It deliberately does
    not apply ``static_weight_patches``: the common external-weight exporter
    installs those compile-time records once before deployment.  At runtime
    the host exchanges only one four-byte token ID and one four-byte result
    through the gated L1BUF aperture.
    """

    document = build_static_decode_token_kernel_document(
        plan,
        position=position,
        position_l1_addr=position_l1_addr,
        restore_final_weight_window=restore_final_weight_window,
        backbone_ffn_pipeline_layers=backbone_ffn_pipeline_layers,
        lm_head_pipeline_segment_count=lm_head_pipeline_segment_count,
    )
    operations, image = npu_assembler.compile_document(document)
    destination = Path(output)
    temporary = destination.with_name(destination.name + ".tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        temporary.write_bytes(image)
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    metadata = document["metadata"]
    scalar_interface = metadata["host_l1_scalar_interface"]
    artifact = {
        "format": "lfm2_static_decode_token_cmd128_v1",
        "artifact_kind": "lfm2_static_decode_token_cmd128",
        "file": destination.name,
        "position": position,
        "valid_tokens": position + 1,
        "commands": len(operations),
        "command_count": len(operations),
        "bytes": len(image),
        "command_bytes": len(image),
        "sha256": hashlib.sha256(image).hexdigest(),
        "input_token_l1_address": int(metadata["input_token_l1_address"]),
        "next_token_l1_addr": int(metadata["next_token_l1_addr"]),
        "output_token_l1_address": int(metadata["output_token_l1_address"]),
        "host_l1_scalar_interface": copy.deepcopy(scalar_interface),
        "runtime_cpu_bytes_per_token": int(metadata["runtime_cpu_bytes_per_token"]),
        "runtime_cpu_scalar_payload_bytes_per_token": int(
            metadata["runtime_cpu_scalar_payload_bytes_per_token"]
        ),
        "runtime_cpu_scalar_token_bytes_per_token": int(
            metadata["runtime_cpu_scalar_token_bytes_per_token"]
        ),
        "runtime_cpu_scalar_result_bytes_per_token": int(
            metadata["runtime_cpu_scalar_result_bytes_per_token"]
        ),
        "runtime_cpu_large_tensor_bytes_per_token": int(
            metadata["runtime_cpu_large_tensor_bytes_per_token"]
        ),
        "intermediate_cpu_copy_bytes": int(metadata["intermediate_cpu_copy_bytes"]),
        "runtime_cpu_vector_math": bool(metadata["runtime_cpu_vector_math"]),
        "runtime_cpu_floating_point_math": bool(
            metadata["runtime_cpu_floating_point_math"]
        ),
        "runtime_cpu_float_math": bool(metadata["runtime_cpu_float_math"]),
        "tail_l1_layout": copy.deepcopy(metadata["tail_l1_layout"]),
        "lm_head_pipeline_enabled": bool(metadata["lm_head_pipeline_enabled"]),
        "lm_head_pipeline_segment_count": int(
            metadata["lm_head_pipeline_segment_count"]
        ),
        "lm_head_pipeline_dependency_event_count": int(
            metadata["lm_head_pipeline_dependency_event_count"]
        ),
        "lm_head_pipeline_event_group_segments": metadata[
            "lm_head_pipeline_event_group_segments"
        ],
        "lm_head_pipeline_scale_preload": bool(
            metadata["lm_head_pipeline_scale_preload"]
        ),
        "lm_head_pipeline_event_rearm_command_count": int(
            metadata["lm_head_pipeline_event_rearm_command_count"]
        ),
        # The per-token image deliberately excludes the DMA state clear: the
        # separately emitted initialization image runs once before token zero
        # and the resulting histories must survive every later launch.
        "state_initialization": copy.deepcopy(metadata["state_initialization"]),
        "state_initializer_is_outside_token_program": True,
        "shortconv_l1_state_init_required": bool(
            metadata["shortconv_l1_state_init_required"]
        ),
        "shortconv_l1_state_init_artifact": copy.deepcopy(
            metadata["shortconv_l1_state_init_artifact"]
        ),
        "static_weight_patches": copy.deepcopy(metadata["static_weight_patches"]),
        "static_weight_patch_application": "common_weight_exporter",
        "static_weight_patches_applied": False,
        "natural_final_weight_window": int(
            metadata["natural_final_weight_window"]
        ),
        "effective_final_weight_window": int(
            metadata["effective_final_weight_window"]
        ),
        "fixed_position_token_executable": True,
        "fixed_position": bool(metadata["fixed_position"]),
        "persistent_long_context_deployment_ready": bool(
            metadata["persistent_long_context_deployment_ready"]
        ),
        "whole_token_executable": True,
    }
    plan["static_decode_token_artifact"] = artifact
    capability_gates = plan.setdefault("capability_gates", {})
    capability_gates["static_decode_backbone_program_emitted"] = True
    capability_gates["static_decode_token_image_emitted"] = True
    return artifact


def write_static_decode_dispatch_manifest(
    plan: dict[str, Any],
    output: str | Path,
    *,
    position: int,
    position_l1_addr: int = KV_POSITION_L1,
    restore_final_weight_window: bool = False,
    include_documents: bool = False,
    backbone_ffn_pipeline_layers: Sequence[int] | None = None,
    lm_head_pipeline_segment_count: int | None = None,
) -> dict[str, Any]:
    """Persist an auditable position-specialized dispatch manifest."""

    manifest = build_static_decode_dispatch_manifest(
        plan,
        position=position,
        position_l1_addr=position_l1_addr,
        restore_final_weight_window=restore_final_weight_window,
        include_documents=include_documents,
        backbone_ffn_pipeline_layers=backbone_ffn_pipeline_layers,
        lm_head_pipeline_segment_count=lm_head_pipeline_segment_count,
    )
    destination = Path(output)
    temporary = destination.with_name(destination.name + ".tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        temporary.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    artifact = {
        "format": "lfm2_static_decode_dispatch_v1",
        "artifact_kind": "lfm2_static_decode_dispatch_manifest",
        "file": destination.name,
        "position": position,
        "valid_tokens": position + 1,
        "bytes": destination.stat().st_size,
        "sha256": _sha256(destination),
        "command_count": int(manifest["metadata"]["command_count"]),
        "contains_documents": include_documents,
        "tail_static_weight_patches": copy.deepcopy(
            manifest["metadata"]["tail_static_weight_patches"]
        ),
        "tail_static_weight_patch_application": "common_weight_exporter",
        "tail_static_weight_patch_canonical_path": (
            "stages[stage=final_token_tail].static_weight_patches"
        ),
        "tail_l1_layout": copy.deepcopy(manifest["metadata"]["tail_l1_layout"]),
        "state_initialization": copy.deepcopy(
            manifest["metadata"]["state_initialization"]
        ),
        "state_initializer_is_outside_token_program": True,
        "shortconv_l1_state_init_required": bool(
            manifest["metadata"]["shortconv_l1_state_init_required"]
        ),
        "shortconv_l1_state_init_artifact": copy.deepcopy(
            manifest["metadata"]["shortconv_l1_state_init_artifact"]
        ),
        "natural_final_weight_window": int(
            manifest["weight_window_contract"]["natural_final_window"]
        ),
        "runtime_cpu_bytes_per_token": int(
            manifest["metadata"]["runtime_cpu_bytes_per_token"]
        ),
        "input_token_l1_address": int(
            manifest["metadata"]["input_token_l1_address"]
        ),
        "output_token_l1_address": int(
            manifest["metadata"]["output_token_l1_address"]
        ),
        "runtime_cpu_scalar_token_bytes_per_token": int(
            manifest["metadata"]["runtime_cpu_scalar_token_bytes_per_token"]
        ),
        "runtime_cpu_scalar_result_bytes_per_token": int(
            manifest["metadata"]["runtime_cpu_scalar_result_bytes_per_token"]
        ),
        "runtime_cpu_large_tensor_bytes_per_token": 0,
        "intermediate_cpu_copy_bytes": 0,
        "runtime_cpu_vector_math": False,
        "runtime_cpu_floating_point_math": False,
        "runtime_cpu_float_math": False,
        "fixed_position": True,
        "persistent_long_context_deployment_ready": False,
    }
    plan["static_decode_dispatch_artifact"] = artifact
    plan.setdefault("capability_gates", {})[
        "static_decode_dispatch_manifest_emitted"
    ] = True
    return artifact


def _quantize_f32_symmetric_int8(raw: bytes) -> tuple[list[int], float, float]:
    if len(raw) == 0 or len(raw) % 4:
        raise LFM2FrontendError("F32 parameter image must contain complete words")
    values = struct.unpack(f"<{len(raw) // 4}f", raw)
    if not all(math.isfinite(value) for value in values):
        raise LFM2FrontendError("F32 parameter contains NaN or infinity")
    maximum = max(abs(value) for value in values)
    scale = _binary32_scale(max(maximum / 127.0, 2.0**-24), "gamma scale")
    quantized = [
        max(-127, min(127, int(round(value / scale)))) for value in values
    ]
    maximum_error = max(
        abs(value - code * scale) for value, code in zip(values, quantized)
    )
    return quantized, scale, maximum_error


def _rmsnorm_operation(
    plan: Mapping[str, Any], operation_name: str
) -> tuple[Mapping[str, Any], str, int]:
    if operation_name == "final_norm":
        operation = next(
            (
                item
                for item in plan["final_operations"]
                if item["name"] == operation_name
            ),
            None,
        )
        input_name = f"layer_{int(plan['model']['layers']) - 1}_ffn_residual"
        rows = 1
    else:
        fields = operation_name.split("_", 2)
        if len(fields) != 3 or fields[0] != "layer":
            raise LFM2FrontendError(
                f"unsupported RMSNorm operation name {operation_name!r}"
            )
        try:
            layer_index = int(fields[1])
        except ValueError as error:
            raise LFM2FrontendError(
                f"unsupported RMSNorm operation name {operation_name!r}"
            ) from error
        layers = plan.get("layers")
        if (
            not isinstance(layers, Sequence)
            or isinstance(layers, (str, bytes))
            or layer_index < 0
            or layer_index >= len(layers)
        ):
            raise LFM2FrontendError("RMSNorm layer index is outside the model")
        operation = next(
            (
                item
                for item in layers[layer_index]["operations"]
                if item["name"] == operation_name
            ),
            None,
        )
        suffix = fields[2]
        if suffix == "mixer_norm":
            input_name = (
                "token_embedding"
                if layer_index == 0
                else f"layer_{layer_index - 1}_ffn_residual"
            )
            rows = 1
        elif suffix == "ffn_norm":
            input_name = f"layer_{layer_index}_mixer_residual"
            rows = 1
        elif suffix == "query_norm":
            input_name = f"layer_{layer_index}_query_projection"
            rows = int(plan["model"]["attention_heads"])
        elif suffix == "key_norm":
            input_name = f"layer_{layer_index}_key_projection"
            rows = 0
        else:
            raise LFM2FrontendError(
                f"unsupported RMSNorm operation name {operation_name!r}"
            )
    if not isinstance(operation, Mapping) or operation.get("operator") != "RMSNorm":
        raise LFM2FrontendError(f"operation {operation_name!r} is not RMSNorm")
    return operation, input_name, rows


def build_real_rmsnorm_description(
    source: str | Path,
    plan: Mapping[str, Any],
    operation_name: str,
) -> dict[str, Any]:
    """Bind one real GGUF RMSNorm to the calibrated static NPU path."""

    calibration = plan.get("calibration")
    gates = plan.get("capability_gates")
    if (
        not isinstance(calibration, Mapping)
        or not isinstance(gates, Mapping)
        or not gates.get("activation_calibration_bound", False)
    ):
        raise LFM2FrontendError("real RMSNorm requires a bound calibration profile")
    operation, input_name, rows = _rmsnorm_operation(plan, operation_name)
    weights = operation.get("weights")
    if not isinstance(weights, list) or len(weights) != 1:
        raise LFM2FrontendError("RMSNorm must bind exactly one gamma tensor")
    gamma_name = str(weights[0])
    model = lfm2_gguf.read_gguf(source)
    gamma_tensor = model.tensor(gamma_name)
    if (
        gamma_tensor.ggml_type != lfm2_gguf.GGML_TYPE_F32
        or len(gamma_tensor.dimensions) != 1
    ):
        raise LFM2FrontendError("RMSNorm gamma must be a rank-one F32 tensor")
    width = int(gamma_tensor.dimensions[0])
    if rows == 0:
        layer_index = int(operation_name.split("_", 2)[1])
        key_tensor = model.tensor(f"blk.{layer_index}.attn_k.weight")
        rows = int(key_tensor.dimensions[1]) // width
    if rows <= 0 or width <= 0 or rows * width > 4096:
        raise LFM2FrontendError("RMSNorm geometry is outside the NPU limits")
    gamma_raw = lfm2_gguf.read_tensor_bytes(source, model, gamma_name)
    gamma, gamma_scale, gamma_error = _quantize_f32_symmetric_int8(gamma_raw)
    activation_scales = calibration.get("activation_scales")
    if not isinstance(activation_scales, Mapping):
        raise LFM2FrontendError("calibration has no activation scale table")
    input_scale = _binary32_scale(
        activation_scales.get(input_name), f"activation_scales.{input_name}"
    )
    output_scale = _binary32_scale(
        activation_scales.get(operation_name),
        f"activation_scales.{operation_name}",
    )
    epsilon = _binary32_scale(
        model.metadata.get("lfm2.attention.layer_norm_rms_epsilon"),
        "lfm2.attention.layer_norm_rms_epsilon",
    )

    def tensor_spec(name: str, shape: list[int], dtype: str) -> dict[str, Any]:
        return {"name": name, "shape": shape, "dtype": dtype}

    shape = [rows, width]
    return {
        "schema_version": 1,
        "attrs": {
            "Codegen": "transformer_npu",
            "global_symbol": f"lfm2_{operation_name}",
        },
        "inputs": [tensor_spec("input", shape, "int8")],
        "constants": [
            {
                **tensor_spec("gamma", [width], "int8"),
                "data": gamma,
            }
        ],
        "nodes": [
            {
                "name": operation_name,
                "op": "relax.nn.rms_norm",
                "inputs": ["input", "gamma"],
                "outputs": [tensor_spec("output", shape, "int8")],
                "attrs": {
                    "epsilon": epsilon,
                    "input_scale": input_scale,
                    "input_zero_point": 0,
                    "gamma_scale": gamma_scale,
                    "gamma_zero_point": 0,
                    "output_scale": output_scale,
                    "output_zero_point": 0,
                },
            }
        ],
        "outputs": ["output"],
        "metadata": {
            "artifact_kind": "lfm2_calibrated_rmsnorm",
            "operation": operation_name,
            "input_activation": input_name,
            "gamma_tensor": gamma_name,
            "shape": shape,
            "input_scale": input_scale,
            "gamma_scale": gamma_scale,
            "output_scale": output_scale,
            "epsilon": epsilon,
            "gamma_quantization": "compile_time_symmetric_int8",
            "gamma_max_abs_error": gamma_error,
            "runtime_parameter_math": False,
        },
    }


def _assign_kv_cache_layout(
    layers: Sequence[dict[str, Any]], context_length: int
) -> dict[str, Any]:
    """Assign layer-major K/V arrays to compiler-managed KV windows."""

    cursor = 0
    entries: list[dict[str, Any]] = []
    for layer in layers:
        if layer["kind"] != "attention":
            continue
        for state in layer["persistent_state"]:
            record_bytes = int(state.get("bytes_per_context_token", 0))
            if record_bytes <= 0 or record_bytes > 4096:
                raise LFM2FrontendError(
                    f"state {state['name']!r} has unsupported KV record size"
                )
            byte_count = record_bytes * context_length
            cursor = _align_up(cursor, 64)
            window_offset = cursor % ADDRESS_WINDOW_BYTES
            if window_offset and window_offset + byte_count > ADDRESS_WINDOW_BYTES:
                cursor = _align_up(cursor, ADDRESS_WINDOW_BYTES)
                window_offset = 0
            window = cursor // ADDRESS_WINDOW_BYTES
            if str(state["name"]).endswith("_key_cache"):
                kind = "key"
            elif str(state["name"]).endswith("_value_cache"):
                kind = "value"
            else:
                raise LFM2FrontendError(
                    f"state {state['name']!r} is not a key/value cache"
                )
            state.update(
                {
                    "bytes": byte_count,
                    "layer": int(layer["index"]),
                    "cache_kind": kind,
                    "gaddr_base_select": "kv",
                    "global_byte_offset": cursor,
                    "address_window": window,
                    "window_byte_offset": window_offset,
                    "scatter_addressable_without_rebase": window == 0,
                }
            )
            entries.append(
                {
                    "name": state["name"],
                    "layer": int(layer["index"]),
                    "cache_kind": kind,
                    "record_bytes": record_bytes,
                    "records": context_length,
                    "bytes": byte_count,
                    "gaddr_base_select": "kv",
                    "global_byte_offset": cursor,
                    "address_window": window,
                    "window_byte_offset": window_offset,
                    "scatter_addressable_without_rebase": window == 0,
                }
            )
            cursor += byte_count
    window_count = (
        0
        if cursor == 0
        else (cursor + ADDRESS_WINDOW_BYTES - 1) // ADDRESS_WINDOW_BYTES
    )
    for layer in layers:
        if layer["kind"] != "attention":
            continue
        layer_entries = [
            entry for entry in entries if entry["layer"] == int(layer["index"])
        ]
        executable = all(
            0 <= int(entry["address_window"]) <= 15
            for entry in layer_entries
        )
        append_operation = next(
            operation
            for operation in layer["operations"]
            if operation["operator"] == "DMAKVAppend"
        )
        append_operation["lowering_status"] = (
            "executable_cmd128_kernel_available"
            if executable
            else "kv_address_window_out_of_range"
        )
        append_operation["instruction_template"] = (
            "build_kv_scatter_kernel_document"
        )
    return {
        "format": "layer_major_key_then_value",
        "index_dtype": "uint32",
        "runtime_index_bytes_per_token": 4,
        "record_alignment": 64,
        "address_window_bytes": ADDRESS_WINDOW_BYTES,
        "required_address_windows": window_count,
        "allocated_bytes": cursor,
        "instruction_level_window_rebase": True,
        "scatter_kernel_available": all(
            0 <= int(entry["address_window"]) <= 15 for entry in entries
        ),
        "entries": entries,
    }


def build_kv_scatter_kernel_document(
    plan: Mapping[str, Any],
    layer_index: int,
    *,
    position_l1_addr: int = KV_POSITION_L1,
    key_l1_addr: int = KV_KEY_L1,
    value_l1_addr: int = KV_VALUE_L1,
) -> dict[str, Any]:
    """Emit static K/V writeback commands for one Attention layer.

    Window changes are explicit ordered control instructions.  The kernel
    restores window zero before returning so independently compiled layer
    programs have a deterministic entry state.
    """

    layout = plan.get("kv_cache_layout")
    if not isinstance(layout, Mapping):
        raise LFM2FrontendError("export plan has no KV cache layout")
    entries = [
        entry
        for entry in layout.get("entries", [])
        if int(entry["layer"]) == layer_index
    ]
    if len(entries) != 2 or {entry["cache_kind"] for entry in entries} != {
        "key",
        "value",
    }:
        raise LFM2FrontendError(
            f"layer {layer_index} does not have one key and one value cache"
        )
    if any(
        int(entry["address_window"]) < 0 or
        int(entry["address_window"]) > 15
        for entry in entries
    ):
        raise LFM2FrontendError(
            f"layer {layer_index} requires a KV address window above 15"
        )
    by_kind = {str(entry["cache_kind"]): entry for entry in entries}
    record_bytes = int(by_kind["key"]["record_bytes"])
    if int(by_kind["value"]["record_bytes"]) != record_bytes:
        raise LFM2FrontendError("key and value cache record sizes differ")
    tensors = {
        "kv_position": {
            "addr": position_l1_addr,
            "space": "l1",
            "dtype": "int32",
        },
        "kv_key": {
            "addr": key_l1_addr,
            "space": "l1",
            "dtype": "int8",
        },
        "kv_value": {
            "addr": value_l1_addr,
            "space": "l1",
            "dtype": "int8",
        },
    }
    operations = []
    current_window = 0

    def append(
        engine: str,
        opcode: str,
        fields: dict[str, Any],
    ) -> None:
        index = len(operations)
        operations.append(
            {
                "name": f"layer_{layer_index}_kv.{index}",
                "command_id": index,
                "engine": engine,
                "opcode": opcode,
                "fields": fields,
                "flags": {"ordered": True},
            }
        )

    for kind in ("key", "value"):
        entry = by_kind[kind]
        window = int(entry["address_window"])
        if window != current_window:
            append(
                "control",
                "SET_KV_WINDOW",
                {"control": {"kv_window": window}},
            )
            current_window = window
        append(
            "dma",
            "SCATTER_ND",
            {
                "common": {
                    "src0": f"kv_{kind}",
                    "aux0": "kv_position",
                    "dst": {
                        "addr": int(entry["window_byte_offset"]),
                        "space": "ddr",
                        "base_select": "kv",
                        "dtype": "int8",
                    },
                },
                "dma": {"block_count": 1, "block_bytes": record_bytes},
            },
        )
    if current_window != 0:
        append(
            "control",
            "SET_KV_WINDOW",
            {"control": {"kv_window": 0}},
        )
    return {
        "schema_version": 1,
        "target": {
            "command_format": npu_assembler.COMMAND_FORMAT,
            "relocatable_gaddr": True,
            "compiler_managed_command_id_reuse": True,
        },
        "tensors": tensors,
        "operations": operations,
        "metadata": {
            "artifact_kind": "lfm2_kv_scatter_kernel_cmd128",
            "layer": layer_index,
            "position_l1_addr": position_l1_addr,
            "key_l1_addr": key_l1_addr,
            "value_l1_addr": value_l1_addr,
            "record_bytes": record_bytes,
            "runtime_cpu_bytes_per_token": 4,
            "runtime_cpu_kv_copy_bytes": 0,
            "initial_kv_window": 0,
            "final_kv_window": 0,
        },
    }

def _layer_plan(
    layer: int,
    tensors: Mapping[str, lfm2_gguf.GGUFTensor],
    consumed: set[str],
    *,
    hidden: int,
    ffn: int,
    head_count: int,
) -> tuple[dict[str, Any], list[lfm2_gguf.GGUFTensor]]:
    prefix = f"blk.{layer}"
    weights: list[lfm2_gguf.GGUFTensor] = []

    def required(suffix: str, shape: Sequence[int], ggml_type: int):
        tensor = _require_tensor(
            tensors, consumed, f"{prefix}.{suffix}", shape, ggml_type
        )
        weights.append(tensor)
        return tensor.name

    attn_norm = required("attn_norm.weight", [hidden], lfm2_gguf.GGML_TYPE_F32)
    ffn_norm = required("ffn_norm.weight", [hidden], lfm2_gguf.GGML_TYPE_F32)
    ffn_gate = required(
        "ffn_gate.weight", [hidden, ffn], lfm2_gguf.GGML_TYPE_Q4_0
    )
    ffn_up = required(
        "ffn_up.weight", [hidden, ffn], lfm2_gguf.GGML_TYPE_Q4_0
    )
    ffn_down = required(
        "ffn_down.weight", [ffn, hidden], lfm2_gguf.GGML_TYPE_Q4_0
    )

    shortconv_name = f"{prefix}.shortconv.conv.weight"
    attention_name = f"{prefix}.attn_q.weight"
    if (shortconv_name in tensors) == (attention_name in tensors):
        raise LFM2FrontendError(
            f"layer {layer} must contain exactly one ShortConv or Attention mixer"
        )

    operations = [
        _operation(
            f"layer_{layer}_mixer_norm",
            "RMSNorm",
            "complex",
            weights=[attn_norm],
        )
    ]
    state: list[dict[str, Any]] = []
    if shortconv_name in tensors:
        kind = "shortconv"
        conv = required(
            "shortconv.conv.weight",
            [SHORTCONV_STATE_ROWS, hidden],
            lfm2_gguf.GGML_TYPE_F32,
        )
        in_proj = required(
            "shortconv.in_proj.weight",
            [hidden, hidden * 3],
            lfm2_gguf.GGML_TYPE_Q4_0,
        )
        out_proj = required(
            "shortconv.out_proj.weight",
            [hidden, hidden],
            lfm2_gguf.GGML_TYPE_Q4_0,
        )
        state_name = f"layer_{layer}_shortconv_state"
        state.append(
            {
                "name": state_name,
                "shape": [SHORTCONV_STATE_ROWS, hidden],
                "dtype": "int32",
                "bytes": SHORTCONV_STATE_ROWS * hidden * 4,
                "lifetime": "persistent_across_tokens",
            }
        )
        operations.extend(
            [
                _operation(
                    f"layer_{layer}_shortconv_in_proj",
                    "NativeQ4Linear",
                    "matrix_complex",
                    weights=[in_proj],
                ),
                _operation(
                    f"layer_{layer}_shortconv_input_gate",
                    "Multiply",
                    "shared_matrix_vector_pe",
                ),
                _operation(
                    f"layer_{layer}_shortconv_state_update",
                    "ShortConvStateUpdate",
                    "dma_l1",
                    state=[state_name],
                ),
                _operation(
                    f"layer_{layer}_shortconv_depthwise",
                    "FP32ReduceMac",
                    "complex",
                    weights=[conv],
                    state=[state_name],
                    lowering_status="real_gguf_kernel_builder_available",
                ),
                _operation(
                    f"layer_{layer}_shortconv_conv_requantize",
                    "FP32Requantize",
                    "complex",
                ),
                _operation(
                    f"layer_{layer}_shortconv_output_gate",
                    "Multiply",
                    "shared_matrix_vector_pe",
                ),
                _operation(
                    f"layer_{layer}_shortconv_output_requantize",
                    "Requantize",
                    "complex",
                ),
                _operation(
                    f"layer_{layer}_shortconv_out_proj",
                    "NativeQ4Linear",
                    "matrix_complex",
                    weights=[out_proj],
                ),
            ]
        )
    else:
        kind = "attention"
        q_proj = required(
            "attn_q.weight", [hidden, hidden], lfm2_gguf.GGML_TYPE_Q4_0
        )
        k_tensor = tensors.get(f"{prefix}.attn_k.weight")
        q_norm_tensor = tensors.get(f"{prefix}.attn_q_norm.weight")
        if k_tensor is None or q_norm_tensor is None:
            raise LFM2FrontendError(
                f"layer {layer} is missing Attention shape-defining tensors"
            )
        if len(k_tensor.dimensions) != 2 or len(q_norm_tensor.dimensions) != 1:
            raise LFM2FrontendError(f"layer {layer} has malformed Attention weights")
        head_width = q_norm_tensor.dimensions[0]
        if hidden != head_count * head_width:
            raise LFM2FrontendError(
                f"layer {layer} Q head geometry does not match hidden size"
            )
        kv_width = k_tensor.dimensions[1]
        if kv_width % head_width:
            raise LFM2FrontendError(
                f"layer {layer} KV width is not divisible by head width"
            )
        kv_heads = kv_width // head_width
        k_proj = required(
            "attn_k.weight", [hidden, kv_width], lfm2_gguf.GGML_TYPE_Q4_0
        )
        v_proj = required(
            "attn_v.weight", [hidden, kv_width], lfm2_gguf.GGML_TYPE_Q4_0
        )
        output_proj = required(
            "attn_output.weight",
            [hidden, hidden],
            lfm2_gguf.GGML_TYPE_Q4_0,
        )
        q_norm = required(
            "attn_q_norm.weight", [head_width], lfm2_gguf.GGML_TYPE_F32
        )
        k_norm = required(
            "attn_k_norm.weight", [head_width], lfm2_gguf.GGML_TYPE_F32
        )
        state.extend(
            [
                {
                    "name": f"layer_{layer}_key_cache",
                    "shape": ["context_length", kv_heads, head_width],
                    "dtype": "int8",
                    "bytes_per_context_token": kv_width,
                    "lifetime": "persistent_across_tokens",
                },
                {
                    "name": f"layer_{layer}_value_cache",
                    "shape": ["context_length", kv_heads, head_width],
                    "dtype": "int8",
                    "bytes_per_context_token": kv_width,
                    "lifetime": "persistent_across_tokens",
                },
            ]
        )
        operations.extend(
            [
                _operation(
                    f"layer_{layer}_query_projection",
                    "NativeQ4Linear",
                    "matrix_complex",
                    weights=[q_proj],
                ),
                _operation(
                    f"layer_{layer}_key_projection",
                    "NativeQ4Linear",
                    "matrix_complex",
                    weights=[k_proj],
                ),
                _operation(
                    f"layer_{layer}_value_projection",
                    "NativeQ4Linear",
                    "matrix_complex",
                    weights=[v_proj],
                ),
                _operation(
                    f"layer_{layer}_query_norm",
                    "RMSNorm",
                    "complex",
                    weights=[q_norm],
                ),
                _operation(
                    f"layer_{layer}_key_norm",
                    "RMSNorm",
                    "complex",
                    weights=[k_norm],
                ),
                _operation(f"layer_{layer}_query_rope", "RoPE", "complex"),
                _operation(f"layer_{layer}_key_rope", "RoPE", "complex"),
                _operation(
                    f"layer_{layer}_kv_append",
                    "DMAKVAppend",
                    "dma",
                    state=[
                        f"layer_{layer}_key_cache",
                        f"layer_{layer}_value_cache",
                    ],
                ),
                _operation(
                    f"layer_{layer}_attention_scores",
                    "AttentionQK",
                    "matrix",
                    state=[f"layer_{layer}_key_cache"],
                    lowering_status="rtl_measured_frontend_wiring_pending",
                ),
                _operation(
                    f"layer_{layer}_attention_softmax",
                    "CausalSoftmax",
                    "complex",
                ),
                _operation(
                    f"layer_{layer}_attention_values",
                    "AttentionPV",
                    "matrix",
                    state=[f"layer_{layer}_value_cache"],
                    lowering_status="rtl_measured_frontend_wiring_pending",
                ),
                _operation(
                    f"layer_{layer}_attention_output",
                    "NativeQ4Linear",
                    "matrix_complex",
                    weights=[output_proj],
                ),
            ]
        )

    operations.extend(
        [
            _operation(
                f"layer_{layer}_mixer_residual", "AddRescale", "complex"
            ),
            _operation(
                f"layer_{layer}_ffn_norm",
                "RMSNorm",
                "complex",
                weights=[ffn_norm],
            ),
            _operation(
                f"layer_{layer}_ffn_gate",
                "NativeQ4Linear",
                "matrix_complex",
                weights=[ffn_gate],
            ),
            _operation(
                f"layer_{layer}_ffn_up",
                "NativeQ4Linear",
                "matrix_complex",
                weights=[ffn_up],
            ),
            _operation(f"layer_{layer}_ffn_silu", "SiLU", "complex"),
            _operation(
                f"layer_{layer}_ffn_multiply",
                "Multiply",
                "shared_matrix_vector_pe",
            ),
            _operation(
                f"layer_{layer}_ffn_down",
                "NativeQ4Linear",
                "matrix_complex",
                weights=[ffn_down],
            ),
            _operation(
                f"layer_{layer}_ffn_residual", "AddRescale", "complex"
            ),
        ]
    )
    return (
        {
            "index": layer,
            "kind": kind,
            "operations": operations,
            "persistent_state": state,
            "weights": [tensor.name for tensor in weights],
        },
        weights,
    )


def build_export_plan(
    path: str | Path,
    *,
    context_length: int = DEFAULT_CONTEXT_LENGTH,
) -> dict[str, Any]:
    """Build a complete static LFM2 decode topology and weight plan."""

    source = Path(path)
    model = lfm2_gguf.read_gguf(source)
    if model.metadata.get("general.architecture") != "lfm2":
        raise LFM2FrontendError("GGUF general.architecture must be 'lfm2'")
    maximum_context = _metadata_int(model.metadata, "lfm2.context_length")
    if context_length < 1 or context_length > maximum_context:
        raise LFM2FrontendError(
            f"context length must be in 1..{maximum_context}"
        )

    hidden = _metadata_int(model.metadata, "lfm2.embedding_length")
    ffn = _metadata_int(model.metadata, "lfm2.feed_forward_length")
    layers_count = _metadata_int(model.metadata, "lfm2.block_count")
    head_count = _metadata_int(model.metadata, "lfm2.attention.head_count")
    vocab = _metadata_int(model.metadata, "lfm2.vocab_size")
    tensors = _tensor_map(model)
    consumed: set[str] = set()
    _tokenizer_image, tokenizer = build_tokenizer_image(model)

    token_embedding = _require_tensor(
        tensors,
        consumed,
        "token_embd.weight",
        [hidden, vocab],
        lfm2_gguf.GGML_TYPE_Q6_K,
    )
    final_norm = _require_tensor(
        tensors,
        consumed,
        "token_embd_norm.weight",
        [hidden],
        lfm2_gguf.GGML_TYPE_F32,
    )

    layers: list[dict[str, Any]] = []
    discovered_weights = [token_embedding, final_norm]
    for layer in range(layers_count):
        layer_plan, layer_weights = _layer_plan(
            layer,
            tensors,
            consumed,
            hidden=hidden,
            ffn=ffn,
            head_count=head_count,
        )
        layers.append(layer_plan)
        discovered_weights.extend(layer_weights)

    unconsumed = sorted(set(tensors) - consumed)
    if unconsumed:
        raise LFM2FrontendError(
            "GGUF contains tensors not represented by the static topology: "
            + ", ".join(unconsumed[:8])
        )

    discovered_by_name = {tensor.name: tensor for tensor in discovered_weights}
    ordered_names: list[str] = []
    for layer in layers:
        for operation in layer["operations"]:
            for name in operation["weights"]:
                if name not in ordered_names:
                    ordered_names.append(name)
    # Final normalization immediately precedes the tied vocabulary projection.
    # Place both after the layer weights so the decode program walks the large
    # resident image monotonically instead of bouncing between windows.
    for name in (final_norm.name, token_embedding.name):
        if name not in ordered_names:
            ordered_names.append(name)
    if set(ordered_names) != set(discovered_by_name):
        missing = sorted(set(discovered_by_name) - set(ordered_names))
        raise LFM2FrontendError(
            "static topology does not consume discovered tensors: "
            + ", ".join(missing[:8])
        )
    ordered_weights = [discovered_by_name[name] for name in ordered_names]

    linear_plans = {
        tensor.name: _linear_plan(tensor)
        for tensor in ordered_weights
        if tensor.ggml_type
        in (lfm2_gguf.GGML_TYPE_Q4_0, lfm2_gguf.GGML_TYPE_Q6_K)
    }
    weight_bindings = [
        _weight_binding(model, tensor, linear_plans.get(tensor.name))
        for tensor in ordered_weights
    ]
    weight_image_bytes, weight_window_count = _assign_weight_windows(
        weight_bindings, linear_plans
    )
    matrix_commands = sum(
        int(plan["matrix_commands"]) for plan in linear_plans.values()
    )
    reduce_commands = sum(
        int(plan["reduce_commands"]) for plan in linear_plans.values()
    )
    packed_weight_bytes = sum(
        int(binding["payload_bytes"]) for binding in weight_bindings
    )

    attention_layers = [
        layer for layer in layers if layer["kind"] == "attention"
    ]
    shortconv_layers = [
        layer for layer in layers if layer["kind"] == "shortconv"
    ]
    kv_cache_layout = _assign_kv_cache_layout(layers, context_length)
    kv_bytes = int(kv_cache_layout["allocated_bytes"])
    shortconv_state_bytes = sum(
        int(state["bytes"])
        for layer in shortconv_layers
        for state in layer["persistent_state"]
    )
    operation_count = sum(len(layer["operations"]) for layer in layers) + 4
    embedding_record_bytes = hidden + hidden // 16 * 16
    embedding_lookup = {
        "tensor": token_embedding.name,
        "quantization": "native_q6_k",
        "hidden": hidden,
        "vocabulary": vocab,
        "code_bytes": hidden,
        "scale_groups": hidden // 16,
        "scale_slot_bytes": 16,
        "scale_byte_offset": hidden,
        "record_bytes": embedding_record_bytes,
        "image_bytes": vocab * embedding_record_bytes,
        "gaddr_base_select": "input",
        "runtime_index_l1_addr": EMBED_INDEX_L1,
        "runtime_cpu_bytes_per_token": 4,
        "runtime_cpu_vector_math": False,
        "artifact": None,
    }

    final_operations = [
        _operation(
            "token_embedding",
            "NativeQ6EmbeddingGather",
            "dma_complex",
            weights=[token_embedding.name],
            lowering_status="executable_cmd128_kernel_available",
        ),
        _operation(
            "final_norm",
            "RMSNorm",
            "complex",
            weights=[final_norm.name],
        ),
        _operation(
            "language_model_head",
            "NativeQ6Linear",
            "matrix_complex",
            weights=[token_embedding.name],
        ),
        _operation("next_token", "Argmax", "complex"),
    ]
    linear_use_order = [
        str(operation["weights"][0])
        for layer in layers
        for operation in layer["operations"]
        if operation["operator"] in ("NativeQ4Linear", "NativeQ6Linear")
    ] + [token_embedding.name]
    current_window = 0
    linear_window_switches = 0
    for name in linear_use_order:
        for segment in linear_plans[name]["segments"]:
            window = int(segment["weight_window"])
            if window != current_window:
                linear_window_switches += 1
                current_window = window
    if current_window != 0:
        linear_window_switches += 1

    return {
        "format_version": FORMAT_VERSION,
        "frontend": "lfm2_gguf_static_decode",
        "artifact_kind": "whole_model_export_plan_not_executable_program",
        "model": {
            "name": model.metadata.get("general.name"),
            "architecture": "lfm2",
            "source": str(source),
            "source_sha256": _sha256(source),
            "source_bytes": source.stat().st_size,
            "tensor_count": len(model.tensors),
            "layers": layers_count,
            "hidden": hidden,
            "ffn": ffn,
            "vocab": vocab,
            "attention_heads": head_count,
            "maximum_context_length": maximum_context,
            "rope_freq_base": _binary32_scale(
                model.metadata.get("lfm2.rope.freq_base"),
                "lfm2.rope.freq_base",
            ),
        },
        "target": {
            "context_length": context_length,
            "activation_dtype": "int8",
            "q4_weight_dtype": "native_q4_0",
            "q6_weight_dtype": "native_q6_k",
            "address_window_bytes": ADDRESS_WINDOW_BYTES,
        },
        "calibration": None,
        "entry": {
            "session_type": "lfm2_350m_decode_session_t",
            "init_symbol": "lfm2_350m_decode_init",
            "run_token_symbol": "lfm2_350m_decode_run_token",
            "deinit_symbol": "lfm2_350m_decode_deinit",
            "input": {"name": "token_id", "dtype": "uint32", "shape": [1]},
            "output": {
                "name": "next_token_id",
                "dtype": "uint32",
                "shape": [1],
            },
        },
        "streaming_output": {
            "required": True,
            "tokenizer": tokenizer,
            "tokenizer_artifact": None,
            "policy": "emit_each_non_control_token_before_next_run_token",
            "maximum_buffered_generated_tokens": 1,
            "history_redecode": False,
            "target_sink": "uart_byte_write",
            "terminal_token_ids": [tokenizer["eos_token_id"]],
            "cpu_scope": "token_table_lookup_and_uart_bytes_only",
            "generated_c_header": f"{STREAMING_C_STEM}.h",
            "generated_c_source": f"{STREAMING_C_STEM}.c",
            "generated_c_symbol": "lfm2_350m_decode_generate_stream",
        },
        "initial_operations": [final_operations[0]],
        "layers": layers,
        "final_operations": final_operations[1:],
        "linear_plans": linear_plans,
        "embedding_lookup": embedding_lookup,
        "kv_cache_layout": kv_cache_layout,
        "external_constants": weight_bindings,
        "final_token_static_weight_patches": None,
        "final_token_static_weight_patch_artifact": None,
        "static_decode_state_init_artifact": None,
        "persistent_state": {
            "shortconv_bytes": shortconv_state_bytes,
            "kv_bytes": kv_bytes,
            "total_bytes": shortconv_state_bytes + kv_bytes,
            "shortconv_layers": len(shortconv_layers),
            "attention_layers": len(attention_layers),
        },
        "totals": {
            "high_level_operations": operation_count,
            "linear_tensors": len(linear_plans),
            "linear_mac": sum(int(plan["mac"]) for plan in linear_plans.values()),
            "matrix_commands": matrix_commands,
            "reduce_commands": reduce_commands,
            "linear_program_commands_min": matrix_commands * 3 + reduce_commands,
            "source_parameter_bytes": sum(
                tensor.byte_count for tensor in ordered_weights
            ),
            "export_parameter_bytes": packed_weight_bytes,
            "external_address_windows": sum(
                int(binding["address_windows"]) for binding in weight_bindings
            ),
            "external_weight_image_bytes": weight_image_bytes,
            "external_embedding_image_bytes": embedding_lookup["image_bytes"],
            "external_weight_layout_span_bytes": sum(
                int(binding["export_bytes"]) for binding in weight_bindings
            ),
            "weight_window_count": weight_window_count,
            "weight_binding_alignment": WEIGHT_BINDING_ALIGNMENT,
            "linear_weight_window_switches_including_restore": (
                linear_window_switches
            ),
            "weight_scale_cross_window_segments": sum(
                int(segment["weight_window"] != segment["scale_window"])
                for linear in linear_plans.values()
                for segment in linear["segments"]
            ),
        },
        "capability_gates": {
            "gguf_tensor_table_validated": True,
            "whole_model_topology_exported": True,
            "native_linear_schedules_exported": True,
            "shortconv_kernel_lowering_available": True,
            "real_shortconv_weight_layout_available": True,
            "rmsnorm_lowering_available": True,
            "persistent_generated_session_available": True,
            "external_constant_codegen_connected": False,
            "native_embedding_kernel_available": True,
            "kv_cache_layout_available": True,
            "kv_scatter_kernel_available": kv_cache_layout[
                "scatter_kernel_available"
            ],
            "native_embedding_image_codegen_connected": False,
            "instruction_level_address_rebase_available": True,
            "instruction_level_kv_rebase_available": True,
            "static_weight_window_layout_available": True,
            "linear_backbone_program_emitted": False,
            "activation_calibration_bound": False,
            "linear_activation_scales_bound": False,
            "real_rmsnorm_kernel_available": False,
            "static_rmsnorm_parameter_layout_available": False,
            "static_shortconv_parameter_layout_available": False,
            "static_ffn_parameter_layout_available": False,
            "static_attention_parameter_layout_available": False,
            "static_rotary_coefficient_layout_available": False,
            "kv_initialization_codegen_connected": False,
            "attention_front_kernel_available": False,
            "attention_short_context_core_kernel_available": False,
            "attention_context_core_kernel_available": False,
            "attention_mixer_layer_kernel_available": False,
            "attention_layer_kernel_available": False,
            "static_decode_dispatch_manifest_emitted": False,
            "static_decode_backbone_program_emitted": False,
            "static_decode_token_image_emitted": False,
            "static_decode_state_init_image_emitted": False,
            "first_layer_entry_program_emitted": False,
            "first_shortconv_core_program_emitted": False,
            "first_shortconv_mixer_program_emitted": False,
            "first_ffn_norm_program_emitted": False,
            "first_complete_layer_program_emitted": False,
            "final_token_tail_kernel_available": False,
            "final_token_static_weight_patches_bound": False,
            "final_token_static_weight_patches_written": False,
            "whole_model_npu_program_emitted": False,
            "one_token_cmodel_validated": False,
            "one_token_soc_validated": False,
        },
        "integration_gaps": [
            "stream native packed weights into external DDR artifacts without CPU copies",
            "emit native Q6 embedding input-region artifact",
            "bind complete static W4A8 activation calibration",
            "bind calibrated real RMSNorm kernels",
            "lower exported linear schedules and operator topology into layer programs",
            "emit planned SET_WEIGHT_WINDOW barriers in the whole-model program",
            "bind ShortConv and KV state to the persistent generated session",
            "instantiate the planned KV scatter kernels in the whole-model program",
            "lower Attention score, Softmax, value aggregation and output projection",
            "write calibrated Final Norm-to-LM Head static QNorm patch into external weight image",
            "validate one complete token in CModel and SoC RTL simulation",
        ],
    }


def write_export_plan(
    path: str | Path,
    output: str | Path,
    *,
    context_length: int = DEFAULT_CONTEXT_LENGTH,
    tokenizer_output: str | Path | None = None,
    weight_output: str | Path | None = None,
    embedding_output: str | Path | None = None,
    kv_initialization_output: str | Path | None = None,
    linear_backbone_output: str | Path | None = None,
    first_layer_output: str | Path | None = None,
    first_shortconv_output: str | Path | None = None,
    first_mixer_output: str | Path | None = None,
    first_ffn_norm_output: str | Path | None = None,
    first_complete_layer_output: str | Path | None = None,
    calibration_profile: str | Path | None = None,
    weight_progress: Callable[[int, int, str], None] | None = None,
    program_document: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    destination = Path(output)
    model = lfm2_gguf.read_gguf(path)
    tokenizer_image, tokenizer = build_tokenizer_image(model)
    plan = build_export_plan(path, context_length=context_length)
    if calibration_profile is not None:
        load_static_calibration_profile(plan, calibration_profile)
    token_destination = (
        Path(tokenizer_output)
        if tokenizer_output is not None
        else destination.with_suffix(".tokenizer.bin")
    )
    token_destination.parent.mkdir(parents=True, exist_ok=True)
    token_destination.write_bytes(tokenizer_image)
    if tokenizer != plan["streaming_output"]["tokenizer"]:
        raise AssertionError("tokenizer metadata changed while exporting")
    plan["streaming_output"]["tokenizer_artifact"] = token_destination.name
    if weight_output is not None:
        write_external_weight_image(
            path,
            model,
            plan,
            weight_output,
            progress=weight_progress,
            program_document=program_document,
        )
    if embedding_output is not None:
        write_native_q6_embedding_image(path, model, plan, embedding_output)
    if kv_initialization_output is not None:
        write_kv_initialization_image(plan, kv_initialization_output)
    if linear_backbone_output is not None:
        write_linear_backbone_image(plan, linear_backbone_output)
    if first_layer_output is not None:
        write_embedding_first_shortconv_in_proj_image(plan, first_layer_output)
    if first_shortconv_output is not None:
        write_embedding_first_shortconv_core_image(plan, first_shortconv_output)
    if first_mixer_output is not None:
        write_embedding_first_shortconv_mixer_image(plan, first_mixer_output)
    if first_ffn_norm_output is not None:
        write_embedding_first_ffn_norm_image(plan, first_ffn_norm_output)
    if first_complete_layer_output is not None:
        write_embedding_first_complete_layer_image(
            plan, first_complete_layer_output
        )
    streaming_header = destination.parent / f"{STREAMING_C_STEM}.h"
    streaming_source = destination.parent / f"{STREAMING_C_STEM}.c"
    streaming_header.write_bytes(build_streaming_output_header())
    streaming_source.write_bytes(build_streaming_output_source())
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return plan


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--context-length", type=int, default=DEFAULT_CONTEXT_LENGTH
    )
    parser.add_argument("--tokenizer-output", type=Path)
    parser.add_argument("--weight-output", type=Path)
    parser.add_argument("--embedding-output", type=Path)
    parser.add_argument("--kv-initialization-output", type=Path)
    parser.add_argument("--linear-backbone-output", type=Path)
    parser.add_argument("--first-layer-output", type=Path)
    parser.add_argument("--first-shortconv-output", type=Path)
    parser.add_argument("--first-mixer-output", type=Path)
    parser.add_argument("--first-ffn-norm-output", type=Path)
    parser.add_argument("--first-complete-layer-output", type=Path)
    parser.add_argument("--calibration-profile", type=Path)
    arguments = parser.parse_args(argv)
    weight_progress = None
    if arguments.weight_output is not None:
        def report_weight_progress(index: int, total: int, name: str) -> None:
            print(
                f"LFM2 weight export: {index}/{total} {name}",
                file=sys.stderr,
                flush=True,
            )

        weight_progress = report_weight_progress
    plan = write_export_plan(
        arguments.model,
        arguments.output,
        context_length=arguments.context_length,
        tokenizer_output=arguments.tokenizer_output,
        weight_output=arguments.weight_output,
        embedding_output=arguments.embedding_output,
        kv_initialization_output=arguments.kv_initialization_output,
        linear_backbone_output=arguments.linear_backbone_output,
        first_layer_output=arguments.first_layer_output,
        first_shortconv_output=arguments.first_shortconv_output,
        first_mixer_output=arguments.first_mixer_output,
        first_ffn_norm_output=arguments.first_ffn_norm_output,
        first_complete_layer_output=arguments.first_complete_layer_output,
        calibration_profile=arguments.calibration_profile,
        weight_progress=weight_progress,
    )
    print(
        "LFM2 static export plan: "
        f"layers={plan['model']['layers']} "
        f"operators={plan['totals']['high_level_operations']} "
        f"matrix={plan['totals']['matrix_commands']} "
        f"reduce={plan['totals']['reduce_commands']} "
        f"output={arguments.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_CONTEXT_LENGTH",
    "CALIBRATION_FORMAT",
    "FORMAT_VERSION",
    "TOKENIZER_HEADER_BYTES",
    "TOKENIZER_MAGIC",
    "TOKENIZER_RECORD_BYTES",
    "LFM2FrontendError",
    "apply_static_calibration_profile",
    "build_attention_front_kernel_document",
    "build_attention_context_core_kernel_document",
    "build_attention_mixer_layer_kernel_document",
    "build_attention_layer_kernel_document",
    "build_attention_short_context_core_kernel_document",
    "build_static_decode_dispatch_manifest",
    "build_static_decode_position_kernel_document",
    "build_static_decode_state_init_kernel_document",
    "build_static_decode_token_kernel_document",
    "build_embedding_first_norm_kernel_document",
    "build_embedding_first_ffn_norm_kernel_document",
    "build_embedding_first_complete_layer_kernel_document",
    "build_embedding_first_shortconv_core_kernel_document",
    "build_embedding_first_shortconv_in_proj_kernel_document",
    "build_embedding_first_shortconv_mixer_kernel_document",
    "build_export_plan",
    "build_ffn_layer_kernel_document",
    "build_linear_backbone_kernel_document",
    "build_native_linear_kernel_document",
    "build_native_q6_embedding_kernel_document",
    "build_real_rmsnorm_description",
    "build_real_shortconv_core_description",
    "build_rotary_coefficient_record",
    "build_shortconv_layer_kernel_document",
    "build_shortconv_mixer_layer_kernel_document",
    "build_streaming_output_header",
    "build_streaming_output_source",
    "build_tokenizer_image",
    "load_static_calibration_profile",
    "write_external_weight_image",
    "write_kv_initialization_image",
    "write_embedding_first_ffn_norm_image",
    "write_embedding_first_complete_layer_image",
    "write_embedding_first_shortconv_core_image",
    "write_embedding_first_shortconv_in_proj_image",
    "write_embedding_first_shortconv_mixer_image",
    "write_linear_backbone_image",
    "write_native_q6_embedding_image",
    "write_static_decode_dispatch_manifest",
    "write_static_decode_state_init_image",
    "write_static_decode_token_image",
    "write_export_plan",
]
