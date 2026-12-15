#!/usr/bin/env python3
"""Export the Qwen2.5 NPU-quantized CPU reference package.

The package preserves AutoAWQ GEMM codes, zero points and per-group scales and
embeds the exact static activation-scale contract consumed by the CModel
command graph.  Python remains the native floating-point oracle; this package
is the fast CPU implementation of the NPU quantized design.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import tempfile
from pathlib import Path

import numpy as np

try:
    from .export_deployment import (
        ALIGNMENT,
        HEADER_BYTES,
        MAGIC,
        MERGE_RECORD_BYTES,
        TEMPLATE_INDEX_BYTES,
        TENSOR_RECORD_BYTES,
        VOCAB_RECORD_BYTES,
        PackageWriter,
        complex_elementwise_slices,
        deployment_generation_token_ids,
        linear_names,
        norm_names,
        pack_direct_grouped_matrix_b,
        rope_coefficients,
        tensor_record,
        tokenizer_tables,
        write_template,
    )
    from .host_kernels import compile_host_template
    from .run import Qwen3Config, QwenInt8Error
    from ...tvm_backend.awq_w4a8_lowering import unpack_awq_gemm
    from ...tvm_backend.qwen25_awq_compositor import (
        quantize_dense_affine_w4,
        quantize_dense_symmetric_w4,
    )
    from ...tvm_backend.qwen25_tokenizer import resolve_qwen25_tokenizer
except ImportError:
    from export_deployment import (  # type: ignore[no-redef]
        ALIGNMENT,
        HEADER_BYTES,
        MAGIC,
        MERGE_RECORD_BYTES,
        TEMPLATE_INDEX_BYTES,
        TENSOR_RECORD_BYTES,
        VOCAB_RECORD_BYTES,
        PackageWriter,
        complex_elementwise_slices,
        deployment_generation_token_ids,
        linear_names,
        norm_names,
        pack_direct_grouped_matrix_b,
        rope_coefficients,
        tensor_record,
        tokenizer_tables,
        write_template,
    )
    from host_kernels import compile_host_template  # type: ignore[no-redef]
    from run import Qwen3Config, QwenInt8Error  # type: ignore[no-redef]
    from compiler.tvm_backend.awq_w4a8_lowering import unpack_awq_gemm
    from compiler.tvm_backend.qwen25_awq_compositor import (
        quantize_dense_affine_w4,
        quantize_dense_symmetric_w4,
    )
    from compiler.tvm_backend.qwen25_tokenizer import resolve_qwen25_tokenizer


TENSOR_FLOAT32 = 3
TENSOR_INT16 = 5
TENSOR_DIRECT_INT4 = 7
TENSOR_INT8 = 8
TENSOR_FLOAT16 = 9
NPU_QUANTIZED_CPU_PACKAGE_MARKER = 3
NPU_EXTENDED_QUANTIZED_CPU_PACKAGE_MARKER = 4
COMPOSITION_ID_BYTES = 20
QUANT_CONTRACT_NAME = "npu.quantization.contract.v1"
MQR4_ARTIFACT_NAME = "npu.mqr4.contract.v1"
MQR4_ARTIFACT_MAGIC = 0x3452514D
MQR4_ARTIFACT_VERSION = 1
MQR4_ARTIFACT_BYTES = 64
MQR4_REQUIRED_FLAGS = 0x3F
CHANNEL_SMOOTH_TENSOR_NAME = "npu.quantization.channel_smooth.v1"
CHANNEL_SMOOTH_FORMAT = "transformer_npu.qwen25_awq_channel_smooth.v1"
OUTPUT_RECONSTRUCTION_FORMAT = "transformer_npu.qwen25_awq_output_reconstruction.v1"
LM_HEAD_SCALE_CORRECTION_FORMAT = (
    "transformer_npu.qwen25_lm_head_scale_correction.v1"
)
QUANT_CONTRACT_COLUMNS = 24
INT8_TO_INT16_SCALE = 127.0 / 32767.0
QUANT_FLAG_DYNAMIC_LINEAR_A8 = 1 << 0
QUANT_FLAG_FP32_SWIGLU = 1 << 1
QUANT_FLAG_LM_HEAD_INT16 = 1 << 2
QUANT_FLAG_GROUP_DYNAMIC_LINEAR_A8 = 1 << 3
QUANT_FLAG_SINGLE_ROUND_GROUP_ACCUM = 1 << 4
QUANT_FLAG_FP32_ATTENTION = 1 << 5
QUANT_FLAG_FP32_BLOCK_OPS = 1 << 6
QUANT_FLAG_FP32_GROUP_ACCUM = 1 << 7
QUANT_FLAG_MATRIX_COMMON_SHIFT_ACCUM = 1 << 8
QUANT_FLAG_DYNAMIC_LINEAR_OUTPUT = 1 << 9
MQR4_QUANT_FLAGS = (
    QUANT_FLAG_DYNAMIC_LINEAR_A8
    | QUANT_FLAG_FP32_SWIGLU
    | QUANT_FLAG_LM_HEAD_INT16
    | QUANT_FLAG_SINGLE_ROUND_GROUP_ACCUM
    | QUANT_FLAG_FP32_ATTENTION
    | QUANT_FLAG_FP32_BLOCK_OPS
    | QUANT_FLAG_MATRIX_COMMON_SHIFT_ACCUM
    | QUANT_FLAG_DYNAMIC_LINEAR_OUTPUT
)
QUANT_PROFILE_FLAGS = {
    "static-v1": 0,
    # Decode rows use a runtime A8 scale, retain the producer's INT16 value
    # until that fused conversion, run the sensitive SiLU/product in FP32,
    # and keep vocabulary logits in INT16.  All choices are encoded in the
    # package contract so CPU validation never depends on environment knobs.
    "llm-balanced-v2": (
        QUANT_FLAG_DYNAMIC_LINEAR_A8
        | QUANT_FLAG_FP32_SWIGLU
        | QUANT_FLAG_LM_HEAD_INT16
    ),
    # CPU feasibility candidate for the next hardware contract.  Preserve
    # producer INT16 until the GEMM boundary and derive one A8 scale for each
    # AWQ K-group.  The group partial sum already has an independent weight
    # scale, so the activation scale can be fused into the same requant step.
    "llm-group-dynamic-v3": (
        QUANT_FLAG_GROUP_DYNAMIC_LINEAR_A8
        | QUANT_FLAG_FP32_SWIGLU
        | QUANT_FLAG_LM_HEAD_INT16
    ),
    # Accuracy-isolation candidate: keep the v3 activation and nonlinear
    # contract, align all K-group fixed-point products in one wide domain,
    # and perform only one nearest-even rounding per output element.
    "llm-group-single-round-v4": (
        QUANT_FLAG_GROUP_DYNAMIC_LINEAR_A8
        | QUANT_FLAG_FP32_SWIGLU
        | QUANT_FLAG_LM_HEAD_INT16
        | QUANT_FLAG_SINGLE_ROUND_GROUP_ACCUM
    ),
    # Keep projection GEMMs on the W4A8 single-round path while retaining
    # RoPE, QK, Softmax and PV in FP32.  This isolates the accuracy cost of
    # narrowing attention intermediates independently from Linear W4A8.
    "llm-group-single-round-fp32-attention-v5": (
        QUANT_FLAG_GROUP_DYNAMIC_LINEAR_A8
        | QUANT_FLAG_FP32_SWIGLU
        | QUANT_FLAG_LM_HEAD_INT16
        | QUANT_FLAG_SINGLE_ROUND_GROUP_ACCUM
        | QUANT_FLAG_FP32_ATTENTION
    ),
    # Standard W4A8 boundary candidate: every Linear still consumes A8 and
    # W4, while normalization, residual paths, attention and layer-to-layer
    # state remain FP32 until the next Linear performs dynamic A8 quantization.
    "llm-w4a8-fp32-block-v6": (
        QUANT_FLAG_GROUP_DYNAMIC_LINEAR_A8
        | QUANT_FLAG_FP32_SWIGLU
        | QUANT_FLAG_LM_HEAD_INT16
        | QUANT_FLAG_SINGLE_ROUND_GROUP_ACCUM
        | QUANT_FLAG_FP32_ATTENTION
        | QUANT_FLAG_FP32_BLOCK_OPS
    ),
    # Match the native NPU grouped execution contract: Matrix emits an INT32
    # partial for each AWQ group and Complex FP32_MAC applies the row and
    # feature scales while accumulating groups.  Linear inputs remain A8 and
    # weights remain W4; only the cross-group/output domain stays FP32.
    "llm-w4a8-fp32-group-accum-v7": (
        QUANT_FLAG_GROUP_DYNAMIC_LINEAR_A8
        | QUANT_FLAG_FP32_SWIGLU
        | QUANT_FLAG_FP32_ATTENTION
        | QUANT_FLAG_FP32_BLOCK_OPS
        | QUANT_FLAG_FP32_GROUP_ACCUM
    ),
    # Hardware-oriented integer Linear candidate.  One symmetric activation
    # scale is measured for the complete token row, while W4 retains its AWQ
    # group-128 scales.  All AWQ groups of one output channel share a fixed-
    # point shift, so Matrix can accumulate unrounded accumulator*multiplier
    # products in one wide integer domain and round only after the final group.
    "llm-w4a8-token-dynamic-matrix-v8": (
        QUANT_FLAG_DYNAMIC_LINEAR_A8
        | QUANT_FLAG_FP32_SWIGLU
        | QUANT_FLAG_LM_HEAD_INT16
        | QUANT_FLAG_SINGLE_ROUND_GROUP_ACCUM
        | QUANT_FLAG_FP32_ATTENTION
        | QUANT_FLAG_FP32_BLOCK_OPS
        | QUANT_FLAG_MATRIX_COMMON_SHIFT_ACCUM
    ),
    # Diagnostic twin of v8: keep the same per-token A8 codes but accumulate
    # group scales in FP32.  Comparing it with v8 isolates activation-granule
    # error from the integer Matrix epilogue.
    "llm-w4a8-token-dynamic-fp32-group-v9": (
        QUANT_FLAG_DYNAMIC_LINEAR_A8
        | QUANT_FLAG_FP32_SWIGLU
        | QUANT_FLAG_FP32_ATTENTION
        | QUANT_FLAG_FP32_BLOCK_OPS
        | QUANT_FLAG_FP32_GROUP_ACCUM
    ),
    # Exact fixed-point form of the proposed Matrix epilogue: retain one
    # multiplier/shift pair per W4 group, align every unrounded product in a
    # wide accumulator, and perform one final RNE conversion.
    "llm-w4a8-token-dynamic-wide-v10": (
        QUANT_FLAG_DYNAMIC_LINEAR_A8
        | QUANT_FLAG_FP32_SWIGLU
        | QUANT_FLAG_LM_HEAD_INT16
        | QUANT_FLAG_SINGLE_ROUND_GROUP_ACCUM
        | QUANT_FLAG_FP32_ATTENTION
        | QUANT_FLAG_FP32_BLOCK_OPS
    ),
    # Integer-only per-token boundary candidate.  Matrix retains each output
    # in the wide fixed-point domain, reduces the row maximum, then performs
    # one power-of-two INT16 normalization and one RNE conversion.
    "llm-w4a8-token-dynamic-wide-output-v11": (
        QUANT_FLAG_DYNAMIC_LINEAR_A8
        | QUANT_FLAG_FP32_SWIGLU
        | QUANT_FLAG_LM_HEAD_INT16
        | QUANT_FLAG_SINGLE_ROUND_GROUP_ACCUM
        | QUANT_FLAG_FP32_ATTENTION
        | QUANT_FLAG_FP32_BLOCK_OPS
        | QUANT_FLAG_DYNAMIC_LINEAR_OUTPUT
    ),
    # Versioned MQR4 execution contract.  Keep one fixed-point shift for all
    # group products of an output channel, accumulate those unrounded products
    # in the wide integer domain, then normalize the complete output row once.
    # This makes the CPU oracle and the MQR4 CModel use the same staged math.
    "llm-w4a8-token-dynamic-mqr4-v20": (
        QUANT_FLAG_DYNAMIC_LINEAR_A8
        | QUANT_FLAG_FP32_SWIGLU
        | QUANT_FLAG_LM_HEAD_INT16
        | QUANT_FLAG_SINGLE_ROUND_GROUP_ACCUM
        | QUANT_FLAG_FP32_ATTENTION
        | QUANT_FLAG_FP32_BLOCK_OPS
        | QUANT_FLAG_MATRIX_COMMON_SHIFT_ACCUM
        | QUANT_FLAG_DYNAMIC_LINEAR_OUTPUT
    ),
}


def _mqr4_artifact_contract(group_size: int) -> bytes:
    """Return the driver-visible MQR4 v1 capability record."""

    if group_size != 128:
        raise QwenInt8Error("MQR4 requires W4 group size 128")
    words = (
        MQR4_ARTIFACT_MAGIC,
        MQR4_ARTIFACT_VERSION,
        MQR4_ARTIFACT_BYTES,
        MQR4_REQUIRED_FLAGS,
        group_size,
        2 << 20,
        1,  # IEEE-754 binary32 source words.
        1,  # Direct signed W4 panels.
        1,  # Dynamic INT16 output plus binary32 scale.
        128,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    return struct.pack("<16I", *words)


def _cpu_host_templates(config: Qwen3Config) -> list[object]:
    """Build the integer Complex programs shared with the CModel path."""

    templates: list[object] = []
    templates.extend(
        compile_host_template(kind, config.hidden_size, epsilon=config.rms_norm_eps)
        for kind in range(1, 6)
    )
    for width in sorted(complex_elementwise_slices(config.intermediate_size)):
        templates.extend(
            compile_host_template(kind, width, epsilon=config.rms_norm_eps)
            for kind in (1, 2, 3, 5)
        )
        templates.append(
            compile_host_template(
                4, width, epsilon=config.rms_norm_eps, dtype="int8"
            )
        )
    templates.extend(
        compile_host_template(6, width, runtime_parameters=True)
        for width in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
    )
    templates.append(compile_host_template(7, config.head_dim))
    return templates


def _f16_bytes(value: np.ndarray) -> bytes:
    return np.ascontiguousarray(value, dtype="<f2").tobytes()


def _embedding_payload(value: np.ndarray, dtype: str, scale: float) -> tuple[int, bytes]:
    """Lookup precision is independent of the W4A8 projection contract."""
    value = np.asarray(value)
    if value.ndim != 2 or not np.all(np.isfinite(value)):
        raise QwenInt8Error("embedding table must be a finite matrix")
    if dtype == "float16":
        converted = np.asarray(value, dtype="<f2")
        if not np.all(np.isfinite(converted)):
            raise QwenInt8Error("embedding table exceeds FP16 range")
        return TENSOR_FLOAT16, converted.tobytes(order="C")
    if dtype != "int8" or not math.isfinite(scale) or scale <= 0.0:
        raise QwenInt8Error("invalid embedding dtype or INT8 scale")
    # Retain the existing INT8 export arithmetic for explicit compatibility.
    quantized = np.clip(np.rint(value / scale), -128, 127).astype(np.int8)
    return TENSOR_INT8, quantized.tobytes(order="C")


def _w8_head_as_w4_pair(value: np.ndarray, group_size: int):
    """Represent symmetric W8 with two W4 terms and one final group merge.

    q8 = (low_signed - (-8)) + 16 * high_signed. The input row is
    repeated, retaining one token scale. Decoder AWQ tensors are untouched.
    """
    from compiler.tvm_backend.awq_w4a8_lowering import AwqGemmWeights

    dense = np.asarray(value, dtype=np.float32)
    if (dense.ndim != 2 or min(dense.shape) < 1 or group_size != 128
            or dense.shape[1] % group_size or not np.all(np.isfinite(dense))):
        raise QwenInt8Error("paired W8 head needs a finite complete group-128 matrix")
    n, k = dense.shape
    grouped = dense.T.reshape(k // group_size, group_size, n)
    scale = np.maximum(np.max(np.abs(grouped), axis=1) / np.float32(127),
                       np.float32(2.0 ** -24))
    q8 = np.clip(np.rint(grouped / scale[:, None, :]), -127, 127).astype(np.int16).reshape(k, n)
    low = (q8 & 15).astype(np.uint8)
    high = ((q8 >> 4) + 8).astype(np.uint8)
    return AwqGemmWeights(
        codes=np.ascontiguousarray(np.concatenate((low, high))),
        zero_points=np.concatenate((np.zeros(scale.shape, dtype=np.uint8),
                                    np.full(scale.shape, 8, dtype=np.uint8))),
        scales=np.concatenate((scale, scale * np.float32(16))),
        group_size=group_size,
    )


def _write_tensor(
    writer: PackageWriter,
    records: list[bytes],
    name: str,
    kind: int,
    shape: tuple[int, ...],
    value: bytes,
) -> int:
    writer.pad()
    offset = writer.tell()
    writer.stream.write(value)
    records.append(tensor_record(name, kind, shape, offset, len(value)))
    return offset


def _read_json(path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise QwenInt8Error(f"cannot read {label} {path}: {error}") from error
    if not isinstance(value, dict):
        raise QwenInt8Error(f"{label} must be a JSON object")
    return value


def _composition_id(composition: dict[str, object]) -> bytes:
    value = composition.get("composition_sha256")
    if not isinstance(value, str) or len(value) != 64:
        raise QwenInt8Error("NPU composition has no valid composition_sha256")
    try:
        digest = bytes.fromhex(value)
    except ValueError as error:
        raise QwenInt8Error(
            "NPU composition has no valid composition_sha256"
        ) from error
    return digest[:COMPOSITION_ID_BYTES]


def _calibration_scale(calibration: dict[str, object], name: str) -> float:
    tensors = calibration.get("tensors")
    if not isinstance(tensors, list):
        raise QwenInt8Error("calibration has no tensors array")
    matches = [item for item in tensors if isinstance(item, dict) and item.get("name") == name]
    if len(matches) != 1:
        raise QwenInt8Error(f"calibration must contain exactly one {name}")
    quantization = matches[0].get("quantization")
    if not isinstance(quantization, dict) or quantization.get("zero_point") != 0:
        raise QwenInt8Error(f"{name} must use symmetric static quantization")
    try:
        scale = float(quantization["scale"])
    except (KeyError, TypeError, ValueError) as error:
        raise QwenInt8Error(f"{name} has no valid scale") from error
    if not math.isfinite(scale) or scale <= 0.0:
        raise QwenInt8Error(f"{name} scale must be positive and finite")
    return scale


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _channel_smooth_maps(
    path: Path | None, *, layers: int, hidden_size: int, group_size: int
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray | None]:
    if path is None:
        return {}, {}, None
    document = _read_json(path.resolve(), "channel SmoothQuant profile")
    model = document.get("model")
    rows = document.get("layers")
    if (
        document.get("format") != CHANNEL_SMOOTH_FORMAT
        or not isinstance(model, dict)
        or model.get("layers") != layers
        or model.get("hidden_size") != hidden_size
        or model.get("group_size") != group_size
        or not isinstance(rows, list)
        or len(rows) != layers
    ):
        raise QwenInt8Error("channel SmoothQuant profile geometry is invalid")
    norm_factors: dict[str, np.ndarray] = {}
    weight_factors: dict[str, np.ndarray] = {}
    encoded = np.empty((layers, 2, hidden_size), dtype="<f4")
    expected_roles = ("attention_input", "mlp_input")
    for expected_layer, row in enumerate(rows):
        if not isinstance(row, dict) or row.get("layer") != expected_layer:
            raise QwenInt8Error("channel SmoothQuant layers are not contiguous")
        boundaries = row.get("boundaries")
        if not isinstance(boundaries, list) or len(boundaries) != 2:
            raise QwenInt8Error("channel SmoothQuant layer has invalid boundaries")
        by_role = {
            item.get("role"): item for item in boundaries if isinstance(item, dict)
        }
        for role_index, role in enumerate(expected_roles):
            item = by_role.get(role)
            if not isinstance(item, dict):
                raise QwenInt8Error(f"channel SmoothQuant profile is missing {role}")
            factors = np.asarray(item.get("factors"), dtype=np.float32)
            norm = item.get("norm_weight")
            consumers = item.get("consumer_weights")
            if (
                factors.shape != (hidden_size,)
                or not np.all(np.isfinite(factors))
                or np.any(factors <= 0.0)
                or not isinstance(norm, str)
                or not isinstance(consumers, list)
                or not consumers
                or not all(isinstance(name, str) for name in consumers)
                or norm in norm_factors
                or any(name in weight_factors for name in consumers)
            ):
                raise QwenInt8Error("channel SmoothQuant boundary is invalid")
            encoded[expected_layer, role_index] = factors
            norm_factors[norm] = factors
            for name in consumers:
                weight_factors[name] = factors
    return norm_factors, weight_factors, encoded


def _output_reconstruction_scales(
    path: Path | None, *, layers: int, group_size: int,
    channel_smooth_profile: Path | None,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Load fixed-code output-aware AWQ scale replacements from an NPZ profile."""
    if path is None:
        return {}, {}
    try:
        with np.load(path.resolve(), allow_pickle=False) as archive:
            if "metadata_json" not in archive.files:
                raise QwenInt8Error("output reconstruction profile has no metadata")
            metadata = json.loads(str(archive["metadata_json"].item()))
            model = metadata.get("model") if isinstance(metadata, dict) else None
            weights = metadata.get("weights") if isinstance(metadata, dict) else None
            algorithm = metadata.get("algorithm") if isinstance(metadata, dict) else None
            bound_smooth = metadata.get("channel_smooth") if isinstance(metadata, dict) else None
            if (
                not isinstance(metadata, dict)
                or metadata.get("format") != OUTPUT_RECONSTRUCTION_FORMAT
                or not isinstance(model, dict)
                or model.get("layers") != layers
                or model.get("group_size") != group_size
                or not isinstance(weights, list)
                or not weights
            ):
                raise QwenInt8Error("output reconstruction profile geometry is invalid")
            default_clipping = (
                algorithm.get("clipping_ratio", 1.0)
                if isinstance(algorithm, dict) else 1.0
            )
            if (not isinstance(default_clipping, (int, float))
                    or not math.isfinite(float(default_clipping))
                    or not 0.0 < float(default_clipping) <= 1.0):
                raise QwenInt8Error("output reconstruction clipping ratio is invalid")
            if bound_smooth is None:
                if channel_smooth_profile is not None:
                    raise QwenInt8Error(
                        "output reconstruction profile was fitted without channel SmoothQuant"
                    )
            elif (
                not isinstance(bound_smooth, dict)
                or not isinstance(bound_smooth.get("sha256"), str)
                or channel_smooth_profile is None
                or bound_smooth["sha256"] != _sha256_file(channel_smooth_profile)
            ):
                raise QwenInt8Error(
                    "output reconstruction profile is bound to a different channel SmoothQuant profile"
                )
            result: dict[str, np.ndarray] = {}
            clipping: dict[str, float] = {}
            for item in weights:
                if not isinstance(item, dict):
                    raise QwenInt8Error("output reconstruction profile weight is invalid")
                name = item.get("name")
                key = item.get("array")
                shape = item.get("shape")
                if (
                    not isinstance(name, str)
                    or not isinstance(key, str)
                    or not isinstance(shape, list)
                    or len(shape) != 2
                    or key not in archive.files
                    or name in result
                ):
                    raise QwenInt8Error("output reconstruction profile weight is invalid")
                scale = np.asarray(archive[key], dtype=np.float32)
                clip = item.get("activation_clipping_ratio", default_clipping)
                expected_shape = tuple(int(value) for value in shape)
                if (
                    scale.shape != expected_shape
                    or scale.shape[0] == 0
                    or scale.shape[1] == 0
                    or not np.all(np.isfinite(scale))
                    or np.any(scale <= 0.0)
                    or not isinstance(clip, (int, float))
                    or not math.isfinite(float(clip))
                    or not 0.0 < float(clip) <= 1.0
                ):
                    raise QwenInt8Error("output reconstruction scale is invalid")
                result[name] = np.ascontiguousarray(scale)
                clipping[name] = float(clip)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise QwenInt8Error(
            f"cannot read output reconstruction profile {path}: {error}"
        ) from error
    return result, clipping


def _lm_head_scale_correction(
    path: Path | None, *, vocab_size: int
) -> np.ndarray | None:
    """Load output-aware per-vocabulary LM Head scale multipliers.

    The correction is deliberately applied to the existing per-output-channel
    W4 scales only.  Codes, zero points, group size and the Matrix ABI remain
    unchanged.  A profile is optional so old packages keep their exact
    behavior; when present it must carry one finite positive multiplier per
    vocabulary row.
    """
    if path is None:
        return None
    try:
        with np.load(path.resolve(), allow_pickle=False) as archive:
            if "metadata_json" not in archive.files or "multipliers" not in archive.files:
                raise QwenInt8Error(
                    "LM Head scale correction has no metadata or multipliers"
                )
            metadata = json.loads(str(archive["metadata_json"].item()))
            if (
                not isinstance(metadata, dict)
                or metadata.get("format") != LM_HEAD_SCALE_CORRECTION_FORMAT
                or metadata.get("vocab_size") != vocab_size
            ):
                raise QwenInt8Error("LM Head scale correction metadata is invalid")
            multipliers = np.asarray(archive["multipliers"], dtype=np.float32)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise QwenInt8Error(
            f"cannot read LM Head scale correction {path}: {error}"
        ) from error
    if (
        multipliers.shape != (vocab_size,)
        or not np.all(np.isfinite(multipliers))
        or np.any(multipliers <= 0.0)
    ):
        raise QwenInt8Error("LM Head scale correction multipliers are invalid")
    return np.ascontiguousarray(multipliers)


def _requantize_smoothed_awq(weights: object, factors: np.ndarray) -> object:
    """Fold input-channel factors into W4 and requantize each AWQ group."""
    if factors.shape != (weights.k,):
        raise QwenInt8Error("channel SmoothQuant weight shape mismatch")
    zeros = np.repeat(weights.zero_points, weights.group_size, axis=0)[: weights.k]
    scales = np.repeat(weights.scales, weights.group_size, axis=0)[: weights.k]
    dense = (
        (weights.codes.astype(np.float32) - zeros.astype(np.float32))
        * scales.astype(np.float32)
        * factors[:, np.newaxis]
    )
    codes = np.empty_like(weights.codes, dtype=np.uint8)
    new_zeros = np.empty_like(weights.zero_points, dtype=np.uint8)
    new_scales = np.empty_like(weights.scales, dtype=np.float32)
    tiny = np.finfo(np.float32).tiny
    for group in range(weights.group_count):
        first = group * weights.group_size
        stop = min(weights.k, first + weights.group_size)
        values = dense[first:stop]
        minimum = np.minimum(np.min(values, axis=0), 0.0)
        maximum = np.maximum(np.max(values, axis=0), 0.0)
        minmax_scale = np.maximum((maximum - minimum) / 15.0, tiny)
        minmax_zero = np.clip(
            np.rint(-minimum / minmax_scale), 0.0, 15.0
        ).astype(np.uint8)
        original_zero = weights.zero_points[group].astype(np.uint8, copy=False)
        original_scale = weights.scales[group].astype(np.float32, copy=False)
        central_factor = float(
            np.exp(np.mean(np.log(factors[first:stop].astype(np.float64))))
        )
        best_error = np.full(weights.n, np.inf, dtype=np.float64)
        best_codes = np.empty((stop - first, weights.n), dtype=np.uint8)
        best_zero = np.empty(weights.n, dtype=np.uint8)
        best_scale = np.empty(weights.n, dtype=np.float32)
        for zero, seed in (
            (original_zero, np.maximum(original_scale * central_factor, tiny)),
            (original_zero, minmax_scale),
            (minmax_zero, np.maximum(original_scale * central_factor, tiny)),
            (minmax_zero, minmax_scale),
        ):
            candidate_scale = np.asarray(seed, dtype=np.float64)
            centered = None
            candidate_codes = None
            for _ in range(2):
                candidate_codes = np.clip(
                    np.rint(values / candidate_scale[np.newaxis, :])
                    + zero[np.newaxis, :],
                    0.0,
                    15.0,
                ).astype(np.uint8)
                centered = (
                    candidate_codes.astype(np.float64)
                    - zero[np.newaxis, :].astype(np.float64)
                )
                denominator = np.sum(centered * centered, axis=0)
                fitted = np.divide(
                    np.sum(values * centered, axis=0),
                    denominator,
                    out=candidate_scale.copy(),
                    where=denominator > 0.0,
                )
                candidate_scale = np.maximum(fitted, tiny)
            assert candidate_codes is not None and centered is not None
            candidate_codes = np.clip(
                np.rint(values / candidate_scale[np.newaxis, :])
                + zero[np.newaxis, :],
                0.0,
                15.0,
            ).astype(np.uint8)
            reconstructed = (
                candidate_codes.astype(np.float64)
                - zero[np.newaxis, :].astype(np.float64)
            ) * candidate_scale[np.newaxis, :]
            error = np.mean((values - reconstructed) ** 2, axis=0)
            selected = error < best_error
            best_error[selected] = error[selected]
            best_codes[:, selected] = candidate_codes[:, selected]
            best_zero[selected] = zero[selected]
            best_scale[selected] = candidate_scale[selected]
        codes[first:stop] = best_codes
        new_zeros[group] = best_zero
        new_scales[group] = best_scale
    return type(weights)(
        codes=np.ascontiguousarray(codes),
        zero_points=np.ascontiguousarray(new_zeros),
        scales=np.ascontiguousarray(new_scales),
        group_size=weights.group_size,
    )


def _quant_contract(
    calibration: dict[str, object], composition: dict[str, object], layers: int,
    quant_profile: str = "llm-balanced-v2",
) -> np.ndarray:
    try:
        profile_flags = QUANT_PROFILE_FLAGS[quant_profile]
    except KeyError as error:
        raise QwenInt8Error(f"unknown quantization profile {quant_profile!r}") from error
    linears = composition.get("linears")
    if not isinstance(linears, list):
        raise QwenInt8Error("NPU composition has no linears array")
    by_name = {
        item.get("name"): item
        for item in linears
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    }
    rows = np.zeros((layers + 1, QUANT_CONTRACT_COLUMNS), dtype="<f4")
    rows[0, 0] = _calibration_scale(calibration, "model.embed_tokens.output")
    rows[0, 1] = (
        _calibration_scale(calibration, f"model.layers.{layers - 1}.output")
        * INT8_TO_INT16_SCALE
    )
    rows[0, 2] = _calibration_scale(calibration, "model.norm.output")
    rows[0, 3] = _calibration_scale(calibration, "lm_head.output")
    if profile_flags & QUANT_FLAG_LM_HEAD_INT16:
        # Logit gaps that decide the next token are commonly much smaller than
        # one INT8 LSB at the full-vocabulary range.
        rows[0, 3] *= INT8_TO_INT16_SCALE
    rows[0, 4] = INT8_TO_INT16_SCALE
    rows[0, 23] = float(profile_flags)
    attention = calibration.get("attention")
    if not isinstance(attention, dict) or not isinstance(attention.get("layers"), list):
        raise QwenInt8Error("calibration has no static attention scale table")
    attention_by_layer = {
        item.get("layer"): item.get("tensors")
        for item in attention["layers"]
        if isinstance(item, dict)
    }

    def linear_output(root: str, projection: str) -> float:
        item = by_name.get(f"{root}.{projection}")
        if not isinstance(item, dict):
            raise QwenInt8Error(f"composition is missing {root}.{projection}")
        try:
            result = float(item["output_scale"])
        except (KeyError, TypeError, ValueError) as error:
            raise QwenInt8Error(f"composition output scale is invalid for {root}.{projection}") from error
        if not math.isfinite(result) or result <= 0.0:
            raise QwenInt8Error(f"composition output scale is invalid for {root}.{projection}")
        return result

    for layer in range(layers):
        root = f"model.layers.{layer}"
        attn = attention_by_layer.get(layer)
        if not isinstance(attn, dict):
            raise QwenInt8Error(f"attention calibration is missing layer {layer}")

        def attn_scale(role: str) -> float:
            item = attn.get(role)
            quantization = item.get("quantization") if isinstance(item, dict) else None
            try:
                value = float(quantization["scale"])
            except (TypeError, KeyError, ValueError) as error:
                raise QwenInt8Error(
                    f"attention layer {layer} role {role} has no valid scale"
                ) from error
            if not math.isfinite(value) or value <= 0.0:
                raise QwenInt8Error(
                    f"attention layer {layer} role {role} has no valid scale"
                )
            return value

        row = rows[layer + 1]
        row[0] = _calibration_scale(calibration, f"{root}.input") * INT8_TO_INT16_SCALE
        row[1] = _calibration_scale(calibration, f"{root}.input_layernorm.output")
        row[2] = linear_output(f"{root}.self_attn", "q_proj")
        row[3] = linear_output(f"{root}.self_attn", "k_proj")
        row[4] = linear_output(f"{root}.self_attn", "v_proj")
        row[5] = max(attn_scale("query_post_rope"), float(row[2]) * 1.000001)
        row[6] = max(attn_scale("key_post_rope"), float(row[3]) * 1.000001)
        row[7] = attn_scale("qk_score")
        row[8] = attn_scale("softmax_probability")
        row[9] = attn_scale("pv_context")
        row[10] = linear_output(f"{root}.self_attn", "o_proj")
        row[11] = (
            _calibration_scale(calibration, f"{root}.post_attention_layernorm.input")
            * INT8_TO_INT16_SCALE
        )
        row[12] = _calibration_scale(calibration, f"{root}.post_attention_layernorm.output")
        row[13] = linear_output(f"{root}.mlp", "gate_proj")
        row[14] = linear_output(f"{root}.mlp", "up_proj")
        row[15] = _calibration_scale(calibration, f"{root}.mlp.gate_proj.output")
        row[16] = _calibration_scale(calibration, f"{root}.mlp.up_proj.output")
        row[17] = _calibration_scale(calibration, f"{root}.mlp.act_fn.output")
        row[18] = _calibration_scale(calibration, f"{root}.mlp.down_proj.input")
        row[19] = linear_output(f"{root}.mlp", "down_proj")
        row[20] = _calibration_scale(calibration, f"{root}.output") * INT8_TO_INT16_SCALE
        row[21] = (
            _calibration_scale(calibration, f"{root}.self_attn.o_proj.output")
            * INT8_TO_INT16_SCALE
        )
        row[22] = (
            _calibration_scale(calibration, f"{root}.mlp.down_proj.output")
            * INT8_TO_INT16_SCALE
        )
        row[23] = float(
            profile_flags
            & (
                QUANT_FLAG_DYNAMIC_LINEAR_A8
                | QUANT_FLAG_GROUP_DYNAMIC_LINEAR_A8
                | QUANT_FLAG_FP32_SWIGLU
                | QUANT_FLAG_SINGLE_ROUND_GROUP_ACCUM
                | QUANT_FLAG_FP32_ATTENTION
                | QUANT_FLAG_FP32_BLOCK_OPS
                | QUANT_FLAG_FP32_GROUP_ACCUM
                | QUANT_FLAG_MATRIX_COMMON_SHIFT_ACCUM
                | QUANT_FLAG_DYNAMIC_LINEAR_OUTPUT
            )
        )
    if not np.all(np.isfinite(rows[:, :23])) or np.any(rows[:, :23] < 0.0):
        raise QwenInt8Error("NPU quantization contract contains invalid values")
    return rows


def export(args: argparse.Namespace) -> None:
    try:
        from safetensors import safe_open
    except ImportError as error:
        raise QwenInt8Error("safetensors is required for AWQ export") from error

    tokenizer_dir = resolve_qwen25_tokenizer(
        args.tokenizer, local_files_only=True
    )
    checkpoint = args.awq_checkpoint.resolve()
    model_path = checkpoint / "model.safetensors"
    if not model_path.is_file():
        raise QwenInt8Error(f"AWQ tensor file is missing: {model_path}")
    raw_config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    calibration = _read_json(args.calibration.resolve(), "calibration")
    composition = _read_json(args.composition.resolve() / "composition.json", "composition")
    composition_id = _composition_id(composition)
    config = Qwen3Config.load(checkpoint, allow_quantized=True)
    if config.model_type != "qwen2" or raw_config.get("model_type") != "qwen2":
        raise QwenInt8Error("AWQ CPU package currently requires a Qwen2 checkpoint")
    quant = raw_config.get("quantization_config")
    if not isinstance(quant, dict) or quant.get("quant_method") != "awq":
        raise QwenInt8Error("checkpoint is not declared as AWQ")
    if quant.get("bits") != 4 or not quant.get("zero_point", False):
        raise QwenInt8Error("CPU reference requires affine UINT4 AWQ weights")
    group_size = int(quant.get("group_size", 0))
    if group_size <= 0 or group_size % 16:
        raise QwenInt8Error("AWQ group size must be a positive multiple of 16")
    norm_smooth, weight_smooth, smooth_tensor = _channel_smooth_maps(
        args.channel_smooth_profile,
        layers=config.num_hidden_layers,
        hidden_size=config.hidden_size,
        group_size=group_size,
    )
    output_reconstruction, output_reconstruction_clipping = _output_reconstruction_scales(
        args.output_reconstruction_profile,
        layers=config.num_hidden_layers,
        group_size=group_size,
        channel_smooth_profile=args.channel_smooth_profile,
    )
    lm_head_scale_correction = _lm_head_scale_correction(
        getattr(args, "lm_head_scale_correction", None),
        vocab_size=config.vocab_size,
    )
    if (getattr(args, "lm_head_group_profile", None) is not None and
            lm_head_scale_correction is not None):
        raise QwenInt8Error("select group reconstruction or vocabulary scale correction, not both")

    vocab, byte_ids, merges, special_ids = tokenizer_tables(
        tokenizer_dir, config.vocab_size
    )
    generation = json.loads(
        (tokenizer_dir / "generation_config.json").read_text(encoding="utf-8")
    )
    declared = generation.get("eos_token_id", [151643, 151645])
    if isinstance(declared, int):
        declared = [declared]
    stop_ids, im_start, im_end = deployment_generation_token_ids(
        vocab, special_ids, [int(item) for item in declared]
    )

    bias_names = [
        f"model.layers.{layer}.self_attn.{projection}.bias"
        for layer in range(config.num_hidden_layers)
        for projection in ("q_proj", "k_proj", "v_proj")
    ]
    templates = _cpu_host_templates(config)
    chunk_count = math.ceil(config.vocab_size / args.vocab_chunk)
    all_linear_names = tuple(linear_names(config.num_hidden_layers))
    unknown_reconstruction = set(output_reconstruction) - set(all_linear_names)
    if unknown_reconstruction:
        raise QwenInt8Error(
            "output reconstruction has unknown Linear weights: "
            + ", ".join(sorted(unknown_reconstruction))
        )
    clipping_tensors = {
        name: ratio for name, ratio in output_reconstruction_clipping.items()
        if ratio < 1.0
    }
    mqr4_enabled = QUANT_PROFILE_FLAGS[args.quant_profile] == MQR4_QUANT_FLAGS
    head_bits = getattr(args, "lm_head_bits", 4)
    residual_passes = getattr(args, "activation_residual_passes", 1)
    if residual_passes not in (1, 2) or (residual_passes == 2 and not mqr4_enabled):
        raise QwenInt8Error("residual A8 requires one or two passes on the hardware MQR4 profile")
    if residual_passes == 2 and clipping_tensors:
        raise QwenInt8Error(
            "residual A8 (2-pass) is incompatible with activation clipping_ratio < 1.0; "
            "use unclipped alpha=1.0 so the second pass captures rounding residuals cleanly"
        )
    if head_bits not in (4, 8):
        raise QwenInt8Error("LM Head effective precision must be 4 or 8 bits")
    lm_head_quant_mode = getattr(args, "lm_head_quant_mode", "symmetric")
    if lm_head_quant_mode not in ("symmetric", "affine_mse"):
        raise QwenInt8Error(f"unsupported --lm-head-quant-mode: {lm_head_quant_mode}")
    if head_bits == 8 and lm_head_quant_mode != "symmetric":
        raise QwenInt8Error("paired W8 head requires symmetric quant mode")
    if head_bits == 8 and (not mqr4_enabled or args.lm_head_scale_columns != 1
            or lm_head_scale_correction is not None
            or getattr(args, "lm_head_group_profile", None) is not None):
        raise QwenInt8Error("paired W8 head requires MQR4 per-column scales without W4 corrections")
    if (getattr(args, "embedding_dtype", "int8") == "float16" and
            not mqr4_enabled):
        raise QwenInt8Error(
            "FP16 embedding requires the hardware floating MQR4 profile"
        )
    tensor_count = (
        3
        + 2 * int(mqr4_enabled)
        + int(head_bits == 8)
        + int(residual_passes == 2)
        + int(smooth_tensor is not None)
        + sum(1 for _ in norm_names(config))
        + 3 * len(all_linear_names)
        + len(clipping_tensors)
        + len(bias_names)
        + 3 * chunk_count
    )
    destination = args.output.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    writer = PackageWriter(temporary_path)
    records: list[bytes] = []
    try:
        writer.reserve(HEADER_BYTES)
        tensor_table_offset = writer.reserve(tensor_count * TENSOR_RECORD_BYTES)
        vocab_table_offset = writer.reserve(len(vocab) * VOCAB_RECORD_BYTES)
        merge_table_offset = writer.reserve(len(merges) * MERGE_RECORD_BYTES)
        template_table_offset = writer.reserve(
            len(templates) * TEMPLATE_INDEX_BYTES
        )
        writer.pad()
        byte_tokens_offset = writer.tell()
        writer.stream.write(struct.pack("<256I", *byte_ids))

        template_indexes: list[bytes] = []
        for template in templates:
            offset, byte_count = write_template(writer, template)
            template_indexes.append(
                struct.pack(
                    "<IIIIQQ",
                    template.rows,
                    template.inner,
                    template.columns,
                    template.operation_kind,
                    offset,
                    byte_count,
                )
            )

        vocab_records: list[bytes] = []
        for token_id, token in enumerate(vocab):
            offset = writer.tell()
            writer.stream.write(token)
            vocab_records.append(
                struct.pack("<QII", offset, len(token), int(token_id in special_ids))
            )

        with safe_open(model_path, framework="pt", device="cpu") as handle:
            keys = frozenset(handle.keys())

            def tensor(name: str) -> np.ndarray:
                if name not in keys:
                    raise QwenInt8Error(f"AWQ tensor {name!r} is missing")
                return np.ascontiguousarray(handle.get_tensor(name).cpu().numpy())

            embedding = tensor("model.embed_tokens.weight")
            contract = _quant_contract(
                calibration, composition, config.num_hidden_layers,
                args.quant_profile,
            )
            embedding_dtype = getattr(args, "embedding_dtype", "int8")
            embedding_kind, embedding_bytes = _embedding_payload(
                embedding, embedding_dtype, float(contract[0, 0])
            )
            _write_tensor(
                writer, records, "model.embed_tokens.weight", embedding_kind,
                tuple(int(item) for item in embedding.shape),
                embedding_bytes,
            )
            _write_tensor(
                writer, records, QUANT_CONTRACT_NAME, TENSOR_FLOAT32,
                tuple(int(item) for item in contract.shape), contract.tobytes(),
            )
            if residual_passes == 2:
                _write_tensor(writer, records, "npu.a8_residual_passes", TENSOR_INT8,
                              (1,), bytes((2,)))
            if mqr4_enabled:
                mqr4_contract = _mqr4_artifact_contract(group_size)
                _write_tensor(
                    writer, records, MQR4_ARTIFACT_NAME, TENSOR_INT8,
                    (len(mqr4_contract),), mqr4_contract,
                )
            if smooth_tensor is not None:
                _write_tensor(
                    writer, records, CHANNEL_SMOOTH_TENSOR_NAME, TENSOR_FLOAT32,
                    tuple(int(item) for item in smooth_tensor.shape),
                    smooth_tensor.tobytes(),
                )
            rope = rope_coefficients(4096, config.head_dim, config.rope_theta)
            _write_tensor(
                writer, records, "rope.coefficients", TENSOR_INT16,
                tuple(int(item) for item in rope.shape), rope.tobytes(),
            )
            if mqr4_enabled:
                from compiler.examples.qwen3_int8.prepare_hardware_float_package import rope_fp32_coefficients
                rope32 = rope_fp32_coefficients(
                    getattr(args, "max_context_tokens", 32768),
                    config.head_dim, config.rope_theta,
                )
                _write_tensor(writer, records, "rope.coefficients.fp32", TENSOR_FLOAT32,
                              tuple(int(item) for item in rope32.shape), rope32.tobytes())
            for name in norm_names(config):
                value = tensor(name)
                factors = norm_smooth.get(name)
                if factors is not None:
                    if value.shape != factors.shape:
                        raise QwenInt8Error(
                            f"channel SmoothQuant norm shape mismatch for {name}"
                        )
                    value = np.asarray(value, dtype=np.float32) / factors
                _write_tensor(
                    writer, records, name, TENSOR_FLOAT16,
                    tuple(int(item) for item in value.shape), _f16_bytes(value),
                )
            for bias_name in bias_names:
                value = tensor(bias_name)
                _write_tensor(
                    writer, records, bias_name, TENSOR_FLOAT16,
                    tuple(int(item) for item in value.shape), _f16_bytes(value),
                )

            for weight_name in all_linear_names:
                prefix = weight_name.removesuffix(".weight")
                weights = unpack_awq_gemm(
                    tensor(prefix + ".qweight"),
                    tensor(prefix + ".qzeros"),
                    tensor(prefix + ".scales"),
                    group_size=group_size,
                )
                factors = weight_smooth.get(weight_name)
                if factors is not None:
                    if factors.shape != (weights.k,):
                        raise QwenInt8Error(
                            f"channel SmoothQuant weight shape mismatch for {weight_name}"
                        )
                    weights = _requantize_smoothed_awq(weights, factors)
                fitted_scales = output_reconstruction.get(weight_name)
                if fitted_scales is not None:
                    if fitted_scales.shape != weights.scales.shape:
                        raise QwenInt8Error(
                            f"output reconstruction scale shape mismatch for {weight_name}"
                        )
                    weights = type(weights)(
                        codes=weights.codes,
                        zero_points=weights.zero_points,
                        scales=fitted_scales,
                        group_size=weights.group_size,
                    )
                signed_codes = weights.signed_codes
                packed = pack_direct_grouped_matrix_b(
                    signed_codes, group_size, dtype="int4"
                )
                _write_tensor(
                    writer, records, weight_name, TENSOR_DIRECT_INT4,
                    (weights.n, weights.k), packed,
                )
                signed_zero = weights.signed_zero_points
                _write_tensor(
                    writer, records, weight_name + ":zero", TENSOR_INT8,
                    tuple(int(item) for item in signed_zero.shape),
                    signed_zero.tobytes(),
                )
                scales = np.ascontiguousarray(weights.scales, dtype="<f4")
                _write_tensor(
                    writer, records, weight_name + ":scale", TENSOR_FLOAT32,
                    tuple(int(item) for item in scales.shape), scales.tobytes(),
                )
                if weight_name in clipping_tensors:
                    clip = np.asarray(
                        [clipping_tensors[weight_name]], dtype="<f4"
                    )
                    _write_tensor(
                        writer, records, weight_name + ":clip", TENSOR_FLOAT32,
                        (1,), clip.tobytes(),
                    )

            lm_head = tensor("lm_head.weight")
            if lm_head.shape != embedding.shape or not np.array_equal(lm_head, embedding):
                raise QwenInt8Error("AWQ checkpoint does not preserve tied lm_head weights")
            if head_bits == 8:
                lm_head_weights = _w8_head_as_w4_pair(lm_head, group_size)
            elif lm_head_quant_mode == "affine_mse":
                lm_head_weights = quantize_dense_affine_w4(
                    lm_head, group_size=group_size,
                    shared_output_columns=args.lm_head_scale_columns,
                )
            else:
                lm_head_weights = quantize_dense_symmetric_w4(
                    lm_head, group_size=group_size,
                    shared_output_columns=args.lm_head_scale_columns,
                )
            if head_bits == 8:
                _write_tensor(writer, records, "lm_head.input_repeat", TENSOR_INT8,
                              (1,), bytes((2,)))
            if getattr(args, "lm_head_group_profile", None) is not None:
                from compiler.tvm_backend.qwen25_lm_head_group_reconstruction import load_group_scales
                if args.lm_head_scale_columns != 1:
                    raise QwenInt8Error("group reconstruction requires per-output-channel LM Head")
                fitted_scales = load_group_scales(
                    args.lm_head_group_profile, lm_head_weights.codes,
                    lm_head_weights.scales,
                )
                lm_head_weights = type(lm_head_weights)(
                    codes=lm_head_weights.codes,
                    zero_points=lm_head_weights.zero_points,
                    scales=fitted_scales, group_size=lm_head_weights.group_size,
                )
            if lm_head_scale_correction is not None:
                if args.lm_head_scale_columns != 1:
                    raise QwenInt8Error(
                        "LM Head scale correction requires per-output-channel scales"
                    )
                lm_head_weights = type(lm_head_weights)(
                    codes=lm_head_weights.codes,
                    zero_points=lm_head_weights.zero_points,
                    scales=np.ascontiguousarray(
                        lm_head_weights.scales
                        * lm_head_scale_correction[np.newaxis, :],
                        dtype=np.float64,
                    ),
                    group_size=lm_head_weights.group_size,
                )
            for index, start in enumerate(range(0, config.vocab_size, args.vocab_chunk)):
                stop = min(start + args.vocab_chunk, config.vocab_size)
                name = f"lm_head.{index:03d}"
                signed_codes = np.ascontiguousarray(
                    lm_head_weights.signed_codes[:, start:stop]
                )
                _write_tensor(
                    writer, records, name, TENSOR_DIRECT_INT4,
                    (stop - start, config.hidden_size * (2 if head_bits == 8 else 1)),
                    pack_direct_grouped_matrix_b(
                        signed_codes, group_size, dtype="int4"
                    ),
                )
                signed_zero = np.ascontiguousarray(
                    lm_head_weights.signed_zero_points[:, start:stop]
                )
                _write_tensor(
                    writer, records, name + ":zero", TENSOR_INT8,
                    tuple(int(item) for item in signed_zero.shape),
                    signed_zero.tobytes(),
                )
                scales = np.ascontiguousarray(
                    lm_head_weights.scales[:, start:stop], dtype="<f4"
                )
                _write_tensor(
                    writer, records, name + ":scale", TENSOR_FLOAT32,
                    tuple(int(item) for item in scales.shape),
                    scales.tobytes(),
                )

        if len(records) != tensor_count:
            raise QwenInt8Error("AWQ CPU tensor inventory changed during export")
        file_bytes = writer.tell()
        header = bytearray(HEADER_BYTES)
        header[:8] = MAGIC
        struct.pack_into("<IIQ", header, 8, HEADER_BYTES, ALIGNMENT, file_bytes)
        struct.pack_into(
            "<10I", header, 24,
            config.hidden_size, config.intermediate_size,
            config.num_hidden_layers, config.num_attention_heads,
            config.num_key_value_heads, config.head_dim, config.vocab_size,
            4, args.vocab_chunk, 1,
        )
        struct.pack_into("<f", header, 64, config.rms_norm_eps)
        struct.pack_into("<d", header, 72, config.rope_theta)
        struct.pack_into(
            "<8I", header, 80, stop_ids[0], stop_ids[1], im_start, im_end,
            tensor_count, len(vocab), len(merges), len(templates),
        )
        struct.pack_into(
            "<5Q", header, 112, tensor_table_offset, vocab_table_offset,
            merge_table_offset, template_table_offset, byte_tokens_offset,
        )
        struct.pack_into("<II", header, 152, 0, 0)
        struct.pack_into("<I", header, 160, group_size)
        struct.pack_into("<I", header, 164, 1)
        struct.pack_into("<I", header, 168,
                         NPU_EXTENDED_QUANTIZED_CPU_PACKAGE_MARKER
                         if head_bits == 8 or residual_passes == 2
                         else NPU_QUANTIZED_CPU_PACKAGE_MARKER)
        header[172:172 + COMPOSITION_ID_BYTES] = composition_id
        writer.write_at(0, bytes(header))
        writer.write_at(tensor_table_offset, b"".join(records))
        writer.write_at(vocab_table_offset, b"".join(vocab_records))
        writer.write_at(
            merge_table_offset,
            b"".join(struct.pack("<4I", *row) for row in merges),
        )
        writer.write_at(template_table_offset, b"".join(template_indexes))
        writer.stream.flush()
        os.fsync(writer.stream.fileno())
    except Exception:
        writer.close()
        temporary_path.unlink(missing_ok=True)
        raise
    writer.close()
    try:
        os.replace(temporary_path, destination)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    print(
        f"wrote NPU-quantized CPU reference package {destination} "
        f"({file_bytes} bytes, group_size={group_size}, "
        f"shared_integer_templates={len(templates)}, "
        f"quant_profile={args.quant_profile}, "
        f"lm_head_scale_columns={args.lm_head_scale_columns}, "
        f"lm_head_scale_correction={getattr(args, 'lm_head_scale_correction', None) is not None}, "
        f"embedding_dtype={getattr(args, 'embedding_dtype', 'int8')}, "
        f"lm_head_effective_bits={head_bits}, "
        f"activation_residual_passes={residual_passes}, "
        f"channel_smooth={args.channel_smooth_profile is not None}, "
        f"output_reconstruction={args.output_reconstruction_profile is not None})"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--awq-checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--composition", type=Path, required=True)
    parser.add_argument("--vocab-chunk", type=int, default=4096)
    parser.add_argument("--max-context-tokens", type=int, default=32768)
    parser.add_argument(
        "--embedding-dtype", choices=("int8", "float16"), default="int8",
        help=("lookup-table storage precision; float16 preserves native embeddings "
              "without changing W4 codes or per-token A8 projections"),
    )
    parser.add_argument(
        "--lm-head-scale-columns",
        type=int,
        default=1,
        help=(
            "number of adjacent vocabulary columns sharing one LM Head W4 "
            "scale; 1 preserves per-output-channel logit resolution"
        ),
    )
    parser.add_argument(
        "--activation-residual-passes", type=int, choices=(1, 2), default=1,
        help="CPU/CModel candidate: two real W4A8 passes plus Complex residual arithmetic; native SoC export pending",
    )
    parser.add_argument(
        "--lm-head-bits", type=int, choices=(4, 8), default=4,
        help="effective head precision; 8 uses two W4 streams in CPU/CModel MQR4 (not a native SoC export)",
    )
    parser.add_argument(
        "--lm-head-quant-mode", choices=("symmetric", "affine_mse"), default="symmetric",
        help=("W4 LM Head quantizer: symmetric (15-level zero=8) or affine_mse "
              "(full 16-level [0,15] asymmetric grid with MSE-optimal scale refinement)"),
    )
    parser.add_argument(
        "--lm-head-group-profile", type=Path,
        help="optional fixed-code group-scale reconstruction NPZ with held-out checks",
    )
    parser.add_argument(
        "--lm-head-scale-correction",
        type=Path,
        help=(
            "optional NPZ of output-aware per-vocabulary LM Head scale "
            "multipliers; W4 codes and zero points remain unchanged"
        ),
    )
    parser.add_argument(
        "--quant-profile",
        choices=tuple(QUANT_PROFILE_FLAGS),
        default="llm-balanced-v2",
        help="compiler-selected activation/nonlinear precision contract",
    )
    parser.add_argument(
        "--channel-smooth-profile",
        type=Path,
        help="optional per-channel SmoothQuant/requantization profile",
    )
    parser.add_argument(
        "--output-reconstruction-profile",
        type=Path,
        help="optional fixed-code output-aware AWQ group-scale NPZ profile",
    )
    args = parser.parse_args()
    if not 1 <= args.max_context_tokens <= 32768:
        parser.error("--max-context-tokens must be in 1..32768")
    if args.vocab_chunk < 8 or args.vocab_chunk > 4096 or args.vocab_chunk % 8:
        parser.error("--vocab-chunk must be a multiple of 8 in 8..4096")
    if args.lm_head_scale_columns <= 0:
        parser.error("--lm-head-scale-columns must be positive")
    return args


def main() -> int:
    try:
        export(parse_args())
        return 0
    except (QwenInt8Error, OSError, ValueError) as error:
        print(f"export_awq_cpu_package.py: {error}", file=os.sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
