#!/usr/bin/env python3
"""Static all-NPU lowering for the final LFM2 decode-token tail.

The LFM2.5-350M checkpoint ties its final language-model projection to the
native Q6_K token embedding tensor.  This module lowers the three tail stages
which must stay on the device:

* the calibrated final RMSNorm;
* the native W6A8/Q6_K vocabulary projection; and
* a sliced raw-binary32 Argmax over the vocabulary.

The builder deliberately consumes the compiler-owned static plan produced by
``lfm2_static_frontend``.  It does not evaluate activations, weights, scales,
or logits in Python at run time.  The only runtime input is the final INT8
residual already resident in L1BUF; the only runtime result is a four-byte
next-token ID in L1BUF.  After sequencer completion the host may read that
one scalar through the gated L1 window; it never reads logits or tensors.

The vocabulary projection uses Direct GEMM compact-A layout.  Final RMSNorm
produces a conventional contiguous INT8 vector, so the builder inserts the
required DMA ``SPLIT`` commands to form the compact W6A8 A panel.  That
conversion is a hardware DMA operation and is intentionally visible in the
program rather than being hidden in generated C glue.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import lfm2_static_frontend
import integer_requant
import npu_assembler


L1_BYTES = 1 << 20
MAX_WEIGHT_WINDOWS = 16
MAX_COMPLEX_SLICE = 256
MAX_VOCABULARY = 65536

# These are compiler-selected L1 allocations, never RTL parameters.  The
# complete-token scheduler can remap all of them by passing keyword arguments
# to ``build_final_token_kernel_document``.
FINAL_RESIDUAL_I8_L1 = 0x60000
FINAL_NORM_GAMMA_L1 = 0x60400
FINAL_NORM_PARAMS_L1 = 0x60800
FINAL_NORM_OUTPUT_I8_L1 = 0x60900
LM_HEAD_COMPACT_A_L1 = 0x61000
LM_HEAD_B_L1 = 0x62000
LM_HEAD_PARTIAL_L1 = 0x66000
LM_HEAD_SCALE_L1 = 0x67000
LM_HEAD_LOGITS_FP32_L1 = 0x68000
NEXT_TOKEN_I32_L1 = 0xA8000


class LFM2FinalTokenError(ValueError):
    """The static plan cannot form an all-NPU final-token tail."""


def _mapping(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise LFM2FinalTokenError(f"{location} must be an object")
    return value


def _integer(
    value: Any,
    location: str,
    minimum: int = 0,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LFM2FinalTokenError(f"{location} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        bounded = f"{minimum}..{maximum}" if maximum is not None else f">={minimum}"
        raise LFM2FinalTokenError(f"{location} must be in {bounded}")
    return value


def _aligned_l1_address(value: Any, location: str) -> int:
    address = _integer(value, location)
    if address % 16:
        raise LFM2FinalTokenError(f"{location} must be 16-byte aligned")
    return address


def _f32(value: Any, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LFM2FinalTokenError(f"{location} must be a finite positive scale")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise LFM2FinalTokenError(f"{location} must be a finite positive scale")
    try:
        result = struct.unpack("<f", struct.pack("<f", result))[0]
    except OverflowError as error:
        raise LFM2FinalTokenError(f"{location} does not fit binary32") from error
    if not math.isfinite(result) or result <= 0.0:
        raise LFM2FinalTokenError(f"{location} does not fit binary32")
    return result


def _validate_ranges(ranges: Sequence[tuple[str, int, int]]) -> None:
    normalized: list[tuple[str, int, int]] = []
    for name, address, byte_count in ranges:
        if address < 0 or byte_count <= 0 or address + byte_count > L1_BYTES:
            raise LFM2FinalTokenError(
                f"{name} L1 range [0x{address:x}, 0x{address + byte_count:x}) "
                f"is outside the {L1_BYTES}-byte L1BUF"
            )
        normalized.append((name, address, byte_count))
    normalized.sort(key=lambda item: item[1])
    for left, right in zip(normalized, normalized[1:]):
        if left[1] + left[2] > right[1]:
            raise LFM2FinalTokenError(
                f"final-token L1 ranges {left[0]!r} and {right[0]!r} overlap"
            )


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _norm_slices(width: int) -> tuple[tuple[int, int, str], ...]:
    """Return ordered RMSNorm reduction/output slices for one row."""

    if width <= MAX_COMPLEX_SLICE:
        return ((0, width, "single"),)
    chunks = [
        (start, min(MAX_COMPLEX_SLICE, width - start))
        for start in range(0, width, MAX_COMPLEX_SLICE)
    ]
    result: list[tuple[int, int, str]] = []
    for index, (start, count) in enumerate(chunks):
        result.append(
            (
                start,
                count,
                "reduce0_final" if index + 1 == len(chunks) else "reduce0_partial",
            )
        )
    for index, (start, count) in enumerate(chunks):
        result.append(
            (
                start,
                count,
                "output_final" if index + 1 == len(chunks) else "output_partial",
            )
        )
    return tuple(result)


def _argmax_slices(vocabulary: int) -> tuple[tuple[int, int, str], ...]:
    result: list[tuple[int, int, str]] = []
    for start in range(0, vocabulary, MAX_COMPLEX_SLICE):
        count = min(MAX_COMPLEX_SLICE, vocabulary - start)
        if vocabulary <= MAX_COMPLEX_SLICE:
            role = "single"
        elif start + count == vocabulary:
            role = "reduce0_final"
        else:
            role = "reduce0_partial"
        result.append((start, count, role))
    return tuple(result)


def _static_final_layout(plan: Mapping[str, Any]) -> tuple[
    int, int, Mapping[str, Any], Mapping[str, Any], int, float, float, float
]:
    """Validate plan-owned QNorm and native-Q6 bindings for the tail."""

    model = _mapping(plan.get("model"), "plan.model")
    hidden = _integer(model.get("hidden"), "plan.model.hidden", 1, 4096)
    vocabulary = _integer(model.get("vocab"), "plan.model.vocab", 1, MAX_VOCABULARY)
    if hidden % 256:
        raise LFM2FinalTokenError(
            "final RMSNorm/Q6_K tail requires a hidden width divisible by 256"
        )

    gates = _mapping(plan.get("capability_gates"), "plan.capability_gates")
    if not gates.get("activation_calibration_bound", False):
        raise LFM2FinalTokenError("final-token tail requires a static calibration")
    if not gates.get("static_rmsnorm_parameter_layout_available", False):
        raise LFM2FinalTokenError(
            "final-token tail requires static RMSNorm parameter allocation"
        )

    norm_parameters = _mapping(
        plan.get("rmsnorm_static_parameters"), "plan.rmsnorm_static_parameters"
    )
    norm_entries = _mapping(norm_parameters.get("entries"), "RMSNorm entries")
    final_norm = _mapping(norm_entries.get("final_norm"), "final_norm parameters")
    if _integer(final_norm.get("gamma_codes_bytes"), "final_norm.gamma_codes_bytes") != hidden:
        raise LFM2FinalTokenError("final_norm gamma width does not match model.hidden")
    if _integer(final_norm.get("qnorm_bytes"), "final_norm.qnorm_bytes") != 64:
        raise LFM2FinalTokenError("final_norm qnorm record must be 64 bytes")
    norm_window = _integer(
        final_norm.get("weight_window"), "final_norm.weight_window", 0, MAX_WEIGHT_WINDOWS - 1
    )
    for key in ("gamma_codes_window_byte_offset", "qnorm_window_byte_offset"):
        _aligned_l1_address(final_norm.get(key), f"final_norm.{key}")

    linear_plans = _mapping(plan.get("linear_plans"), "plan.linear_plans")
    lm_head = _mapping(linear_plans.get("token_embd.weight"), "LM Head linear plan")
    if lm_head.get("quantization") != "native_q6_k":
        raise LFM2FinalTokenError("LM Head must remain native Q6_K")
    shape = lm_head.get("shape_k_n")
    if not isinstance(shape, list) or len(shape) != 2:
        raise LFM2FinalTokenError("LM Head shape_k_n must be a two-element list")
    if (int(shape[0]), int(shape[1])) != (hidden, vocabulary):
        raise LFM2FinalTokenError("LM Head shape does not match hidden/vocabulary")
    segments = lm_head.get("segments")
    if not isinstance(segments, list) or not segments:
        raise LFM2FinalTokenError("LM Head has no native Q6_K segments")
    for index, segment_value in enumerate(segments):
        segment = _mapping(segment_value, f"LM Head segment {index}")
        for key in (
            "weight_window",
            "scale_window",
            "weight_window_byte_offset",
            "scale_window_byte_offset",
            "weight_bytes",
            "scale_bytes",
            "partial_bytes",
        ):
            _integer(segment.get(key), f"LM Head segment {index}.{key}")
        if int(segment["weight_window"]) != int(segment["scale_window"]):
            raise LFM2FinalTokenError("LM Head segment has cross-window scale data")

    calibration = _mapping(plan.get("calibration"), "plan.calibration")
    activation_scales = _mapping(
        calibration.get("activation_scales"), "plan.calibration.activation_scales"
    )
    linear_scales = _mapping(
        calibration.get("linear_input_scales"), "plan.calibration.linear_input_scales"
    )
    layers = _integer(model.get("layers"), "plan.model.layers", 1)
    residual_name = f"layer_{layers - 1}_ffn_residual"
    final_norm_scale = _f32(
        activation_scales.get("final_norm"), "activation_scales.final_norm"
    )
    residual_scale = _f32(
        activation_scales.get(residual_name), f"activation_scales.{residual_name}"
    )
    lm_head_scale = _f32(
        linear_scales.get("token_embd.weight"),
        "linear_input_scales.token_embd.weight",
    )
    return (
        hidden,
        vocabulary,
        final_norm,
        lm_head,
        norm_window,
        residual_scale,
        final_norm_scale,
        lm_head_scale,
    )


def _final_norm_gamma_parameters(
    plan: Mapping[str, Any], final_norm: Mapping[str, Any]
) -> tuple[float, float]:
    """Return compile-time gamma scale and epsilon for a replacement QNorm.

    The external image writer records these values in the plan after it emits
    the gamma payload.  A pre-image plan has only the GGUF source, so the
    frontend's existing calibrated descriptor is used to derive the same two
    compile-time values without any runtime arithmetic.
    """

    gamma_scale = final_norm.get("gamma_scale")
    epsilon = final_norm.get("epsilon")
    if gamma_scale is not None and epsilon is not None:
        return (
            _f32(gamma_scale, "final_norm.gamma_scale"),
            _f32(epsilon, "final_norm.epsilon"),
        )
    model = _mapping(plan.get("model"), "plan.model")
    source = model.get("source")
    if not isinstance(source, str) or not source:
        raise LFM2FinalTokenError(
            "final_norm scale conversion requires gamma_scale/epsilon metadata "
            "or plan.model.source"
        )
    try:
        description = lfm2_static_frontend.build_real_rmsnorm_description(
            source, plan, "final_norm"
        )
    except (OSError, lfm2_static_frontend.LFM2FrontendError) as error:
        raise LFM2FinalTokenError(
            f"cannot derive final_norm static parameters: {error}"
        ) from error
    metadata = _mapping(description.get("metadata"), "final_norm description metadata")
    return (
        _f32(metadata.get("gamma_scale"), "final_norm.gamma_scale"),
        _f32(metadata.get("epsilon"), "final_norm.epsilon"),
    )


def _final_norm_patch_offset(
    plan: Mapping[str, Any], final_norm: Mapping[str, Any]
) -> int:
    """Reserve one compiler-owned 64-byte record after Final Norm metadata."""

    explicit = final_norm.get("lm_head_qnorm_global_byte_offset")
    if explicit is not None:
        return _integer(explicit, "final_norm.lm_head_qnorm_global_byte_offset")
    allocation_end = _integer(final_norm.get("allocation_end"), "final_norm.allocation_end")
    candidate = _align_up(allocation_end, 64)
    gamma_name = final_norm.get("gamma_tensor")
    if not isinstance(gamma_name, str) or not gamma_name:
        raise LFM2FinalTokenError("final_norm.gamma_tensor is required for a scale patch")
    bindings = plan.get("external_constants")
    if not isinstance(bindings, Sequence) or isinstance(bindings, (str, bytes)):
        raise LFM2FinalTokenError(
            "final_norm scale conversion requires external constant bindings"
        )
    ordered = sorted(
        (_mapping(binding, f"external_constants[{index}]") for index, binding in enumerate(bindings)),
        key=lambda binding: _integer(binding.get("export_byte_offset"), "binding.export_byte_offset"),
    )
    binding_index = next(
        (index for index, binding in enumerate(ordered) if binding.get("name") == gamma_name),
        None,
    )
    if binding_index is None:
        raise LFM2FinalTokenError("final_norm gamma is not an external constant")
    if binding_index + 1 < len(ordered):
        limit = _integer(
            ordered[binding_index + 1].get("export_byte_offset"),
            "next external constant export_byte_offset",
        )
    else:
        totals = _mapping(plan.get("totals"), "plan.totals")
        limit = _integer(
            totals.get("external_weight_image_bytes"),
            "totals.external_weight_image_bytes",
        )
    if candidate + 64 > limit:
        raise LFM2FinalTokenError(
            "no compiler-owned 64-byte alignment gap remains for Final Norm "
            "to LM Head scale conversion"
        )
    return candidate


def _final_norm_parameter_source(
    plan: Mapping[str, Any],
    final_norm: Mapping[str, Any],
    *,
    residual_scale: float,
    final_norm_scale: float,
    lm_head_scale: float,
) -> tuple[int, int, list[dict[str, Any]]]:
    """Select the Final Norm QNorm source, generating a static patch if needed."""

    if final_norm_scale == lm_head_scale:
        return (
            _integer(final_norm.get("weight_window"), "final_norm.weight_window"),
            _integer(
                final_norm.get("qnorm_window_byte_offset"),
                "final_norm.qnorm_window_byte_offset",
            ),
            [],
        )
    gamma_scale, epsilon = _final_norm_gamma_parameters(plan, final_norm)
    payload = integer_requant.prepare_qnorm_parameters(
        residual_scale,
        0,
        gamma_scale,
        0,
        lm_head_scale,
        0,
        "int8",
        epsilon=epsilon,
    ).pack()
    offset = _final_norm_patch_offset(plan, final_norm)
    window = offset // lfm2_static_frontend.ADDRESS_WINDOW_BYTES
    if window >= MAX_WEIGHT_WINDOWS:
        raise LFM2FinalTokenError("Final Norm scale patch is outside weight windows")
    return (
        window,
        offset % lfm2_static_frontend.ADDRESS_WINDOW_BYTES,
        [
            {
                "name": "final_norm_to_lm_head_qnorm",
                "global_byte_offset": offset,
                "weight_window": window,
                "window_byte_offset": offset % lfm2_static_frontend.ADDRESS_WINDOW_BYTES,
                "bytes": len(payload),
                "data": list(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "compile_time_only": True,
            }
        ],
    )


def build_final_token_kernel_document(
    plan: Mapping[str, Any],
    *,
    final_residual_l1_addr: int = FINAL_RESIDUAL_I8_L1,
    norm_gamma_l1_addr: int = FINAL_NORM_GAMMA_L1,
    norm_params_l1_addr: int = FINAL_NORM_PARAMS_L1,
    norm_output_l1_addr: int = FINAL_NORM_OUTPUT_I8_L1,
    compact_a_l1_addr: int = LM_HEAD_COMPACT_A_L1,
    weight_l1_addr: int = LM_HEAD_B_L1,
    partial_l1_addr: int = LM_HEAD_PARTIAL_L1,
    scale_l1_addr: int = LM_HEAD_SCALE_L1,
    logits_l1_addr: int = LM_HEAD_LOGITS_FP32_L1,
    next_token_l1_addr: int = NEXT_TOKEN_I32_L1,
    initial_weight_window: int = 0,
    restore_weight_window: bool = True,
    lm_head_pipeline_segment_count: int = 0,
    lm_head_pipeline_weight_l1_addrs: Sequence[int] | None = None,
    lm_head_pipeline_partial_l1_addrs: Sequence[int] | None = None,
    lm_head_pipeline_scale_l1_addrs: Sequence[int] | None = None,
    lm_head_pipeline_event_group_segments: int | None = None,
    lm_head_pipeline_scale_preload: bool = False,
) -> dict[str, Any]:
    """Build final RMSNorm → native Q6_K LM Head → NPU Argmax cmd128 IR.

    ``final_residual_l1_addr`` is an already-populated INT8 tensor from the
    preceding final residual operator.  No CPU-side data conversion is part of
    this artifact.  The generated `NEXT_TOKEN` result is an INT32 token ID.
    """

    (
        hidden,
        vocabulary,
        final_norm,
        lm_head,
        norm_window,
        residual_scale,
        final_norm_scale,
        lm_head_scale,
    ) = _static_final_layout(plan)
    qnorm_window, qnorm_window_offset, static_weight_patches = (
        _final_norm_parameter_source(
            plan,
            final_norm,
            residual_scale=residual_scale,
            final_norm_scale=final_norm_scale,
            lm_head_scale=lm_head_scale,
        )
    )
    addresses = {
        "final_residual_l1_addr": _aligned_l1_address(
            final_residual_l1_addr, "final_residual_l1_addr"
        ),
        "norm_gamma_l1_addr": _aligned_l1_address(norm_gamma_l1_addr, "norm_gamma_l1_addr"),
        "norm_params_l1_addr": _aligned_l1_address(norm_params_l1_addr, "norm_params_l1_addr"),
        "norm_output_l1_addr": _aligned_l1_address(norm_output_l1_addr, "norm_output_l1_addr"),
        "compact_a_l1_addr": _aligned_l1_address(compact_a_l1_addr, "compact_a_l1_addr"),
        "weight_l1_addr": _aligned_l1_address(weight_l1_addr, "weight_l1_addr"),
        "partial_l1_addr": _aligned_l1_address(partial_l1_addr, "partial_l1_addr"),
        "scale_l1_addr": _aligned_l1_address(scale_l1_addr, "scale_l1_addr"),
        "logits_l1_addr": _aligned_l1_address(logits_l1_addr, "logits_l1_addr"),
        "next_token_l1_addr": _aligned_l1_address(next_token_l1_addr, "next_token_l1_addr"),
    }
    current_weight_window = _integer(
        initial_weight_window,
        "initial_weight_window",
        0,
        MAX_WEIGHT_WINDOWS - 1,
    )
    if not isinstance(restore_weight_window, bool):
        raise LFM2FinalTokenError("restore_weight_window must be a boolean")
    if (
        not isinstance(lm_head_pipeline_segment_count, int)
        or isinstance(lm_head_pipeline_segment_count, bool)
        or lm_head_pipeline_segment_count < 0
        or lm_head_pipeline_segment_count > len(lm_head["segments"])
    ):
        raise LFM2FinalTokenError(
            "lm_head_pipeline_segment_count is outside the LM Head segment range"
        )
    pipeline_enabled = lm_head_pipeline_segment_count > 0
    if not isinstance(lm_head_pipeline_scale_preload, bool):
        raise LFM2FinalTokenError(
            "lm_head_pipeline_scale_preload must be a boolean"
        )
    if lm_head_pipeline_scale_preload and not pipeline_enabled:
        raise LFM2FinalTokenError(
            "LM Head pipeline scale preload requires a nonzero segment count"
        )
    pipeline_addresses: dict[str, tuple[int, int]] = {}
    raw_pipeline_addresses = {
        "weight": lm_head_pipeline_weight_l1_addrs,
        "partial": lm_head_pipeline_partial_l1_addrs,
        "scale": lm_head_pipeline_scale_l1_addrs,
    }
    if pipeline_enabled:
        for name, raw_addresses in raw_pipeline_addresses.items():
            if (
                not isinstance(raw_addresses, Sequence)
                or isinstance(raw_addresses, (str, bytes))
                or len(raw_addresses) != 2
            ):
                raise LFM2FinalTokenError(
                    "LM Head pipelined "
                    f"{name} workspace must contain exactly two addresses"
                )
            pipeline_addresses[name] = (
                _aligned_l1_address(raw_addresses[0], f"lm_head_pipeline_{name}_l1_addrs[0]"),
                _aligned_l1_address(raw_addresses[1], f"lm_head_pipeline_{name}_l1_addrs[1]"),
            )
    elif any(value is not None for value in raw_pipeline_addresses.values()):
        raise LFM2FinalTokenError(
            "LM Head pipeline workspace requires a nonzero segment count"
        )
    if lm_head_pipeline_event_group_segments is not None and not pipeline_enabled:
        raise LFM2FinalTokenError(
            "LM Head pipeline event groups require a nonzero segment count"
        )

    max_weight_bytes = max(int(segment["weight_bytes"]) for segment in lm_head["segments"])
    max_partial_bytes = max(int(segment["partial_bytes"]) for segment in lm_head["segments"])
    max_scale_bytes = max(int(segment["scale_bytes"]) for segment in lm_head["segments"])
    l1_ranges: list[tuple[str, int, int]] = [
            ("final residual", addresses["final_residual_l1_addr"], hidden),
            ("final norm gamma", addresses["norm_gamma_l1_addr"], hidden),
            ("final norm parameters", addresses["norm_params_l1_addr"], 64),
            ("final norm output", addresses["norm_output_l1_addr"], hidden),
            ("LM Head compact A", addresses["compact_a_l1_addr"], hidden * 2),
            ("LM Head B", addresses["weight_l1_addr"], max_weight_bytes),
            ("LM Head partial", addresses["partial_l1_addr"], max_partial_bytes),
            ("LM Head scale", addresses["scale_l1_addr"], max_scale_bytes),
            ("LM Head logits", addresses["logits_l1_addr"], vocabulary * 4),
            ("next token", addresses["next_token_l1_addr"], 16),
    ]
    if pipeline_enabled:
        for bank in range(2):
            l1_ranges.extend(
                (
                    (
                        f"LM Head pipeline weight {bank}",
                        pipeline_addresses["weight"][bank],
                        max_weight_bytes,
                    ),
                    (
                        f"LM Head pipeline partial {bank}",
                        pipeline_addresses["partial"][bank],
                        max_partial_bytes,
                    ),
                    (
                        f"LM Head pipeline scale {bank}",
                        pipeline_addresses["scale"][bank],
                        max_scale_bytes,
                    ),
                )
            )
    _validate_ranges(l1_ranges)

    tensors: dict[str, dict[str, Any]] = {
        "final_residual": {
            "addr": addresses["final_residual_l1_addr"],
            "space": "l1",
            "dtype": "int8",
        },
        "final_norm_gamma": {
            "addr": addresses["norm_gamma_l1_addr"],
            "space": "l1",
            "dtype": "int8",
        },
        "final_norm_params": {
            "addr": addresses["norm_params_l1_addr"],
            "space": "l1",
            "dtype": "int32",
        },
        "final_norm_output": {
            "addr": addresses["norm_output_l1_addr"],
            "space": "l1",
            "dtype": "int8",
        },
        "lm_head_compact_a": {
            "addr": addresses["compact_a_l1_addr"],
            "space": "l1",
            "dtype": "int8",
        },
        "next_token": {
            "addr": addresses["next_token_l1_addr"],
            "space": "l1",
            "dtype": "int32",
        },
    }
    operations: list[dict[str, Any]] = []

    def append(engine: str, opcode: str, fields: Mapping[str, Any]) -> None:
        operations.append(
            {
                "name": f"lfm2.final_token.{len(operations)}",
                "command_id": 0,
                "engine": engine,
                "opcode": opcode,
                "fields": dict(fields),
                "flags": {"ordered": True},
            }
        )

    def select_weight(window: int) -> None:
        nonlocal current_weight_window
        if window == current_weight_window:
            return
        append(
            "control",
            "SET_WEIGHT_WINDOW",
            {"control": {"weight_window": window}},
        )
        current_weight_window = window

    select_weight(norm_window)
    append(
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": {
                    "addr": int(final_norm["gamma_codes_window_byte_offset"]),
                    "space": "ddr",
                    "base_select": "weight",
                    "dtype": "int8",
                },
                "dst": "final_norm_gamma",
            },
            "dma": {"shape": [hidden], "count": hidden},
        },
    )
    select_weight(qnorm_window)
    append(
        "dma",
        "COPY_1D",
        {
            "common": {
                "src0": {
                    "addr": qnorm_window_offset,
                    "space": "ddr",
                    "base_select": "weight",
                    "dtype": "int32",
                },
                "dst": "final_norm_params",
            },
            "dma": {"shape": [16], "count": 16},
        },
    )
    for start, count, slice_role in _norm_slices(hidden):
        append(
            "complex",
            "NORM",
            {
                "common": {
                    "src0": {
                        "addr": addresses["final_residual_l1_addr"] + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "src1": {
                        "addr": addresses["norm_gamma_l1_addr"] + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "dst": {
                        "addr": addresses["norm_output_l1_addr"] + start,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "quant_params": "final_norm_params",
                },
                "complex": {
                    "rows": 1,
                    "length": count,
                    "function": "rmsnorm",
                    "slice_role": slice_role,
                },
            },
        )

    # W6A8 compact A stores each four contiguous INT8 activation values in an
    # eight-byte root.  SPLIT expands the contiguous RMSNorm result in DMA.
    packed_groups = hidden // 4
    for group_start in range(0, packed_groups, 64):
        group_count = min(64, packed_groups - group_start)
        append(
            "dma",
            "SPLIT",
            {
                "common": {
                    "src0": {
                        "addr": addresses["norm_output_l1_addr"] + group_start * 4,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "dst": {
                        "addr": addresses["compact_a_l1_addr"] + group_start * 8,
                        "space": "l1",
                        "dtype": "int8",
                    },
                },
                "dma": {
                    "segment_count": group_count,
                    "segment_bytes": 4,
                    "segment_stride": 8,
                },
            },
        )

    linear_document = lfm2_static_frontend.build_native_linear_kernel_document(
        plan,
        "token_embd.weight",
        initial_weight_window=current_weight_window,
        restore_weight_window=False,
        activation_l1_addr=addresses["compact_a_l1_addr"],
        weight_l1_addr=addresses["weight_l1_addr"],
        partial_l1_addr=addresses["partial_l1_addr"],
        scale_l1_addr=addresses["scale_l1_addr"],
        accumulator_l1_addr=addresses["logits_l1_addr"],
        pipeline_segment_count=lm_head_pipeline_segment_count,
        pipeline_weight_l1_addrs=(
            pipeline_addresses["weight"] if pipeline_enabled else None
        ),
        pipeline_partial_l1_addrs=(
            pipeline_addresses["partial"] if pipeline_enabled else None
        ),
        pipeline_scale_l1_addrs=(
            pipeline_addresses["scale"] if pipeline_enabled else None
        ),
        pipeline_event_group_segments=lm_head_pipeline_event_group_segments,
        pipeline_scale_preload=lm_head_pipeline_scale_preload,
    )
    tensors.update(linear_document["tensors"])
    linear_operation_names = {
        str(operation["name"]): f"lfm2.final_token.{len(operations) + index}"
        for index, operation in enumerate(linear_document["operations"])
    }
    for operation in linear_document["operations"]:
        copied = dict(operation)
        source_name = str(copied["name"])
        dependencies = copied.get("depends_on", [])
        if not isinstance(dependencies, Sequence) or isinstance(
            dependencies, (str, bytes)
        ):
            raise LFM2FinalTokenError("LM Head linear operation has invalid dependencies")
        if dependencies:
            copied["depends_on"] = [
                linear_operation_names[str(dependency)]
                for dependency in dependencies
            ]
        copied["name"] = linear_operation_names[source_name]
        copied["command_id"] = 0
        copied["flags"] = dict(copied.get("flags", {}))
        operations.append(copied)
    current_weight_window = int(linear_document["metadata"]["final_weight_window"])

    for start, count, slice_role in _argmax_slices(vocabulary):
        append(
            "complex",
            "ARGMAX",
            {
                "common": {
                    "src0": {
                        "addr": addresses["logits_l1_addr"] + start * 4,
                        "space": "l1",
                        "dtype": "int32",
                    },
                    "dst": "next_token",
                },
                "complex": {
                    "rows": 1,
                    "length": count,
                    "slice_role": slice_role,
                    "fp32_input": True,
                },
            },
        )

    if restore_weight_window and current_weight_window != 0:
        append(
            "control",
            "SET_WEIGHT_WINDOW",
            {"control": {"weight_window": 0}},
        )
        current_weight_window = 0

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
            "artifact_kind": "lfm2_final_token_tail_cmd128",
            "stages": [
                "final_rmsnorm",
                "dma_compact_w6a8_a",
                "native_q6_k_lm_head",
                "fp32_argmax",
            ],
            "hidden": hidden,
            "vocabulary": vocabulary,
            "final_residual_l1_addr": addresses["final_residual_l1_addr"],
            "final_norm_output_l1_addr": addresses["norm_output_l1_addr"],
            "lm_head_compact_a_l1_addr": addresses["compact_a_l1_addr"],
            "lm_head_logits_l1_addr": addresses["logits_l1_addr"],
            "next_token_l1_addr": addresses["next_token_l1_addr"],
            "norm_command_count": 2 + len(_norm_slices(hidden)),
            "compact_a_dma_command_count": (packed_groups + 63) // 64,
            "lm_head_command_count": len(linear_document["operations"]),
            "argmax_command_count": len(_argmax_slices(vocabulary)),
            "command_count": len(operations),
            "final_norm_calibration_scale": final_norm_scale,
            "lm_head_input_scale": lm_head_scale,
            "static_weight_patches": static_weight_patches,
            "runtime_cpu_bytes_per_token": 4,
            "runtime_cpu_scalar_result_bytes_per_token": 4,
            "runtime_cpu_large_tensor_bytes_per_token": 0,
            "intermediate_cpu_copy_bytes": 0,
            "runtime_cpu_vector_math": False,
            "runtime_cpu_float_math": False,
            "final_weight_window": current_weight_window,
            "dependency_scheduled": pipeline_enabled,
            "lm_head_pipeline_segment_count": lm_head_pipeline_segment_count,
            "lm_head_pipeline_dependency_event_count": int(
                linear_document["metadata"]["pipeline_dependency_event_count"]
            ),
            "lm_head_pipeline_event_group_segments": linear_document["metadata"][
                "pipeline_event_group_segments"
            ],
            "lm_head_pipeline_scale_preload": bool(
                linear_document["metadata"]["pipeline_scale_preload"]
            ),
            "lm_head_pipeline_event_rearm_command_count": int(
                linear_document["metadata"]["pipeline_event_rearm_command_count"]
            ),
            "lm_head_pipeline_workspace": (
                {
                    "weight_l1_addrs": list(pipeline_addresses["weight"]),
                    "partial_l1_addrs": list(pipeline_addresses["partial"]),
                    "scale_l1_addrs": list(pipeline_addresses["scale"]),
                    "bank_count": 2,
                    "bank_release": "final FP32_REDUCE_MAC from two segments prior",
                    "scale_preload": bool(
                        linear_document["metadata"]["pipeline_scale_preload"]
                    ),
                }
                if pipeline_enabled
                else None
            ),
            "whole_token_executable": False,
            "tail_executable": True,
        },
    }


def write_final_token_kernel_image(
    plan: Mapping[str, Any], output: str | Path, **kwargs: Any
) -> dict[str, Any]:
    """Assemble and atomically write a final-token tail cmd128 image."""

    document = build_final_token_kernel_document(plan, **kwargs)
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
    return {
        "format": "lfm2_final_token_tail_cmd128_v1",
        "file": destination.name,
        "commands": len(operations),
        "bytes": len(image),
        "sha256": hashlib.sha256(image).hexdigest(),
        "runtime_cpu_bytes_per_token": 4,
        "runtime_cpu_scalar_result_bytes_per_token": 4,
        "runtime_cpu_large_tensor_bytes_per_token": 0,
        "intermediate_cpu_copy_bytes": 0,
        "runtime_cpu_vector_math": False,
        "runtime_cpu_float_math": False,
        "next_token_l1_addr": int(metadata["next_token_l1_addr"]),
        "static_weight_patches": list(metadata["static_weight_patches"]),
        "whole_token_executable": False,
        "tail_executable": True,
    }


def apply_final_token_static_weight_patches(
    document: Mapping[str, Any], weight_image: bytearray
) -> None:
    """Install compiler-time Final Norm scale records into a weight image.

    This helper is for the model exporter, before deployment.  It is not part
    of generated runtime C and never executes on the target CPU.  Keeping the
    patch explicit lets the generic external-weight writer remain independent
    while ensuring that a calibration-bound Final RMSNorm can target the exact
    scale expected by the native Q6_K LM Head.
    """

    metadata = _mapping(document.get("metadata"), "final-token document.metadata")
    patches = metadata.get("static_weight_patches", [])
    if not isinstance(patches, Sequence) or isinstance(patches, (str, bytes)):
        raise LFM2FinalTokenError("static_weight_patches must be a list")
    for index, patch_value in enumerate(patches):
        patch = _mapping(patch_value, f"static_weight_patches[{index}]")
        offset = _integer(
            patch.get("global_byte_offset"),
            f"static_weight_patches[{index}].global_byte_offset",
        )
        data_value = patch.get("data")
        if not isinstance(data_value, list) or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 255
            for value in data_value
        ):
            raise LFM2FinalTokenError(
                f"static_weight_patches[{index}].data must be byte values"
            )
        data = bytes(data_value)
        if len(data) != _integer(
            patch.get("bytes"), f"static_weight_patches[{index}].bytes", 1
        ):
            raise LFM2FinalTokenError(
                f"static_weight_patches[{index}] byte count does not match data"
            )
        if offset + len(data) > len(weight_image):
            raise LFM2FinalTokenError(
                f"static_weight_patches[{index}] exceeds the external weight image"
            )
        if hashlib.sha256(data).hexdigest() != patch.get("sha256"):
            raise LFM2FinalTokenError(
                f"static_weight_patches[{index}] checksum does not match data"
            )
        weight_image[offset : offset + len(data)] = data


__all__ = [
    "FINAL_NORM_GAMMA_L1",
    "FINAL_NORM_OUTPUT_I8_L1",
    "FINAL_NORM_PARAMS_L1",
    "FINAL_RESIDUAL_I8_L1",
    "LFM2FinalTokenError",
    "LM_HEAD_B_L1",
    "LM_HEAD_COMPACT_A_L1",
    "LM_HEAD_LOGITS_FP32_L1",
    "LM_HEAD_PARTIAL_L1",
    "LM_HEAD_SCALE_L1",
    "NEXT_TOKEN_I32_L1",
    "apply_final_token_static_weight_patches",
    "build_final_token_kernel_document",
    "write_final_token_kernel_image",
]
