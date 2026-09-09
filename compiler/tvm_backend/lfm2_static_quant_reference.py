#!/usr/bin/env python3
"""CPU oracle for the calibrated static LFM2 W4A8 token data path.

This module intentionally models the *lowered* static arithmetic rather than
the native floating-point LFM equations.  It consumes the same GGUF Q4_0/Q6_K
source tensors and the calibrated static plan used by the cmd128 exporter:

* Q6_K embedding codes and per-16-element scales are expanded as the native
  embedding gather does;
* every activation boundary uses the static INT8 scale and CModel-compatible
  nearest-even FP32 requantization;
* Q4_0 linears use INT8 x INT4 block dot products and the binary32 folded
  block scale used by the Direct W4A8 image;
* RMSNorm, ShortConv, SiLU, integer requantization, and FP32 residual adds
  retain the static order of operations.

The current version deliberately covers one position-zero token through the
embedding and the first two ShortConv + SwiGLU FFN layers.  It emits a stable
trace for every implemented graph boundary and can dump each exact oracle
buffer for byte-level CModel comparison.  It does **not** claim whole-model
equivalence: layers 2--15, persistent multi-token ShortConv/KV state,
Attention, final Q6 LM head, and Argmax remain outside this module's scope.
Keeping that boundary explicit makes this useful for separating a front-end
quantization/lowering issue from an execution-engine issue before extending a
full-token oracle.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import struct
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


_HERE = Path(__file__).resolve().parent
_TRADITIONAL = _HERE.parent / "traditional"
if str(_TRADITIONAL) not in sys.path:
    sys.path.insert(0, str(_TRADITIONAL))

import integer_requant
import lfm2_gguf


class LFM2StaticQuantReferenceError(ValueError):
    """The supplied static plan or requested position is unsupported."""


@dataclasses.dataclass(frozen=True)
class TensorTrace:
    """A compact, reproducible record of one oracle graph boundary."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    scale: float | None
    minimum: float | int
    maximum: float | int
    absolute_maximum: float
    saturated_elements: int
    sha256: str


@dataclasses.dataclass(frozen=True)
class Layer0Result:
    """The position-zero layer-0 outputs needed for CModel comparison."""

    token_id: int
    embedding_fp32: np.ndarray
    final_residual_fp32: np.ndarray
    final_residual_int8: np.ndarray
    shortconv_state_int32: np.ndarray
    traces: tuple[TensorTrace, ...]


@dataclasses.dataclass(frozen=True)
class Layer0Layer1Result:
    """Continuous position-zero result through the two ShortConv layers.

    ``layer0`` is a snapshot taken before the layer-1 operations are appended
    to the trace.  Layer-1 consumes its FP32/INT8 residual buffers directly;
    no host-side conversion or state reconstruction occurs between layers.
    """

    token_id: int
    layer0: Layer0Result
    layer1_final_residual_fp32: np.ndarray
    layer1_final_residual_int8: np.ndarray
    layer1_shortconv_state_int32: np.ndarray
    traces: tuple[TensorTrace, ...]


def _f32(value: float) -> float:
    """Round one operation result to IEEE-754 binary32."""

    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _require_mapping(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise LFM2StaticQuantReferenceError(f"{location} must be an object")
    return value


def _require_int(value: Any, location: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise LFM2StaticQuantReferenceError(
            f"{location} must be an integer >= {minimum}"
        )
    return value


def _require_positive_f32(value: Any, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LFM2StaticQuantReferenceError(
            f"{location} must be a positive binary32 value"
        )
    result = _f32(float(value))
    if not math.isfinite(result) or result <= 0.0:
        raise LFM2StaticQuantReferenceError(
            f"{location} must be a positive finite binary32 value"
        )
    return result


def _canonical_array(value: np.ndarray, dtype: np.dtype[Any]) -> np.ndarray:
    """Return a little-endian contiguous array suitable for trace hashing."""

    return np.ascontiguousarray(np.asarray(value, dtype=dtype))


def fp32_requantize_int8(values: np.ndarray, output_scale: float) -> np.ndarray:
    """Model ``FP32_REQUANTIZE`` for a symmetric INT8 static boundary.

    The CModel first rounds the reciprocal to binary32, then rounds every
    product to binary32 before nearest-even conversion and saturation.  The
    explicit scalar conversion keeps that order visible and avoids a host
    vector library silently contracting operations.
    """

    scale = _require_positive_f32(output_scale, "output_scale")
    reciprocal = _f32(1.0 / scale)
    source = np.asarray(values, dtype=np.float32).reshape(-1)
    scaled = np.asarray(
        [_f32(float(item) * reciprocal) for item in source], dtype=np.float32
    )
    return np.clip(np.rint(scaled), -128, 127).astype(np.int8).reshape(
        np.asarray(values).shape
    )


def symmetric_f32_int8_codes(values: np.ndarray) -> tuple[np.ndarray, float]:
    """Reproduce the compiler's static F32 gamma quantization rule."""

    source = np.asarray(values, dtype=np.float32).reshape(-1)
    if source.size == 0 or not np.all(np.isfinite(source)):
        raise LFM2StaticQuantReferenceError(
            "F32 static parameter must be non-empty and finite"
        )
    scale = _f32(max(float(np.max(np.abs(source))) / 127.0, 2.0**-24))
    codes = np.clip(np.rint(source / np.float32(scale)), -127, 127).astype(
        np.int8
    )
    return codes.reshape(np.asarray(values).shape), scale


def native_q6_embedding_row(raw: bytes, hidden: int) -> np.ndarray:
    """Expand one native Q6_K embedding row in static gather order."""

    if hidden <= 0 or hidden % 256:
        raise LFM2StaticQuantReferenceError(
            "native Q6 embedding hidden width must be a positive multiple of 256"
        )
    expected = hidden // 256 * 210
    if len(raw) != expected:
        raise LFM2StaticQuantReferenceError(
            f"native Q6 embedding row has {len(raw)} bytes, expected {expected}"
        )
    values: list[float] = []
    for offset in range(0, len(raw), 210):
        delta, scales, codes = lfm2_gguf.decode_q6_k_block_components(
            raw[offset : offset + 210]
        )
        for group in range(16):
            effective_scale = _f32(delta * scales[group])
            values.extend(
                _f32(float(code) * effective_scale)
                for code in codes[group * 16 : (group + 1) * 16]
            )
    return np.asarray(values, dtype=np.float32)


def q4_w4a8_linear(
    raw: bytes,
    input_codes: np.ndarray,
    input_scale: float,
    *,
    k: int,
    n: int,
) -> np.ndarray:
    """Evaluate a native Q4_0 static Direct W4A8 linear in CPU memory.

    ``raw`` is the original GGUF tensor.  Its nibbles remain the exact INT4
    multiplier inputs; each 32-element dot product is converted with the
    binary32-folded ``Q4 scale * activation scale`` used by the generated
    external weight image.  The final accumulation follows K-block order.
    """

    if k <= 0 or n <= 0 or k % 32:
        raise LFM2StaticQuantReferenceError(
            "Q4 W4A8 linear requires positive K/N and K divisible by 32"
        )
    scale = _require_positive_f32(input_scale, "linear input_scale")
    expected = n * (k // 32) * 18
    if len(raw) != expected:
        raise LFM2StaticQuantReferenceError(
            f"Q4 tensor has {len(raw)} bytes, expected {expected} for [{k},{n}]"
        )
    inputs = np.asarray(input_codes, dtype=np.int8).reshape(-1)
    if inputs.size != k:
        raise LFM2StaticQuantReferenceError(
            f"Q4 W4A8 input has {inputs.size} elements, expected {k}"
        )
    blocks = k // 32
    records = np.frombuffer(
        raw, dtype=np.dtype([("scale", "<f2"), ("packed", "u1", (16,))])
    ).reshape(n, blocks)
    packed_codes = records["packed"]
    codes = np.concatenate(
        (packed_codes & np.uint8(0x0F), packed_codes >> np.uint8(4)), axis=2
    ).astype(np.int16)
    codes -= 8
    partials = np.sum(
        codes * inputs.astype(np.int16).reshape(1, blocks, 32),
        axis=2,
        dtype=np.int32,
    )
    scales = records["scale"].astype(np.float32)
    combined_scales = np.float32(scales * np.float32(scale))
    accumulator = np.zeros(n, dtype=np.float32)
    for block in range(blocks):
        term = np.float32(
            partials[:, block].astype(np.float32) * combined_scales[:, block]
        )
        accumulator = np.float32(accumulator + term)
    return accumulator


def rmsnorm_int8(
    input_codes: np.ndarray,
    input_scale: float,
    gamma_codes: np.ndarray,
    gamma_scale: float,
    output_scale: float,
    epsilon: float,
) -> np.ndarray:
    """Evaluate the static symmetric INT8 RMSNorm numerical contract."""

    source = np.asarray(input_codes, dtype=np.int8).reshape(-1)
    gamma = np.asarray(gamma_codes, dtype=np.int8).reshape(-1)
    if source.size == 0 or source.size != gamma.size:
        raise LFM2StaticQuantReferenceError(
            "RMSNorm input and gamma must be non-empty and equally sized"
        )
    source_scale = _require_positive_f32(input_scale, "RMSNorm input_scale")
    gamma_factor = _require_positive_f32(gamma_scale, "RMSNorm gamma_scale")
    destination_scale = _require_positive_f32(output_scale, "RMSNorm output_scale")
    epsilon_f32 = _require_positive_f32(epsilon, "RMSNorm epsilon")
    real_input = np.float32(source.astype(np.float32) * np.float32(source_scale))
    denominator = np.sqrt(
        np.mean(real_input * real_input, dtype=np.float32) + np.float32(epsilon_f32)
    )
    normalized = np.float32(
        real_input
        / denominator
        * gamma.astype(np.float32)
        * np.float32(gamma_factor)
    )
    return fp32_requantize_int8(normalized, destination_scale)


class StaticW4A8P0Oracle:
    """Trace the implemented position-zero static W4A8 graph prefix."""

    def __init__(self, model_path: str | Path, plan: Mapping[str, Any]) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise LFM2StaticQuantReferenceError(
                f"GGUF model is not a regular file: {self.model_path}"
            )
        self.plan = dict(plan)
        self.model = lfm2_gguf.read_gguf(self.model_path)
        self._raw_cache: dict[str, bytes] = {}
        self._arrays: dict[str, np.ndarray] = {}
        self._traces: list[TensorTrace] = []
        self._validate_plan()

    @classmethod
    def from_plan_file(
        cls, model_path: str | Path, plan_path: str | Path
    ) -> "StaticW4A8P0Oracle":
        source = Path(plan_path)
        try:
            parsed = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise LFM2StaticQuantReferenceError(
                f"cannot read static plan {source}: {error}"
            ) from error
        return cls(model_path, _require_mapping(parsed, "static plan"))

    def _validate_plan(self) -> None:
        model = _require_mapping(self.plan.get("model"), "plan.model")
        target = _require_mapping(self.plan.get("target"), "plan.target")
        if target.get("activation_dtype") != "int8":
            raise LFM2StaticQuantReferenceError(
                "oracle requires a static INT8 activation plan"
            )
        if model.get("architecture") != "lfm2":
            raise LFM2StaticQuantReferenceError("plan architecture must be lfm2")
        self.hidden = _require_int(model.get("hidden"), "plan.model.hidden", minimum=1)
        if self.hidden != int(self.model.metadata.get("lfm2.embedding_length", 0)):
            raise LFM2StaticQuantReferenceError(
                "plan hidden width does not match GGUF metadata"
            )
        if self.hidden != 1024:
            raise LFM2StaticQuantReferenceError(
                "initial oracle implementation currently supports hidden width 1024"
            )
        layers = self.plan.get("layers")
        if not isinstance(layers, Sequence) or isinstance(layers, (str, bytes)):
            raise LFM2StaticQuantReferenceError("plan.layers must be a list")
        if not layers or not isinstance(layers[0], Mapping) or layers[0].get("kind") != "shortconv":
            raise LFM2StaticQuantReferenceError(
                "position-zero oracle requires layer 0 to be ShortConv"
            )
        for name in (
            "calibration",
            "linear_plans",
            "rmsnorm_static_parameters",
            "shortconv_static_parameters",
            "ffn_static_parameters",
            "embedding_lookup",
        ):
            _require_mapping(self.plan.get(name), f"plan.{name}")

    def _raw(self, name: str) -> bytes:
        if name not in self._raw_cache:
            self._raw_cache[name] = lfm2_gguf.read_tensor_bytes(
                self.model_path, self.model, name
            )
        return self._raw_cache[name]

    def _trace(
        self,
        name: str,
        value: np.ndarray,
        *,
        dtype: np.dtype[Any],
        scale: float | None = None,
    ) -> np.ndarray:
        if name in self._arrays:
            raise LFM2StaticQuantReferenceError(f"duplicate trace name {name!r}")
        array = _canonical_array(value, dtype)
        if scale is not None:
            scale = _require_positive_f32(scale, f"trace {name} scale")
        if array.dtype.kind in ("i", "u"):
            minimum: float | int = int(np.min(array))
            maximum: float | int = int(np.max(array))
        else:
            minimum = float(np.min(array))
            maximum = float(np.max(array))
        if not np.all(np.isfinite(array.astype(np.float32))):
            raise LFM2StaticQuantReferenceError(f"trace {name!r} contains NaN/Inf")
        saturated = 0
        if array.dtype == np.dtype(np.int8):
            saturated = int(np.count_nonzero((array == -128) | (array == 127)))
        self._arrays[name] = array.copy()
        self._traces.append(
            TensorTrace(
                name=name,
                dtype=array.dtype.name,
                shape=tuple(int(item) for item in array.shape),
                scale=scale,
                minimum=minimum,
                maximum=maximum,
                absolute_maximum=float(np.max(np.abs(array.astype(np.float32)))),
                saturated_elements=saturated,
                sha256=hashlib.sha256(array.tobytes()).hexdigest(),
            )
        )
        return array

    def _calibration_scale(self, name: str) -> float:
        calibration = _require_mapping(self.plan["calibration"], "plan.calibration")
        scales = _require_mapping(
            calibration.get("activation_scales"), "plan.calibration.activation_scales"
        )
        if name not in scales:
            raise LFM2StaticQuantReferenceError(
                f"calibration is missing activation scale for {name!r}"
            )
        return _require_positive_f32(scales[name], f"activation scale {name}")

    def _rms_entry(self, operation_name: str) -> Mapping[str, Any]:
        root = _require_mapping(
            self.plan["rmsnorm_static_parameters"], "plan.rmsnorm_static_parameters"
        )
        entries = _require_mapping(root.get("entries"), "RMSNorm entries")
        if operation_name not in entries:
            raise LFM2StaticQuantReferenceError(
                f"static plan is missing RMSNorm entry {operation_name!r}"
            )
        return _require_mapping(entries[operation_name], operation_name)

    def _rmsnorm(self, operation_name: str, input_codes: np.ndarray) -> np.ndarray:
        entry = self._rms_entry(operation_name)
        gamma_name = str(entry.get("gamma_tensor", ""))
        if not gamma_name:
            raise LFM2StaticQuantReferenceError(
                f"{operation_name} does not identify a gamma tensor"
            )
        gamma_raw = self._raw(gamma_name)
        gamma_values = np.frombuffer(gamma_raw, dtype="<f4").copy()
        gamma_codes, gamma_scale = symmetric_f32_int8_codes(gamma_values)
        expected_gamma_scale = _require_positive_f32(
            entry.get("gamma_scale"), f"{operation_name}.gamma_scale"
        )
        if gamma_scale != expected_gamma_scale:
            raise LFM2StaticQuantReferenceError(
                f"{operation_name} gamma quantization scale differs from plan"
            )
        self._trace(
            f"{operation_name}.gamma", gamma_codes, dtype=np.dtype(np.int8), scale=gamma_scale
        )
        result = rmsnorm_int8(
            input_codes,
            _require_positive_f32(entry.get("input_scale"), f"{operation_name}.input_scale"),
            gamma_codes,
            gamma_scale,
            _require_positive_f32(entry.get("output_scale"), f"{operation_name}.output_scale"),
            _require_positive_f32(entry.get("epsilon"), f"{operation_name}.epsilon"),
        )
        return self._trace(
            operation_name,
            result,
            dtype=np.dtype(np.int8),
            scale=_require_positive_f32(entry.get("output_scale"), f"{operation_name}.output_scale"),
        )

    def _q4_linear(
        self, operation_name: str, tensor_name: str, input_codes: np.ndarray, input_scale: float
    ) -> np.ndarray:
        linear_plans = _require_mapping(self.plan["linear_plans"], "plan.linear_plans")
        if tensor_name not in linear_plans:
            raise LFM2StaticQuantReferenceError(
                f"static plan is missing linear plan {tensor_name!r}"
            )
        linear = _require_mapping(linear_plans[tensor_name], tensor_name)
        shape = linear.get("shape_k_n")
        if (
            not isinstance(shape, Sequence)
            or isinstance(shape, (str, bytes))
            or len(shape) != 2
        ):
            raise LFM2StaticQuantReferenceError(
                f"linear plan {tensor_name!r} has no [K,N] shape"
            )
        k = _require_int(shape[0], f"{tensor_name}.K", minimum=1)
        n = _require_int(shape[1], f"{tensor_name}.N", minimum=1)
        if linear.get("quantization") != "native_q4_0":
            raise LFM2StaticQuantReferenceError(
                f"layer-0 oracle expected native Q4_0 tensor {tensor_name!r}"
            )
        requested_scale = _require_positive_f32(
            input_scale, f"{operation_name} input scale"
        )
        planned_scale = _require_positive_f32(
            linear.get("activation_scale"), f"{tensor_name}.activation_scale"
        )
        if requested_scale != planned_scale:
            raise LFM2StaticQuantReferenceError(
                f"{operation_name} input scale does not match the static linear plan"
            )
        result = q4_w4a8_linear(
            self._raw(tensor_name), input_codes, requested_scale, k=k, n=n
        )
        return self._trace(
            f"{operation_name}.fp32", result, dtype=np.dtype("<f4")
        )

    def _embedding(self, token_id: int) -> np.ndarray:
        lookup = _require_mapping(self.plan["embedding_lookup"], "plan.embedding_lookup")
        tensor_name = str(lookup.get("tensor", ""))
        if not tensor_name:
            raise LFM2StaticQuantReferenceError("embedding lookup has no tensor")
        tensor = self.model.tensor(tensor_name)
        if tensor.ggml_type != lfm2_gguf.GGML_TYPE_Q6_K or len(tensor.dimensions) != 2:
            raise LFM2StaticQuantReferenceError("embedding must be a Q6_K matrix")
        hidden, vocabulary = (int(item) for item in tensor.dimensions)
        if hidden != self.hidden:
            raise LFM2StaticQuantReferenceError("embedding hidden width differs from plan")
        if token_id < 0 or token_id >= vocabulary:
            raise LFM2StaticQuantReferenceError(
                f"token {token_id} is outside embedding vocabulary 0..{vocabulary - 1}"
            )
        row_bytes = tensor.byte_count // vocabulary
        with self.model_path.open("rb") as stream:
            stream.seek(self.model.data_offset + tensor.offset + token_id * row_bytes)
            row = stream.read(row_bytes)
        result = native_q6_embedding_row(row, hidden)
        return self._trace("token_embedding.fp32", result, dtype=np.dtype("<f4"))

    @staticmethod
    def _fp32_add(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        if left.shape != right.shape:
            raise LFM2StaticQuantReferenceError("FP32 residual add shape mismatch")
        return np.asarray(
            [_f32(float(a) + float(b)) for a, b in zip(left, right)],
            dtype=np.float32,
        )

    def _shortconv_layer(
        self,
        layer_index: int,
        normalized: np.ndarray,
        input_residual_fp32: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate one position-zero ShortConv mixer with a zeroed history.

        A ShortConv history belongs to a layer, so layer 1 gets a separate
        zeroed [3, 1024] state at position zero.  The caller retains the
        returned state precisely because the multi-position transition is not
        implemented by this prefix oracle yet.
        """

        layer = _require_int(layer_index, "ShortConv layer", minimum=0)
        prefix = f"layer_{layer}"
        label = f"layer{layer}"
        root = _require_mapping(
            self.plan["shortconv_static_parameters"], "plan.shortconv_static_parameters"
        )
        entries = _require_mapping(root.get("entries"), "ShortConv entries")
        entry = _require_mapping(entries.get(str(layer)), f"ShortConv layer {layer}")
        in_proj = self._q4_linear(
            f"{prefix}_shortconv_in_proj",
            f"blk.{layer}.shortconv.in_proj.weight",
            normalized,
            _require_positive_f32(
                self._rms_entry(f"{prefix}_mixer_norm").get("output_scale"),
                f"{label} mixer-norm output scale",
            ),
        )
        projected = fp32_requantize_int8(
            in_proj,
            _require_positive_f32(
                entry.get("in_proj_output_scale"), f"{label} in-proj scale"
            ),
        )
        self._trace(
            f"{prefix}_shortconv_in_proj", projected, dtype=np.dtype(np.int8),
            scale=_require_positive_f32(
                entry.get("in_proj_output_scale"), f"{label} in-proj scale"
            ),
        )
        if projected.size != self.hidden * 3:
            raise LFM2StaticQuantReferenceError(
                f"{label} ShortConv projection shape changed"
            )
        b_gate = projected[: self.hidden]
        c_gate = projected[self.hidden : 2 * self.hidden]
        x_gate = projected[2 * self.hidden :]
        input_gate = b_gate.astype(np.int32) * x_gate.astype(np.int32)
        self._trace(
            f"{prefix}_shortconv_input_gate", input_gate, dtype=np.dtype("<i4"),
            scale=_require_positive_f32(
                entry.get("input_gate_accumulator_scale"), f"{label} input-gate scale"
            ),
        )
        state = np.zeros((4, 3, 256), dtype=np.int32)
        state[:, 2, :] = input_gate.reshape(4, 256)
        self._trace(
            f"{prefix}_shortconv_state_update", state, dtype=np.dtype("<i4"),
            scale=_require_positive_f32(
                entry.get("input_gate_accumulator_scale"), f"{label} input-gate scale"
            ),
        )
        conv_raw = self._raw(f"blk.{layer}.shortconv.conv.weight")
        conv_weights = np.frombuffer(conv_raw, dtype="<f4").copy().reshape(
            self.hidden, 3
        )
        input_gate_scale = _require_positive_f32(
            entry.get("input_gate_accumulator_scale"), f"{label} input-gate scale"
        )
        conv_fp32 = np.asarray(
            [
                _f32(
                    float(input_gate[index])
                    * _f32(float(conv_weights[index, 2]) * input_gate_scale)
                )
                for index in range(self.hidden)
            ],
            dtype=np.float32,
        )
        self._trace(
            f"{prefix}_shortconv_depthwise.fp32", conv_fp32, dtype=np.dtype("<f4")
        )
        conv_codes = fp32_requantize_int8(
            conv_fp32,
            _require_positive_f32(entry.get("conv_output_scale"), f"{label} conv scale"),
        )
        self._trace(
            f"{prefix}_shortconv_conv_requantize", conv_codes, dtype=np.dtype(np.int8),
            scale=_require_positive_f32(
                entry.get("conv_output_scale"), f"{label} conv scale"
            ),
        )
        output_gate = c_gate.astype(np.int32) * conv_codes.astype(np.int32)
        self._trace(
            f"{prefix}_shortconv_output_gate", output_gate, dtype=np.dtype("<i4"),
            scale=_require_positive_f32(
                entry.get("output_gate_accumulator_scale"), f"{label} output-gate scale"
            ),
        )
        output_params = integer_requant.prepare_qrequant_parameters(
            _require_positive_f32(
                entry.get("output_gate_accumulator_scale"), f"{label} output-gate scale"
            ),
            _require_positive_f32(
                entry.get("output_scale"), f"{label} ShortConv output scale"
            ),
            0,
            "int8",
        )
        output_codes = np.asarray(
            [
                integer_requant.reference_qrequant(int(value), output_params)
                for value in output_gate
            ],
            dtype=np.int8,
        )
        self._trace(
            f"{prefix}_shortconv_output_requantize", output_codes,
            dtype=np.dtype(np.int8),
            scale=_require_positive_f32(
                entry.get("output_scale"), f"{label} ShortConv output scale"
            ),
        )
        out_proj = self._q4_linear(
            f"{prefix}_shortconv_out_proj",
            f"blk.{layer}.shortconv.out_proj.weight",
            output_codes,
            _require_positive_f32(
                entry.get("output_scale"), f"{label} ShortConv output scale"
            ),
        )
        mixer_fp32 = self._fp32_add(input_residual_fp32, out_proj)
        self._trace(
            f"{prefix}_mixer_residual.fp32", mixer_fp32, dtype=np.dtype("<f4")
        )
        mixer_codes = fp32_requantize_int8(
            mixer_fp32,
            _require_positive_f32(
                entry.get("mixer_residual_output_scale"),
                f"{label} mixer residual scale",
            ),
        )
        self._trace(
            f"{prefix}_mixer_residual", mixer_codes, dtype=np.dtype(np.int8),
            scale=_require_positive_f32(
                entry.get("mixer_residual_output_scale"),
                f"{label} mixer residual scale",
            ),
        )
        return mixer_fp32, mixer_codes, state

    def _ffn_layer(
        self, layer_index: int, mixer_fp32: np.ndarray, mixer_codes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        layer = _require_int(layer_index, "FFN layer", minimum=0)
        prefix = f"layer_{layer}"
        label = f"layer{layer}"
        root = _require_mapping(
            self.plan["ffn_static_parameters"], "plan.ffn_static_parameters"
        )
        entries = _require_mapping(root.get("entries"), "FFN entries")
        entry = _require_mapping(entries.get(str(layer)), f"FFN layer {layer}")
        normalized = self._rmsnorm(f"{prefix}_ffn_norm", mixer_codes)
        norm_scale = _require_positive_f32(
            entry.get("norm_output_scale"), f"{label} FFN norm scale"
        )
        gate_fp32 = self._q4_linear(
            f"{prefix}_ffn_gate", f"blk.{layer}.ffn_gate.weight", normalized, norm_scale
        )
        gate_codes = fp32_requantize_int8(
            gate_fp32,
            _require_positive_f32(entry.get("gate_output_scale"), f"{label} gate scale"),
        )
        self._trace(
            f"{prefix}_ffn_gate", gate_codes, dtype=np.dtype(np.int8),
            scale=_require_positive_f32(
                entry.get("gate_output_scale"), f"{label} gate scale"
            ),
        )
        gate_real = np.float32(
            gate_codes.astype(np.float32)
            * np.float32(
                _require_positive_f32(entry.get("gate_output_scale"), f"{label} gate scale")
            )
        )
        silu_real = np.float32(
            gate_real / np.float32(1.0 + np.exp(-gate_real.astype(np.float64)))
        )
        silu_codes = fp32_requantize_int8(
            silu_real,
            _require_positive_f32(entry.get("silu_output_scale"), f"{label} SiLU scale"),
        )
        self._trace(
            f"{prefix}_ffn_silu", silu_codes, dtype=np.dtype(np.int8),
            scale=_require_positive_f32(
                entry.get("silu_output_scale"), f"{label} SiLU scale"
            ),
        )
        up_fp32 = self._q4_linear(
            f"{prefix}_ffn_up", f"blk.{layer}.ffn_up.weight", normalized, norm_scale
        )
        up_codes = fp32_requantize_int8(
            up_fp32,
            _require_positive_f32(entry.get("up_output_scale"), f"{label} up scale"),
        )
        self._trace(
            f"{prefix}_ffn_up", up_codes, dtype=np.dtype(np.int8),
            scale=_require_positive_f32(
                entry.get("up_output_scale"), f"{label} up scale"
            ),
        )
        product_i32 = silu_codes.astype(np.int32) * up_codes.astype(np.int32)
        self._trace(
            f"{prefix}_ffn_multiply.i32", product_i32, dtype=np.dtype("<i4"),
            scale=_require_positive_f32(
                entry.get("product_accumulator_scale"), f"{label} product scale"
            ),
        )
        product_params = integer_requant.prepare_qrequant_parameters(
            _require_positive_f32(
                entry.get("product_accumulator_scale"), f"{label} product scale"
            ),
            _require_positive_f32(
                entry.get("multiply_output_scale"), f"{label} multiply scale"
            ),
            0,
            "int8",
        )
        product_codes = np.asarray(
            [
                integer_requant.reference_qrequant(int(value), product_params)
                for value in product_i32
            ],
            dtype=np.int8,
        )
        self._trace(
            f"{prefix}_ffn_multiply", product_codes, dtype=np.dtype(np.int8),
            scale=_require_positive_f32(
                entry.get("multiply_output_scale"), f"{label} multiply scale"
            ),
        )
        down_fp32 = self._q4_linear(
            f"{prefix}_ffn_down",
            f"blk.{layer}.ffn_down.weight",
            product_codes,
            _require_positive_f32(
                entry.get("multiply_output_scale"), f"{label} multiply scale"
            ),
        )
        residual_fp32 = self._fp32_add(mixer_fp32, down_fp32)
        self._trace(
            f"{prefix}_ffn_residual.fp32", residual_fp32, dtype=np.dtype("<f4")
        )
        residual_codes = fp32_requantize_int8(
            residual_fp32,
            _require_positive_f32(
                entry.get("residual_output_scale"), f"{label} FFN residual scale"
            ),
        )
        self._trace(
            f"{prefix}_ffn_residual", residual_codes, dtype=np.dtype(np.int8),
            scale=_require_positive_f32(
                entry.get("residual_output_scale"), f"{label} FFN residual scale"
            ),
        )
        return residual_fp32, residual_codes

    def _begin_position_zero(self, token_id: int) -> tuple[int, np.ndarray, np.ndarray]:
        """Reset traces and materialize the shared p0 embedding boundary."""

        token = _require_int(token_id, "token_id", minimum=0)
        self._arrays = {}
        self._traces = []
        embedding_fp32 = self._embedding(token)
        embedding_scale = self._calibration_scale("token_embedding")
        embedding_codes = fp32_requantize_int8(embedding_fp32, embedding_scale)
        self._trace(
            "token_embedding", embedding_codes, dtype=np.dtype(np.int8), scale=embedding_scale
        )
        return token, embedding_fp32, embedding_codes

    def _run_layer_zero(
        self, token: int, embedding_fp32: np.ndarray, embedding_codes: np.ndarray
    ) -> Layer0Result:
        """Run layer 0 after the p0 embedding boundary has been emitted."""

        normalized = self._rmsnorm("layer_0_mixer_norm", embedding_codes)
        mixer_fp32, mixer_codes, state = self._shortconv_layer(
            0, normalized, embedding_fp32
        )
        residual_fp32, residual_codes = self._ffn_layer(0, mixer_fp32, mixer_codes)
        return Layer0Result(
            token_id=token,
            embedding_fp32=embedding_fp32.copy(),
            final_residual_fp32=residual_fp32.copy(),
            final_residual_int8=residual_codes.copy(),
            shortconv_state_int32=state.copy(),
            traces=tuple(self._traces),
        )

    def run_position_zero(self, token_id: int) -> Layer0Result:
        """Run the embedding and complete layer-0 position-zero prefix."""

        token, embedding_fp32, embedding_codes = self._begin_position_zero(token_id)
        return self._run_layer_zero(token, embedding_fp32, embedding_codes)

    def run_position_zero_through_layer1(self, token_id: int) -> Layer0Layer1Result:
        """Run one p0 token continuously through ShortConv layers 0 and 1.

        The second mixer consumes the final FP32 and INT8 residuals generated
        by layer 0.  The two ShortConv history buffers are independent
        architectural state, so layer 1 starts from its own zero history at
        p0 while the returned layer-0 state remains available for a future
        multi-position implementation.
        """

        layers = self.plan.get("layers")
        if (
            not isinstance(layers, Sequence)
            or isinstance(layers, (str, bytes))
            or len(layers) < 2
            or not isinstance(layers[1], Mapping)
            or layers[1].get("kind") != "shortconv"
        ):
            raise LFM2StaticQuantReferenceError(
                "position-zero layer-1 oracle requires a ShortConv layer 1"
            )
        token, embedding_fp32, embedding_codes = self._begin_position_zero(token_id)
        layer0 = self._run_layer_zero(token, embedding_fp32, embedding_codes)
        layer1_normalized = self._rmsnorm(
            "layer_1_mixer_norm", layer0.final_residual_int8
        )
        mixer_fp32, mixer_codes, layer1_state = self._shortconv_layer(
            1, layer1_normalized, layer0.final_residual_fp32
        )
        layer1_fp32, layer1_codes = self._ffn_layer(1, mixer_fp32, mixer_codes)
        return Layer0Layer1Result(
            token_id=token,
            layer0=layer0,
            layer1_final_residual_fp32=layer1_fp32.copy(),
            layer1_final_residual_int8=layer1_codes.copy(),
            layer1_shortconv_state_int32=layer1_state.copy(),
            traces=tuple(self._traces),
        )

    def trace_manifest(self) -> dict[str, Any]:
        """Return a JSON-safe summary without pretending it is full-model output."""

        completed_layer1 = any(
            trace.name.startswith("layer_1_") for trace in self._traces
        )
        implemented = [
            "position_0_native_q6_embedding",
            "layer_0_rmsnorm",
            "layer_0_shortconv",
            "layer_0_swiglu_ffn",
        ]
        if completed_layer1:
            implemented.extend(
                [
                    "layer_1_rmsnorm",
                    "layer_1_shortconv",
                    "layer_1_swiglu_ffn",
                ]
            )
        return {
            "format": "lfm2_static_w4a8_cpu_oracle_trace_v1",
            "scope": {
                "implemented": implemented,
                "not_implemented": [
                    "layers_2_to_15",
                    "persistent_shortconv_across_positions",
                    "attention_kv_rope_softmax",
                    "final_norm",
                    "native_q6_lm_head",
                    "argmax",
                ],
                "whole_model_equivalent": False,
            },
            "model": {
                "path": str(self.model_path),
                "sha256": _sha256(self.model_path),
                "hidden": self.hidden,
            },
            "traces": [dataclasses.asdict(trace) for trace in self._traces],
        }

    def dump_arrays(self, directory: str | Path) -> dict[str, str]:
        """Write raw little-endian trace arrays for binary CModel comparisons."""

        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        result: dict[str, str] = {}
        for index, trace in enumerate(self._traces):
            path = target / f"{index:02d}_{trace.name.replace('.', '_')}.{trace.dtype}.bin"
            path.write_bytes(self._arrays[trace.name].tobytes())
            result[trace.name] = path.name
        return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _path_argument(value: str) -> Path:
    path = Path(value)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"not a regular file: {path}")
    return path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=_path_argument, help="LFM2 GGUF")
    parser.add_argument("--plan", required=True, type=_path_argument, help="calibrated static plan JSON")
    parser.add_argument("--token-id", required=True, type=lambda value: int(value, 0))
    parser.add_argument(
        "--through-layer1",
        action="store_true",
        help="extend the position-zero trace through complete ShortConv layer 1",
    )
    parser.add_argument("--trace-json", type=Path, help="write trace manifest JSON")
    parser.add_argument("--dump-dir", type=Path, help="write raw trace buffers")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        oracle = StaticW4A8P0Oracle.from_plan_file(args.model, args.plan)
        result = (
            oracle.run_position_zero_through_layer1(args.token_id)
            if args.through_layer1
            else oracle.run_position_zero(args.token_id)
        )
        manifest = oracle.trace_manifest()
        if args.dump_dir is not None:
            manifest["trace_files"] = oracle.dump_arrays(args.dump_dir)
        if args.trace_json is not None:
            args.trace_json.parent.mkdir(parents=True, exist_ok=True)
            args.trace_json.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        print(
            "LFM2 static W4A8 CPU oracle PASS "
            f"position=0 token={result.token_id} traces={len(result.traces)} "
            f"final_residual_sha256={manifest['traces'][-1]['sha256']} "
            f"scope={'embedding+layers0_1' if args.through_layer1 else 'embedding+layer0_only'}",
            flush=True,
        )
        return 0
    except (LFM2StaticQuantReferenceError, OSError, ValueError) as error:
        print(f"lfm2_static_quant_reference: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "LFM2StaticQuantReferenceError",
    "Layer0Result",
    "Layer0Layer1Result",
    "StaticW4A8P0Oracle",
    "TensorTrace",
    "fp32_requantize_int8",
    "native_q6_embedding_row",
    "q4_w4a8_linear",
    "rmsnorm_int8",
    "symmetric_f32_int8_codes",
]
