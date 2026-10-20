#!/usr/bin/env python3
"""Convert a serialized TVM Relax external function to an NPU model package.

The conversion code intentionally does not import TVM.  A TVM integration
layer can inspect a Relax function and serialize its static tensor
information, constants, and calls into ordinary Python/JSON values.  This
module validates that description, creates the high-level model document used
by :mod:`npu_model_compiler`, and reuses the existing model artifact writer.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_TRADITIONAL = _HERE.parent / "traditional"
if str(_TRADITIONAL) not in sys.path:
    sys.path.insert(0, str(_TRADITIONAL))

import integer_requant
import model_artifacts
import npu_assembler
import npu_model_compiler
import tvm_generated_npu_runner


RELAX_DESCRIPTION_VERSION = 1
CODEGEN_NAME = "transformer_npu"
SUPPORTED_DATA_DTYPES = frozenset(("int4", "int8", "int16"))
SUPPORTED_VECTOR_DTYPES = frozenset(("int8", "int16"))
SUPPORTED_VALUE_DTYPES = frozenset(("int4", "int8", "int16", "int32"))
_TARGET_OPTION_ALIASES = {
    "array_rows": "base_mul_rows",
    "array_cols": "base_mul_cols",
}


class RelaxBackendError(ValueError):
    """A stable serialized-Relax conversion or validation error."""


@dataclass(frozen=True)
class RelaxTensorSpec:
    """Static tensor information copied from a Relax tensor type."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    scale: float | None = None

    def declaration(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
        }
        if self.scale is not None:
            result["scale"] = self.scale
        return result


def _error(location: str, message: str) -> RelaxBackendError:
    return RelaxBackendError(f"{location}: {message}")


def _object(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise _error(location, "must be a JSON object")
    return value


def _array(value: Any, location: str) -> list[Any]:
    if not isinstance(value, list):
        raise _error(location, "must be a JSON array")
    return value


def _name(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value:
        raise _error(location, "must be a non-empty string")
    return value


def _integer(
    value: Any,
    location: str,
    minimum: int = 0,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _error(location, "must be an integer")
    if value < minimum:
        raise _error(location, f"must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise _error(location, f"must be at most {maximum}")
    return value


def _float(value: Any, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _error(location, "must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise _error(location, "must be finite")
    return result


def _records(value: Any, location: str) -> list[Mapping[str, Any]]:
    if value is None:
        return []
    if isinstance(value, list):
        return [
            _object(item, f"{location}[{index}]")
            for index, item in enumerate(value)
        ]
    source = _object(value, location)
    result: list[Mapping[str, Any]] = []
    for name, raw in source.items():
        record = dict(_object(raw, f"{location}.{name}"))
        if "name" in record and record["name"] != name:
            raise _error(
                f"{location}.{name}.name",
                "does not match the object key",
            )
        record["name"] = name
        result.append(record)
    return result


def _shape(value: Any, location: str) -> tuple[int, ...]:
    raw = _array(value, location)
    if not raw or len(raw) > npu_model_compiler.MAX_RANK:
        raise _error(
            location,
            f"rank must be in 1..{npu_model_compiler.MAX_RANK}",
        )
    return tuple(
        _integer(item, f"{location}[{index}]", 1)
        for index, item in enumerate(raw)
    )


def _dtype(value: Any, location: str) -> str:
    if not isinstance(value, str):
        raise _error(location, "must be an integer dtype name")
    result = value.lower()
    if result not in SUPPORTED_VALUE_DTYPES:
        raise _error(
            location,
            "this backend supports int4, int8, int16, and INT32 results",
        )
    return result


def _tensor_spec(record: Mapping[str, Any], location: str) -> RelaxTensorSpec:
    scale: float | None = None
    if "scale" in record:
        scale = _float(record["scale"], f"{location}.scale")
        if scale <= 0.0:
            raise _error(f"{location}.scale", "must be positive")
    return RelaxTensorSpec(
        name=_name(record.get("name"), f"{location}.name"),
        shape=_shape(record.get("shape"), f"{location}.shape"),
        dtype=_dtype(record.get("dtype"), f"{location}.dtype"),
        scale=scale,
    )


def _product(shape: Sequence[int]) -> int:
    result = 1
    for dimension in shape:
        result *= dimension
    return result


def _broadcast_shape(
    left: RelaxTensorSpec,
    right: RelaxTensorSpec,
    location: str,
) -> tuple[int, ...]:
    def is_feature(
        candidate: tuple[int, ...],
        full: tuple[int, ...],
    ) -> bool:
        return (
            len(full) >= 2
            and candidate != full
            and candidate[-1] == full[-1]
            and _product(candidate) == full[-1]
        )

    if left.shape == right.shape:
        return left.shape
    if _product(left.shape) == 1:
        return right.shape
    if _product(right.shape) == 1:
        return left.shape
    if is_feature(left.shape, right.shape):
        return right.shape
    if is_feature(right.shape, left.shape):
        return left.shape
    raise _error(
        location,
        "inputs require equal shapes, one [1] scalar, or a feature vector "
        "matching the last dimension",
    )


_OP_ALIASES = {
    "matmul": "MatMul",
    "add": "Add",
    "qadd": "Add",
    "mul": "Mul",
    "qmul": "Mul",
    "multiply": "Mul",
    "requantize": "Requantize",
    "qrequant": "Requantize",
    "fp32_requantize": "FP32Requantize",
    "fp32requantize": "FP32Requantize",
    "fp32_reduce_mac": "FP32ReduceMac",
    "fp32reducemac": "FP32ReduceMac",
    "shortconv_state_update": "ShortConvStateUpdate",
    "shortconvstateupdate": "ShortConvStateUpdate",
    "relu": "ReLU",
    "tanh": "Tanh",
    "qtanh": "Tanh",
    "sigmoid": "Sigmoid",
    "qsigmoid": "Sigmoid",
    "softmax": "Softmax",
    "qsoftmax": "Softmax",
    "gelu": "GELU",
    "qgelu": "GELU",
    "silu": "SiLU",
    "qsilu": "SiLU",
    "layer_norm": "LayerNorm",
    "layernorm": "LayerNorm",
    "qlayernorm": "LayerNorm",
    "rms_norm": "RMSNorm",
    "rmsnorm": "RMSNorm",
    "qrmsnorm": "RMSNorm",
    "gather": "Gather",
    "gather_nd": "Gather",
    "take": "Gather",
    "argmax": "ArgMax",
}

_ACTIVATION_OPS = frozenset(("GELU", "SiLU", "Tanh", "Sigmoid"))
_NORMALIZATION_OPS = frozenset(("LayerNorm", "RMSNorm"))


def _last_axis(value: Any, rank: int, location: str) -> int:
    """Normalize a serialized one-axis Relax reduction to the final axis."""

    raw = value
    if isinstance(raw, list):
        if len(raw) != 1:
            raise _error(location, "must contain exactly one axis")
        raw = raw[0]
    axis = _integer(raw, location, -rank, rank - 1)
    normalized = axis if axis >= 0 else rank + axis
    if normalized != rank - 1:
        raise _error(location, "must select the last tensor axis")
    return normalized


def _canonical_op(value: Any, location: str) -> str:
    raw = _name(value, location)
    lowered = raw.lower()
    if lowered.startswith(f"{CODEGEN_NAME}."):
        lowered = lowered.split(".", 1)[1]
    if lowered.startswith("relax."):
        lowered = lowered[len("relax.") :]
    if lowered.startswith("nn."):
        lowered = lowered[len("nn.") :]
    key = lowered.rsplit(".", 1)[-1]
    if key not in _OP_ALIASES:
        supported = ", ".join(
            f"{CODEGEN_NAME}.{name}"
            for name in sorted(_OP_ALIASES)
        )
        raise _error(location, f"unsupported call {raw!r}; supported: {supported}")
    return _OP_ALIASES[key]


def _node_op(record: Mapping[str, Any], location: str) -> tuple[str, str]:
    resolved: list[tuple[str, str]] = []
    composite = record.get("composite")
    if composite is not None:
        composite_name = _name(composite, f"{location}.composite")
        if not composite_name.lower().startswith(f"{CODEGEN_NAME}."):
            raise _error(
                f"{location}.composite",
                f"must use the {CODEGEN_NAME}.* namespace",
            )
        resolved.append(
            (
                "composite",
                _canonical_op(composite_name, f"{location}.composite"),
            )
        )
    for field in ("op", "type"):
        if field in record:
            resolved.append(
                (
                    field,
                    _canonical_op(record[field], f"{location}.{field}"),
                )
            )
    if not resolved:
        raise _error(location, "requires composite, op, or type")
    canonical = resolved[0][1]
    if any(value != canonical for _field, value in resolved[1:]):
        details = ", ".join(f"{field}={value}" for field, value in resolved)
        raise _error(location, f"call names disagree ({details})")
    composite_name = (
        _name(composite, f"{location}.composite")
        if composite is not None
        else f"{CODEGEN_NAME}.{canonical.lower()}"
    )
    return canonical, composite_name


def _node_outputs(
    record: Mapping[str, Any],
    location: str,
    known: Mapping[str, RelaxTensorSpec],
) -> tuple[RelaxTensorSpec, ...]:
    raw_outputs = record.get("outputs")
    if raw_outputs is None and "output" in record:
        raw_outputs = [record["output"]]
    outputs = _array(raw_outputs, f"{location}.outputs")
    if not outputs:
        raise _error(f"{location}.outputs", "must not be empty")

    output_shapes = record.get("output_shapes")
    output_dtypes = record.get("output_dtypes")
    if len(outputs) == 1:
        if output_shapes is None and "output_shape" in record:
            output_shapes = [record["output_shape"]]
        if output_shapes is None and "shape" in record:
            output_shapes = [record["shape"]]
        if output_dtypes is None and "output_dtype" in record:
            output_dtypes = [record["output_dtype"]]
        if output_dtypes is None and "dtype" in record:
            output_dtypes = [record["dtype"]]
    parsed_shapes = (
        None
        if output_shapes is None
        else _array(output_shapes, f"{location}.output_shapes")
    )
    parsed_dtypes = (
        None
        if output_dtypes is None
        else _array(output_dtypes, f"{location}.output_dtypes")
    )
    if parsed_shapes is not None and len(parsed_shapes) != len(outputs):
        raise _error(
            f"{location}.output_shapes",
            "count does not match outputs",
        )
    if parsed_dtypes is not None and len(parsed_dtypes) != len(outputs):
        raise _error(
            f"{location}.output_dtypes",
            "count does not match outputs",
        )

    result: list[RelaxTensorSpec] = []
    for index, raw in enumerate(outputs):
        item_location = f"{location}.outputs[{index}]"
        if isinstance(raw, dict):
            spec = _tensor_spec(raw, item_location)
        else:
            name = _name(raw, item_location)
            if name in known:
                spec = known[name]
            elif parsed_shapes is not None and parsed_dtypes is not None:
                spec = RelaxTensorSpec(
                    name=name,
                    shape=_shape(
                        parsed_shapes[index],
                        f"{location}.output_shapes[{index}]",
                    ),
                    dtype=_dtype(
                        parsed_dtypes[index],
                        f"{location}.output_dtypes[{index}]",
                    ),
                )
            else:
                raise _error(
                    item_location,
                    "requires a tensor record, a tensors declaration, or "
                    "output_shapes plus output_dtypes",
                )
        result.append(spec)
    return tuple(result)


def _node_attributes(
    record: Mapping[str, Any],
    op_type: str,
    source: Sequence[RelaxTensorSpec],
    destination: RelaxTensorSpec,
    location: str,
) -> dict[str, Any]:
    raw = record.get("attrs", record.get("attributes", {}))
    attrs = dict(_object(raw, f"{location}.attrs"))
    allowed = {
        "MatMul": {
            "out_dtype",
            "output_dtype",
            "output_shift",
            "block_m",
            "block_n",
            "block_k",
            "block_group_rows",
            "block_group_columns",
        },
        "Add": {
            "saturate_enable",
            "scale",
            "input0_scale",
            "input1_scale",
            "output_scale",
            "input0_zero_point",
            "input1_zero_point",
            "output_zero_point",
            "activation_min",
            "activation_max",
        },
        "Mul": {
            "out_dtype",
            "output_dtype",
            "input0_scale",
            "input1_scale",
            "output_scale",
            "input0_zero_point",
            "input1_zero_point",
            "output_zero_point",
            "activation_min",
            "activation_max",
        },
        "Requantize": {
            "out_dtype",
            "output_dtype",
            "accumulator_scale",
            "output_scale",
            "output_zero_point",
            "activation_min",
            "activation_max",
        },
        "FP32Requantize": {
            "out_dtype",
            "output_dtype",
            "output_scale",
            "output_zero_point",
            "activation_min",
            "activation_max",
        },
        "FP32ReduceMac": {"rows"},
        "ShortConvStateUpdate": set(),
        "ReLU": {"scale"},
        "Softmax": {
            "axis",
            "input_scale",
            "output_scale",
            "input_zero_point",
            "output_zero_point",
        },
        "GELU": {
            "input_scale",
            "output_scale",
            "input_zero_point",
            "output_zero_point",
            "clip_min",
            "clip_max",
        },
        "SiLU": {
            "input_scale",
            "output_scale",
            "input_zero_point",
            "output_zero_point",
            "clip_min",
            "clip_max",
        },
        "Tanh": {
            "input_scale",
            "output_scale",
            "input_zero_point",
            "output_zero_point",
            "clip_min",
            "clip_max",
        },
        "Sigmoid": {
            "input_scale",
            "output_scale",
            "input_zero_point",
            "output_zero_point",
            "clip_min",
            "clip_max",
        },
        "LayerNorm": {
            "axis",
            "axes",
            "epsilon",
            "center",
            "scale",
            "input_scale",
            "gamma_scale",
            "beta_scale",
            "output_scale",
            "input_zero_point",
            "gamma_zero_point",
            "beta_zero_point",
            "output_zero_point",
        },
        "RMSNorm": {
            "axis",
            "axes",
            "epsilon",
            "input_scale",
            "gamma_scale",
            "output_scale",
            "input_zero_point",
            "gamma_zero_point",
            "output_zero_point",
        },
        "Gather": {"axis", "batch_dims"},
        "ArgMax": {"axis", "keepdims", "select_last_index"},
    }[op_type]
    unknown = sorted(set(attrs) - allowed)
    if unknown:
        raise _error(
            f"{location}.attrs",
            "unsupported attribute(s): " + ", ".join(unknown),
        )

    out_dtype = attrs.pop("out_dtype", None)
    output_dtype = attrs.get("output_dtype")
    parsed_output_dtypes: list[tuple[str, str]] = []
    for field, value in (
        ("out_dtype", out_dtype),
        ("output_dtype", output_dtype),
    ):
        if value not in (None, "", "void"):
            parsed_output_dtypes.append(
                (
                    field,
                    _dtype(value, f"{location}.attrs.{field}"),
                )
            )
    if (
        len(parsed_output_dtypes) == 2
        and parsed_output_dtypes[0][1] != parsed_output_dtypes[1][1]
    ):
        raise _error(
            f"{location}.attrs",
            "out_dtype and output_dtype disagree",
        )
    for field, parsed in parsed_output_dtypes:
        if parsed != destination.dtype:
            raise _error(
                f"{location}.attrs.{field}",
                f"is {parsed}, but output tensor uses {destination.dtype}",
            )

    if op_type == "Gather":
        rank = len(source[0].shape)
        axis = _integer(
            attrs.get("axis", 0),
            f"{location}.attrs.axis",
            -rank,
            rank - 1,
        )
        if axis < 0:
            axis += rank
        if axis != 0:
            raise _error(
                f"{location}.attrs.axis",
                "fixed-record Gather requires axis 0",
            )
        batch_dims = _integer(
            attrs.get("batch_dims", 0),
            f"{location}.attrs.batch_dims",
            0,
        )
        if batch_dims != 0:
            raise _error(
                f"{location}.attrs.batch_dims",
                "fixed-record Gather requires batch_dims 0",
            )
        attrs["axis"] = 0
        attrs["batch_dims"] = 0
    elif op_type == "ArgMax":
        attrs["axis"] = _last_axis(
            attrs.get("axis", -1),
            len(source[0].shape),
            f"{location}.attrs.axis",
        )
        for field in ("keepdims", "select_last_index"):
            value = attrs.get(field, False)
            if not isinstance(value, bool):
                raise _error(f"{location}.attrs.{field}", "must be a boolean")
            attrs[field] = value
        if attrs["select_last_index"]:
            raise _error(
                f"{location}.attrs.select_last_index",
                "must be false because hardware keeps the first maximum",
            )
    elif op_type == "FP32ReduceMac":
        inferred_rows = source[0].shape[-2]
        if "rows" in attrs:
            requested_rows = _integer(
                attrs["rows"], f"{location}.attrs.rows", 1, 32
            )
            if requested_rows != inferred_rows:
                raise _error(
                    f"{location}.attrs.rows",
                    f"must match the source reduction axis ({inferred_rows})",
                )
        attrs["rows"] = inferred_rows
    elif op_type in ("Requantize", "FP32Requantize"):
        attrs["output_dtype"] = destination.dtype
        scale_fields = (
            ("accumulator_scale", "output_scale")
            if op_type == "Requantize"
            else ("output_scale",)
        )
        for field in scale_fields:
            attrs[field] = _float(attrs.get(field), f"{location}.attrs.{field}")
            if attrs[field] <= 0.0:
                raise _error(f"{location}.attrs.{field}", "must be positive")
        dtype_min, dtype_max = {
            "int4": (-8, 7),
            "int8": (-128, 127),
            "int16": (-32768, 32767),
        }[destination.dtype]
        for field in ("output_zero_point", "activation_min", "activation_max"):
            if field in attrs:
                attrs[field] = _integer(
                    attrs[field], f"{location}.attrs.{field}", dtype_min, dtype_max
                )
        if "output_zero_point" not in attrs:
            raise _error(
                f"{location}.attrs.output_zero_point", "is required"
            )
        if attrs.get("activation_min", dtype_min) > attrs.get(
            "activation_max", dtype_max
        ):
            raise _error(
                f"{location}.attrs",
                "activation_min must not exceed activation_max",
            )
    elif op_type == "MatMul":
        attrs["output_dtype"] = destination.dtype
        attrs["output_shift"] = _integer(
            attrs.get("output_shift", 0),
            f"{location}.attrs.output_shift",
            0,
            31,
        )
        for field in (
            "block_m",
            "block_n",
            "block_k",
            "block_group_rows",
            "block_group_columns",
        ):
            if field in attrs:
                attrs[field] = _integer(
                    attrs[field],
                    f"{location}.attrs.{field}",
                    1,
                )
        if destination.dtype == "int32" and attrs["output_shift"] != 0:
            raise _error(
                f"{location}.attrs.output_shift",
                "must be zero for an INT32 MatMul output",
            )
    elif op_type == "Mul":
        qmul_fields = {
            "input0_scale",
            "input1_scale",
            "output_scale",
            "input0_zero_point",
            "input1_zero_point",
            "output_zero_point",
        }
        present_qmul_fields = qmul_fields & set(attrs)
        if present_qmul_fields and present_qmul_fields != qmul_fields:
            missing = sorted(qmul_fields - present_qmul_fields)
            raise _error(
                f"{location}.attrs",
                "integer rescaled Mul is missing: " + ", ".join(missing),
            )
        if present_qmul_fields:
            if destination.dtype != source[0].dtype:
                raise _error(
                    f"{location}.outputs[0].dtype",
                    "integer rescaled Mul must preserve the input dtype",
                )
            for field in ("input0_scale", "input1_scale", "output_scale"):
                attrs[field] = _float(
                    attrs[field], f"{location}.attrs.{field}"
                )
                if attrs[field] <= 0.0:
                    raise _error(
                        f"{location}.attrs.{field}", "must be positive"
                    )
            dtype_min, dtype_max = (
                (-128, 127)
                if destination.dtype == "int8"
                else (-32768, 32767)
            )
            for field in (
                "input0_zero_point",
                "input1_zero_point",
                "output_zero_point",
                "activation_min",
                "activation_max",
            ):
                if field in attrs:
                    attrs[field] = _integer(
                        attrs[field],
                        f"{location}.attrs.{field}",
                        dtype_min,
                        dtype_max,
                    )
            if attrs.get("activation_min", dtype_min) > attrs.get(
                "activation_max", dtype_max
            ):
                raise _error(
                    f"{location}.attrs",
                    "activation_min must not exceed activation_max",
                )
        else:
            attrs["output_dtype"] = "int32"
            if destination.dtype != "int32":
                raise _error(
                    f"{location}.outputs[0].dtype",
                    "widening Mul output must use int32",
                )
    elif op_type == "Add":
        if "saturate_enable" in attrs and not isinstance(
            attrs["saturate_enable"], bool
        ):
            raise _error(
                f"{location}.attrs.saturate_enable",
                "must be a boolean",
            )
        qadd_fields = {
            "input0_scale",
            "input1_scale",
            "output_scale",
            "input0_zero_point",
            "input1_zero_point",
            "output_zero_point",
        }
        present_qadd_fields = qadd_fields & set(attrs)
        if present_qadd_fields and present_qadd_fields != qadd_fields:
            missing = sorted(qadd_fields - present_qadd_fields)
            raise _error(
                f"{location}.attrs",
                "integer rescaled Add is missing: " + ", ".join(missing),
            )
        if present_qadd_fields:
            if "saturate_enable" in attrs or "scale" in attrs:
                raise _error(
                    f"{location}.attrs",
                    "integer rescaled Add cannot use scale or saturate_enable",
                )
            for field in ("input0_scale", "input1_scale", "output_scale"):
                attrs[field] = _float(
                    attrs[field], f"{location}.attrs.{field}"
                )
                if attrs[field] <= 0.0:
                    raise _error(
                        f"{location}.attrs.{field}", "must be positive"
                    )
            dtype_min, dtype_max = (
                (-128, 127)
                if destination.dtype == "int8"
                else (-32768, 32767)
            )
            for field in (
                "input0_zero_point",
                "input1_zero_point",
                "output_zero_point",
                "activation_min",
                "activation_max",
            ):
                if field in attrs:
                    attrs[field] = _integer(
                        attrs[field],
                        f"{location}.attrs.{field}",
                        dtype_min,
                        dtype_max,
                    )
            if attrs.get("activation_min", dtype_min) > attrs.get(
                "activation_max", dtype_max
            ):
                raise _error(
                    f"{location}.attrs",
                    "activation_min must not exceed activation_max",
                )
    elif op_type in _ACTIVATION_OPS:
        if "input_scale" not in attrs and source[0].scale is not None:
            attrs["input_scale"] = source[0].scale
        if "output_scale" not in attrs and destination.scale is not None:
            attrs["output_scale"] = destination.scale
        zero_point_fields = {"input_zero_point", "output_zero_point"}
        present_zero_points = zero_point_fields & set(attrs)
        if present_zero_points and present_zero_points != zero_point_fields:
            missing = sorted(zero_point_fields - present_zero_points)
            raise _error(
                f"{location}.attrs",
                "quantized activation is missing: " + ", ".join(missing),
            )
        if present_zero_points and not {
            "input_scale",
            "output_scale",
        }.issubset(attrs):
            raise _error(
                f"{location}.attrs",
                "quantized activation requires input_scale and output_scale",
            )
        if present_zero_points:
            dtype_min, dtype_max = (
                (-128, 127)
                if destination.dtype == "int8"
                else (-32768, 32767)
            )
            for field in sorted(zero_point_fields):
                attrs[field] = _integer(
                    attrs[field],
                    f"{location}.attrs.{field}",
                    dtype_min,
                    dtype_max,
                )
    elif op_type == "Softmax":
        attrs["axis"] = _last_axis(
            attrs.get("axis", -1),
            len(source[0].shape),
            f"{location}.attrs.axis",
        )
        if "input_scale" not in attrs and source[0].scale is not None:
            attrs["input_scale"] = source[0].scale
        if "output_scale" not in attrs and destination.scale is not None:
            attrs["output_scale"] = destination.scale
        zero_point_fields = {"input_zero_point", "output_zero_point"}
        present_zero_points = zero_point_fields & set(attrs)
        if present_zero_points and present_zero_points != zero_point_fields:
            missing = sorted(zero_point_fields - present_zero_points)
            raise _error(
                f"{location}.attrs",
                "quantized Softmax is missing: " + ", ".join(missing),
            )
        if present_zero_points and not {
            "input_scale",
            "output_scale",
        }.issubset(attrs):
            raise _error(
                f"{location}.attrs",
                "quantized Softmax requires input_scale and output_scale",
            )
        if present_zero_points:
            dtype_min, dtype_max = (
                (-128, 127)
                if destination.dtype == "int8"
                else (-32768, 32767)
            )
            for field in sorted(zero_point_fields):
                attrs[field] = _integer(
                    attrs[field],
                    f"{location}.attrs.{field}",
                    dtype_min,
                    dtype_max,
                )
    elif op_type in _NORMALIZATION_OPS:
        if "axis" in attrs and "axes" in attrs:
            raise _error(
                f"{location}.attrs",
                "axis and axes cannot both be present",
            )
        attrs["axis"] = _last_axis(
            attrs.pop("axes", attrs.pop("axis", -1)),
            len(source[0].shape),
            f"{location}.attrs.axes",
        )
        if op_type == "LayerNorm":
            for field in ("center", "scale"):
                value = attrs.pop(field, True)
                if value is not True:
                    raise _error(
                        f"{location}.attrs.{field}",
                        "must be true for the NPU LayerNorm operation",
                    )
        if "input_scale" not in attrs and source[0].scale is not None:
            attrs["input_scale"] = source[0].scale
        if "gamma_scale" not in attrs and source[1].scale is not None:
            attrs["gamma_scale"] = source[1].scale
        if (
            op_type == "LayerNorm"
            and "beta_scale" not in attrs
            and source[2].scale is not None
        ):
            attrs["beta_scale"] = source[2].scale
        if "output_scale" not in attrs and destination.scale is not None:
            attrs["output_scale"] = destination.scale
        zero_point_fields = {
            "input_zero_point",
            "gamma_zero_point",
            "output_zero_point",
        }
        if op_type == "LayerNorm":
            zero_point_fields.add("beta_zero_point")
        present_zero_points = zero_point_fields & set(attrs)
        if present_zero_points and present_zero_points != zero_point_fields:
            missing = sorted(zero_point_fields - present_zero_points)
            raise _error(
                f"{location}.attrs",
                "quantized normalization is missing: " + ", ".join(missing),
            )
        required_scales = {"input_scale", "gamma_scale", "output_scale"}
        if op_type == "LayerNorm":
            required_scales.add("beta_scale")
        if present_zero_points and not required_scales.issubset(attrs):
            missing = sorted(required_scales - set(attrs))
            raise _error(
                f"{location}.attrs",
                "quantized normalization is missing: " + ", ".join(missing),
            )
        if present_zero_points:
            dtype_min, dtype_max = (
                (-128, 127)
                if destination.dtype == "int8"
                else (-32768, 32767)
            )
            for field in sorted(zero_point_fields):
                attrs[field] = _integer(
                    attrs[field],
                    f"{location}.attrs.{field}",
                    dtype_min,
                    dtype_max,
                )
    elif op_type == "ReLU":
        if "scale" not in attrs and source[0].scale is not None:
            attrs["scale"] = source[0].scale
    for field in (
        "scale",
        "input_scale",
        "gamma_scale",
        "beta_scale",
        "output_scale",
        "clip_min",
        "clip_max",
    ):
        if field in attrs:
            attrs[field] = _float(
                attrs[field],
                f"{location}.attrs.{field}",
            )
    for field in (
        "scale",
        "input_scale",
        "gamma_scale",
        "beta_scale",
        "output_scale",
    ):
        if field in attrs and attrs[field] <= 0.0:
            raise _error(f"{location}.attrs.{field}", "must be positive")
    if op_type in _ACTIVATION_OPS:
        if "input_zero_point" not in attrs:
            for field in ("input_scale", "output_scale"):
                value = attrs.get(field, 1.0)
                try:
                    npu_assembler.power2_exponent(
                        value,
                        f"{location}.attrs.{field}",
                    )
                except npu_assembler.CompileError as error:
                    raise _error(
                        f"{location}.attrs.{field}",
                        "must equal 2^e with e in -8..7",
                    ) from error
        clip_pair = (
            attrs.get("clip_min", -16.0),
            attrs.get("clip_max", 16.0),
        )
        if (
            "input_zero_point" not in attrs
            and clip_pair not in npu_assembler.CLIP_PROFILES
        ):
            raise _error(
                f"{location}.attrs",
                "activation clip must be ±16, ±8, ±4, or ±2",
            )
        if (
            not math.isfinite(clip_pair[0])
            or not math.isfinite(clip_pair[1])
            or clip_pair[0] >= clip_pair[1]
        ):
            raise _error(
                f"{location}.attrs",
                "activation clip bounds must be finite and increasing",
            )
    if op_type == "Softmax":
        if "input_zero_point" not in attrs:
            for field in ("input_scale", "output_scale"):
                value = attrs.get(field, 1.0)
                try:
                    npu_assembler.power2_exponent(
                        value,
                        f"{location}.attrs.{field}",
                    )
                except npu_assembler.CompileError as error:
                    raise _error(
                        f"{location}.attrs.{field}",
                        "must equal 2^e with e in -8..7",
                    ) from error
    if op_type in _NORMALIZATION_OPS:
        epsilon = _float(
            attrs.get("epsilon", 1.0e-5),
            f"{location}.attrs.epsilon",
        )
        if not math.isfinite(epsilon) or epsilon <= 0.0:
            raise _error(
                f"{location}.attrs.epsilon",
                "must be positive and finite",
            )
        attrs["epsilon"] = epsilon
        if "input_zero_point" not in attrs:
            try:
                npu_assembler.epsilon_profile(
                    epsilon,
                    f"{location}.attrs.epsilon",
                )
            except npu_assembler.CompileError as error:
                raise _error(
                    f"{location}.attrs.epsilon",
                    "must be 1e-5, 1e-6, 1e-3, or 1e-4",
                ) from error
            scale_fields = ["input_scale", "gamma_scale", "output_scale"]
            if op_type == "LayerNorm":
                scale_fields.append("beta_scale")
            for field in scale_fields:
                value = attrs.get(field, 1.0)
                try:
                    npu_assembler.power2_exponent(
                        value,
                        f"{location}.attrs.{field}",
                    )
                except npu_assembler.CompileError as error:
                    raise _error(
                        f"{location}.attrs.{field}",
                        "must equal 2^e with e in -8..7",
                    ) from error
    return attrs


def _validate_node(
    op_type: str,
    source: Sequence[RelaxTensorSpec],
    destination: RelaxTensorSpec,
    constants: set[str],
    location: str,
) -> None:
    expected_inputs = {
        "MatMul": 2,
        "Add": 2,
        "Mul": 2,
        "ReLU": 1,
        "Softmax": 1,
        "GELU": 1,
        "SiLU": 1,
        "Tanh": 1,
        "Sigmoid": 1,
        "LayerNorm": 3,
        "RMSNorm": 2,
        "Requantize": 1,
        "FP32Requantize": 1,
        "FP32ReduceMac": 2,
        "ShortConvStateUpdate": 2,
        "Gather": 2,
        "ArgMax": 1,
    }[op_type]
    if len(source) != expected_inputs:
        raise _error(
            f"{location}.inputs",
            f"{op_type} requires {expected_inputs} inputs",
        )

    if op_type == "Gather":
        table, indices = source
        if table.name not in constants:
            raise _error(
                f"{location}.inputs[0]",
                "Gather table must be a serialized constant",
            )
        if len(table.shape) != 2:
            raise _error(
                f"{location}.inputs[0]",
                "fixed-record Gather table must be rank 2",
            )
        if table.dtype not in SUPPORTED_DATA_DTYPES:
            raise _error(
                f"{location}.inputs[0]",
                "Gather table must use int4, int8 or int16",
            )
        if indices.dtype != "int32" or len(indices.shape) != 1:
            raise _error(
                f"{location}.inputs[1]",
                "Gather indices must be a rank-1 int32 tensor",
            )
        if _product(indices.shape) > 256:
            raise _error(
                f"{location}.inputs[1]",
                "one Gather call supports at most 256 indices",
            )
        block_bytes = (
            table.shape[1]
            * {"int4": 4, "int8": 8, "int16": 16}[table.dtype]
            + 7
        ) // 8
        if block_bytes > 4096:
            raise _error(
                f"{location}.inputs[0]",
                "one Gather record must not exceed 4096 bytes",
            )
        expected_shape = (*indices.shape, table.shape[1])
        if destination.shape != expected_shape or destination.dtype != table.dtype:
            raise _error(
                f"{location}.outputs[0]",
                f"must use shape {list(expected_shape)} and dtype {table.dtype}",
            )
        return

    if op_type == "ArgMax":
        source_tensor = source[0]
        if source_tensor.dtype not in ("int8", "int16", "int32"):
            raise _error(
                f"{location}.inputs[0]",
                "ArgMax input requires int8, int16 or int32",
            )
        rows = _product(source_tensor.shape[:-1]) if source_tensor.shape[:-1] else 1
        if source_tensor.shape[-1] > 256 and rows != 1:
            raise _error(
                location,
                "sliced ArgMax supports exactly one row",
            )
        if destination.dtype != "int32" or _product(destination.shape) != rows:
            raise _error(
                f"{location}.outputs[0]",
                f"must contain {rows} int32 index value(s)",
            )
        return

    if op_type in ("Requantize", "FP32Requantize"):
        if source[0].dtype != "int32":
            raise _error(
                location,
                f"{op_type} input must use an int32 raw binary32 container"
                if op_type == "FP32Requantize"
                else "Requantize input must use int32",
            )
        if destination.dtype not in SUPPORTED_DATA_DTYPES:
            raise _error(
                location,
                "Requantize output must use int4, int8 or int16",
            )
        if destination.shape != source[0].shape:
            raise _error(
                f"{location}.outputs[0].shape",
                "must preserve the input shape",
            )
        return

    if op_type == "FP32ReduceMac":
        partials, scales = source
        if partials.dtype != "int32" or scales.dtype != "int32":
            raise _error(
                location,
                "FP32ReduceMac inputs must use int32 containers",
            )
        if partials.shape != scales.shape or len(partials.shape) != 3:
            raise _error(
                location,
                "FP32ReduceMac inputs must share [tiles, rows, width] shape",
            )
        tiles, rows, width = partials.shape
        if rows > 32 or width > 256 or width % 4:
            raise _error(
                location,
                "FP32ReduceMac requires rows<=32 and aligned width<=256",
            )
        if destination.dtype != "int32" or destination.shape != (tiles, width):
            raise _error(
                f"{location}.outputs[0]",
                f"must use shape {[tiles, width]} and dtype int32",
            )
        return

    if op_type == "ShortConvStateUpdate":
        state, new_values = source
        if state.dtype != "int32" or new_values.dtype != "int32":
            raise _error(location, "ShortConv state tensors must use int32")
        if len(state.shape) != 3 or state.shape[1] != 3:
            raise _error(
                location,
                "ShortConv state must use [tiles, 3, width] layout",
            )
        expected_new = (state.shape[0], state.shape[2])
        if new_values.shape != expected_new:
            raise _error(
                f"{location}.inputs[1]",
                f"must use shape {list(expected_new)}",
            )
        if state.shape[2] > 256 or state.shape[2] % 4:
            raise _error(
                location,
                "ShortConv state width must be aligned and no greater than 256",
            )
        if destination.dtype != "int32" or destination.shape != state.shape:
            raise _error(
                f"{location}.outputs[0]",
                "must preserve the state shape and int32 dtype",
            )
        return

    if op_type == "MatMul":
        left, right = source
        if (
            len(left.shape) < 2
            or len(left.shape) > npu_model_compiler.MAX_RANK
            or len(right.shape) != 2
        ):
            raise _error(
                location,
                "MatMul requires a rank-2..5 left tensor and rank-2 Matrix B",
            )
        if left.shape[-1] != right.shape[0]:
            raise _error(location, "MatMul K dimensions do not match")
        same_integer_type = left.dtype == right.dtype and left.dtype in ("int8", "int16")
        w4a8 = left.dtype == "int8" and right.dtype == "int4"
        if not (same_integer_type or w4a8):
            raise _error(
                location,
                "MatMul activations must use int8 or int16; supported pairs are "
                "int8/int4, int8/int8 and int16/int16",
            )
        if right.name not in constants:
            raise _error(
                f"{location}.inputs[1]",
                "Matrix B must be a serialized constant",
            )
        expected_shape = (*left.shape[:-1], right.shape[1])
        if destination.shape != expected_shape:
            raise _error(
                f"{location}.outputs[0].shape",
                f"must be {list(expected_shape)}",
            )
        if destination.dtype not in (left.dtype, "int32"):
            raise _error(
                f"{location}.outputs[0].dtype",
                f"must be {left.dtype} or int32",
            )
        return

    if op_type in ("Add", "Mul"):
        left, right = source
        if left.dtype != right.dtype or left.dtype not in SUPPORTED_VECTOR_DTYPES:
            raise _error(
                location,
                f"{op_type} inputs must share the int8 or int16 dtype",
            )
        expected_shape = _broadcast_shape(left, right, location)
        if destination.shape != expected_shape:
            raise _error(
                f"{location}.outputs[0].shape",
                f"must be {list(expected_shape)}",
            )
        expected_dtypes = (
            ("int32", left.dtype) if op_type == "Mul" else (left.dtype,)
        )
        if destination.dtype not in expected_dtypes:
            raise _error(
                f"{location}.outputs[0].dtype",
                f"{op_type} output must use " + " or ".join(expected_dtypes),
            )
        return

    source_spec = source[0]
    if source_spec.dtype not in SUPPORTED_VECTOR_DTYPES:
        raise _error(location, f"{op_type} input must use int8 or int16")
    if op_type in _NORMALIZATION_OPS:
        gamma = source[1]
        if gamma.name not in constants:
            raise _error(
                f"{location}.inputs[1]",
                "normalization gamma must be a serialized constant",
            )
        if gamma.shape != (source_spec.shape[-1],):
            raise _error(
                f"{location}.inputs[1]",
                "gamma must have the final-axis shape",
            )
        if gamma.dtype != source_spec.dtype:
            raise _error(
                f"{location}.inputs[1]",
                "gamma dtype must match the input dtype",
            )
        if op_type == "LayerNorm":
            beta = source[2]
            if beta.name not in constants:
                raise _error(
                    f"{location}.inputs[2]",
                    "LayerNorm beta must be a serialized constant",
                )
            if beta.shape != (source_spec.shape[-1],):
                raise _error(
                    f"{location}.inputs[2]",
                    "beta must have the final-axis shape",
                )
            if beta.dtype != source_spec.dtype:
                raise _error(
                    f"{location}.inputs[2]",
                    "beta dtype must match the input dtype",
                )
    if (
        destination.shape != source_spec.shape
        or destination.dtype != source_spec.dtype
    ):
        raise _error(
            f"{location}.outputs[0]",
            f"{op_type} output must preserve input shape and dtype",
        )


def relax_function_to_model_document(
    description: Mapping[str, Any],
    *,
    source_name: str = "tvm_relax.json",
) -> dict[str, Any]:
    """Convert one serialized Relax external function to model schema v1.

    The accepted description is composed only of JSON-compatible values:

    * ``attrs.Codegen`` is ``"transformer_npu"`` and ``global_symbol`` names
      the external function.
    * ``inputs`` and ``constants`` contain static tensor records.
    * ``tensors`` may declare intermediate tensors referenced by name.
    * ``nodes`` contain ``name``, ``composite`` or ``op``, tensor names, and
      output tensor records.  Composite names use ``transformer_npu.*``.
      ``transformer_npu.mul`` denotes widening INT8/INT16 multiplication with
      an INT32 result. ``transformer_npu.qmul`` denotes same-dtype quantized
      multiplication with explicit input and output quantization parameters.
      The supported calls cover Matrix, Vector, Complex and DMA operations:
      MatMul, Add, Mul, ReLU, Sigmoid, Tanh, GELU, SiLU, Softmax,
      LayerNorm, RMSNorm and fixed-record Gather/Take.
    * ``outputs`` names the function result tensors.
    """

    root = _object(description, "document")
    version = _integer(
        root.get("schema_version"),
        "schema_version",
        RELAX_DESCRIPTION_VERSION,
    )
    if version != RELAX_DESCRIPTION_VERSION:
        raise _error("schema_version", f"unsupported version {version}")
    function_attrs = _object(root.get("attrs", {}), "attrs")
    codegen = root.get(
        "codegen",
        function_attrs.get("Codegen", function_attrs.get("codegen")),
    )
    if codegen != CODEGEN_NAME:
        raise _error(
            "attrs.Codegen",
            f"must be {CODEGEN_NAME!r}",
        )
    global_symbol = _name(
        root.get(
            "global_symbol",
            function_attrs.get(
                "global_symbol",
                root.get("name"),
            ),
        ),
        "global_symbol",
    )

    inputs_raw = _records(root.get("inputs"), "inputs")
    constants_raw = _records(root.get("constants"), "constants")
    declared_raw = _records(root.get("tensors"), "tensors")
    if not inputs_raw:
        raise _error("inputs", "at least one input is required")

    specs: dict[str, RelaxTensorSpec] = {}
    input_specs: list[RelaxTensorSpec] = []
    constant_specs: list[RelaxTensorSpec] = []

    def register(
        spec: RelaxTensorSpec,
        location: str,
        *,
        permit_identical: bool = False,
    ) -> None:
        previous = specs.get(spec.name)
        if previous is not None:
            if permit_identical and previous == spec:
                return
            raise _error(location, f"duplicate tensor {spec.name!r}")
        specs[spec.name] = spec

    for index, record in enumerate(inputs_raw):
        spec = _tensor_spec(record, f"inputs[{index}]")
        if spec.dtype not in SUPPORTED_VALUE_DTYPES:
            raise _error(
                f"inputs[{index}].dtype",
                "external inputs must use int4, int8, int16 or int32",
            )
        register(spec, f"inputs[{index}].name")
        input_specs.append(spec)
    for index, record in enumerate(constants_raw):
        location = f"constants[{index}]"
        spec = _tensor_spec(record, location)
        if spec.dtype not in SUPPORTED_VALUE_DTYPES:
            raise _error(
                f"{location}.dtype",
                "constants must use int4, int8, int16 or int32",
            )
        if "data" not in record:
            raise _error(f"{location}.data", "is required")
        if not isinstance(record["data"], list):
            raise _error(f"{location}.data", "must be a JSON array")
        register(spec, f"{location}.name")
        constant_specs.append(spec)
    for index, record in enumerate(declared_raw):
        spec = _tensor_spec(record, f"tensors[{index}]")
        register(spec, f"tensors[{index}].name")

    raw_nodes_value = root.get("nodes", root.get("operators"))
    raw_nodes = _array(raw_nodes_value, "nodes")
    if not raw_nodes:
        raise _error("nodes", "at least one node is required")
    nodes = [
        _object(item, f"nodes[{index}]")
        for index, item in enumerate(raw_nodes)
    ]

    node_outputs: list[tuple[RelaxTensorSpec, ...]] = []
    producer: dict[str, str] = {}
    node_names: set[str] = set()
    for index, record in enumerate(nodes):
        location = f"nodes[{index}]"
        node_name = _name(record.get("name"), f"{location}.name")
        if node_name in node_names:
            raise _error(f"{location}.name", f"duplicate node {node_name!r}")
        node_names.add(node_name)
        outputs = _node_outputs(record, location, specs)
        for output in outputs:
            if output.name in producer or output.name in {
                item.name for item in input_specs + constant_specs
            }:
                raise _error(
                    f"{location}.outputs",
                    f"tensor {output.name!r} has more than one producer",
                )
            register(
                output,
                f"{location}.outputs",
                permit_identical=output.name in specs,
            )
            producer[output.name] = node_name
        node_outputs.append(outputs)

    constant_names = {item.name for item in constant_specs}
    generated_constants: list[dict[str, Any]] = []
    operators: list[dict[str, Any]] = []
    composites: list[str] = []
    for index, (record, outputs) in enumerate(zip(nodes, node_outputs)):
        location = f"nodes[{index}]"
        node_name = _name(record.get("name"), f"{location}.name")
        op_type, composite = _node_op(record, location)
        raw_inputs = _array(record.get("inputs"), f"{location}.inputs")
        input_names = tuple(
            _name(item, f"{location}.inputs[{input_index}]")
            for input_index, item in enumerate(raw_inputs)
        )
        missing = [name for name in input_names if name not in specs]
        if missing:
            raise _error(
                f"{location}.inputs",
                "unknown tensor(s): " + ", ".join(missing),
            )
        if len(outputs) != 1:
            raise _error(
                f"{location}.outputs",
                f"{op_type} currently requires one output",
            )
        source_specs = [specs[name] for name in input_names]
        destination = outputs[0]
        _validate_node(
            op_type,
            source_specs,
            destination,
            constant_names,
            location,
        )
        attributes = _node_attributes(
            record,
            op_type,
            source_specs,
            destination,
            location,
        )
        if op_type == "Add" and "input0_scale" in attributes:
            parameter_name = f"__qadd_params_{len(generated_constants)}"
            while parameter_name in specs or parameter_name in constant_names:
                parameter_name += "_"
            try:
                parameters = integer_requant.prepare_qadd_parameters(
                    attributes["input0_scale"],
                    attributes["input0_zero_point"],
                    attributes["input1_scale"],
                    attributes["input1_zero_point"],
                    attributes["output_scale"],
                    attributes["output_zero_point"],
                    destination.dtype,
                    activation_min=attributes.get("activation_min"),
                    activation_max=attributes.get("activation_max"),
                )
            except integer_requant.IntegerRequantError as error:
                raise _error(f"{location}.attrs", str(error)) from error
            generated_constants.append(
                {
                    "name": parameter_name,
                    "shape": [16],
                    "dtype": "int32",
                    "data": list(parameters.words()),
                }
            )
            constant_names.add(parameter_name)
            attributes["quant_params"] = parameter_name
        elif op_type == "Mul" and "input0_scale" in attributes:
            parameter_name = f"__qmul_params_{len(generated_constants)}"
            while parameter_name in specs or parameter_name in constant_names:
                parameter_name += "_"
            try:
                parameters = integer_requant.prepare_qmul_parameters(
                    attributes["input0_scale"],
                    attributes["input0_zero_point"],
                    attributes["input1_scale"],
                    attributes["input1_zero_point"],
                    attributes["output_scale"],
                    attributes["output_zero_point"],
                    destination.dtype,
                    activation_min=attributes.get("activation_min"),
                    activation_max=attributes.get("activation_max"),
                )
            except integer_requant.IntegerRequantError as error:
                raise _error(f"{location}.attrs", str(error)) from error
            generated_constants.append(
                {
                    "name": parameter_name,
                    "shape": [16],
                    "dtype": "int32",
                    "data": list(parameters.words()),
                }
            )
            constant_names.add(parameter_name)
            attributes["quant_params"] = parameter_name
        elif op_type == "Requantize":
            parameter_name = f"__qrequant_params_{len(generated_constants)}"
            while parameter_name in specs or parameter_name in constant_names:
                parameter_name += "_"
            try:
                parameters = integer_requant.prepare_qrequant_parameters(
                    attributes["accumulator_scale"],
                    attributes["output_scale"],
                    attributes["output_zero_point"],
                    destination.dtype,
                    activation_min=attributes.get("activation_min"),
                    activation_max=attributes.get("activation_max"),
                )
            except integer_requant.IntegerRequantError as error:
                raise _error(f"{location}.attrs", str(error)) from error
            generated_constants.append(
                {
                    "name": parameter_name,
                    "shape": [16],
                    "dtype": "int32",
                    "data": list(parameters.words()),
                }
            )
            constant_names.add(parameter_name)
            attributes["quant_params"] = parameter_name
        elif op_type == "FP32Requantize":
            parameter_name = f"__qfp32_requant_params_{len(generated_constants)}"
            while parameter_name in specs or parameter_name in constant_names:
                parameter_name += "_"
            try:
                parameters = integer_requant.prepare_qfp32_requant_parameters(
                    attributes["output_scale"],
                    attributes["output_zero_point"],
                    destination.dtype,
                    activation_min=attributes.get("activation_min"),
                    activation_max=attributes.get("activation_max"),
                )
            except integer_requant.IntegerRequantError as error:
                raise _error(f"{location}.attrs", str(error)) from error
            generated_constants.append(
                {
                    "name": parameter_name,
                    "shape": [16],
                    "dtype": "int32",
                    "data": list(parameters.words()),
                }
            )
            constant_names.add(parameter_name)
            attributes["quant_params"] = parameter_name
        elif op_type in _ACTIVATION_OPS and "input_zero_point" in attributes:
            parameter_name = f"__qact_params_{len(generated_constants)}"
            while parameter_name in specs or parameter_name in constant_names:
                parameter_name += "_"
            try:
                parameters = integer_requant.prepare_qactivation_parameters(
                    attributes["input_scale"],
                    attributes["input_zero_point"],
                    attributes["output_scale"],
                    attributes["output_zero_point"],
                    destination.dtype,
                    clip_min=attributes.get("clip_min", -16.0),
                    clip_max=attributes.get("clip_max", 16.0),
                )
            except integer_requant.IntegerRequantError as error:
                raise _error(f"{location}.attrs", str(error)) from error
            generated_constants.append(
                {
                    "name": parameter_name,
                    "shape": [16],
                    "dtype": "int32",
                    "data": list(parameters.words()),
                }
            )
            constant_names.add(parameter_name)
            attributes["quant_params"] = parameter_name
        elif op_type == "Softmax" and "input_zero_point" in attributes:
            parameter_name = f"__qsoftmax_params_{len(generated_constants)}"
            while parameter_name in specs or parameter_name in constant_names:
                parameter_name += "_"
            try:
                parameters = integer_requant.prepare_qsoftmax_parameters(
                    attributes["input_scale"],
                    attributes["input_zero_point"],
                    attributes["output_scale"],
                    attributes["output_zero_point"],
                    destination.dtype,
                )
            except integer_requant.IntegerRequantError as error:
                raise _error(f"{location}.attrs", str(error)) from error
            generated_constants.append(
                {
                    "name": parameter_name,
                    "shape": [16],
                    "dtype": "int32",
                    "data": list(parameters.words()),
                }
            )
            constant_names.add(parameter_name)
            attributes["quant_params"] = parameter_name
        elif op_type in _NORMALIZATION_OPS and "input_zero_point" in attributes:
            parameter_name = f"__qnorm_params_{len(generated_constants)}"
            while parameter_name in specs or parameter_name in constant_names:
                parameter_name += "_"
            try:
                parameters = integer_requant.prepare_qnorm_parameters(
                    attributes["input_scale"],
                    attributes["input_zero_point"],
                    attributes["gamma_scale"],
                    attributes["gamma_zero_point"],
                    attributes["output_scale"],
                    attributes["output_zero_point"],
                    destination.dtype,
                    epsilon=attributes["epsilon"],
                    beta_scale=(
                        attributes["beta_scale"]
                        if op_type == "LayerNorm"
                        else None
                    ),
                    beta_zero_point=attributes.get("beta_zero_point", 0),
                )
            except integer_requant.IntegerRequantError as error:
                raise _error(f"{location}.attrs", str(error)) from error
            generated_constants.append(
                {
                    "name": parameter_name,
                    "shape": [16],
                    "dtype": "int32",
                    "data": list(parameters.words()),
                }
            )
            constant_names.add(parameter_name)
            attributes["quant_params"] = parameter_name
        operators.append(
            {
                "name": node_name,
                "type": op_type,
                "inputs": list(input_names),
                "outputs": [destination.name],
                "attributes": attributes,
            }
        )
        composites.append(composite)

    raw_function_outputs = _array(root.get("outputs"), "outputs")
    if not raw_function_outputs:
        raise _error("outputs", "at least one function output is required")
    function_outputs: list[str] = []
    for index, raw in enumerate(raw_function_outputs):
        location = f"outputs[{index}]"
        if isinstance(raw, dict):
            spec = _tensor_spec(raw, location)
            if spec.name not in specs or specs[spec.name] != spec:
                raise _error(location, "does not match a graph tensor")
            name = spec.name
        else:
            name = _name(raw, location)
            if name not in specs:
                raise _error(location, f"unknown tensor {name!r}")
        function_outputs.append(name)

    initial_names = {item.name for item in input_specs + constant_specs}

    def compiler_declaration(spec: RelaxTensorSpec) -> dict[str, Any]:
        declaration = spec.declaration()
        if len(spec.shape) > 2:
            declaration["shape"] = [
                _product(spec.shape[:-1]),
                spec.shape[-1],
            ]
        return declaration

    tensor_declarations = [
        compiler_declaration(spec)
        for name, spec in specs.items()
        if name not in initial_names
    ]
    constants = []
    constant_record_by_name = {
        _name(record.get("name"), f"constants[{index}].name"): record
        for index, record in enumerate(constants_raw)
    }
    for spec in constant_specs:
        declaration = compiler_declaration(spec)
        declaration["data"] = constant_record_by_name[spec.name]["data"]
        constants.append(declaration)
    constants.extend(generated_constants)

    document = {
        "schema_version": npu_model_compiler.MODEL_SCHEMA_VERSION,
        "model": {
            "name": global_symbol,
            "source_format": "tvm_relax",
        },
        "frontend": {
            "source_format": "tvm_relax",
            "source_file": source_name,
            "codegen": CODEGEN_NAME,
            "global_symbol": global_symbol,
            "composites": composites,
        },
        "inputs": [compiler_declaration(item) for item in input_specs],
        "constants": constants,
        "tensors": tensor_declarations,
        "operators": operators,
        "outputs": function_outputs,
    }
    try:
        npu_model_compiler.parse_model_document(document)
    except npu_model_compiler.ModelCompileError as error:
        raise _error("model", str(error)) from error
    return document


def compile_relax_function(
    description: Mapping[str, Any],
    target: npu_model_compiler.TargetConfig | None = None,
    *,
    source_name: str = "tvm_relax.json",
) -> npu_model_compiler.CompilationResult:
    """Convert and compile one serialized Relax external function."""

    document = relax_function_to_model_document(
        description,
        source_name=source_name,
    )
    result = npu_model_compiler.compile_model_document(
        document,
        target or npu_model_compiler.TargetConfig(),
        source_name=source_name,
    )
    result.runtime["frontend"] = dict(document["frontend"])
    return result


def target_from_codegen_options(
    options: Mapping[str, Any] | None,
) -> npu_model_compiler.TargetConfig:
    """Build and validate an NPU target from TVM RunCodegen options."""

    raw = {} if options is None else dict(_object(options, "options"))
    defaults = npu_model_compiler.TargetConfig()
    field_names = {
        field.name
        for field in dataclasses.fields(defaults)
        if field.init
    }
    allowed = field_names | set(_TARGET_OPTION_ALIASES)
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise _error(
            "options",
            "unsupported option(s): " + ", ".join(unknown),
        )

    values = {
        field.name: getattr(defaults, field.name)
        for field in dataclasses.fields(defaults)
        if field.init
    }
    explicit: dict[str, tuple[str, int]] = {}
    for option_name, raw_value in raw.items():
        field_name = _TARGET_OPTION_ALIASES.get(option_name, option_name)
        if field_name == "direct_array_enable":
            if isinstance(raw_value, bool):
                value = int(raw_value)
            else:
                value = _integer(
                    raw_value, f"options.{option_name}", 0, 1
                )
        else:
            value = _integer(raw_value, f"options.{option_name}", 0)
        previous = explicit.get(field_name)
        if previous is not None and previous[1] != value:
            raise _error(
                f"options.{option_name}",
                f"conflicts with options.{previous[0]}",
            )
        explicit[field_name] = (option_name, value)
        values[field_name] = (
            bool(value)
            if field_name == "direct_array_enable"
            else value
        )

    target = npu_model_compiler.TargetConfig(**values)
    try:
        npu_model_compiler.validate_target(target)
    except npu_model_compiler.ModelCompileError as error:
        raise _error("options", str(error)) from error
    return target


def _runtime_binding_rows(
    bindings: Sequence[Mapping[str, Any]],
) -> str:
    rows: list[str] = []
    for binding in bindings:
        shape = [int(item) for item in binding["shape"]]
        padded_shape = shape + [0] * (
            npu_model_compiler.MAX_RANK - len(shape)
        )
        rows.append(
            "    {"
            + f"{model_artifacts.c_string(str(binding['name']))}, "
            + f"{int(binding['base_select'])}u, "
            + f"{npu_assembler.DTYPE_CODES[str(binding['dtype'])]}u, "
            + f"{len(shape)}u, 0u, "
            + f"UINT32_C(0x{int(binding['region_offset']):x}), "
            + f"{int(binding['bytes'])}u, "
            + "{"
            + ", ".join(f"{dimension}u" for dimension in padded_shape)
            + "}},"
        )
    return "\n".join(rows) if rows else "    {0},"


def _runtime_direct_panel_rows(
    panels: Sequence[Mapping[str, Any]],
) -> str:
    rows: list[str] = []
    for panel in panels:
        rows.append(
            "    {"
            + f"{int(panel['m'])}u, {int(panel['n'])}u, {int(panel['k'])}u, "
            + f"{npu_assembler.DTYPE_CODES[str(panel['dtype'])]}u, "
            + f"{int(panel['source_base_select'])}u, "
            + f"{int(panel['destination_base_select'])}u, "
            + f"{int(panel['packed_a_base_select'])}u, "
            + f"{int(panel['packed_c_base_select'])}u, "
            + f"{npu_assembler.DTYPE_CODES[str(panel['output_dtype'])]}u, "
            + f"{int(bool(panel.get('compact_a', False)))}u, "
            + f"{int(bool(panel.get('b_int4', False)))}u, "
            + f"UINT32_C(0x{int(panel['source_region_offset']):x}), "
            + f"{int(panel['source_bytes'])}u, "
            + f"UINT32_C(0x{int(panel['destination_region_offset']):x}), "
            + f"{int(panel['destination_bytes'])}u, "
            + f"UINT32_C(0x{int(panel['packed_a_region_offset']):x}), "
            + f"{int(panel['packed_a_bytes'])}u, "
            + f"UINT32_C(0x{int(panel['packed_c_region_offset']):x}), "
            + f"{int(panel['packed_c_bytes'])}u}},"
        )
    return (
        "\n".join(rows)
        if rows
        else (
            "    {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, "
            "0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u},"
        )
    )


def _runtime_batch_rows(result: npu_model_compiler.CompilationResult) -> str:
    rows: list[str] = []
    command_offset = 0
    command_id_offset = 0
    batches = result.runtime["batches"]
    execution = result.runtime["batch_execution"]
    if len(batches) != len(execution):
        raise RelaxBackendError(
            "runtime batch and execution metadata counts disagree"
        )
    for batch, metadata in zip(batches, execution):
        count = len(batch)
        rows.append(
            "    {"
            + f"{command_offset}u, {count}u, {command_id_offset}u, "
            + f"{int(bool(metadata.get('host_sync_before', False)))}u, "
            + f"{int(bool(metadata.get('host_sync_after', True)))}u, "
            + f"{int(bool(metadata.get('contains_event_rearm', False)))}u, "
            + "0u},"
        )
        command_offset += count
        command_id_offset += count
    command_count = len(result.command_image) // 16
    if command_offset != command_count:
        raise RelaxBackendError(
            "runtime batches do not cover the generated instruction array"
        )
    return "\n".join(rows) if rows else "    {0},"


def _runtime_view_source(
    stem: str,
    result: npu_model_compiler.CompilationResult,
    entry_symbol: str,
    *,
    include_dlpack: bool = True,
    embed_weights: bool = True,
) -> bytes:
    package_symbol = model_artifacts.c_identifier(
        model_artifacts.c_package_stem(stem)
    )
    view_symbol = model_artifacts.c_identifier(f"{stem}_runtime_view")
    input_symbol = model_artifacts.c_identifier(f"{stem}_runtime_inputs")
    output_symbol = model_artifacts.c_identifier(f"{stem}_runtime_outputs")
    direct_symbol = model_artifacts.c_identifier(f"{stem}_runtime_direct_panels")
    batch_symbol = model_artifacts.c_identifier(f"{stem}_runtime_batches")
    regions = [0] * 6
    for region in result.runtime["ddr_regions"].values():
        regions[int(region["selector"])] = int(region["bytes"])
    region_row = ", ".join(f"{value}u" for value in regions)
    input_count = len(result.runtime["inputs"])
    output_count = len(result.runtime["outputs"])
    direct_panels = list(result.runtime.get("direct_panels", []))
    direct_panel_count = len(direct_panels)
    batch_count = len(result.runtime["batches"])
    command_count = len(result.command_image) // 16
    command_id_count = sum(
        len(batch) for batch in result.runtime["batches"]
    )
    dlpack_include = (
        "#include <dlpack/dlpack.h>\n"
        if include_dlpack
        else ""
    )
    weights_expression = (
        f"{package_symbol}_weights"
        if embed_weights
        else "(const uint8_t *)0"
    )
    content = f"""
{dlpack_include}\
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define NPU_TVM_EXTERN_C extern "C"
#define NPU_TVM_STATIC_ASSERT(condition, message) \\
    static_assert(condition, message)
#else
#define NPU_TVM_EXTERN_C
#define NPU_TVM_STATIC_ASSERT(condition, message) \\
    _Static_assert(condition, message)
#endif

#ifndef NPU_TVM_RUNTIME_ABI_TYPES
#define NPU_TVM_RUNTIME_ABI_TYPES
#define NPU_TVM_RUNTIME_ABI_VERSION 2u
#define NPU_TVM_RUNTIME_MAX_RANK 5u
#define NPU_TVM_RUNTIME_REGION_COUNT 6u

typedef struct {{
    const char *name;
    uint8_t base_select;
    uint8_t dtype;
    uint8_t rank;
    uint8_t reserved;
    uint32_t region_offset;
    uint32_t bytes;
    uint32_t shape[NPU_TVM_RUNTIME_MAX_RANK];
}} npu_tvm_runtime_binding_t;

typedef struct {{
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint8_t dtype;
    uint8_t source_base_select;
    uint8_t destination_base_select;
    uint8_t packed_a_base_select;
    uint8_t packed_c_base_select;
    uint8_t output_dtype;
    uint8_t compact_a;
    uint8_t b_int4;
    uint32_t source_region_offset;
    uint32_t source_bytes;
    uint32_t destination_region_offset;
    uint32_t destination_bytes;
    uint32_t packed_a_region_offset;
    uint32_t packed_a_bytes;
    uint32_t packed_c_region_offset;
    uint32_t packed_c_bytes;
}} npu_tvm_runtime_direct_panel_t;

typedef struct {{
    uint32_t command_offset;
    uint32_t command_count;
    uint32_t command_id_offset;
    uint8_t host_sync_before;
    uint8_t host_sync_after;
    uint8_t contains_event_rearm;
    uint8_t reserved;
}} npu_tvm_runtime_batch_t;

typedef struct {{
    uint32_t abi_version;
    const char *model_name;
    const uint8_t *command_bytes;
    uint32_t command_count;
    const uint16_t *command_ids;
    uint32_t command_id_count;
    const uint8_t *weights;
    uint32_t weight_bytes;
    uint8_t weight_base_select;
    uint8_t reserved0[3];
    uint32_t weight_region_offset;
    uint32_t region_bytes[NPU_TVM_RUNTIME_REGION_COUNT];
    const npu_tvm_runtime_binding_t *inputs;
    uint32_t input_count;
    const npu_tvm_runtime_binding_t *outputs;
    uint32_t output_count;
    const npu_tvm_runtime_direct_panel_t *direct_panels;
    uint32_t direct_panel_count;
    const npu_tvm_runtime_batch_t *batches;
    uint32_t batch_count;
    uint32_t l1_base;
    uint32_t l1_bytes;
    uint32_t l1_banks;
    uint32_t ddr_region_capacity_bytes;
    uint16_t task_entries;
    uint8_t mt;
    uint8_t kt;
    uint8_t nt;
    uint8_t base_mul_rows;
    uint8_t base_mul_cols;
    uint8_t reserved1;
}} npu_tvm_runtime_model_t;

NPU_TVM_EXTERN_C int32_t npu_tvm_runtime_invoke(
    const npu_tvm_runtime_model_t *model,
    DLTensor *const *inputs,
    int32_t num_inputs,
    DLTensor *const *outputs,
    int32_t num_outputs);
#endif

NPU_TVM_STATIC_ASSERT(
    sizeof({package_symbol}_cmd128_t) == 16u,
    "generated NPU instruction storage must use 16 bytes");

static const npu_tvm_runtime_binding_t
{input_symbol}[{max(1, input_count)}] = {{
{_runtime_binding_rows(result.runtime["inputs"])}
}};

static const npu_tvm_runtime_binding_t
{output_symbol}[{max(1, output_count)}] = {{
{_runtime_binding_rows(result.runtime["outputs"])}
}};

static const npu_tvm_runtime_direct_panel_t
{direct_symbol}[{max(1, direct_panel_count)}] = {{
{_runtime_direct_panel_rows(direct_panels)}
}};

static const npu_tvm_runtime_batch_t
{batch_symbol}[{max(1, batch_count)}] = {{
{_runtime_batch_rows(result)}
}};

static const npu_tvm_runtime_model_t {view_symbol} = {{
    NPU_TVM_RUNTIME_ABI_VERSION,
    {model_artifacts.c_string(str(result.model_name))},
    (const uint8_t *)(const void *){package_symbol}_commands,
    {command_count}u,
    {package_symbol}_batch_command_ids,
    {command_id_count}u,
    {weights_expression},
    {len(result.constant_image)}u,
    {int(result.runtime["constant_base_select"])}u,
    {{0u, 0u, 0u}},
    UINT32_C(0x{int(result.runtime["constant_region_offset"]):x}),
    {{{region_row}}},
    {input_symbol},
    {input_count}u,
    {output_symbol},
    {output_count}u,
    {direct_symbol},
    {direct_panel_count}u,
    {batch_symbol},
    {batch_count}u,
    {int(result.runtime["l1_base"])}u,
    {int(result.runtime["l1_bytes"])}u,
    {int(result.runtime["l1_banks"])}u,
    {int(result.runtime["ddr_region_capacity_bytes"])}u,
    {int(result.runtime["task_entries"])}u,
    {int(result.runtime["mt"])}u,
    {int(result.runtime["kt"])}u,
    {int(result.runtime["nt"])}u,
    {int(result.runtime["base_mul_rows"])}u,
    {int(result.runtime["base_mul_cols"])}u,
    0u,
}};

NPU_TVM_EXTERN_C int32_t {entry_symbol}(
    DLTensor *const *inputs,
    int32_t num_inputs,
    DLTensor *const *outputs,
    int32_t num_outputs)
{{
    return npu_tvm_runtime_invoke(
        &{view_symbol},
        inputs,
        num_inputs,
        outputs,
        num_outputs);
}}

NPU_TVM_EXTERN_C int32_t {entry_symbol}_with_weights(
    DLTensor *const *inputs,
    int32_t num_inputs,
    DLTensor *const *outputs,
    int32_t num_outputs,
    const uint8_t *weights,
    uint32_t weight_bytes)
{{
    npu_tvm_runtime_model_t model = {view_symbol};

    if (weights == NULL || weight_bytes != model.weight_bytes) {{
        return -1;
    }}
    model.weights = weights;
    return npu_tvm_runtime_invoke(
        &model,
        inputs,
        num_inputs,
        outputs,
        num_outputs);
}}
"""
    return content.lstrip().encode("ascii")


def build_tvm_aot_translation_unit(
    stem: str,
    result: npu_model_compiler.CompilationResult,
    entry_symbol: str,
    *,
    runtime_c_source: str | None = None,
    embed_weights: bool = True,
) -> bytes:
    """Generate CPU-side AOT entry code plus NPU instructions and weights."""

    source = model_artifacts.build_model_c_translation_unit(
        stem,
        result,
        max_rank=npu_model_compiler.MAX_RANK,
        embed_weights=embed_weights,
    )
    source += b"\n" + _runtime_view_source(
        stem, result, entry_symbol, embed_weights=embed_weights
    )
    if runtime_c_source is not None:
        try:
            runtime_bytes = runtime_c_source.encode("ascii")
        except UnicodeEncodeError as error:
            raise RelaxBackendError(
                "runtime_c_source must contain ASCII C source"
            ) from error
        source += b"\n" + runtime_bytes + b"\n"
    return source


def build_tvm_aot_entry_source(
    stem: str,
    result: npu_model_compiler.CompilationResult,
    entry_symbol: str,
    *,
    embed_weights: bool = True,
) -> bytes:
    """Generate the CPU entry source used beside the model C package."""

    package_stem = model_artifacts.c_package_stem(stem)
    include = (
        f"#include {model_artifacts.c_string(package_stem + '.h')}\n"
        "#include <npu_tvm_runtime.h>\n\n"
    ).encode("ascii")
    return include + _runtime_view_source(
        stem,
        result,
        entry_symbol,
        include_dlpack=False,
        embed_weights=embed_weights,
    )


def make_artifact_callback(
    *,
    artifact_dir: Path | None = None,
    emit_raw: bool = False,
    embed_artifacts: bool | None = None,
    runtime_c_source: str | None = None,
    external_weights: bool = False,
):
    """Create the callback consumed by TVM's Transformer NPU code generator.

    The generated files contain NPU instruction words, weights, tensor
    bindings, execution batches, and two CPU-callable entries.  The legacy
    TVM ABI entry delegates device access to ``npu_tvm_runtime_invoke``.  The
    model-specific generated entry calls the thin driver directly and needs
    only a caller-owned DMA arena plus polling or interrupt platform hooks.
    Set ``embed_artifacts`` for JIT tests.  A bare-metal build can disable it
    and compile the files in ``artifact_dir`` beside TVM's CPU C output.
    """

    output_directory = (
        None if artifact_dir is None else Path(artifact_dir).resolve()
    )
    if embed_artifacts is None:
        embed_artifacts = output_directory is None
    if not isinstance(embed_artifacts, bool):
        raise RelaxBackendError("embed_artifacts must be a boolean")
    if not isinstance(external_weights, bool):
        raise RelaxBackendError("external_weights must be a boolean")
    if not embed_artifacts and output_directory is None:
        raise RelaxBackendError(
            "artifact_dir is required when embed_artifacts is false"
        )
    if not embed_artifacts and runtime_c_source is not None:
        raise RelaxBackendError(
            "runtime_c_source requires embed_artifacts"
        )
    if external_weights and embed_artifacts:
        raise RelaxBackendError(
            "external_weights requires file-based artifacts"
        )

    def callback(
        description: Mapping[str, Any],
        options: Mapping[str, Any],
    ) -> dict[str, Any]:
        target = target_from_codegen_options(options)
        result = compile_relax_function(description, target)
        normalized_description = model_artifacts.canonical_json(description)
        target_description = model_artifacts.canonical_json(
            dataclasses.asdict(target)
        )
        digest = hashlib.sha256(
            normalized_description + target_description
        ).hexdigest()[:12]
        global_symbol = _name(
            _object(description, "description")
            .get("attrs", {})
            .get("global_symbol"),
            "description.attrs.global_symbol",
        )
        key = model_artifacts.c_identifier(
            f"tvm_{global_symbol}_{digest}"
        )
        entry_symbol = model_artifacts.c_identifier(f"{key}_entry")
        generated_entry_symbol = model_artifacts.c_identifier(
            f"{key}_generated_entry"
        )
        translation_unit = (
            build_tvm_aot_translation_unit(
                key,
                result,
                entry_symbol,
                runtime_c_source=runtime_c_source,
            )
            if embed_artifacts
            else b""
        )

        if output_directory is not None:
            package_stem = model_artifacts.c_package_stem(key)
            source_name = f"{key}.relax.json"
            files: dict[str, bytes] = {
                source_name: normalized_description,
                f"{package_stem}.h": model_artifacts.build_model_c_header(
                    key,
                    result,
                    max_rank=npu_model_compiler.MAX_RANK,
                    embed_weights=not external_weights,
                ),
                f"{package_stem}.c": model_artifacts.build_model_c_source(
                    key,
                    result,
                    max_rank=npu_model_compiler.MAX_RANK,
                    embed_weights=not external_weights,
                ),
                f"{key}.tvm_entry.c": build_tvm_aot_entry_source(
                    key,
                    result,
                    entry_symbol,
                    embed_weights=not external_weights,
                ),
                f"{key}.generated_entry.c": (
                    tvm_generated_npu_runner.build_generated_npu_source(
                        key,
                        result,
                        generated_entry_symbol,
                        external_weights=external_weights,
                    )
                ),
            }
            if external_weights:
                files[f"{key}.const.bin"] = result.constant_image
            if emit_raw:
                model_document = relax_function_to_model_document(
                    description,
                    source_name=source_name,
                )
                files.update(
                    {
                        f"{key}.model.json": (
                            model_artifacts.canonical_json(model_document)
                        ),
                        f"{key}.npuasm.json": (
                            model_artifacts.canonical_json(result.low_ir)
                        ),
                        f"{key}.cmd.bin": result.command_image,
                        f"{key}.const.bin": result.constant_image,
                        f"{key}.runtime.json": (
                            model_artifacts.canonical_json(result.runtime)
                        ),
                    }
                )
            generated_workspace_bytes = (
                tvm_generated_npu_runner.generated_arena_layout(
                    result, external_weights=external_weights
                )[1]
            )
            replay_rearm_event_count = (
                tvm_generated_npu_runner
                .generated_replay_rearm_event_count(result)
            )
            manifest = json.loads(
                model_artifacts.build_model_manifest_from_source(
                    source_name,
                    normalized_description,
                    result,
                    files,
                )
            )
            manifest["generated_entry"] = {
                "symbol": generated_entry_symbol,
                "init_symbol": f"{generated_entry_symbol}_init",
                "run_token_symbol": f"{generated_entry_symbol}_run_token",
                "deinit_symbol": f"{generated_entry_symbol}_deinit",
                "workspace_bytes": generated_workspace_bytes,
                "persistent_session": True,
                "replay_rearm_event_count": replay_rearm_event_count,
            }
            if external_weights:
                manifest["generated_entry"]["weight_storage"] = (
                    "external_ddr_resident"
                )
                manifest["generated_entry"]["weight_artifact"] = (
                    f"{key}.const.bin"
                )
                manifest["generated_entry"]["weight_region_bytes"] = int(
                    result.runtime["ddr_regions"]["weight"]["bytes"]
                )
                manifest["generated_entry"]["weight_region_offset"] = int(
                    result.runtime["constant_region_offset"]
                )
            files[f"{key}.manifest.json"] = (
                model_artifacts.canonical_json(manifest)
            )
            output_directory.mkdir(parents=True, exist_ok=True)
            for file_name, content in files.items():
                npu_assembler.atomic_write(
                    output_directory / file_name,
                    content,
                )

        return {
            "entry_symbol": entry_symbol,
            "generated_entry_symbol": generated_entry_symbol,
            "generated_init_symbol": f"{generated_entry_symbol}_init",
            "generated_run_token_symbol": (
                f"{generated_entry_symbol}_run_token"
            ),
            "generated_deinit_symbol": f"{generated_entry_symbol}_deinit",
            "generated_workspace_bytes": (
                tvm_generated_npu_runner.generated_arena_layout(
                    result, external_weights=external_weights
                )[1]
            ),
            "replay_rearm_event_count": (
                tvm_generated_npu_runner
                .generated_replay_rearm_event_count(result)
            ),
            "c_source": (
                translation_unit.decode("ascii")
                if embed_artifacts
                else ""
            ),
            "const_vars": [],
            "artifact_key": key,
            "runtime_input_count": len(result.runtime["inputs"]),
            "runtime_output_count": len(result.runtime["outputs"]),
            "command_count": len(result.command_image) // 16,
            "weight_bytes": len(result.constant_image),
            "weight_storage": (
                "external_ddr_resident"
                if external_weights
                else "embedded_c_array"
            ),
        }

    return callback


def output_artifacts(
    input_path: Path,
    target: npu_model_compiler.TargetConfig,
    emit_raw: bool,
    _cli_options: Any | None = None,
) -> tuple[dict[str, bytes], npu_model_compiler.CompilationResult]:
    """Build the existing C model package from serialized Relax JSON."""

    document_holder: dict[str, Mapping[str, Any]] = {}

    def load_document(path: Path) -> Mapping[str, Any]:
        description = model_artifacts.load_json_document(
            path,
            error_type=RelaxBackendError,
        )
        document = relax_function_to_model_document(
            description,
            source_name=path.name,
        )
        document_holder["document"] = document
        return document

    def compile_document(
        document: Mapping[str, Any],
        configuration: npu_model_compiler.TargetConfig,
        *,
        source_name: str,
    ) -> npu_model_compiler.CompilationResult:
        result = npu_model_compiler.compile_model_document(
            document,
            configuration,
            source_name=source_name,
        )
        result.runtime["frontend"] = dict(document["frontend"])
        return result

    files, result = model_artifacts.output_artifacts(
        input_path,
        target,
        emit_raw,
        load_document=load_document,
        compile_document=compile_document,
        max_rank=npu_model_compiler.MAX_RANK,
    )
    if emit_raw:
        stem = input_path.stem
        files.pop(f"{stem}.manifest.json")
        files[f"{stem}.model.json"] = model_artifacts.canonical_json(
            document_holder["document"]
        )
        files[f"{stem}.manifest.json"] = model_artifacts.build_model_manifest(
            input_path,
            result,
            files,
        )
    return files, result


def main(argv: Sequence[str] | None = None) -> int:
    """Compile serialized Relax JSON with the standard model compiler CLI."""

    return model_artifacts.run_cli(
        argv,
        target_type=npu_model_compiler.TargetConfig,
        output_artifacts_fn=output_artifacts,
        error_type=RelaxBackendError,
    )


__all__ = [
    "CODEGEN_NAME",
    "RELAX_DESCRIPTION_VERSION",
    "RelaxBackendError",
    "RelaxTensorSpec",
    "build_tvm_aot_entry_source",
    "build_tvm_aot_translation_unit",
    "compile_relax_function",
    "make_artifact_callback",
    "output_artifacts",
    "relax_function_to_model_document",
    "target_from_codegen_options",
]


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        RelaxBackendError,
        npu_model_compiler.ModelCompileError,
        npu_assembler.CompileError,
        OSError,
    ) as error:
        raise SystemExit(f"TVM Relax NPU backend failed: {error}") from error
