"""Complex kernels for optional Qwen Host-operator offload.

All tensor boundaries use symmetric INT16 (zero point 0). RMS statistics
use a reduced integer range so the *global* sum of squares fits INT32.
No wide normalization or Softmax is split into independent normalizations.
Raw binary32 Argmax uses an INT32 tensor container so the CPU does not scan
the full vocabulary logits.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import npu_model_compiler as compiler
import integer_requant as quant

(
    SUMSQ,
    RESIDUAL,
    MULTIPLY,
    SWIGLU,
    RMSNORM,
    SOFTMAX,
    ROPE,
    HEAD_NORM_ROPE,
    FP32_MAC,
    ARGMAX,
) = range(1, 11)


@dataclass(frozen=True)
class HostTemplate:
    result: compiler.CompilationResult
    operation_kind: int
    inner: int
    parameter_segments: tuple[tuple[int, int], ...]
    rows: int = 1

    @property
    def columns(self) -> int:
        return self.inner


def rms_integer_limit(width: int) -> int:
    if not 1 <= width <= 16384:
        raise ValueError("RMS width must be in 1..16384")
    return min(32767, math.isqrt(((1 << 31) - 1) // width))


def compile_host_template(
    kind: int, width: int, *, epsilon: float = 1.0e-6, rows: int = 1,
    dtype: str = "int16", runtime_parameters: bool = False,
) -> HostTemplate:
    if rows != 1 and kind != FP32_MAC:
        raise ValueError("only FP32_MAC Host templates support multiple rows")
    if not 1 <= rows <= 64:
        raise ValueError("Host template rows must be in 1..64")
    if kind == ARGMAX:
        if not 1 <= width <= (1 << 18):
            raise ValueError("raw binary32 Argmax width must be in 1..262144")
        limit = 0
    else:
        limit = rms_integer_limit(width)
    if dtype not in ("int8", "int16") or (dtype == "int8" and kind != SWIGLU):
        raise ValueError("INT8 Host templates are reserved for static SwiGLU")
    document = {
        "schema_version": 1, "model": {"name": f"qwen_host_{kind}_{width}"},
        "inputs": [{"name": "x", "shape": [1, width], "dtype": dtype}],
        "constants": [], "operators": [], "outputs": ["out"],
    }
    parameter_names = []

    def params(name, values):
        parameter_names.append(name)
        document["constants"].append({"name": name, "shape": [16],
                                      "dtype": "int32", "data": list(values)})

    def op(name, kind, inputs, out, attrs):
        document["operators"].append({"name": name, "type": kind, "inputs": inputs,
                                      "outputs": [out], "attributes": attrs})

    if kind == FP32_MAC:
        document["inputs"] = [
            {"name": "x", "shape": [rows, width], "dtype": "int32"},
            {"name": "scale", "shape": [1, width], "dtype": "int32"},
            {
                "name": "row_scale",
                "shape": [rows, 4],
                "dtype": "int32",
            },
            {
                "name": "accumulator",
                "shape": [rows, width],
                "dtype": "int32",
            },
        ]
        op(
            "fp32_mac",
            "FP32Mac",
            ["x", "scale", "row_scale", "accumulator"],
            "out",
            {"src0_i32": True},
        )
    elif kind == ARGMAX:
        document["inputs"] = [
            {"name": "x", "shape": [1, width], "dtype": "int32"},
        ]
        op(
            "argmax",
            "ArgMax",
            ["x"],
            "out",
            {"axis": -1, "keepdims": True, "fp32_input": True},
        )
    elif kind == SUMSQ:
        op("sum_squares", "ReduceSumSquare", ["x"], "out", {"input_abs_max": limit})
    elif kind == SOFTMAX:
        values = quant.prepare_qsoftmax_parameters(
            1.0 / 256.0,
            0,
            1.0 / 32767.0,
            0,
            "int16",
        ).words()
        if runtime_parameters:
            params("qsoftmax", values)
        else:
            document["constants"].append(
                {
                    "name": "qsoftmax",
                    "shape": [16],
                    "dtype": "int32",
                    "data": list(values),
                }
            )
        op(
            "softmax",
            "Softmax",
            ["x"],
            "out",
            {"quant_params": "qsoftmax"},
        )
    else:
        document["inputs"].append(
            {
                "name": "y",
                "shape": (
                    [width]
                    if kind in (RMSNORM, HEAD_NORM_ROPE)
                    else [1, width]
                ),
                "dtype": dtype,
            }
        )
        if kind == ROPE:
            op("rope", "RoPE", ["x", "y"], "out", {})
        elif kind in (RMSNORM, HEAD_NORM_ROPE):
            params(
                "qnorm",
                quant.prepare_qnorm_parameters(
                    1.0,
                    0,
                    1.0,
                    0,
                    1.0,
                    0,
                    "int16",
                    epsilon=epsilon,
                ).words(),
            )
            op(
                "rmsnorm",
                "RMSNorm",
                ["x", "y"],
                "out" if kind == RMSNORM else "normalized",
                {"epsilon": epsilon, "quant_params": "qnorm"},
            )
            if kind == HEAD_NORM_ROPE:
                document["inputs"].append(
                    {
                        "name": "coefficients",
                        "shape": [1, width],
                        "dtype": "int16",
                    }
                )
                op(
                    "rope",
                    "RoPE",
                    ["normalized", "coefficients"],
                    "out",
                    {},
                )
        elif kind == RESIDUAL:
            params("qadd", quant.prepare_qadd_parameters(1., 0, 1., 0, 2., 0, "int16").words())
            op("residual", "Add", ["x", "y"], "out", {"quant_params": "qadd"})
        elif kind in (MULTIPLY, SWIGLU):
            source = "x"
            if kind == SWIGLU:
                params("qact", quant.prepare_qactivation_parameters(
                    1., 0, 1., 0, dtype, clip_min=-80., clip_max=80.).words())
                op("silu", "SiLU", ["x"], "activated", {"quant_params": "qact"})
                source = "activated"
            params("qmul", quant.prepare_qmul_parameters(
                1., 0, 1., 0, 32767. if dtype == "int16" else 127., 0,
                dtype,
            ).words())
            op("multiply", "Mul", [source, "y"], "out", {"quant_params": "qmul"})
        else:
            raise ValueError("unknown Qwen Host kernel")
    result = compiler.compile_model_document(document, compiler.TargetConfig(ddr_bytes=1 << 24))
    entries = {row["name"]: row for row in result.runtime["memory_plan"]}
    base = result.runtime["constant_region_offset"]
    segments = tuple((int(entries[name]["region_offset"]) - base, 64) for name in parameter_names)
    return HostTemplate(result, kind, width, segments, rows=rows)


def causal_segment_lengths(key_count: int, query_position: int,
                           valid_length: int, segment_width: int = 256) -> tuple[int, ...]:
    """Global positions; cache length and causality both constrain visibility.

    A masked segment has no MAX candidate and contributes zero to SUM. All
    unmasked segments must use the SAME global maximum and denominator.
    """
    if key_count < 0 or query_position < -1 or not 0 <= valid_length <= key_count or segment_width <= 0:
        raise ValueError("invalid causal reduction geometry")
    visible = min(valid_length, query_position + 1)
    return tuple(max(0, min(segment_width, visible - start))
                 for start in range(0, key_count, segment_width))
