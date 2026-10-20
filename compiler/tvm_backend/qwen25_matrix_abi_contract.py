"""Bit-level numerical contract for the token-dynamic W4A8 Matrix path.

This mirrors the static-W/token-A split-scale Matrix branch used by the CPU/CModel
runtime in ``qwen3_chat_runtime.cpp``: dynamic per-token A8, AWQ affine W4
centering, Q31 multiplier formation, common-exponent wide accumulation,
dynamic INT16 output normalization, and FP32 bias addition after that
normalization.  It is deliberately separate from the smoother floating
reconstruction feature used during calibration.  A candidate must first agree
with this module (and then the C++ diagnostic dump) before its surrogate loss
is allowed to choose exported scales.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


MINIMUM_A8_SCALE = float(2.0**-24)


class MatrixAbiContractError(ValueError):
    """The requested W4A8 Matrix operation is outside the RTL contract."""


@dataclass(frozen=True)
class MatrixAbiTrace:
    """Observable state needed to compare a surrogate with Matrix runtime."""

    activation_scales: np.ndarray
    activation_codes: np.ndarray
    common_shifts: np.ndarray
    output_scales: np.ndarray


def _round_nearest_even(value: float) -> int:
    if not math.isfinite(value):
        raise MatrixAbiContractError("non-finite fixed-point value")
    return int(np.rint(value))


def _round_shift_nearest_even(value: int, shift: int) -> int:
    """Match C++ ``round_shift_nearest_even_wide`` for signed integers."""

    if shift < 0 or shift > 126:
        raise MatrixAbiContractError("wide fixed-point rounding shift is outside contract")
    if shift == 0:
        return value
    negative = value < 0
    magnitude = -value if negative else value
    quotient, remainder = divmod(magnitude, 1 << shift)
    halfway = 1 << (shift - 1)
    rounded = quotient + int(
        remainder > halfway or (remainder == halfway and (quotient & 1) != 0)
    )
    return -rounded if negative else rounded


def _matrix_fixed_point(value: float) -> tuple[int, int]:
    """Return the Q31 multiplier and right shift used by the Matrix RTL."""

    if not math.isfinite(value) or value <= 0.0:
        raise MatrixAbiContractError("invalid Matrix requantization multiplier")
    significand, exponent = math.frexp(value)
    multiplier = int(math.floor(significand * 2147483648.0 + 0.5))
    if multiplier == 2147483648:
        multiplier >>= 1
        exponent += 1
    shift = 31 - exponent
    if shift < 1 or shift > 63:
        raise MatrixAbiContractError("Matrix requantization multiplier is outside hardware range")
    return multiplier, shift


def _rtl_reciprocal(value: np.float32) -> np.float32:
    significand, exponent = math.frexp(float(value))
    mantissa = np.float32(significand * 2.0)
    exponent -= 1
    seed_a = np.float32(float.fromhex("0x1.69696ap+0"))
    seed_b = np.float32(float.fromhex("0x1.e1e1e2p-2"))
    y = np.float32(seed_a - np.float32(seed_b * mantissa))
    for _ in range(3):
        product = np.float32(mantissa * y)
        y = np.float32(y * np.float32(np.float32(2.0) - product))
    return np.float32(math.ldexp(float(y), -exponent))


def token_dynamic_w4a8_matrix(
    inputs: np.ndarray,
    codes: np.ndarray,
    zero_points: np.ndarray,
    weight_scales: np.ndarray,
    *,
    group_size: int,
    clipping_ratio: float = 1.0,
    bias: np.ndarray | None = None,
) -> tuple[np.ndarray, MatrixAbiTrace]:
    """Execute the deployed Matrix integer contract for a small calibration batch.

    ``codes`` may use either unsigned AWQ nibbles or the exporter signed
    coordinate system because centering is performed as ``code - zero``.  The
    operation returns the dequantized dynamic-INT16 output exactly as the CPU
    Matrix reference does; callers can inspect the trace to locate an ABI
    mismatch before fitting any scale.
    """

    source = np.asarray(inputs, dtype=np.float32)
    raw_codes = np.asarray(codes)
    raw_zero = np.asarray(zero_points)
    scales = np.asarray(weight_scales, dtype=np.float32)
    if (
        source.ndim != 2
        or raw_codes.ndim != 2
        or raw_zero.ndim != 2
        or scales.ndim != 2
        or group_size <= 0
        or raw_codes.shape[0] != source.shape[1]
        or raw_codes.shape[0] % group_size != 0
        or raw_zero.shape != scales.shape
        or raw_zero.shape != (raw_codes.shape[0] // group_size, raw_codes.shape[1])
        or not 0.0 < clipping_ratio <= 1.0
        or not np.all(np.isfinite(source))
        or not np.all(np.isfinite(scales))
        or np.any(scales <= 0.0)
    ):
        raise MatrixAbiContractError("invalid token-dynamic Matrix inputs")
    rows, inner = source.shape
    groups, columns = scales.shape
    if bias is None:
        bias_values = np.zeros(columns, dtype=np.float32)
    else:
        bias_values = np.asarray(bias, dtype=np.float32)
        if bias_values.shape != (columns,) or not np.all(np.isfinite(bias_values)):
            raise MatrixAbiContractError("invalid Matrix bias")

    activation_scales = np.empty(rows, dtype=np.float64)
    activation_codes = np.empty((rows, inner), dtype=np.int8)
    output = np.empty((rows, columns), dtype=np.float32)
    common_shifts = np.empty((rows, columns), dtype=np.int16)
    output_scales = np.empty(rows, dtype=np.float32)
    centered = raw_codes.astype(np.int64) - raw_zero[
        np.arange(inner, dtype=np.int64) // group_size
    ].astype(np.int64)

    for row in range(rows):
        clipped = np.float32(np.max(np.abs(source[row])) * np.float32(clipping_ratio))
        scaled = np.float32(clipped * np.float32(float.fromhex("0x1.020408p-7")))
        floored = scaled < MINIMUM_A8_SCALE
        published = np.float32(MINIMUM_A8_SCALE) if floored else scaled
        activation_scale = float(published)
        activation_scales[row] = activation_scale
        inverse = np.float32(2.0**24) if floored else _rtl_reciprocal(published)
        activation = np.clip(np.rint(np.asarray(source[row] * inverse, dtype=np.float32)),
                             -128.0, 127.0).astype(np.int8)
        activation_codes[row] = activation
        partials = np.empty((groups, columns), dtype=np.int64)
        for group in range(groups):
            start = group * group_size
            stop = start + group_size
            partials[group] = activation[start:stop].astype(np.int64) @ centered[start:stop]

        fixed: list[list[tuple[int, int]]] = []
        for group in range(groups):
            fixed.append([
                _matrix_fixed_point(float(scales[group, column]))
                for column in range(columns)
            ])
        shifts = np.asarray(
            [max(fixed[group][column][1] for group in range(groups))
             for column in range(columns)],
            dtype=np.int16,
        )
        common_shifts[row] = shifts
        accumulators: list[int] = []
        for column in range(columns):
            common_shift = int(shifts[column])
            accumulator = 0
            for group in range(groups):
                multiplier, weight_shift = fixed[group][column]
                accumulator += (int(partials[group, column]) * multiplier) << (
                    common_shift - weight_shift
                )
            accumulators.append(accumulator)

        row_shift = int(np.max(shifts))
        aligned = [
            accumulator << (row_shift - int(shifts[column]))
            for column, accumulator in enumerate(accumulators)
        ]
        token_multiplier, token_shift = _matrix_fixed_point(activation_scale)
        aligned = [value * token_multiplier for value in aligned]
        row_shift += token_shift
        maximum = max((abs(value) for value in aligned), default=0)
        output_shift = 0
        while output_shift < 114 and maximum > (32767 << output_shift):
            output_shift += 1
        dynamic_scale = np.float32(math.ldexp(1.0, output_shift - row_shift))
        output_scales[row] = dynamic_scale
        for column, accumulator in enumerate(aligned):
            code = max(-32768, min(32767, _round_shift_nearest_even(accumulator, output_shift)))
            # Bias stays outside Matrix's dynamic INT16 normalization.
            # Including it in the wide accumulator changes the selected output
            # scale and is observably different for Q/K/V projections.
            output[row, column] = (
                np.float32(code) * dynamic_scale + bias_values[column]
            )

    return output, MatrixAbiTrace(
        activation_scales=activation_scales,
        activation_codes=activation_codes,
        common_shifts=common_shifts,
        output_scales=output_scales,
    )
