"""Canonical affine-quantization contract shared by model front ends.

External formats use different names and storage conventions for the same
equation.  The compiler normalizes all of them to::

    real = scale * (stored_integer - zero_point)

The Matrix backend consumes signed INT4/INT8 codes.  Unsigned four-bit AWQ
codes are therefore translated exactly by subtracting eight from both the
stored code and its zero point; the represented real value is unchanged.
"""

from __future__ import annotations

import dataclasses
import math
import struct
from collections.abc import Mapping
from typing import Any


MATRIX_REQUANT_MAGIC = 0x3152514D  # little-endian ``MQR1``
MATRIX_REQUANT_HEADER_BYTES = 64
MATRIX_REQUANT_ENTRY_BYTES = 8
MATRIX_REQUANT_CHANNELS = 16
MATRIX_REQUANT_RECORD_BYTES = (
    MATRIX_REQUANT_HEADER_BYTES
    + MATRIX_REQUANT_CHANNELS * MATRIX_REQUANT_ENTRY_BYTES
)
MATRIX_REQUANT_SLOT_BYTES = 64
MATRIX_REQUANT_RECORD_SLOTS = (
    MATRIX_REQUANT_RECORD_BYTES // MATRIX_REQUANT_SLOT_BYTES
)
MATRIX_COMPACT_REQUANT_RECORD_BYTES = (
    MATRIX_REQUANT_CHANNELS * MATRIX_REQUANT_ENTRY_BYTES
)
MATRIX_COMPACT_REQUANT_RECORD_SLOTS = (
    MATRIX_COMPACT_REQUANT_RECORD_BYTES // MATRIX_REQUANT_SLOT_BYTES
)
MATRIX_COMPACT_REQUANT_MARKER = 0xA0
MATRIX_ULTRA_COMPACT_REQUANT_RECORD_BYTES = 64
MATRIX_ULTRA_COMPACT_REQUANT_RECORD_SLOTS = 1
MATRIX_ULTRA_COMPACT_MULTIPLIER_SHIFT = 9
MATRIX_ULTRA_COMPACT_SHIFT_MIN = 23
MATRIX_ULTRA_COMPACT_SHIFT_MAX = 38


class QuantizationContractError(ValueError):
    """A source quantization scheme cannot be represented exactly."""


@dataclasses.dataclass(frozen=True)
class AffineQuantizationSpec:
    """Model-independent affine quantization metadata for one tensor role."""

    storage_dtype: str
    expressed_dtype: str
    scale_dtype: str
    bits: int
    signed: bool
    channel_axis: int | None
    group_axis: int | None
    group_size: int | None
    has_zero_point: bool
    algorithm: str

    def as_dict(self) -> dict[str, Any]:
        result = dataclasses.asdict(self)
        result["scheme"] = "affine"
        result["equation"] = "real=scale*(q-zero_point)"
        return result


@dataclasses.dataclass(frozen=True)
class MatrixAffineContract:
    """Canonical linear-layer contract emitted into the native decode IR."""

    weight: AffineQuantizationSpec
    activation: AffineQuantizationSpec
    accumulator_dtype: str = "int32"
    output_dtype: str = "int8"
    rounding: str = "nearest_even"
    overflow: str = "saturate"
    zero_point_correction: str = "matrix_epilogue"

    def as_dict(self) -> dict[str, Any]:
        return {
            "weight": self.weight.as_dict(),
            "activation": self.activation.as_dict(),
            "accumulator_dtype": self.accumulator_dtype,
            "output_dtype": self.output_dtype,
            "rounding": self.rounding,
            "overflow": self.overflow,
            "zero_point_correction": self.zero_point_correction,
            "requant_owner": "matrix",
        }


def awq_matrix_contract(config: Mapping[str, Any]) -> MatrixAffineContract:
    """Validate an AWQ config and return the canonical W4A8 Matrix contract."""

    method = str(config.get("quant_method", "")).lower()
    version = str(config.get("version", "")).lower()
    bits = config.get("bits")
    group_size = config.get("group_size", config.get("q_group_size"))
    zero_point = config.get("zero_point")
    if method != "awq":
        raise QuantizationContractError("quant_method must be awq")
    if bits != 4:
        raise QuantizationContractError("the NPU AWQ path requires 4-bit weights")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
        raise QuantizationContractError("AWQ group_size must be a positive integer")
    if group_size % 16:
        raise QuantizationContractError("AWQ group_size must be a multiple of 16")
    if zero_point is not True:
        raise QuantizationContractError("the AWQ affine path requires explicit zero points")
    if version not in ("gemm", "gemv"):
        raise QuantizationContractError("AWQ version must be GEMM or GEMV")
    weight = AffineQuantizationSpec(
        storage_dtype="uint4",
        expressed_dtype="float16",
        scale_dtype="float16",
        bits=4,
        signed=False,
        channel_axis=0,
        group_axis=1,
        group_size=group_size,
        has_zero_point=True,
        algorithm="awq",
    )
    activation = AffineQuantizationSpec(
        storage_dtype="int8",
        expressed_dtype="float32",
        scale_dtype="float32",
        bits=8,
        signed=True,
        channel_axis=None,
        group_axis=None,
        group_size=None,
        has_zero_point=True,
        algorithm="calibrated_static",
    )
    return MatrixAffineContract(weight=weight, activation=activation)


def signed_int4_code(code: int) -> int:
    """Translate one AWQ uint4 code to the NPU signed-INT4 representation."""

    if isinstance(code, bool) or not isinstance(code, int) or not 0 <= code <= 15:
        raise QuantizationContractError("AWQ INT4 code must be in 0..15")
    return code - 8


def signed_int4_zero_point(zero_point: int) -> int:
    """Translate one AWQ uint4 zero point without changing affine values."""

    return signed_int4_code(zero_point)


@dataclasses.dataclass(frozen=True)
class MatrixRequantEntry:
    """Per-output-channel Matrix epilogue parameters.

    ``multiplier`` and ``shift`` implement
    ``round_nearest_even(corrected_accumulator * multiplier / 2**shift)``.
    The two weight fields support the standard affine dot-product correction
    without subtracting a zero point in every physical multiplier.
    """

    multiplier: int
    shift: int
    weight_zero_point: int
    weight_sum: int

    def pack(self) -> bytes:
        if not 0 < self.multiplier <= 0x7FFFFFFF:
            raise QuantizationContractError("Matrix multiplier must be in 1..2^31-1")
        if not 1 <= self.shift <= 63:
            raise QuantizationContractError("Matrix requant shift must be in 1..63")
        if not -8 <= self.weight_zero_point <= 7:
            raise QuantizationContractError("signed INT4 weight zero point must be in -8..7")
        if not -32768 <= self.weight_sum <= 32767:
            raise QuantizationContractError("weight_sum must fit signed16")
        return struct.pack(
            "<IBbh", self.multiplier, self.shift,
            self.weight_zero_point, self.weight_sum,
        )


@dataclasses.dataclass(frozen=True)
class MatrixRequantHeader:
    """Hardware-visible header for Direct GEMM integrated requantization."""

    output_dtype: str
    input_zero_point: int
    output_zero_point: int
    activation_min: int
    activation_max: int
    group_size: int
    entry_count: int
    per_output_channel: bool

    def pack(self) -> bytes:
        dtype_codes = {"int4": 0, "int8": 1, "int32": 2, "int16": 3}
        if self.output_dtype not in dtype_codes:
            raise QuantizationContractError("unsupported Matrix requant output dtype")
        if not -128 <= self.input_zero_point <= 127:
            raise QuantizationContractError("INT8 input zero point must be in -128..127")
        limits = {
            "int4": (-8, 7), "int8": (-128, 127),
            "int16": (-32768, 32767),
            "int32": (-(1 << 31), (1 << 31) - 1),
        }[self.output_dtype]
        for name, value in (
            ("output_zero_point", self.output_zero_point),
            ("activation_min", self.activation_min),
            ("activation_max", self.activation_max),
        ):
            if not limits[0] <= value <= limits[1]:
                raise QuantizationContractError(f"{name} is outside output dtype")
        if self.activation_min > self.activation_max:
            raise QuantizationContractError("activation_min exceeds activation_max")
        if self.group_size <= 0 or self.group_size > 4096:
            raise QuantizationContractError("Matrix group_size must be in 1..4096")
        if self.entry_count not in (1, 16):
            raise QuantizationContractError("Matrix entry_count must be 1 or 16")
        if self.per_output_channel != (self.entry_count == 16):
            raise QuantizationContractError("per-output flag must agree with entry_count")
        flags = dtype_codes[self.output_dtype] | (int(self.per_output_channel) << 2)
        words = [
            MATRIX_REQUANT_MAGIC,
            flags,
            self.input_zero_point & 0xFFFFFFFF,
            self.output_zero_point & 0xFFFFFFFF,
            self.activation_min & 0xFFFFFFFF,
            self.activation_max & 0xFFFFFFFF,
            self.group_size,
            self.entry_count,
            MATRIX_REQUANT_HEADER_BYTES,
        ] + [0] * 7
        result = struct.pack("<16I", *words)
        assert len(result) == MATRIX_REQUANT_HEADER_BYTES
        return result


def pack_matrix_requant_record(
    header: MatrixRequantHeader,
    entries: list[MatrixRequantEntry] | tuple[MatrixRequantEntry, ...],
) -> bytes:
    """Pack one fixed-size hardware ``MQR1`` record.

    The profile selector addresses 64-byte slots, while Direct Matrix always
    fetches the complete 192-byte record.  A shared entry is replicated into
    all sixteen physical entry positions so DMA staging and profile allocation
    never depend on a variable record length.
    """

    values = tuple(entries)
    if header.entry_count == 1:
        if len(values) != 1:
            raise QuantizationContractError(
                "shared Matrix requantization requires exactly one entry"
            )
        values = values * MATRIX_REQUANT_CHANNELS
    elif header.entry_count == MATRIX_REQUANT_CHANNELS:
        if len(values) != MATRIX_REQUANT_CHANNELS:
            raise QuantizationContractError(
                "per-output Matrix requantization requires sixteen entries"
            )
    else:
        raise QuantizationContractError(
            "Matrix requant entry_count must be one or sixteen"
        )
    result = header.pack() + b"".join(entry.pack() for entry in values)
    assert len(result) == MATRIX_REQUANT_RECORD_BYTES
    return result


def pack_matrix_compact_requant_record(
    header: MatrixRequantHeader,
    entries: list[MatrixRequantEntry] | tuple[MatrixRequantEntry, ...],
) -> bytes:
    """Pack the symmetric, per-output ``MQR2`` Direct-Matrix profile.

    Decode workloads overwhelmingly use zero-point-zero INT8 activations and
    zero-point-zero outputs.  Repeating the 64-byte MQR1 header for every
    16-column AWQ group therefore wastes one third of parameter bandwidth.
    MQR2 stores only the sixteen 8-byte entries.  Bits 7:6 of every entry's
    shift byte carry the output dtype and the high nibble of its weight-zero-
    point byte carries a format marker.  The low six/four bits retain the
    original shift and signed INT4 zero point exactly.  Group size comes from
    the Matrix descriptor and clamps are the full output-dtype range.

    General affine profiles continue to use MQR1.
    """

    limits = {
        "int4": (-8, 7),
        "int8": (-128, 127),
        "int16": (-32768, 32767),
        "int32": (-(1 << 31), (1 << 31) - 1),
    }
    dtype_codes = {"int4": 0, "int8": 1, "int32": 2, "int16": 3}
    if header.output_dtype not in dtype_codes:
        raise QuantizationContractError("unsupported compact Matrix output dtype")
    if (
        header.input_zero_point != 0
        or header.output_zero_point != 0
        or (header.activation_min, header.activation_max)
        != limits[header.output_dtype]
        or header.entry_count != MATRIX_REQUANT_CHANNELS
        or not header.per_output_channel
    ):
        raise QuantizationContractError(
            "compact Matrix requantization requires symmetric full-range "
            "per-output parameters"
        )
    values = tuple(entries)
    if len(values) != MATRIX_REQUANT_CHANNELS:
        raise QuantizationContractError(
            "compact Matrix requantization requires sixteen entries"
        )
    result = bytearray()
    encoded_dtype = dtype_codes[header.output_dtype] << 6
    for entry in values:
        packed = bytearray(entry.pack())
        packed[4] = (packed[4] & 0x3F) | encoded_dtype
        packed[5] = MATRIX_COMPACT_REQUANT_MARKER | (packed[5] & 0x0F)
        result.extend(packed)
    assert len(result) == MATRIX_COMPACT_REQUANT_RECORD_BYTES
    return bytes(result)


def _round_divide_even_positive(value: int, divisor: int) -> int:
    quotient, remainder = divmod(value, divisor)
    halfway = divisor // 2
    return quotient + int(
        remainder > halfway or (remainder == halfway and (quotient & 1) != 0)
    )


def pack_matrix_ultra_compact_requant_record(
    header: MatrixRequantHeader,
    entries: list[MatrixRequantEntry] | tuple[MatrixRequantEntry, ...],
) -> bytes:
    """Pack the Qwen decode ``MQR3`` profile into one 64-byte L1 slot.

    MQR3 retains one 32-bit word per output lane.  It stores a 22-bit positive
    multiplier at Q31 bit 9 precision, a four-bit shift in 23..38, the signed
    INT4 weight zero point and the output dtype.  A shift of 39 is normalized
    to 38 by halving the multiplier before quantization.  Symmetric INT8
    activations make every weight-sum correction zero, so omitting that field
    does not alter the affine equation used by this profile class.
    """

    limits = {
        "int4": (-8, 7),
        "int8": (-128, 127),
        "int16": (-32768, 32767),
        "int32": (-(1 << 31), (1 << 31) - 1),
    }
    dtype_codes = {"int4": 0, "int8": 1, "int32": 2, "int16": 3}
    if header.output_dtype not in dtype_codes:
        raise QuantizationContractError("unsupported ultra-compact Matrix output dtype")
    if (
        header.input_zero_point != 0
        or header.output_zero_point != 0
        or (header.activation_min, header.activation_max)
        != limits[header.output_dtype]
        or header.entry_count != MATRIX_REQUANT_CHANNELS
        or not header.per_output_channel
    ):
        raise QuantizationContractError(
            "ultra-compact Matrix requantization requires symmetric full-range "
            "per-output parameters"
        )
    values = tuple(entries)
    if len(values) != MATRIX_REQUANT_CHANNELS:
        raise QuantizationContractError(
            "ultra-compact Matrix requantization requires sixteen entries"
        )
    result = bytearray()
    for entry in values:
        if entry.weight_sum != 0:
            raise QuantizationContractError(
                "ultra-compact Matrix requantization requires zero weight_sum"
            )
        shift = entry.shift
        extra_shift = 0
        if shift > MATRIX_ULTRA_COMPACT_SHIFT_MAX:
            extra_shift = shift - MATRIX_ULTRA_COMPACT_SHIFT_MAX
            shift = MATRIX_ULTRA_COMPACT_SHIFT_MAX
        if not MATRIX_ULTRA_COMPACT_SHIFT_MIN <= shift <= MATRIX_ULTRA_COMPACT_SHIFT_MAX:
            raise QuantizationContractError(
                "ultra-compact Matrix shift cannot be represented"
            )
        # Perform one exact round-to-nearest-even across the combined right shift
        # instead of iterative /2 rounding followed by a second /512 rounding.
        encoded_multiplier = _round_divide_even_positive(
            entry.multiplier,
            1 << (MATRIX_ULTRA_COMPACT_MULTIPLIER_SHIFT + extra_shift),
        )
        if not 0 < encoded_multiplier < (1 << 22):
            raise QuantizationContractError(
                "ultra-compact Matrix multiplier cannot be represented"
            )
        word = (
            encoded_multiplier
            | ((shift - MATRIX_ULTRA_COMPACT_SHIFT_MIN) << 22)
            | ((entry.weight_zero_point & 0xF) << 26)
            | (dtype_codes[header.output_dtype] << 30)
        )
        result.extend(struct.pack("<I", word))
    assert len(result) == MATRIX_ULTRA_COMPACT_REQUANT_RECORD_BYTES
    return bytes(result)


def matrix_fixed_point(real_multiplier: float) -> tuple[int, int]:
    """Encode a positive scale ratio for the Matrix wide-product epilogue."""

    value = float(real_multiplier)
    if not math.isfinite(value) or value <= 0.0:
        raise QuantizationContractError("Matrix real multiplier must be positive and finite")
    significand, exponent = math.frexp(value)
    multiplier = int(math.floor(significand * (1 << 31) + 0.5))
    if multiplier == 1 << 31:
        multiplier >>= 1
        exponent += 1
    shift = 31 - exponent
    if not 1 <= shift <= 63:
        raise QuantizationContractError("Matrix scale ratio is outside fixed-point range")
    return multiplier, shift
