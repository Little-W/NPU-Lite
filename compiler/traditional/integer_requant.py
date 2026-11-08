#!/usr/bin/env python3
"""Fixed-point parameter preparation shared by integer compiler paths."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass


QADD_PARAMS_MAGIC = 0x31444151
QADD_PARAMS_BYTES = 64
QMUL_PARAMS_MAGIC = 0x314C4D51
QMUL_PARAMS_BYTES = 64
QREQUANT_PARAMS_MAGIC = 0x31515251
QREQUANT_PARAMS_BYTES = 64
QFP32_REQUANT_PARAMS_MAGIC = 0x31524651
QFP32_REQUANT_EXACT_PARAMS_MAGIC = 0x32524651
QFP32_REQUANT_PARAMS_BYTES = 64
QACT_PARAMS_MAGIC = 0x31544151
QACT_PARAMS_BYTES = 64
# QLT1 has the same 64-byte numeric layout as QAT1.  It is an opt-in
# marker for the static INT8 SiLU path; regular callers must keep emitting
# QAT1 unless they explicitly request this marker.
QACT_LUT_PARAMS_MAGIC = 0x31544C51
QACT_LUT_TABLE_BYTES = 256
QSOFTMAX_PARAMS_MAGIC = 0x314D5351
QSOFTMAX_PARAMS_BYTES = 64
QNORM_PARAMS_MAGIC = 0x314D4E51
QNORM_PARAMS_BYTES = 64
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_DTYPE_LIMITS = {
    "int8": (-(1 << 7), (1 << 7) - 1),
    "int16": (-(1 << 15), (1 << 15) - 1),
}
_REQUANT_DTYPE_LIMITS = {
    "int4": (-(1 << 3), (1 << 3) - 1),
    **_DTYPE_LIMITS,
}


class IntegerRequantError(ValueError):
    """Invalid fixed-point scaling parameters."""


@dataclass(frozen=True)
class QAddParameters:
    """Integer ADD parameters in the hardware-visible 64-byte layout."""

    input0_offset: int
    input1_offset: int
    output_offset: int
    input0_multiplier: int
    input1_multiplier: int
    output_multiplier: int
    input0_shift: int
    input1_shift: int
    output_shift: int
    left_shift: int
    activation_min: int
    activation_max: int

    def words(self) -> tuple[int, ...]:
        return (
            QADD_PARAMS_MAGIC,
            self.input0_offset,
            self.input1_offset,
            self.output_offset,
            self.input0_multiplier,
            self.input1_multiplier,
            self.output_multiplier,
            self.input0_shift,
            self.input1_shift,
            self.output_shift,
            self.left_shift,
            self.activation_min,
            self.activation_max,
            0,
            0,
            0,
        )

    def pack(self) -> bytes:
        result = struct.pack("<I12i3I", *self.words())
        assert len(result) == QADD_PARAMS_BYTES
        return result


@dataclass(frozen=True)
class QMulParameters:
    """Integer MUL parameters in the hardware-visible 64-byte layout."""

    input0_offset: int
    input1_offset: int
    output_offset: int
    output_multiplier: int
    output_shift: int
    activation_min: int
    activation_max: int

    def words(self) -> tuple[int, ...]:
        return (
            QMUL_PARAMS_MAGIC,
            self.input0_offset,
            self.input1_offset,
            self.output_offset,
            self.output_multiplier,
            self.output_shift,
            self.activation_min,
            self.activation_max,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        )

    def pack(self) -> bytes:
        result = struct.pack("<I7i8I", *self.words())
        assert len(result) == QMUL_PARAMS_BYTES
        return result


@dataclass(frozen=True)
class QRequantParameters:
    """INT32-to-integer requantization parameters in the public layout."""

    output_offset: int
    output_multiplier: int
    output_shift: int
    activation_min: int
    activation_max: int

    def words(self) -> tuple[int, ...]:
        return (
            QREQUANT_PARAMS_MAGIC,
            self.output_offset,
            self.output_multiplier,
            self.output_shift,
            self.activation_min,
            self.activation_max,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        )

    def pack(self) -> bytes:
        result = struct.pack("<I5i10I", *self.words())
        assert len(result) == QREQUANT_PARAMS_BYTES
        return result


@dataclass(frozen=True)
class QFP32RequantParameters:
    """Binary32-to-integer requantization parameters in the public layout."""

    output_scale: float
    output_zero_point: int
    activation_min: int
    activation_max: int
    output_layout: int = 0
    exact: bool = False

    def _unsigned_words(self) -> tuple[int, ...]:
        output_scale_bits = struct.unpack(
            "<I", struct.pack("<f", self.output_scale)
        )[0]
        return (
            QFP32_REQUANT_EXACT_PARAMS_MAGIC if self.exact else QFP32_REQUANT_PARAMS_MAGIC,
            output_scale_bits,
            self.output_zero_point & 0xFFFFFFFF,
            self.activation_min & 0xFFFFFFFF,
            self.activation_max & 0xFFFFFFFF,
            self.output_layout,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        )

    def words(self) -> tuple[int, ...]:
        return tuple(
            word if word < (1 << 31) else word - (1 << 32)
            for word in self._unsigned_words()
        )

    def pack(self) -> bytes:
        result = struct.pack("<16I", *self._unsigned_words())
        assert len(result) == QFP32_REQUANT_PARAMS_BYTES
        return result


@dataclass(frozen=True)
class QActivationParameters:
    """Quantized activation parameters in the hardware-visible layout."""

    input_scale: float
    output_scale: float
    input_zero_point: int
    output_zero_point: int
    clip_min: float
    clip_max: float
    magic: int = QACT_PARAMS_MAGIC
    lut_addr: int = 0

    def _unsigned_words(self) -> tuple[int, ...]:
        def float_word(value: float) -> int:
            return struct.unpack("<I", struct.pack("<f", value))[0]

        return (
            self.magic,
            float_word(self.input_scale),
            float_word(self.output_scale),
            self.input_zero_point & 0xFFFFFFFF,
            self.output_zero_point & 0xFFFFFFFF,
            float_word(self.clip_min),
            float_word(self.clip_max),
            self.lut_addr,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        )

    def words(self) -> tuple[int, ...]:
        return tuple(
            word if word < (1 << 31) else word - (1 << 32)
            for word in self._unsigned_words()
        )

    def pack(self) -> bytes:
        result = struct.pack("<16I", *self._unsigned_words())
        assert len(result) == QACT_PARAMS_BYTES
        return result


@dataclass(frozen=True)
class QSoftmaxParameters:
    """Quantized Softmax parameters in the hardware-visible layout."""

    input_scale: float
    output_scale: float
    input_zero_point: int
    output_zero_point: int

    def _unsigned_words(self) -> tuple[int, ...]:
        def float_word(value: float) -> int:
            return struct.unpack("<I", struct.pack("<f", value))[0]

        return (
            QSOFTMAX_PARAMS_MAGIC,
            float_word(self.input_scale),
            float_word(self.output_scale),
            self.input_zero_point & 0xFFFFFFFF,
            self.output_zero_point & 0xFFFFFFFF,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        )

    def words(self) -> tuple[int, ...]:
        return tuple(
            word if word < (1 << 31) else word - (1 << 32)
            for word in self._unsigned_words()
        )

    def pack(self) -> bytes:
        result = struct.pack("<16I", *self._unsigned_words())
        assert len(result) == QSOFTMAX_PARAMS_BYTES
        return result


@dataclass(frozen=True)
class QNormParameters:
    """Quantized normalization parameters in the hardware-visible layout."""

    input_scale: float
    gamma_scale: float
    beta_scale: float
    output_scale: float
    epsilon: float
    input_zero_point: int
    gamma_zero_point: int
    beta_zero_point: int
    output_zero_point: int

    def _unsigned_words(self) -> tuple[int, ...]:
        def float_word(value: float) -> int:
            return struct.unpack("<I", struct.pack("<f", value))[0]

        return (
            QNORM_PARAMS_MAGIC,
            float_word(self.input_scale),
            float_word(self.gamma_scale),
            float_word(self.beta_scale),
            float_word(self.output_scale),
            float_word(self.epsilon),
            self.input_zero_point & 0xFFFFFFFF,
            self.gamma_zero_point & 0xFFFFFFFF,
            self.beta_zero_point & 0xFFFFFFFF,
            self.output_zero_point & 0xFFFFFFFF,
            0,
            0,
            0,
            0,
            0,
            0,
        )

    def words(self) -> tuple[int, ...]:
        return tuple(
            word if word < (1 << 31) else word - (1 << 32)
            for word in self._unsigned_words()
        )

    def pack(self) -> bytes:
        result = struct.pack("<16I", *self._unsigned_words())
        assert len(result) == QNORM_PARAMS_BYTES
        return result


def _positive_finite(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise IntegerRequantError(f"{name} must be positive and finite")
    return result


def _integer(value: int, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise IntegerRequantError(f"{name} must be an integer")
    if value < minimum or value > maximum:
        raise IntegerRequantError(
            f"{name} must be in {minimum}..{maximum}"
        )
    return value


def quantize_multiplier_smaller_than_one(real_multiplier: float) -> tuple[int, int]:
    """Return the signed Q31 multiplier and non-positive binary shift."""

    value = float(real_multiplier)
    if not math.isfinite(value) or value < 0.0 or value >= 1.0:
        raise IntegerRequantError(
            "fixed-point multiplier must be finite and in [0, 1)"
        )
    if value == 0.0:
        return 0, 0
    significand, shift = math.frexp(value)
    multiplier = int(math.floor(significand * (1 << 31) + 0.5))
    if multiplier == 1 << 31:
        multiplier //= 2
        shift += 1
    if shift > 0:
        raise IntegerRequantError(
            "fixed-point multiplier requires a positive shift"
        )
    if shift < -31:
        return 0, 0
    return multiplier, shift


def quantize_multiplier(real_multiplier: float) -> tuple[int, int]:
    """Return the TFLite signed Q31 multiplier and binary shift."""

    value = float(real_multiplier)
    if not math.isfinite(value) or value < 0.0:
        raise IntegerRequantError(
            "fixed-point multiplier must be finite and non-negative"
        )
    if value == 0.0:
        return 0, 0
    significand, shift = math.frexp(value)
    multiplier = int(math.floor(significand * (1 << 31) + 0.5))
    if multiplier == 1 << 31:
        multiplier //= 2
        shift += 1
    if shift < -31:
        return 0, 0
    if shift > 30:
        raise IntegerRequantError(
            "fixed-point multiplier shift exceeds the supported range"
        )
    return multiplier, shift


def prepare_qadd_parameters(
    input0_scale: float,
    input0_zero_point: int,
    input1_scale: float,
    input1_zero_point: int,
    output_scale: float,
    output_zero_point: int,
    dtype: str,
    *,
    activation_min: int | None = None,
    activation_max: int | None = None,
) -> QAddParameters:
    """Prepare the fixed-point ADD parameters used by integer TFLite kernels."""

    normalized_dtype = str(dtype).lower()
    if normalized_dtype not in _DTYPE_LIMITS:
        raise IntegerRequantError("integer ADD supports int8 or int16")
    value_min, value_max = _DTYPE_LIMITS[normalized_dtype]
    scale0 = _positive_finite(input0_scale, "input0_scale")
    scale1 = _positive_finite(input1_scale, "input1_scale")
    scale_out = _positive_finite(output_scale, "output_scale")
    zero0 = _integer(input0_zero_point, "input0_zero_point", value_min, value_max)
    zero1 = _integer(input1_zero_point, "input1_zero_point", value_min, value_max)
    zero_out = _integer(output_zero_point, "output_zero_point", value_min, value_max)
    clamp_min = _integer(
        value_min if activation_min is None else activation_min,
        "activation_min",
        value_min,
        value_max,
    )
    clamp_max = _integer(
        value_max if activation_max is None else activation_max,
        "activation_max",
        value_min,
        value_max,
    )
    if clamp_min > clamp_max:
        raise IntegerRequantError("activation_min must not exceed activation_max")

    left_shift = 20 if normalized_dtype == "int8" else 15
    twice_max_input_scale = 2.0 * max(scale0, scale1)
    output_real_multiplier = twice_max_input_scale / (
        float(1 << left_shift) * scale_out
    )
    input0_multiplier, input0_shift = quantize_multiplier_smaller_than_one(
        scale0 / twice_max_input_scale
    )
    input1_multiplier, input1_shift = quantize_multiplier_smaller_than_one(
        scale1 / twice_max_input_scale
    )
    output_multiplier, output_shift = quantize_multiplier_smaller_than_one(
        output_real_multiplier
    )
    return QAddParameters(
        input0_offset=-zero0,
        input1_offset=-zero1,
        output_offset=zero_out,
        input0_multiplier=input0_multiplier,
        input1_multiplier=input1_multiplier,
        output_multiplier=output_multiplier,
        input0_shift=input0_shift,
        input1_shift=input1_shift,
        output_shift=output_shift,
        left_shift=left_shift,
        activation_min=clamp_min,
        activation_max=clamp_max,
    )


def prepare_qmul_parameters(
    input0_scale: float,
    input0_zero_point: int,
    input1_scale: float,
    input1_zero_point: int,
    output_scale: float,
    output_zero_point: int,
    dtype: str,
    *,
    activation_min: int | None = None,
    activation_max: int | None = None,
) -> QMulParameters:
    """Prepare the fixed-point MUL parameters used by integer TFLite kernels."""

    normalized_dtype = str(dtype).lower()
    if normalized_dtype not in _DTYPE_LIMITS:
        raise IntegerRequantError("integer MUL supports int8 or int16")
    value_min, value_max = _DTYPE_LIMITS[normalized_dtype]
    scale0 = _positive_finite(input0_scale, "input0_scale")
    scale1 = _positive_finite(input1_scale, "input1_scale")
    scale_out = _positive_finite(output_scale, "output_scale")
    zero0 = _integer(input0_zero_point, "input0_zero_point", value_min, value_max)
    zero1 = _integer(input1_zero_point, "input1_zero_point", value_min, value_max)
    zero_out = _integer(output_zero_point, "output_zero_point", value_min, value_max)
    if normalized_dtype == "int16" and (zero0 != 0 or zero1 != 0 or zero_out != 0):
        raise IntegerRequantError("INT16 MUL requires symmetric zero points")
    clamp_min = _integer(
        value_min if activation_min is None else activation_min,
        "activation_min",
        value_min,
        value_max,
    )
    clamp_max = _integer(
        value_max if activation_max is None else activation_max,
        "activation_max",
        value_min,
        value_max,
    )
    if clamp_min > clamp_max:
        raise IntegerRequantError("activation_min must not exceed activation_max")
    output_multiplier, output_shift = quantize_multiplier(
        scale0 * scale1 / scale_out
    )
    maximum_shift = 15 if normalized_dtype == "int8" else 0
    if output_shift > maximum_shift:
        raise IntegerRequantError(
            "integer MUL scale can overflow the supported INT32 multiplier input"
        )
    maximum0 = max(abs(value_min - zero0), abs(value_max - zero0))
    maximum1 = max(abs(value_min - zero1), abs(value_max - zero1))
    shifted_maximum = maximum0 * maximum1 * (1 << max(output_shift, 0))
    if shifted_maximum > _INT32_MAX:
        raise IntegerRequantError(
            "integer MUL scale can overflow the TFLite INT32 multiplier input"
        )
    return QMulParameters(
        input0_offset=-zero0,
        input1_offset=-zero1,
        output_offset=zero_out,
        output_multiplier=output_multiplier,
        output_shift=output_shift,
        activation_min=clamp_min,
        activation_max=clamp_max,
    )


def prepare_qrequant_parameters(
    accumulator_scale: float,
    output_scale: float,
    output_zero_point: int,
    dtype: str,
    *,
    input_dtype: str = "int32",
    activation_min: int | None = None,
    activation_max: int | None = None,
) -> QRequantParameters:
    """Prepare a TFLite-style INT32 accumulator requantization record."""

    normalized_dtype = str(dtype).lower()
    if normalized_dtype not in _REQUANT_DTYPE_LIMITS:
        raise IntegerRequantError(
            "requantization output supports int4, int8 or int16"
        )
    value_min, value_max = _REQUANT_DTYPE_LIMITS[normalized_dtype]
    scale_in = _positive_finite(accumulator_scale, "accumulator_scale")
    scale_out = _positive_finite(output_scale, "output_scale")
    zero_out = _integer(output_zero_point, "output_zero_point", value_min, value_max)
    clamp_min = _integer(
        value_min if activation_min is None else activation_min,
        "activation_min",
        value_min,
        value_max,
    )
    clamp_max = _integer(
        value_max if activation_max is None else activation_max,
        "activation_max",
        value_min,
        value_max,
    )
    if clamp_min > clamp_max:
        raise IntegerRequantError("activation_min must not exceed activation_max")
    normalized_input_dtype = str(input_dtype).lower()
    maximum_shift = {"int8": 23, "int16": 15, "int32": 0}.get(
        normalized_input_dtype
    )
    if maximum_shift is None:
        raise IntegerRequantError("requantization input supports int8, int16 or int32")
    real_multiplier = scale_in / scale_out
    if normalized_input_dtype == "int32" and real_multiplier >= 1.0:
        raise IntegerRequantError(
            "requantization accumulator_scale/output_scale must be less than one"
        )
    output_multiplier, output_shift = quantize_multiplier(real_multiplier)
    if output_shift > maximum_shift:
        raise IntegerRequantError(
            "requantization scale can overflow the supported INT32 multiplier input"
        )
    return QRequantParameters(
        output_offset=zero_out,
        output_multiplier=output_multiplier,
        output_shift=output_shift,
        activation_min=clamp_min,
        activation_max=clamp_max,
    )


@dataclass(frozen=True)
class Q15RoPEInputParameters:
    """Static input rescale and a proven bound for a Q1.15 rotation.

    The caller must use ``output_scale`` for both the rotated codes and every
    consumer (KV, QK, etc.). This is range protection, not an activation clip.
    """

    output_scale: float
    input_limit: int
    coefficient_l1_bound: int
    requant: QRequantParameters


def prepare_q15_rope_input_parameters(
    input_scale: float,
    preferred_output_scale: float,
    *,
    coefficient_l1_bound: int = 46342,
) -> Q15RoPEInputParameters:
    """Reserve rotation headroom using the existing INT16 requantizer.

    ``coefficient_l1_bound`` must bound |cos_code|+|sin_code| for every
    position using this scale: 46342 safely covers rounded unit-circle Q15
    tables; 65536 covers arbitrary signed16 coefficients. The upper RNE tie
    (32767.5 -> 32768) is excluded. Check the *encoded* multiplier, because
    a real-valued scale inequality alone does not prove runtime behavior.
    """

    source = _positive_finite(input_scale, "input_scale")
    preferred = _positive_finite(preferred_output_scale, "preferred_output_scale")
    gain = _integer(coefficient_l1_bound, "coefficient_l1_bound", 1, 65536)
    limit = min(32767, ((32767 << 15) + (1 << 14) - 1) // gain)
    scale = _positive_finite(
        max(preferred, source * (32768.0 / limit)), "rope_output_scale"
    )
    for _ in range(8):
        params = prepare_qrequant_parameters(
            source, scale, 0, "int16", input_dtype="int16"
        )
        # Positive multipliers are monotone over the complete INT16 domain.
        # Do not clamp to +/-limit: scaling must prevent that loss itself.
        endpoints = [reference_qrequant(value, params) for value in (-32768, 32767)]
        if max(abs(value) for value in endpoints) <= limit:
            return Q15RoPEInputParameters(scale, limit, gain, params)
        scale = _positive_finite(scale * (1.0 + 2.0**-20), "rope_output_scale")
    raise IntegerRequantError("cannot encode a range-safe Q15 RoPE input scale")


def prepare_qfp32_requant_parameters(
    output_scale: float,
    output_zero_point: int,
    dtype: str,
    *,
    activation_min: int | None = None,
    activation_max: int | None = None,
    output_layout: int = 0,
    exact: bool = False,
) -> QFP32RequantParameters:
    """Prepare the 64-byte record consumed by ``FP32_REQUANTIZE``."""

    normalized_dtype = str(dtype).lower()
    if not isinstance(exact, bool) or (exact and normalized_dtype not in ("int8", "int16")):
        raise IntegerRequantError("QFR2 exact requantization requires INT8 or INT16")
    if normalized_dtype not in _REQUANT_DTYPE_LIMITS:
        raise IntegerRequantError(
            "FP32 requantization output supports int4, int8 or int16"
        )
    value_min, value_max = _REQUANT_DTYPE_LIMITS[normalized_dtype]
    scale_out = _positive_finite(output_scale, "output_scale")
    if exact:
        try:
            scale_bits = struct.unpack("<I", struct.pack("<f", scale_out))[0]
        except OverflowError as error:
            raise IntegerRequantError("QFR2 output_scale must be finite positive FP32") from error
        if not scale_bits or scale_bits >= 0x7F800000:
            raise IntegerRequantError("QFR2 output_scale must be finite positive FP32")
    zero_out = _integer(
        output_zero_point, "output_zero_point", value_min, value_max
    )
    clamp_min = _integer(
        value_min if activation_min is None else activation_min,
        "activation_min",
        value_min,
        value_max,
    )
    clamp_max = _integer(
        value_max if activation_max is None else activation_max,
        "activation_max",
        value_min,
        value_max,
    )
    if clamp_min > clamp_max:
        raise IntegerRequantError("activation_min must not exceed activation_max")
    layout = _integer(output_layout, "output_layout", 0, 0)
    return QFP32RequantParameters(
        output_scale=scale_out,
        output_zero_point=zero_out,
        activation_min=clamp_min,
        activation_max=clamp_max,
        output_layout=layout,
        exact=exact,
    )


def prepare_qactivation_parameters(
    input_scale: float,
    input_zero_point: int,
    output_scale: float,
    output_zero_point: int,
    dtype: str,
    *,
    clip_min: float = -16.0,
    clip_max: float = 16.0,
    record_magic: int = QACT_PARAMS_MAGIC,
    lut_addr: int = 0,
) -> QActivationParameters:
    """Prepare the numeric record for a quantized Complex activation.

    ``QAT1`` remains the default ABI marker.  ``QLT1`` is reserved for the
    static INT8 SiLU path and shares exactly the same numeric payload.
    """

    normalized_dtype = str(dtype).lower()
    if normalized_dtype not in _DTYPE_LIMITS:
        raise IntegerRequantError("quantized activation supports int8 or int16")
    value_min, value_max = _DTYPE_LIMITS[normalized_dtype]
    scale_in = _positive_finite(input_scale, "input_scale")
    scale_out = _positive_finite(output_scale, "output_scale")
    zero_in = _integer(
        input_zero_point, "input_zero_point", value_min, value_max
    )
    zero_out = _integer(
        output_zero_point, "output_zero_point", value_min, value_max
    )
    lower = float(clip_min)
    upper = float(clip_max)
    if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
        raise IntegerRequantError(
            "activation clip bounds must be finite and increasing"
        )
    magic = _integer(record_magic, "record_magic", 0, 0xFFFFFFFF)
    if magic not in (QACT_PARAMS_MAGIC, QACT_LUT_PARAMS_MAGIC):
        raise IntegerRequantError("record_magic must select QAT1 or QLT1")
    table_addr = _integer(lut_addr, "lut_addr", 0, (1 << 20) - 1)
    if magic != QACT_LUT_PARAMS_MAGIC and table_addr != 0:
        raise IntegerRequantError("lut_addr is only valid for QLT1")
    if table_addr != 0 and (
        table_addr & 7 or table_addr + QACT_LUT_TABLE_BYTES > (1 << 20)
    ):
        raise IntegerRequantError(
            "lut_addr must be 8-byte aligned and contain a 256-byte L1 table"
        )
    return QActivationParameters(
        input_scale=scale_in,
        output_scale=scale_out,
        input_zero_point=zero_in,
        output_zero_point=zero_out,
        clip_min=lower,
        clip_max=upper,
        magic=magic,
        lut_addr=table_addr,
    )


def _fp32(value: float) -> float:
    """Round one elementary result to IEEE binary32."""

    return struct.unpack("<f", struct.pack("<f", value))[0]


def _fp32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _fp32_from_bits(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _fp32_add(a: float, b: float) -> float:
    return _fp32(a + b)


def _fp32_sub(a: float, b: float) -> float:
    return _fp32(a - b)


def _fp32_mul(a: float, b: float) -> float:
    return _fp32(a * b)


def _round_nearest_integer_float(value: float) -> int:
    negative = value < 0.0
    magnitude = -value if negative else value
    integer = int(magnitude)
    fraction = _fp32_sub(magnitude, float(integer))
    if fraction > 0.5 or (fraction == 0.5 and integer & 1):
        integer += 1
    return -integer if negative else integer


def _pow2_integer(exponent: int) -> float:
    if exponent < -149:
        return 0.0
    if exponent < -126:
        return _fp32_from_bits(1 << (exponent + 149))
    if exponent > 127:
        return _fp32_from_bits(0x7F7FFFFF)
    return _fp32_from_bits((exponent + 127) << 23)


def _scale_pow2_saturating(value: float, exponent: int) -> float:
    while exponent > 127:
        value = _fp32_mul(value, _pow2_integer(127))
        exponent -= 127
        bits = _fp32_bits(value)
        if bits & 0x7F800000 == 0x7F800000:
            return _fp32_from_bits((bits & 0x80000000) | 0x7F7FFFFF)
    while exponent < -149:
        value = _fp32_mul(value, _pow2_integer(-149))
        exponent += 149
        if value == 0.0:
            return value
    value = _fp32_mul(value, _pow2_integer(exponent))
    bits = _fp32_bits(value)
    if bits & 0x7F800000 == 0x7F800000:
        return _fp32_from_bits((bits & 0x80000000) | 0x7F7FFFFF)
    return value


def _normalize_positive_float(value: float) -> tuple[float, int]:
    bits = _fp32_bits(value)
    exponent_field = (bits >> 23) & 0xFF
    if exponent_field == 0:
        value = _fp32_mul(value, float.fromhex("0x1p+24"))
        bits = _fp32_bits(value)
        exponent_field = (bits >> 23) & 0xFF
        exponent = exponent_field - 127 - 24
    else:
        exponent = exponent_field - 127
    return _fp32_from_bits(0x3F800000 | (bits & 0x007FFFFF)), exponent


def _exp_approx(value: float) -> float:
    if math.isnan(value):
        return 0.0
    if value < -16.0:
        return 0.0
    if value > 16.0:
        value = 16.0
    exponent = _round_nearest_integer_float(
        _fp32_mul(value, float.fromhex("0x1.715476p+0"))
    )
    reduced = _fp32_sub(
        value,
        _fp32_mul(float(exponent), float.fromhex("0x1.62e300p-1")),
    )
    reduced = _fp32_sub(
        reduced,
        _fp32_mul(float(exponent), float.fromhex("0x1.2fefa2p-17")),
    )
    polynomial = float.fromhex("0x1.6c16c2p-10")
    for coefficient in (
        "0x1.111112p-7",
        "0x1.555556p-5",
        "0x1.555556p-3",
        "0x1.000000p-1",
        "0x1.000000p+0",
        "0x1.000000p+0",
    ):
        polynomial = _fp32_add(
            float.fromhex(coefficient), _fp32_mul(reduced, polynomial)
        )
    return _fp32_mul(polynomial, _pow2_integer(exponent))


def _reciprocal_approx(value: float) -> float:
    bits = _fp32_bits(value)
    sign = bits & 0x80000000
    magnitude_bits = bits & 0x7FFFFFFF
    exponent_bits = magnitude_bits & 0x7F800000
    if magnitude_bits == 0:
        return _fp32_from_bits(sign | 0x7F7FFFFF)
    if exponent_bits == 0x7F800000:
        if magnitude_bits & 0x007FFFFF:
            return 0.0
        return _fp32_from_bits(sign)
    magnitude = _fp32_from_bits(magnitude_bits)
    mantissa, exponent = _normalize_positive_float(magnitude)
    estimate = _fp32_sub(
        float.fromhex("0x1.69696ap+0"),
        _fp32_mul(float.fromhex("0x1.e1e1e2p-2"), mantissa),
    )
    for _ in range(3):
        product = _fp32_mul(mantissa, estimate)
        estimate = _fp32_mul(estimate, _fp32_sub(2.0, product))
    estimate = _scale_pow2_saturating(estimate, -exponent)
    return _fp32_from_bits(_fp32_bits(estimate) | sign)


def _sigmoid_approx(value: float) -> float:
    if math.isnan(value):
        return 0.0
    if value > 16.0:
        return 1.0
    if value < -16.0:
        return 0.0
    negative = bool(_fp32_bits(value) & 0x80000000)
    exponential = _exp_approx(_fp32(-abs(value)))
    inverse = _reciprocal_approx(_fp32_add(1.0, exponential))
    return _fp32_mul(exponential, inverse) if negative else inverse


def _silu_approx(value: float) -> float:
    if math.isnan(value):
        return 0.0
    if value > 16.0:
        return value
    if value < -16.0:
        return 0.0
    return _fp32_mul(value, _sigmoid_approx(value))


def _float_to_int_rne(value: float) -> int:
    bits = _fp32_bits(value)
    sign = bits & 0x80000000
    exponent_field = (bits >> 23) & 0xFF
    fraction_field = bits & 0x007FFFFF
    magnitude = 0
    remainder = 0
    half = 0
    if exponent_field == 0xFF:
        if fraction_field:
            return 0
        return _INT32_MIN if sign else _INT32_MAX
    if exponent_field == 0:
        remainder = fraction_field
        exponent = -126
    else:
        significand = 0x00800000 | fraction_field
        exponent = exponent_field - 127
        if exponent >= 31:
            return _INT32_MIN if sign else _INT32_MAX
        if exponent >= 23:
            magnitude = significand << (exponent - 23)
        elif exponent >= 0:
            shift = 23 - exponent
            magnitude = significand >> shift
            remainder = significand & ((1 << shift) - 1)
            half = 1 << (shift - 1)
        else:
            remainder = significand
            if exponent == -1:
                half = 0x00800000
    if exponent == -1:
        increment = remainder > half
    else:
        increment = (
            exponent >= 0
            and remainder != 0
            and (remainder > half or (remainder == half and magnitude & 1))
        )
    if increment:
        magnitude += 1
    if sign:
        return _INT32_MIN if magnitude >= 0x80000000 else -magnitude
    return min(magnitude, _INT32_MAX)


def build_qactivation_silu_lut(params: QActivationParameters) -> bytes:
    """Build the bit-exact 256-entry INT8 SiLU table consumed by QLT1.

    Entries are indexed by ``raw_byte ^ 0x80`` so table entry zero represents
    signed input -128, matching the RTL cache layout.  Every elementary
    floating-point operation rounds to binary32 and uses the same polynomial
    exp/reciprocal sequence as the Complex scalar compatibility path.
    """

    if params.magic != QACT_LUT_PARAMS_MAGIC:
        raise IntegerRequantError("SiLU LUT generation requires QLT1")
    table = bytearray()
    input_scale = _fp32(params.input_scale)
    output_reciprocal = _reciprocal_approx(_fp32(params.output_scale))
    clip_min = _fp32(params.clip_min)
    clip_max = _fp32(params.clip_max)
    for signed_code in range(-128, 128):
        centered = signed_code - params.input_zero_point
        value = _fp32_mul(_fp32(float(centered)), input_scale)
        value = min(max(value, clip_min), clip_max)
        activated = _silu_approx(value)
        scaled = _fp32_mul(activated, output_reciprocal)
        output = _float_to_int_rne(scaled) + params.output_zero_point
        table.append(min(max(output, -128), 127) & 0xFF)
    assert len(table) == QACT_LUT_TABLE_BYTES
    return bytes(table)


def prepare_qsoftmax_parameters(
    input_scale: float,
    input_zero_point: int,
    output_scale: float,
    output_zero_point: int,
    dtype: str,
) -> QSoftmaxParameters:
    """Prepare the numeric record for a quantized Softmax operation."""

    normalized_dtype = str(dtype).lower()
    if normalized_dtype not in _DTYPE_LIMITS:
        raise IntegerRequantError("quantized Softmax supports int8 or int16")
    value_min, value_max = _DTYPE_LIMITS[normalized_dtype]
    return QSoftmaxParameters(
        input_scale=_positive_finite(input_scale, "input_scale"),
        output_scale=_positive_finite(output_scale, "output_scale"),
        input_zero_point=_integer(
            input_zero_point, "input_zero_point", value_min, value_max
        ),
        output_zero_point=_integer(
            output_zero_point, "output_zero_point", value_min, value_max
        ),
    )


def prepare_qnorm_parameters(
    input_scale: float,
    input_zero_point: int,
    gamma_scale: float,
    gamma_zero_point: int,
    output_scale: float,
    output_zero_point: int,
    dtype: str,
    *,
    epsilon: float,
    beta_scale: float | None = None,
    beta_zero_point: int = 0,
) -> QNormParameters:
    """Prepare the numeric record for quantized LayerNorm or RMSNorm."""

    normalized_dtype = str(dtype).lower()
    if normalized_dtype not in _DTYPE_LIMITS:
        raise IntegerRequantError(
            "quantized normalization supports int8 or int16"
        )
    value_min, value_max = _DTYPE_LIMITS[normalized_dtype]
    epsilon_value = _positive_finite(epsilon, "epsilon")
    if beta_scale is None:
        normalized_beta_scale = 0.0
        normalized_beta_zero = 0
    else:
        normalized_beta_scale = _positive_finite(beta_scale, "beta_scale")
        normalized_beta_zero = _integer(
            beta_zero_point, "beta_zero_point", value_min, value_max
        )
    return QNormParameters(
        input_scale=_positive_finite(input_scale, "input_scale"),
        gamma_scale=_positive_finite(gamma_scale, "gamma_scale"),
        beta_scale=normalized_beta_scale,
        output_scale=_positive_finite(output_scale, "output_scale"),
        epsilon=epsilon_value,
        input_zero_point=_integer(
            input_zero_point, "input_zero_point", value_min, value_max
        ),
        gamma_zero_point=_integer(
            gamma_zero_point, "gamma_zero_point", value_min, value_max
        ),
        beta_zero_point=normalized_beta_zero,
        output_zero_point=_integer(
            output_zero_point, "output_zero_point", value_min, value_max
        ),
    )


def _truncating_divide(numerator: int, denominator: int) -> int:
    quotient = abs(numerator) // denominator
    return -quotient if numerator < 0 else quotient


def saturating_rounding_doubling_high_mul(left: int, right: int) -> int:
    """Bit-exact signed 32-bit high multiply used by the hardware path."""

    if left == _INT32_MIN and right == _INT32_MIN:
        return _INT32_MAX
    product = left * right
    nudge = (1 << 30) if product >= 0 else 1 - (1 << 30)
    return _truncating_divide(product + nudge, 1 << 31)


def rounding_divide_by_power_of_two(value: int, exponent: int) -> int:
    """Round a signed integer division by 2**exponent away from a tie."""

    if exponent < 0 or exponent > 31:
        raise IntegerRequantError("division exponent must be in 0..31")
    if exponent == 0:
        return value
    mask = (1 << exponent) - 1
    remainder = value & mask
    threshold = (mask >> 1) + (1 if value < 0 else 0)
    return (value >> exponent) + (1 if remainder > threshold else 0)


def multiply_by_quantized_multiplier(value: int, multiplier: int, shift: int) -> int:
    if shift < -31 or shift > 30:
        raise IntegerRequantError("fixed-point shift must be in -31..30")
    if shift > 0:
        value *= 1 << shift
        if value < _INT32_MIN or value > _INT32_MAX:
            raise IntegerRequantError("fixed-point left shift overflows INT32")
    return rounding_divide_by_power_of_two(
        saturating_rounding_doubling_high_mul(value, multiplier),
        max(-shift, 0),
    )


def reference_qadd(input0: int, input1: int, params: QAddParameters) -> int:
    """Evaluate one element with the same fixed-point order as the NPU."""

    scaled0 = multiply_by_quantized_multiplier(
        (input0 + params.input0_offset) * (1 << params.left_shift),
        params.input0_multiplier,
        params.input0_shift,
    )
    scaled1 = multiply_by_quantized_multiplier(
        (input1 + params.input1_offset) * (1 << params.left_shift),
        params.input1_multiplier,
        params.input1_shift,
    )
    scaled_sum = multiply_by_quantized_multiplier(
        scaled0 + scaled1,
        params.output_multiplier,
        params.output_shift,
    )
    return min(
        params.activation_max,
        max(params.activation_min, scaled_sum + params.output_offset),
    )


def reference_qmul(input0: int, input1: int, params: QMulParameters) -> int:
    """Evaluate one element with the TFLite integer MUL operation order."""

    product = (input0 + params.input0_offset) * (
        input1 + params.input1_offset
    )
    scaled = multiply_by_quantized_multiplier(
        product,
        params.output_multiplier,
        params.output_shift,
    )
    return min(
        params.activation_max,
        max(params.activation_min, scaled + params.output_offset),
    )


def reference_qrequant(value: int, params: QRequantParameters) -> int:
    """Requantize one signed INT32 accumulator with TFLite operation order."""

    if value < _INT32_MIN or value > _INT32_MAX:
        raise IntegerRequantError("requantization input must fit INT32")
    scaled = multiply_by_quantized_multiplier(
        value,
        params.output_multiplier,
        params.output_shift,
    )
    return min(
        params.activation_max,
        max(params.activation_min, scaled + params.output_offset),
    )
