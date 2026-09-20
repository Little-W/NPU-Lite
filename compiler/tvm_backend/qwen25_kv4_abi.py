"""Byte-stable Qwen2.5 KV4 cache ABI for the Direct W4A8 data path.

A decoder layer has two KV heads of 64 elements.  K and V are independently
quantized for every token/head with signed symmetric INT4 and one binary16
scale.  The record is deliberately 136 bytes: it is a multiple of the
64-bit DMA beat while avoiding padding that would destroy the 32K DDR budget.

The format is only a storage/numerical contract.  A Direct W4A8 QK consumer
must apply each gathered K scale to its individual score.  A PV consumer must
multiply each probability by its gathered V scale before its Dynamic-A8 stage;
applying a V scale after the dot product is mathematically wrong because the
scale changes with the history row.
"""

from __future__ import annotations

import math
import struct
from typing import Iterable, Sequence

KV_HEADS = 2
HEAD_DIM = 64
INT4_MIN = -8
INT4_MAX = 7
CODES_PER_BYTE = 2
CODES_BYTES_PER_HEAD = HEAD_DIM // CODES_PER_BYTE
SCALE_BYTES = 2
# K codes for all heads, V codes for all heads, then K/V scales in identical
# head order.  128 code bytes + four binary16 scales = 136 bytes.
KV4_RECORD_BYTES = 2 * KV_HEADS * CODES_BYTES_PER_HEAD + 2 * KV_HEADS * SCALE_BYTES
K_CODES_OFFSET = 0
V_CODES_OFFSET = K_CODES_OFFSET + KV_HEADS * CODES_BYTES_PER_HEAD
K_SCALES_OFFSET = V_CODES_OFFSET + KV_HEADS * CODES_BYTES_PER_HEAD
V_SCALES_OFFSET = K_SCALES_OFFSET + KV_HEADS * SCALE_BYTES


class Kv4AbiError(ValueError):
    """The supplied heads cannot be represented by the Qwen2.5 KV4 ABI."""


def _as_head(values: Iterable[float], *, role: str) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if len(result) != HEAD_DIM:
        raise Kv4AbiError(f"{role} head must have {HEAD_DIM} elements")
    if not all(math.isfinite(value) for value in result):
        raise Kv4AbiError(f"{role} head must contain finite values")
    return result


def _fp16_scale(scale: float) -> float:
    """Store/reload a positive scale exactly as the cache will carry it."""
    if not math.isfinite(scale) or scale <= 0.0:
        return 1.0
    try:
        rounded = struct.unpack("<e", struct.pack("<e", scale))[0]
    except OverflowError as exc:
        raise Kv4AbiError("KV head scale exceeds binary16 range") from exc
    if not math.isfinite(rounded) or rounded <= 0.0:
        # A tiny non-zero head can underflow binary16.  Its quantized codes are
        # still all zero at this precision, so use the smallest normal scale
        # instead of creating a zero-divide decode contract.
        rounded = struct.unpack("<e", b"\x00\x04")[0]
    return float(rounded)


def quantize_head(values: Iterable[float], *, role: str = "KV") -> tuple[bytes, float]:
    """Return packed signed-INT4 codes and the stored binary16 scale.

    The code is quantized against the *rounded* binary16 scale, not its
    full-precision precursor.  Therefore software golden and hardware see the
    same dequantization equation ``x_hat = q * s_fp16``.
    """
    head = _as_head(values, role=role)
    max_abs = max(abs(value) for value in head)
    if max_abs == 0.0:
        return bytes(CODES_BYTES_PER_HEAD), 1.0
    scale = _fp16_scale(max_abs / INT4_MAX)
    codes: list[int] = []
    for value in head:
        code = int(round(value / scale))
        codes.append(max(INT4_MIN, min(INT4_MAX, code)))
    packed = bytearray(CODES_BYTES_PER_HEAD)
    for index in range(0, HEAD_DIM, 2):
        # Low nibble is the lower element, matching the project-wide packed
        # INT4 ABI and Direct W4A8 B operand convention.
        low = codes[index] & 0xF
        high = codes[index + 1] & 0xF
        packed[index // 2] = low | (high << 4)
    return bytes(packed), scale


def dequantize_head(codes: bytes, scale: float) -> tuple[float, ...]:
    if len(codes) != CODES_BYTES_PER_HEAD:
        raise Kv4AbiError(f"packed KV head must have {CODES_BYTES_PER_HEAD} bytes")
    scale = _fp16_scale(float(scale))
    values: list[float] = []
    for packed in codes:
        for nibble in (packed & 0xF, packed >> 4):
            signed = nibble - 16 if nibble & 0x8 else nibble
            values.append(signed * scale)
    return tuple(values)


def _split_heads(heads: Sequence[Iterable[float]], *, role: str) -> tuple[tuple[float, ...], ...]:
    if len(heads) != KV_HEADS:
        raise Kv4AbiError(f"{role} requires exactly {KV_HEADS} heads")
    return tuple(_as_head(head, role=role) for head in heads)


def pack_record(k_heads: Sequence[Iterable[float]], v_heads: Sequence[Iterable[float]]) -> bytes:
    """Pack K and V vectors for one decoder layer/token into 136 bytes."""
    k_values = _split_heads(k_heads, role="K")
    v_values = _split_heads(v_heads, role="V")
    k_quantized = [quantize_head(head, role="K") for head in k_values]
    v_quantized = [quantize_head(head, role="V") for head in v_values]
    result = bytearray(KV4_RECORD_BYTES)
    for head, (codes, _scale) in enumerate(k_quantized):
        start = K_CODES_OFFSET + head * CODES_BYTES_PER_HEAD
        result[start:start + CODES_BYTES_PER_HEAD] = codes
    for head, (codes, _scale) in enumerate(v_quantized):
        start = V_CODES_OFFSET + head * CODES_BYTES_PER_HEAD
        result[start:start + CODES_BYTES_PER_HEAD] = codes
    for head, (_codes, scale) in enumerate(k_quantized):
        struct.pack_into("<e", result, K_SCALES_OFFSET + head * SCALE_BYTES, scale)
    for head, (_codes, scale) in enumerate(v_quantized):
        struct.pack_into("<e", result, V_SCALES_OFFSET + head * SCALE_BYTES, scale)
    return bytes(result)


def unpack_record(record: bytes) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]]:
    """Decode a KV4 record into dequantized K and V head vectors."""
    if len(record) != KV4_RECORD_BYTES:
        raise Kv4AbiError(f"KV4 record must have {KV4_RECORD_BYTES} bytes")
    k_result: list[tuple[float, ...]] = []
    v_result: list[tuple[float, ...]] = []
    for head in range(KV_HEADS):
        k_codes = record[K_CODES_OFFSET + head * CODES_BYTES_PER_HEAD:
                         K_CODES_OFFSET + (head + 1) * CODES_BYTES_PER_HEAD]
        v_codes = record[V_CODES_OFFSET + head * CODES_BYTES_PER_HEAD:
                         V_CODES_OFFSET + (head + 1) * CODES_BYTES_PER_HEAD]
        k_scale = struct.unpack_from("<e", record, K_SCALES_OFFSET + head * SCALE_BYTES)[0]
        v_scale = struct.unpack_from("<e", record, V_SCALES_OFFSET + head * SCALE_BYTES)[0]
        k_result.append(dequantize_head(k_codes, k_scale))
        v_result.append(dequantize_head(v_codes, v_scale))
    return tuple(k_result), tuple(v_result)


def record_offsets() -> dict[str, int]:
    """Return immutable byte offsets for compiler/RTL descriptor generators."""
    return {
        "k_codes": K_CODES_OFFSET,
        "v_codes": V_CODES_OFFSET,
        "k_scales": K_SCALES_OFFSET,
        "v_scales": V_SCALES_OFFSET,
        "record_bytes": KV4_RECORD_BYTES,
    }


def quantize_int8(values: Iterable[float]) -> tuple[tuple[int, ...], float]:
    """Symmetrically quantize one dynamic-A8 row using its stored scale."""
    row = tuple(float(value) for value in values)
    if not row or not all(math.isfinite(value) for value in row):
        raise Kv4AbiError("dynamic A8 row must be non-empty and finite")
    maximum = max(abs(value) for value in row)
    if maximum == 0.0:
        return tuple(0 for _ in row), 1.0
    scale = maximum / 127.0
    return (
        tuple(max(-127, min(127, int(round(value / scale)))) for value in row),
        scale,
    )


def qk_score_from_w4a8(
    q_codes: Sequence[int], q_scale: float, k_codes: bytes, k_scale: float,
) -> float:
    """Reference one QK score after Direct W4A8's integer dot product.

    This is the legal place to apply the gathered K scale: each output score
    has exactly one K head/token scale.
    """
    if len(q_codes) != HEAD_DIM:
        raise Kv4AbiError(f"Q code row must have {HEAD_DIM} elements")
    k_values = dequantize_head(k_codes, k_scale)
    q_values = tuple(int(value) * float(q_scale) for value in q_codes)
    return sum(left * right for left, right in zip(q_values, k_values))


def pv_dynamic_a8_input(
    probabilities: Sequence[float], v_scales: Sequence[float],
) -> tuple[tuple[int, ...], float]:
    """Create the Direct-W4A8 A row for one PV reduction tile.

    ``v_scales`` is per history token.  Quantizing only ``probabilities`` and
    trying to multiply a V scale after GEMM would compute
    ``scale * sum(p*qV)`` and is invalid.  This function forms
    ``p[t] * sV[t]`` first, then performs the normal per-row Dynamic-A8
    quantization.  Matrix can therefore accumulate the packed V4 codes with
    no per-MAC floating operation.
    """
    if len(probabilities) != len(v_scales) or not probabilities:
        raise Kv4AbiError("PV probabilities and V scales must be non-empty and same length")
    weighted = []
    for probability, scale in zip(probabilities, v_scales):
        probability = float(probability)
        scale = float(scale)
        if not math.isfinite(probability) or not math.isfinite(scale) or scale <= 0.0:
            raise Kv4AbiError("PV probabilities must be finite and V scales positive")
        weighted.append(probability * scale)
    return quantize_int8(weighted)
