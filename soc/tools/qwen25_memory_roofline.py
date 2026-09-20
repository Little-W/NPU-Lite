#!/usr/bin/env python3
"""Compute the external-memory roofline for Qwen2.5 decoder tokens.

The Q25FUL2 decoder reads the complete W4 model once per decoded token.  At
long context it also streams every prior K/V record once for each decoder
layer.  This tool isolates that unavoidable payload from DMA command and
compute-cycle effects, so a token/s target is not attributed to a scheduler
change that cannot meet the DDR byte budget.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from typing import Any


QWEN25_DECODER_LAYERS = 24
QWEN25_KV_HEADS = 2
QWEN25_HEAD_DIM = 64
# Measured from the Q25FUL2 MQR4 static graph.  These weights are W4 packed
# panels plus their immutable profile payloads that must be read once/token.
Q25FUL2_WEIGHT_BYTES = 246_980_608
# Position-zero DDR trace minus weights and its one 512-B K/V record/layer.
# It covers immutable parameter/profile records, command fetch and small
# activation traffic.  Keeping it explicit avoids presenting a KV-only bound
# as a whole-token number.
Q25FUL2_FIXED_NON_KV_BYTES = 18_542_736


@dataclasses.dataclass(frozen=True)
class Roofline:
    context_tokens: int
    kv_bits: int
    kv_scale_bytes: int
    kv_record_bytes: int
    kv_history_bytes: int
    fixed_bytes: int
    payload_bytes: int
    bus_bytes_per_cycle: float
    effective_bandwidth_bytes_per_second: float
    ceiling_tokens_per_second: float
    target_tokens_per_second: float
    required_efficiency: float

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def kv_record_bytes(*, kv_bits: int, kv_scale_bytes: int,
                    kv_heads: int = QWEN25_KV_HEADS,
                    head_dim: int = QWEN25_HEAD_DIM) -> int:
    """Return bytes for one token's K and V across all KV heads.

    ``kv_scale_bytes`` is the scale storage for *one* K or V vector.  A
    per-token/per-head FP16 affine scale consequently uses two bytes, and a
    record stores ``2 * kv_heads`` such scale values.  W4 records remain
    byte-addressable: two codes are packed in each byte.
    """
    if kv_bits not in (4, 8, 16):
        raise ValueError("kv_bits must be one of 4, 8 or 16")
    if kv_scale_bytes < 0:
        raise ValueError("kv_scale_bytes must be non-negative")
    code_bits = 2 * kv_heads * head_dim * kv_bits
    if code_bits % 8:
        raise ValueError("K/V code layout is not byte aligned")
    return code_bits // 8 + 2 * kv_heads * kv_scale_bytes


def estimate(*, context_tokens: int, kv_bits: int,
             kv_scale_bytes: int, target_tokens_per_second: float,
             clock_hz: float, data_bus_bits: int, efficiency: float,
             weight_bytes: int = Q25FUL2_WEIGHT_BYTES,
             fixed_non_kv_bytes: int = Q25FUL2_FIXED_NON_KV_BYTES,
             layers: int = QWEN25_DECODER_LAYERS) -> Roofline:
    if context_tokens < 1 or layers < 1:
        raise ValueError("context_tokens and layers must be positive")
    if clock_hz <= 0 or data_bus_bits <= 0 or data_bus_bits % 8:
        raise ValueError("clock_hz and byte-addressable data_bus_bits must be positive")
    if not 0 < efficiency <= 1:
        raise ValueError("efficiency must be in (0, 1]")
    if target_tokens_per_second <= 0:
        raise ValueError("target_tokens_per_second must be positive")
    if weight_bytes < 0 or fixed_non_kv_bytes < 0:
        raise ValueError("payload constants must be non-negative")

    record = kv_record_bytes(kv_bits=kv_bits, kv_scale_bytes=kv_scale_bytes)
    history = context_tokens * layers * record
    payload = weight_bytes + fixed_non_kv_bytes + history
    bus_bytes = data_bus_bits / 8.0
    effective_bandwidth = clock_hz * bus_bytes * efficiency
    ceiling = effective_bandwidth / payload
    required_efficiency = (
        payload * target_tokens_per_second / (clock_hz * bus_bytes)
    )
    return Roofline(
        context_tokens=context_tokens,
        kv_bits=kv_bits,
        kv_scale_bytes=kv_scale_bytes,
        kv_record_bytes=record,
        kv_history_bytes=history,
        fixed_bytes=weight_bytes + fixed_non_kv_bytes,
        payload_bytes=payload,
        bus_bytes_per_cycle=bus_bytes,
        effective_bandwidth_bytes_per_second=effective_bandwidth,
        ceiling_tokens_per_second=ceiling,
        target_tokens_per_second=target_tokens_per_second,
        required_efficiency=required_efficiency,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-tokens", type=int, default=32_768)
    parser.add_argument("--kv-bits", type=int, choices=(4, 8, 16), default=16)
    parser.add_argument("--kv-scale-bytes", type=int, default=0,
                        help="bytes per per-token/per-head K or V scale")
    parser.add_argument("--target-token-per-second", type=float, default=1.9)
    parser.add_argument("--clock-hz", type=float, default=100_000_000)
    parser.add_argument("--data-bus-bits", type=int, default=64)
    parser.add_argument("--efficiency", type=float, default=0.90)
    parser.add_argument("--weight-bytes", type=int, default=Q25FUL2_WEIGHT_BYTES)
    parser.add_argument("--fixed-non-kv-bytes", type=int,
                        default=Q25FUL2_FIXED_NON_KV_BYTES)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = estimate(
        context_tokens=args.context_tokens,
        kv_bits=args.kv_bits,
        kv_scale_bytes=args.kv_scale_bytes,
        target_tokens_per_second=args.target_token_per_second,
        clock_hz=args.clock_hz,
        data_bus_bits=args.data_bus_bits,
        efficiency=args.efficiency,
        weight_bytes=args.weight_bytes,
        fixed_non_kv_bytes=args.fixed_non_kv_bytes,
    )
    if args.json:
        print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
        return
    mib = 1024 * 1024
    print(
        f"context={result.context_tokens} KV{result.kv_bits} "
        f"record={result.kv_record_bytes} B history={result.kv_history_bytes / mib:.3f} MiB "
        f"payload={result.payload_bytes / mib:.3f} MiB "
        f"ceiling={result.ceiling_tokens_per_second:.4f} token/s "
        f"required_efficiency={result.required_efficiency:.4%}"
    )


if __name__ == "__main__":
    main()
