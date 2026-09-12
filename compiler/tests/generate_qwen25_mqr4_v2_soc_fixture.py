#!/usr/bin/env python3
"""Generate the deterministic K256/N17 Q25M4S1 SoC regression image."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from compiler.traditional.npu_model_compiler import pack_direct_panel_b_values
from compiler.tvm_backend.awq_w4a8_lowering import AwqGemmWeights
from compiler.tvm_backend.qwen25_awq_compositor import FORMAT as COMPOSITION_FORMAT
from compiler.tvm_backend.qwen25_mqr4_v2_soc_package import (
    build_composition_linear_soc_package,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ddr-base", type=lambda value: int(value, 0),
                        default=0x0000_0010_0000_0000)
    args = parser.parse_args()
    root = args.work.resolve()
    root.mkdir(parents=True, exist_ok=True)
    k, n = 256, 17
    codes = (np.arange(k * n, dtype=np.uint32).reshape(k, n) % 16).astype(np.uint8)
    zero = np.array([[8] * n, [7] * n], dtype=np.uint8)
    scales = np.array([
        [0.001 + column * 0.00001 for column in range(n)],
        [0.002 + column * 0.00001 for column in range(n)],
    ], dtype=np.float32)
    weights = AwqGemmWeights(codes, zero, scales, 128)
    panel = bytearray()
    for column in range(0, n, 16):
        columns = min(16, n - column)
        for group in range(2):
            tile = np.ascontiguousarray(
                weights.signed_codes[group * 128:(group + 1) * 128,
                                     column:column + columns], dtype=np.int8
            )
            panel.extend(pack_direct_panel_b_values(
                tile.reshape(-1).tolist(), 128, columns, "int4", "int8"
            ))
    panel_bytes = bytes(panel)
    (root / "weights.w4.bin").write_bytes(panel_bytes)
    composition = {
        "format": COMPOSITION_FORMAT,
        "linears": [{
            "name": "model.layers.0.self_attn.o_proj", "k": k, "n": n,
            "group_size": 128, "group_count": 2, "has_bias": False,
            "artifact_ranges": {
                "weights": {"offset": 0, "size_bytes": len(panel_bytes)}
            },
        }],
        "artifacts": {"weights": {
            "file": "weights.w4.bin", "size_bytes": len(panel_bytes),
            "sha256": hashlib.sha256(panel_bytes).hexdigest(),
        }},
    }
    (root / "composition.json").write_text(
        json.dumps(composition, sort_keys=True), encoding="utf-8"
    )
    source = np.linspace(-1.0, 1.0, k, dtype=np.float32)
    manifest = build_composition_linear_soc_package(
        root, "model.layers.0.self_attn.o_proj", weights, source,
        args.output, ddr_base=args.ddr_base, clipping_ratio=0.98,
    )
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
