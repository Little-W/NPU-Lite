#!/usr/bin/env python3
"""Append compiler-produced FP32 RoPE constants to a quantized chat artifact.

All existing weight/code/zero/scale tensors remain byte-identical. Adding a
tensor selects the hardware numerical block program; no prefix KV is added.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct

import numpy as np


def rope_fp32_coefficients(capacity: int, dimension: int, theta: float) -> np.ndarray:
    if not (1 <= capacity <= 32768) or dimension <= 0 or dimension % 2 or not np.isfinite(theta) or theta <= 0:
        raise ValueError("invalid static FP32 RoPE capacity/geometry")
    angles = np.arange(capacity, dtype=np.float64)[:, None] / np.power(
        theta, np.arange(0, dimension, 2, dtype=np.float64)[None, :] / dimension)
    return np.concatenate((np.cos(angles), np.sin(angles)), axis=1).astype("<f4")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-context-tokens", type=int, default=32768)
    args = parser.parse_args()
    if not 1 <= args.max_context_tokens <= 32768:
        parser.error("context capacity must be in 1..32768")
    if args.package.resolve() == args.output.resolve() or args.output.exists():
        parser.error("output must be a new artifact")
    with args.package.open("rb") as source:
        header = bytearray(source.read(192))
        if header[:8] != b"QNPUAOT\0" or struct.unpack_from("<I", header, 168)[0] not in (3, 4):
            parser.error("expected a composition-bound quantized package")
        count = struct.unpack_from("<I", header, 96)[0]
        table_offset = struct.unpack_from("<Q", header, 112)[0]
        source.seek(table_offset)
        table = source.read(count * 112)
        if len(table) != count * 112:
            parser.error("truncated tensor table")
        names = [table[i * 112:i * 112 + 72].split(b"\0")[0] for i in range(count)]
        if b"rope.coefficients.fp32" in names:
            parser.error("package already contains the hardware RoPE table")
    # QNPUAOT configuration: hidden/head count gives the rotary dimension.
    hidden = struct.unpack_from("<I", header, 24)[0]
    heads = struct.unpack_from("<I", header, 36)[0]
    theta = struct.unpack_from("<d", header, 72)[0]
    if heads == 0:
        parser.error("zero attention heads")
    dimension = hidden // heads
    if hidden % heads or dimension % 2 or not np.isfinite(theta) or theta <= 0:
        parser.error("invalid package RoPE geometry")
    payload = rope_fp32_coefficients(args.max_context_tokens, dimension, theta).tobytes()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.package, args.output)
    with args.output.open("r+b") as target:
        target.seek(0, 2)
        offset = (target.tell() + 63) & ~63
        target.seek(offset); target.write(payload)
        new_table = (target.tell() + 63) & ~63
        record = bytearray(112)
        record[:len(b"rope.coefficients.fp32")] = b"rope.coefficients.fp32"
        struct.pack_into("<IIIII", record, 72, 3, 2, args.max_context_tokens, dimension, 0)
        struct.pack_into("<QQ", record, 96, offset, len(payload))
        target.seek(new_table); target.write(table); target.write(record)
        struct.pack_into("<I", header, 96, count + 1)
        struct.pack_into("<Q", header, 112, new_table)
        struct.pack_into("<Q", header, 16, target.tell())
        target.seek(0); target.write(header)
    def digest(path: Path) -> str:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(format="transformer_npu.hardware_float_package.v1",
                  source=str(args.package.resolve()), source_sha256=digest(args.package),
                  output=str(args.output.resolve()), output_sha256=digest(args.output),
                  maximum_context_tokens=args.max_context_tokens, head_dimension=dimension,
                  existing_tensor_payloads_unchanged=True, prefix_kv=False,
                  arithmetic="static W / token A split scale + RTL Complex descriptors")
    args.output.with_suffix(args.output.suffix + ".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
