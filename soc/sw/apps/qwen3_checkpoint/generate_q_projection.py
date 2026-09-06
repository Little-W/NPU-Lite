#!/usr/bin/env python3
"""Generate the first Qwen3 Q-projection INT4 tile for SoC checkpoints."""

from __future__ import annotations

import argparse
import shutil
import struct
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "compiler" / "traditional"))
sys.path.insert(0, str(ROOT / "compiler" / "tvm_backend"))

import tvm_relax_backend  # noqa: E402
import tvm_static_aot_compiler  # noqa: E402


ROWS = 1
INNER = 32
COLUMNS = 16
Q_WEIGHT_RECORD = 114
TENSOR_RECORD_BYTES = 112


def q_weight(package: Path) -> tuple[bytes, int, int]:
    with package.open("rb") as stream:
        header = stream.read(192)
        if header[:8] != b"QNPUAOT\0":
            raise ValueError("input is not a Qwen NPU deployment package")
        tensor_table = struct.unpack_from("<Q", header, 112)[0]
        stream.seek(tensor_table + Q_WEIGHT_RECORD * TENSOR_RECORD_BYTES)
        record = stream.read(TENSOR_RECORD_BYTES)
        name = record[:72].split(b"\0", 1)[0]
        kind, rank, columns, inner = struct.unpack_from("<IIII", record, 72)
        offset, byte_count = struct.unpack_from("<QQ", record, 96)
        if (name != b"model.layers.0.self_attn.q_proj.weight" or
                kind != 4 or rank != 2 or columns != 2048 or inner != 1024):
            raise ValueError("record 114 is not the expected Q projection")
        stream.seek(offset)
        return stream.read(byte_count), columns, inner


def unpack_weight(packed: bytes, columns: int, inner: int,
                  k: int, n: int) -> int:
    column_tiles = (columns + 7) // 8
    scalar = (((k // 16) * column_tiles + n // 8) * 16 + k % 16) * 8 + n % 8
    nibble = (packed[scalar // 2] >> (4 * (scalar & 1))) & 0x0F
    return nibble - 16 if nibble & 8 else nibble


def description(package: Path) -> dict[str, object]:
    packed, package_columns, package_inner = q_weight(package)
    values = [
        unpack_weight(packed, package_columns, package_inner, inner, column)
        for inner in range(INNER)
        for column in range(COLUMNS)
    ]
    symbol = "soc_qwen3_q_group0_tile0"
    return {
        "schema_version": 1,
        "codegen": "transformer_npu",
        "attrs": {"Codegen": "transformer_npu", "global_symbol": symbol},
        "global_symbol": symbol,
        "inputs": [
            {"name": "input", "shape": [ROWS, INNER], "dtype": "int4"}
        ],
        "constants": [
            {
                "name": "weight",
                "shape": [INNER, COLUMNS],
                "dtype": "int4",
                "data": values,
            }
        ],
        "nodes": [
            {
                "name": "projected",
                "op": "relax.matmul",
                "inputs": ["input", "weight"],
                "outputs": [
                    {
                        "name": "projected",
                        "shape": [ROWS, COLUMNS],
                        "dtype": "int32",
                    }
                ],
                "attrs": {"out_dtype": "int32"},
            }
        ],
        "outputs": ["projected"],
    }


def generate(package: Path, output: Path) -> None:
    if output.exists():
        shutil.rmtree(output)
    npu_dir = output / "npu"
    callback = tvm_relax_backend.make_artifact_callback(
        artifact_dir=npu_dir,
        emit_raw=False,
        embed_artifacts=False,
    )
    artifact = callback(
        description(package),
        {
            "array_rows": 16,
            "array_cols": 16,
            "direct_array_enable": 1,
            "ddr_bytes": 32 * 1024,
        },
    )
    plan = {
        "format_version": 1,
        "model_name": "qwen3_q_checkpoint",
        "entry_symbol": "qwen3_q_checkpoint_run",
        "tensors": [
            {
                "id": "input", "shape": [ROWS, INNER], "dtype": "int4",
                "storage": "input", "index": 0,
            },
            {
                "id": "projected", "shape": [ROWS, COLUMNS],
                "dtype": "int32", "storage": "output", "index": 0,
            },
        ],
        "steps": [
            {
                "kind": "npu", "symbol": artifact["entry_symbol"],
                "inputs": ["input"], "outputs": ["projected"],
            }
        ],
    }
    tvm_static_aot_compiler.emit_static_aot_package(
        plan, output, stem="qwen3_q_checkpoint"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    generate(arguments.package.resolve(), arguments.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
