#!/usr/bin/env python3
"""Generate a deterministic packed-INT4 NPU static-AOT package."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "compiler" / "traditional"))
sys.path.insert(0, str(ROOT / "compiler" / "tvm_backend"))

import tvm_relax_backend  # noqa: E402
import tvm_static_aot_compiler  # noqa: E402


ROWS = 16
INNER = 16
COLUMNS = 16


def weight(inner: int, column: int) -> int:
    return (inner * 5 + column * 3) % 15 - 7


def description() -> dict[str, object]:
    symbol = "soc_int4_matmul"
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
                "data": [
                    weight(inner, column)
                    for inner in range(INNER)
                    for column in range(COLUMNS)
                ],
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


def generate(output: Path) -> None:
    if output.exists():
        shutil.rmtree(output)
    npu_dir = output / "npu"
    callback = tvm_relax_backend.make_artifact_callback(
        artifact_dir=npu_dir,
        emit_raw=False,
        embed_artifacts=False,
    )
    artifact = callback(
        description(),
        {
            "array_rows": 16,
            "array_cols": 16,
            "direct_array_enable": 1,
            "ddr_bytes": 32 * 1024,
        },
    )
    plan = {
        "format_version": 1,
        "model_name": "tvm_static_model",
        "entry_symbol": "tvm_static_model_run",
        "tensors": [
            {
                "id": "input",
                "shape": [ROWS, INNER],
                "dtype": "int4",
                "storage": "input",
                "index": 0,
            },
            {
                "id": "projected",
                "shape": [ROWS, COLUMNS],
                "dtype": "int32",
                "storage": "output",
                "index": 0,
            },
        ],
        "steps": [
            {
                "kind": "npu",
                "symbol": artifact["entry_symbol"],
                "generated_symbol": artifact["generated_entry_symbol"],
                "npu_workspace_bytes": artifact[
                    "generated_workspace_bytes"
                ],
                "inputs": ["input"],
                "outputs": ["projected"],
            }
        ],
    }
    tvm_static_aot_compiler.emit_static_aot_package(
        plan, output, stem="tvm_static_model"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
