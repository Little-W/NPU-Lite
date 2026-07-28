#!/usr/bin/env python3
"""Combine model scale and compiler artifact data into one report."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Sequence


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-report", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"{path} does not contain a JSON object")
    return value


def atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_bytes(content)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    model = load_object(args.model_report)
    manifest = load_object(args.manifest)
    parameters = int(model["parameters"]["total"])
    command_count = int(manifest["command_count"])
    weight_bytes = int(manifest["weight_bytes"])
    batches = manifest["command_batches"]
    lowered = manifest["lowered_operations"]
    if not isinstance(batches, list) or not isinstance(lowered, list):
        raise RuntimeError("compiler manifest arrays are missing")
    if parameters < 220_000:
        raise RuntimeError(
            f"parameter count {parameters} is below the stress-test floor"
        )
    if weight_bytes < 220_000:
        raise RuntimeError(
            f"weight image {weight_bytes} bytes is below the test floor"
        )
    if str(model["model_sha256"]) != str(manifest["source_sha256"]):
        raise RuntimeError(
            "model report and compiler manifest refer to different models"
        )
    if command_count < 900 or command_count > 1024:
        raise RuntimeError(
            f"command count {command_count} is outside 900..1024"
        )
    if not batches or any(
        not isinstance(batch, list) or not 1 <= len(batch) <= 8
        for batch in batches
    ):
        raise RuntimeError("command batches must contain 1..8 commands")
    batch_command_ids = [
        int(command_id)
        for batch in batches
        for command_id in batch
    ]
    if (
        len(batch_command_ids) != command_count
        or sorted(batch_command_ids) != list(range(command_count))
    ):
        raise RuntimeError(
            "command batches do not cover every command exactly once"
        )
    matrix_rows = model["logical_matrix_multiplications"]
    if not any(
        int(item["n"]) > 64 or int(item["k"]) > 64
        for item in matrix_rows
    ):
        raise RuntimeError("no matrix exceeds an inline 64-element axis")

    opcode_counts = Counter(
        str(item["opcode"]) for item in lowered
    )
    engine_counts = Counter(
        str(item["engine"]) for item in lowered
    )
    high_level_counts = Counter(
        str(item["high_level_node"]) for item in lowered
    )
    required_opcodes = {
        "GEMM",
        "GEMM_ZERO",
        "GEMM_ACCUM",
        "BMM",
        "SOFTMAX",
        "NORM",
        "ACT",
    }
    missing_opcodes = sorted(required_opcodes - opcode_counts.keys())
    if missing_opcodes:
        raise RuntimeError(
            "compiled program is missing expected operations: "
            + ", ".join(missing_opcodes)
        )
    summary = {
        "format_version": 1,
        "model": {
            "name": manifest["model_name"],
            "parameters": parameters,
            "estimated_mac_count": int(
                model["estimated_mac_count"]
            ),
            "shape": model["shape"],
            "logical_matrix_multiplications": matrix_rows,
        },
        "compiler": {
            "command_count": command_count,
            "command_bytes": command_count * 16,
            "command_batch_count": len(batches),
            "largest_command_batch": max(
                len(batch) for batch in batches
            ),
            "weight_bytes": weight_bytes,
            "ddr_base": int(manifest["ddr_base"]),
            "ddr_bytes": int(manifest["ddr_bytes"]),
            "ddr_allocation_end": int(
                manifest["ddr_allocation_end"]
            ),
            "engine_operation_counts": dict(
                sorted(engine_counts.items())
            ),
            "opcode_counts": dict(sorted(opcode_counts.items())),
            "high_level_operation_counts": dict(
                sorted(high_level_counts.items())
            ),
        },
        "checks": {
            "parameters_at_least_220000": True,
            "weight_bytes_at_least_220000": True,
            "model_sha256_matches_manifest": True,
            "command_count_at_least_900": True,
            "command_count_at_most_1024": True,
            "batches_cover_commands_once": True,
            "batch_size_at_most_8": True,
            "matrix_axis_above_64_present": True,
            "large_matrix_operations_present": True,
        },
    }
    atomic_write(
        args.output,
        (
            json.dumps(
                summary, indent=2, sort_keys=True, allow_nan=False
            )
            + "\n"
        ).encode("utf-8"),
    )
    print(
        f"compile_summary={args.output} parameters={parameters} "
        f"weight_bytes={weight_bytes} commands={command_count} "
        f"batches={len(batches)} "
        f"ddr_end=0x{int(manifest['ddr_allocation_end']):x}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
