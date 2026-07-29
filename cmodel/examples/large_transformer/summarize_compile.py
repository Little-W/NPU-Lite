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
    profile = str(model.get("stress_profile", "large"))
    if profile not in ("large", "million", "large_matrix"):
        raise RuntimeError(f"unknown stress profile {profile!r}")
    parameter_floor = {
        "large": 220_000,
        "million": 1_000_000,
        "large_matrix": 1_000_000,
    }[profile]
    tensor_type = str(model.get("tensor_type", "int8"))
    dtype_bits = {
        "int4": 4,
        "int8": 8,
        "int16": 16,
    }.get(tensor_type)
    if dtype_bits is None:
        raise RuntimeError(f"unsupported tensor type {tensor_type!r}")
    memory_schedule = manifest.get("memory_schedule")
    finite_l1_schedule = (
        isinstance(memory_schedule, dict)
        and memory_schedule.get("mode") == "task_streaming"
    )
    command_floor = (
        850
        if profile == "large" and finite_l1_schedule
        else (900 if profile == "large" else 1025)
    )
    command_ceiling = {
        "large": 1024,
        "million": 8192,
        "large_matrix": 16384,
    }[profile]
    if profile == "large_matrix" and tensor_type == "int4":
        command_ceiling = 20_000
    command_count = int(manifest["command_count"])
    weight_bytes = int(manifest["weight_bytes"])
    batches = manifest["command_batches"]
    lowered = manifest["lowered_operations"]
    if not isinstance(batches, list) or not isinstance(lowered, list):
        raise RuntimeError("compiler manifest arrays are missing")
    if parameters < parameter_floor:
        raise RuntimeError(
            f"parameter count {parameters} is below the stress-test floor"
        )
    weight_byte_floor = (
        parameter_floor * dtype_bits + 7
    ) // 8
    if weight_bytes < weight_byte_floor:
        raise RuntimeError(
            f"weight image {weight_bytes} bytes is below the test floor"
        )
    if str(model["model_sha256"]) != str(manifest["source_sha256"]):
        raise RuntimeError(
            "model report and compiler manifest refer to different models"
        )
    if command_count < command_floor or command_count > command_ceiling:
        raise RuntimeError(
            f"command count {command_count} is outside "
            f"{command_floor}..{command_ceiling}"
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
    if len(batch_command_ids) != command_count:
        raise RuntimeError(
            "command batches do not cover every command position"
        )
    if any(
        command_id < 0 or command_id >= 1024
        for command_id in batch_command_ids
    ):
        raise RuntimeError("a command identifier exceeds its 10-bit field")
    if any(len(set(batch)) != len(batch) for batch in batches):
        raise RuntimeError(
            "a host-submitted batch repeats a live command identifier"
        )
    identifiers_reused = len(set(batch_command_ids)) < command_count
    command_id_use_counts = Counter(batch_command_ids)
    manifest_reuse = bool(
        manifest.get("command_ids_reused_after_host_ack", False)
    )
    if identifiers_reused != manifest_reuse:
        raise RuntimeError(
            "command identifier reuse flag does not match the batches"
        )
    if profile == "large":
        if sorted(batch_command_ids) != list(range(command_count)):
            raise RuntimeError(
                "large profile command identifiers are not consecutive"
            )
    elif not identifiers_reused:
        raise RuntimeError(
            f"{profile} profile did not exercise command identifier reuse"
        )
    matrix_rows = model["logical_matrix_multiplications"]
    if not any(
        int(item["n"]) > 64 or int(item["k"]) > 64
        for item in matrix_rows
    ):
        raise RuntimeError("no matrix exceeds an inline 64-element axis")
    estimated_macs = int(model["estimated_mac_count"])
    if profile == "large_matrix":
        input_shape = model["shape"]["input"]
        if (
            input_shape != [1, 32, 64]
            or int(model["shape"]["ffn_width"]) != 7680
            or estimated_macs < 32_000_000
            or not any(
                int(item["m"]) >= 32
                for item in matrix_rows
            )
        ):
            raise RuntimeError(
                "large_matrix profile does not contain the required "
                "large matrix workload"
            )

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
    }
    if profile != "large_matrix":
        required_opcodes.add("ACT")
    missing_opcodes = sorted(required_opcodes - opcode_counts.keys())
    if missing_opcodes:
        raise RuntimeError(
            "compiled program is missing expected operations: "
            + ", ".join(missing_opcodes)
        )
    summary = {
        "format_version": 1,
        "stress_profile": profile,
        "model": {
            "name": manifest["model_name"],
            "parameters": parameters,
            "estimated_mac_count": int(
                estimated_macs
            ),
            "shape": model["shape"],
            "logical_matrix_multiplications": matrix_rows,
        },
        "compiler": {
            "command_count": command_count,
            "command_id_capacity": int(
                manifest["command_id_capacity"]
            ),
            "command_ids_reused_after_host_ack": identifiers_reused,
            "reused_command_id_count": sum(
                count > 1
                for count in command_id_use_counts.values()
            ),
            "maximum_uses_per_command_id": max(
                command_id_use_counts.values()
            ),
            "command_bytes": command_count * 16,
            "command_batch_count": len(batches),
            "largest_command_batch": max(
                len(batch) for batch in batches
            ),
            "weight_bytes": weight_bytes,
            "ddr_region_capacity_bytes": int(
                manifest["ddr_region_capacity_bytes"]
            ),
            "ddr_regions": manifest["ddr_regions"],
            "ddr_allocated_bytes": sum(
                int(region["bytes"])
                for region in manifest["ddr_regions"].values()
            ),
            "l1_base": int(manifest["l1_base"]),
            "l1_bytes": int(manifest["l1_bytes"]),
            "l1_allocation_end": int(
                manifest["l1_allocation_end"]
            ),
            "l1_headroom_bytes": int(
                manifest["l1_headroom_bytes"]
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
            f"parameters_at_least_{parameter_floor}": True,
            f"weight_bytes_at_least_{weight_byte_floor}": True,
            "model_sha256_matches_manifest": True,
            f"command_count_at_least_{command_floor}": True,
            f"command_count_at_most_{command_ceiling}": True,
            "batches_cover_command_positions": True,
            "batch_size_at_most_8": True,
            "command_ids_fit_10_bits": True,
            "command_ids_distinct_within_each_batch": True,
            "command_id_reuse_matches_manifest": True,
            "matrix_axis_above_64_present": True,
            "profile_specific_matrix_requirements": True,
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
        f"regions={manifest['ddr_regions']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
