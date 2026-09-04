#!/usr/bin/env python3
"""Generate a TVM Relax matrix fixture for the RTL model testbench."""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
COMPILER = ROOT / "compiler"
sys.path.insert(0, str(COMPILER))
sys.path.insert(0, str(COMPILER / "tests"))

import model_artifacts  # noqa: E402
import tvm_relax_backend  # noqa: E402
from test_tvm_large_matrix_cmodel_e2e import (  # noqa: E402
    INPUT,
    WEIGHT,
    _build_large_matmul_module,
)

import tvm  # noqa: E402
from tvm import relax  # noqa: E402
from tvm.relax.backend.contrib.transformer_npu import (  # noqa: E402
    partition_for_transformer_npu,
    set_artifact_callback,
)


SYSTEM_MEMORY_BYTES = 2 << 20
PROFILE = "tvm_large_matrix"


def fnv1a64(values: bytes) -> str:
    value = 0xCBF29CE484222325
    for item in values:
        value ^= item
        value = (value * 0x100000001B3) & 0xFFFF_FFFF_FFFF_FFFF
    return f"{value:016x}"


def write_hex(path: Path, values: bytes, digits: int = 2) -> None:
    path.write_text(
        "".join(f"{value:0{digits}x}\n" for value in values),
        encoding="ascii",
    )


def write_commands(path: Path, image: bytes) -> list[int]:
    if len(image) % 16 != 0:
        raise RuntimeError("TVM command image is not 128-bit aligned")
    commands = [
        int.from_bytes(image[offset : offset + 16], "little")
        for offset in range(0, len(image), 16)
    ]
    path.write_text(
        "".join(f"{command:032x}\n" for command in commands),
        encoding="ascii",
    )
    return commands


def pack_direct_a(values: np.ndarray) -> bytes:
    rows, inner = values.shape
    groups = (inner + 3) // 4
    packed = bytearray((rows // 16) * groups * 128)
    for row in range(rows):
        tile_base = (row // 16) * groups * 128
        for k in range(inner):
            offset = (
                tile_base
                + (k // 4) * 128
                + (row % 16) * 8
                + (k % 4)
            )
            packed[offset] = int(values[row, k]) & 0xFF
    return bytes(packed)


def pack_direct_c(values: np.ndarray) -> bytes:
    rows, columns = values.shape
    packed = bytearray((rows // 16) * (columns // 16) * 1024)
    for row in range(rows):
        for column in range(columns):
            tile_base = (
                (row // 16) * (columns // 16) + (column // 16)
            ) * 1024
            offset = (
                tile_base
                + ((column % 16) // 2) * 128
                + (row % 16) * 8
                + (column % 2) * 4
            )
            struct.pack_into("<i", packed, offset, int(values[row, column]))
    return bytes(packed)


def build_fixture(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = output_dir / "tvm_artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[dict] = []
    base_callback = tvm_relax_backend.make_artifact_callback(
        artifact_dir=artifact_dir,
        emit_raw=True,
        embed_artifacts=False,
    )

    def callback(description, options):
        artifact = base_callback(description, options)
        artifacts.append(artifact)
        return artifact

    previous_callback = set_artifact_callback(callback)
    try:
        partitioned = partition_for_transformer_npu(_build_large_matmul_module())
        relax.transform.RunCodegen(
            {
                "transformer_npu": {
                    "array_rows": 16,
                    "array_cols": 16,
                    "direct_array_enable": 1,
                }
            }
        )(partitioned)
    finally:
        set_artifact_callback(previous_callback)

    if len(artifacts) != 1:
        raise RuntimeError("TVM fixture expected one external matrix function")
    artifact_key = artifacts[0]["artifact_key"]
    runtime = json.loads(
        (artifact_dir / f"{artifact_key}.runtime.json").read_text(
            encoding="utf-8"
        )
    )
    command_image = (artifact_dir / f"{artifact_key}.cmd.bin").read_bytes()
    weight_image = (artifact_dir / f"{artifact_key}.const.bin").read_bytes()
    output = (INPUT.astype(np.int32) @ WEIGHT.astype(np.int32)).astype("<i4")
    direct_panels = runtime.get("direct_panels", [])
    if len(direct_panels) != 1:
        raise RuntimeError("TVM fixture expected one Direct panel record")
    panel = direct_panels[0]
    input_bytes = pack_direct_a(INPUT)
    output_bytes = pack_direct_c(output)

    regions, offsets, total_bytes = model_artifacts._region_layout(
        type("Result", (), {"runtime": runtime})()
    )
    if total_bytes > SYSTEM_MEMORY_BYTES:
        raise RuntimeError("TVM fixture exceeds the RTL system memory size")
    base_by_name = {name: offset for name, offset in offsets.items()}
    base_by_name["kv"] = base_by_name.get("kv", 0)
    input_ddr = (
        base_by_name["work"] + int(panel["packed_a_region_offset"])
    )
    weight_ddr = base_by_name["weight"] + int(runtime["constant_region_offset"])
    output_ddr = (
        base_by_name["work"] + int(panel["packed_c_region_offset"])
    )
    commands = write_commands(output_dir / "commands.hex", command_image)
    write_hex(output_dir / "weights.hex", weight_image)
    write_hex(output_dir / "input.hex", input_bytes)
    write_hex(output_dir / "expected_encoder.hex", output_bytes)
    write_hex(output_dir / "expected_logits.hex", output_bytes[:512])
    batches = runtime["batches"]
    (output_dir / "batches.hex").write_text(
        "".join(f"{len(batch):02x}\n" for batch in batches),
        encoding="ascii",
    )

    operation_counts = {
        engine: sum(1 for item in runtime["operations"] if item["engine"] == engine)
        for engine in ("dma", "matrix", "vector", "complex", "control")
    }
    dma_command_count = sum(
        5 <= ((command >> 122) & 0x3F) <= 11 for command in commands
    )
    matrix_runs: list[int] = []
    current = 0
    for item in runtime["operations"]:
        if item["engine"] == "matrix":
            current += 1
        elif current:
            matrix_runs.append(current)
            current = 0
    if current:
        matrix_runs.append(current)
    manifest = {
        "format_version": 1,
        "model_profile": PROFILE,
        "parameters": 4194304,
        "tokens": 64,
        "width": 64,
        "heads": 1,
        "head_width": 64,
        "ffn_width": 1024,
        "estimated_macs": 4194304,
        "command_bits": 128,
        "command_count": len(commands),
        "commands_fnv1a64": fnv1a64(command_image),
        "batch_count": len(batches),
        "weight_bytes": len(weight_image),
        "weight_ddr": weight_ddr,
        "input_base": base_by_name["input"],
        "weight_base": base_by_name["weight"],
        "work_base": base_by_name["work"],
        "work_bytes": int(runtime["ddr_regions"]["work"]["bytes"]),
        "work_region_bytes": int(runtime["ddr_regions"]["work"]["bytes"]),
        "output_base": base_by_name["output"],
        "output_region_bytes": int(runtime["ddr_regions"]["output"]["bytes"]),
        "kv_base": base_by_name["kv"],
        "kv_bytes": int(runtime["ddr_regions"]["kv"]["bytes"]),
        "m_axi_addr_base": 0,
        "m_axi_addr_limit": total_bytes - 8,
        "physical_base_source": "generated_c_config",
        "weights_fnv1a64": fnv1a64(weight_image),
        "l1_bytes": int(runtime["l1_bytes"]),
        "l1_allocation_end": int(runtime["l1_allocation_end"]),
        "l1_headroom_bytes": int(runtime["l1_bytes"]) - int(runtime["l1_allocation_end"]),
        "system_memory_bytes": SYSTEM_MEMORY_BYTES,
        "input_ddr": input_ddr,
        "input_bytes": len(input_bytes),
        "input_fnv1a64": fnv1a64(input_bytes),
        "probe_ddr": output_ddr,
        "probe_bytes": len(output_bytes),
        "probe_fnv1a64": fnv1a64(output_bytes),
        "logits_ddr": output_ddr,
        "logits_bytes": 512,
        "logits_fnv1a64": fnv1a64(output_bytes[:512]),
        "dma_operations": operation_counts["dma"],
        "matrix_operations": operation_counts["matrix"],
        "vector_operations": operation_counts["vector"],
        "complex_operations": operation_counts["complex"],
        "control_operations": operation_counts["control"],
        "dma_command_count": dma_command_count,
        "adjacent_matrix_pairs": sum(
            1
            for left, right in zip(runtime["operations"], runtime["operations"][1:])
            if left["engine"] == right["engine"] == "matrix"
        ),
        "longest_matrix_run": max(matrix_runs, default=0),
        "input_region_bytes": int(runtime["ddr_regions"]["input"]["bytes"]),
        "weight_region_bytes": int(runtime["ddr_regions"]["weight"]["bytes"]),
        "kv_region_bytes": int(runtime["ddr_regions"]["kv"]["bytes"]),
        "commands_file": "commands.hex",
        "batches_file": "batches.hex",
        "weights_file": "weights.hex",
        "input_file": "input.hex",
        "probe_file": "expected_encoder.hex",
        "logits_file": "expected_logits.hex",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    manifest = build_fixture(args.output_dir.resolve())
    print(
        "tvm_large_matrix_fixture "
        f"commands={manifest['command_count']} "
        f"batches={manifest['batch_count']} "
        f"weights={manifest['weight_bytes']} "
        f"input={manifest['input_bytes']} "
        f"output={manifest['probe_bytes']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
