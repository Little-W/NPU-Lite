#!/usr/bin/env python3
"""Validate and run one TVM Relax NPU partition on the RTL testbench."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Sequence


def fnv1a64(values: bytes) -> str:
    value = 0xCBF29CE484222325
    for item in values:
        value ^= item
        value = (value * 0x100000001B3) & 0xFFFF_FFFF_FFFF_FFFF
    return f"{value:016x}"


def read_hex(path: Path, digits: int) -> list[int]:
    result: list[int] = []
    for line_number, raw in enumerate(
        path.read_text(encoding="ascii").splitlines(), start=1
    ):
        value = raw.strip()
        if len(value) != digits:
            raise RuntimeError(
                f"{path}:{line_number}: expected {digits} hex digits"
            )
        try:
            result.append(int(value, 16))
        except ValueError as error:
            raise RuntimeError(
                f"{path}:{line_number}: invalid hexadecimal value"
            ) from error
    if not result:
        raise RuntimeError(f"{path}: no data")
    return result


def fixture_file(root: Path, manifest: dict[str, Any], key: str) -> Path:
    name = manifest.get(key)
    if not isinstance(name, str) or not name:
        raise RuntimeError(f"manifest field {key} is missing")
    path = (root / name).resolve()
    if path.parent != root.resolve() or not path.is_file():
        raise RuntimeError(f"manifest field {key} does not name a fixture file")
    return path


def require_integer(manifest: dict[str, Any], key: str, minimum: int = 0) -> int:
    value = manifest.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RuntimeError(f"manifest field {key} must be an integer >= {minimum}")
    return value


def validate_fixture(root: Path) -> tuple[dict[str, Any], dict[str, Path]]:
    manifest_path = root / "manifest.json"
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise RuntimeError("fixture manifest must be a JSON object")
    manifest: dict[str, Any] = document
    if manifest.get("format_version") != 1:
        raise RuntimeError("fixture format version is unsupported")
    if manifest.get("source") != "TVM Relax":
        raise RuntimeError("fixture was not generated from TVM Relax")
    if manifest.get("codegen") != "relax.ext.transformer_npu":
        raise RuntimeError("fixture did not use the TVM NPU external compiler")
    if manifest.get("command_bits") != 128:
        raise RuntimeError("fixture command width is not 128 bits")
    model = manifest.get("model")
    if not isinstance(model, str) or not model:
        raise RuntimeError("fixture model name is missing")
    if manifest.get("accelerated_partition") != ["relax.matmul"]:
        raise RuntimeError("fixture accelerator partition is not the expected MatMul")
    if manifest.get("tvm_relax_cpu_operations") != ["relax.add"]:
        raise RuntimeError("fixture TVM Relax CPU operation list is invalid")
    if not isinstance(manifest.get("cpu_dpi_continuation_operations"), list):
        raise RuntimeError("fixture CPU/DPI continuation list is missing")

    command_count = require_integer(manifest, "command_count", 1)
    batch_count = require_integer(manifest, "batch_count", 1)
    matrix_rows = require_integer(manifest, "matrix_rows", 1)
    matrix_inner = require_integer(manifest, "matrix_inner", 1)
    matrix_cols = require_integer(manifest, "matrix_cols", 1)
    input_bytes = require_integer(manifest, "input_bytes", 1)
    weight_bytes = require_integer(manifest, "weight_bytes", 1)
    reference_weight_bytes = require_integer(
        manifest,
        "reference_weight_bytes",
        1,
    )
    reference_bias_bytes = require_integer(
        manifest,
        "reference_bias_bytes",
        4,
    )
    output_bytes = require_integer(manifest, "output_bytes", 8)
    if input_bytes != matrix_rows * matrix_inner:
        raise RuntimeError("input size does not match the matrix shape")
    if reference_weight_bytes != matrix_inner * matrix_cols:
        raise RuntimeError("reference weight size does not match the matrix shape")
    if output_bytes != matrix_rows * matrix_cols * 4:
        raise RuntimeError("output size does not match the INT32 matrix result")
    if reference_bias_bytes != matrix_cols * 4:
        raise RuntimeError("reference bias size does not match matrix columns")
    if weight_bytes < reference_weight_bytes:
        raise RuntimeError("packed weight image is shorter than the source weights")
    if require_integer(manifest, "matrix_task_count", 1) < 1:
        raise RuntimeError("fixture contains no Matrix task")
    if require_integer(manifest, "l1_allocation_end", 1) > require_integer(
        manifest,
        "l1_bytes",
        1,
    ):
        raise RuntimeError("fixture L1 allocation exceeds its configured capacity")

    paths = {
        "commands": fixture_file(root, manifest, "commands_file"),
        "batches": fixture_file(root, manifest, "batches_file"),
        "weights": fixture_file(root, manifest, "weights_file"),
        "reference_weights": fixture_file(
            root,
            manifest,
            "reference_weight_file",
        ),
        "reference_bias": fixture_file(root, manifest, "reference_bias_file"),
        "input": fixture_file(root, manifest, "input_file"),
        "expected_partition": fixture_file(
            root,
            manifest,
            "expected_partition_file",
        ),
        "expected_add": fixture_file(root, manifest, "expected_add_file"),
        "cpu_reference": fixture_file(root, manifest, "cpu_reference_file"),
        "expected_final": fixture_file(
            root,
            manifest,
            "expected_final_file",
        ),
    }
    commands = read_hex(paths["commands"], 32)
    batches = read_hex(paths["batches"], 2)
    weights = read_hex(paths["weights"], 2)
    reference_weights = read_hex(paths["reference_weights"], 2)
    reference_bias = read_hex(paths["reference_bias"], 2)
    inputs = read_hex(paths["input"], 2)
    expected_partition = read_hex(paths["expected_partition"], 2)
    expected_add = read_hex(paths["expected_add"], 2)
    expected_final = read_hex(paths["expected_final"], 2)
    cpu_reference = paths["cpu_reference"].read_bytes()
    if len(commands) != command_count or len(batches) != batch_count:
        raise RuntimeError("command or batch file count does not match the manifest")
    if len(weights) != weight_bytes:
        raise RuntimeError("packed weight file count does not match the manifest")
    if len(reference_weights) != reference_weight_bytes:
        raise RuntimeError("reference weight file count does not match the manifest")
    if len(reference_bias) != reference_bias_bytes:
        raise RuntimeError("reference bias file count does not match the manifest")
    if len(inputs) != input_bytes or len(expected_partition) != output_bytes:
        raise RuntimeError("input or partition output file count does not match")
    if len(expected_add) != output_bytes:
        raise RuntimeError("TVM Relax add output size does not match the partition")
    final_output_bytes = require_integer(manifest, "final_output_bytes", 4)
    if final_output_bytes % 4 or len(expected_final) != final_output_bytes:
        raise RuntimeError("final CPU/DPI output size is invalid")
    if len(cpu_reference) != require_integer(manifest, "cpu_reference_bytes", 1):
        raise RuntimeError("CPU/DPI reference data size does not match the manifest")
    if any(size < 1 or size > 8 for size in batches) or sum(batches) != command_count:
        raise RuntimeError("batches do not cover the command image in 1..8-word groups")
    command_ids = [((command >> 112) & 0x3FF) for command in commands]
    expected_ids = [index & 0x3FF for index in range(command_count)]
    if command_ids != expected_ids or manifest.get("command_ids") != command_ids:
        raise RuntimeError("TVM command identifiers do not follow allocation order")
    if any(((command >> 122) & 0x3F) == 0 for command in commands):
        raise RuntimeError("command image contains opcode zero")
    operations = manifest.get("operation_counts")
    if not isinstance(operations, dict):
        raise RuntimeError("operation count summary is missing")
    if sum(int(operations.get(name, -1)) for name in (
        "dma",
        "matrix",
        "vector",
        "complex",
        "control",
    )) != command_count:
        raise RuntimeError("operation count summary does not cover commands")
    content_by_digest_key = {
        "commands_fnv1a64": bytes(
            item
            for command in commands
            for item in command.to_bytes(16, byteorder="little")
        ),
        "weights_fnv1a64": bytes(weights),
        "reference_weight_fnv1a64": bytes(reference_weights),
        "reference_bias_fnv1a64": bytes(reference_bias),
        "input_fnv1a64": bytes(inputs),
        "expected_partition_fnv1a64": bytes(expected_partition),
        "expected_add_fnv1a64": bytes(expected_add),
        "cpu_reference_fnv1a64": cpu_reference,
        "expected_final_fnv1a64": bytes(expected_final),
    }
    for key, content in content_by_digest_key.items():
        expected = manifest.get(key)
        if not isinstance(expected, str) or fnv1a64(content) != expected:
            raise RuntimeError(f"{key} does not match the manifest")

    for name in ("input", "weight", "work", "output", "kv"):
        require_integer(manifest, f"{name}_base", 0)
    for name in ("input_ddr", "weight_ddr", "output_ddr"):
        require_integer(manifest, name, 0)
    memory_bytes = require_integer(manifest, "system_memory_bytes", 8)
    limit = require_integer(manifest, "m_axi_addr_limit", 0)
    if limit + 8 > memory_bytes or limit % 8:
        raise RuntimeError("AXI Master range does not fit the system memory model")
    return manifest, paths


def run_fixture(
    fixture_dir: Path,
    manifest: dict[str, Any],
    paths: dict[str, Path],
    executable: Path,
) -> list[str]:
    if not executable.is_file():
        raise RuntimeError(f"RTL executable does not exist: {executable}")
    expected = paths["expected_partition"]
    plusargs = [
        f"+COMMAND_HEX={paths['commands']}",
        f"+COMMAND_COUNT={manifest['command_count']}",
        f"+BATCH_HEX={paths['batches']}",
        f"+BATCH_COUNT={manifest['batch_count']}",
        f"+WEIGHT_HEX={paths['weights']}",
        f"+WEIGHT_BYTES={manifest['weight_bytes']}",
        f"+WEIGHT_DDR={manifest['weight_ddr']}",
        f"+INPUT_HEX={paths['input']}",
        f"+INPUT_BYTES={manifest['input_bytes']}",
        f"+INPUT_DDR={manifest['input_ddr']}",
        f"+INPUT_BASE={manifest['input_base']}",
        f"+WEIGHT_BASE={manifest['weight_base']}",
        f"+WORK_BASE={manifest['work_base']}",
        f"+WORK_BYTES={manifest['work_bytes']}",
        f"+OUTPUT_BASE={manifest['output_base']}",
        f"+OUTPUT_REGION_BYTES={manifest['output_region_bytes']}",
        f"+KV_BASE={manifest['kv_base']}",
        f"+KV_BYTES={manifest['kv_bytes']}",
        f"+M_AXI_ADDR_BASE=0",
        f"+M_AXI_ADDR_LIMIT={manifest['m_axi_addr_limit']}",
        f"+PROBE_HEX={expected}",
        f"+PROBE_BYTES={manifest['output_bytes']}",
        f"+PROBE_DDR={manifest['output_ddr']}",
        f"+PROBE_FNV={manifest['expected_partition_fnv1a64']}",
        f"+LOGITS_HEX={expected}",
        f"+LOGITS_BYTES={manifest['output_bytes']}",
        f"+LOGITS_DDR={manifest['output_ddr']}",
        f"+LOGITS_FNV={manifest['expected_partition_fnv1a64']}",
        f"+DMA_COMMAND_COUNT={manifest['operation_counts']['dma']}",
        f"+L1_ALLOCATION_END={manifest['l1_allocation_end']}",
        f"+MATRIX_ROWS={manifest['matrix_rows']}",
        f"+MATRIX_INNER={manifest['matrix_inner']}",
        f"+MATRIX_COLS={manifest['matrix_cols']}",
        f"+REFERENCE_WEIGHT_HEX={paths['reference_weights']}",
        f"+REFERENCE_WEIGHT_BYTES={manifest['reference_weight_bytes']}",
        f"+REFERENCE_BIAS_HEX={paths['reference_bias']}",
        f"+REFERENCE_BIAS_BYTES={manifest['reference_bias_bytes']}",
        f"+ADD_EXPECTED_HEX={paths['expected_add']}",
        f"+ADD_EXPECTED_BYTES={manifest['expected_add_bytes']}",
        f"+CPU_REFERENCE_BIN={paths['cpu_reference']}",
        f"+FINAL_EXPECTED_HEX={paths['expected_final']}",
        f"+FINAL_EXPECTED_BYTES={manifest['final_output_bytes']}",
    ]
    completed = subprocess.run(
        [str(executable), *plusargs],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(fixture_dir),
    )
    lines = (completed.stdout + completed.stderr).splitlines()
    if completed.returncode:
        raise RuntimeError(
            f"RTL test failed for {manifest['model']} with exit code "
            f"{completed.returncode}\n" + "\n".join(lines[-80:])
        )
    if not any(line.startswith("TB_TVM_MODEL_DPI_REFERENCE_PASS") for line in lines):
        raise RuntimeError("RTL test did not report the NPU DPI comparison")
    if not any(
        line.startswith("TB_TVM_MODEL_CPU_DPI_REFERENCE_PASS") for line in lines
    ):
        raise RuntimeError("RTL test did not report the CPU/DPI comparison")
    if not any(line.startswith("TB_TVM_MODEL_E2E_PASS") for line in lines):
        raise RuntimeError("RTL test did not report the TVM model pass marker")
    return lines


def checked_outputs(lines: list[str], marker: str) -> int:
    for line in lines:
        match = re.fullmatch(rf"{re.escape(marker)} checked_outputs=(\d+)", line)
        if match:
            return int(match.group(1))
    raise RuntimeError(f"RTL test did not provide a valid {marker} count")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture-dir", required=True, type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    fixture_dir = args.fixture_dir.resolve()
    manifest, paths = validate_fixture(fixture_dir)
    print(
        "TVM_MODEL_FIXTURE_VALID "
        f"model={manifest['model']} commands={manifest['command_count']} "
        f"matrix={manifest['matrix_rows']}x{manifest['matrix_inner']}x"
        f"{manifest['matrix_cols']}",
        flush=True,
    )
    if args.run is None:
        return 0
    lines = run_fixture(fixture_dir, manifest, paths, args.run.resolve())
    npu_dpi_checked = checked_outputs(lines, "TB_TVM_MODEL_DPI_REFERENCE_PASS")
    cpu_dpi_checked = checked_outputs(
        lines,
        "TB_TVM_MODEL_CPU_DPI_REFERENCE_PASS",
    )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(
                {
                    "model": manifest["model"],
                    "command_count": manifest["command_count"],
                    "matrix_shape": [
                        manifest["matrix_rows"],
                        manifest["matrix_inner"],
                        manifest["matrix_cols"],
                    ],
                    "npu_instruction_operations": manifest[
                        "accelerated_partition"
                    ],
                    "tvm_relax_cpu_operations": manifest[
                        "tvm_relax_cpu_operations"
                    ],
                    "cpu_dpi_continuation_operations": manifest[
                        "cpu_dpi_continuation_operations"
                    ],
                    "npu_dpi_checked_outputs": npu_dpi_checked,
                    "cpu_dpi_checked_outputs": cpu_dpi_checked,
                    "simulator_lines": lines,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    print(
        "TVM_MODEL_RTL_E2E_PASS "
        f"model={manifest['model']} commands={manifest['command_count']} "
        f"npu_dpi_checked={npu_dpi_checked} "
        f"cpu_dpi_checked={cpu_dpi_checked}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
