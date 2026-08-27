#!/usr/bin/env python3
"""Convert one TVM Relax RTL fixture into the UVM artifact layout.

The source fixture is produced by ``rtl/tb/models/generate_tvm_model_fixtures.py``.
This converter only copies TVM-generated commands, constant data and input data;
it never imports or invokes the traditional model compiler.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any


MAGIC = 0x4E50_554D_4F44_4C31
VERSION = 4
RUNTIME_CONFIG_MAGIC = 0x4E50_5543_4647_3100
METADATA_WORDS = 128
MAX_COMMANDS = 256
MAX_BATCHES = 64
MAX_EXPECTED_BYTES = 65536


def read_hex_bytes(path: Path) -> bytes:
    values: list[int] = []
    for line_number, raw in enumerate(
        path.read_text(encoding="ascii").splitlines(), start=1
    ):
        value = raw.strip()
        if len(value) != 2:
            raise RuntimeError(f"{path}:{line_number}: expected one byte")
        try:
            values.append(int(value, 16))
        except ValueError as error:
            raise RuntimeError(f"{path}:{line_number}: invalid byte") from error
    return bytes(values)


def copy_named_file(
    fixture_dir: Path,
    manifest: dict[str, Any],
    field: str,
    output_dir: Path,
    output_name: str,
) -> Path:
    name = manifest.get(field)
    if not isinstance(name, str) or not name:
        raise RuntimeError(f"manifest field {field} is missing")
    source = (fixture_dir / name).resolve()
    if source.parent != fixture_dir.resolve() or not source.is_file():
        raise RuntimeError(f"manifest field {field} is not a fixture file")
    destination = output_dir / output_name
    shutil.copyfile(source, destination)
    return destination


def write_sparse_hex(path: Path, regions: list[tuple[int, bytes]]) -> None:
    lines: list[str] = []
    for address, content in sorted(regions, key=lambda item: item[0]):
        if not content:
            continue
        lines.append(f"@{address:x}\n")
        lines.extend(f"{value:02x}\n" for value in content)
    path.write_text("".join(lines), encoding="ascii")


def require_integer(manifest: dict[str, Any], name: str, minimum: int = 0) -> int:
    value = manifest.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RuntimeError(f"manifest field {name} must be an integer >= {minimum}")
    return value


def build_artifacts(fixture_dir: Path, output_dir: Path) -> dict[str, Any]:
    manifest_path = fixture_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise RuntimeError("fixture manifest must be an object")
    if manifest.get("source") != "TVM Relax":
        raise RuntimeError("fixture does not originate from TVM Relax")
    if manifest.get("codegen") != "relax.ext.transformer_npu":
        raise RuntimeError("fixture does not use the TVM NPU external compiler")
    if manifest.get("accelerated_partition") != ["relax.matmul"]:
        raise RuntimeError("fixture has an unexpected NPU partition")

    model = manifest.get("model")
    if not isinstance(model, str) or not model:
        raise RuntimeError("fixture model name is missing")
    command_count = require_integer(manifest, "command_count", 1)
    batch_count = require_integer(manifest, "batch_count", 1)
    output_bytes = require_integer(manifest, "output_bytes", 4)
    final_output_bytes = require_integer(manifest, "final_output_bytes", 4)
    input_bytes = require_integer(manifest, "input_bytes", 1)
    weight_bytes = require_integer(manifest, "weight_bytes", 1)
    input_ddr = require_integer(manifest, "input_ddr")
    weight_ddr = require_integer(manifest, "weight_ddr")
    output_ddr = require_integer(manifest, "output_ddr")
    input_base = require_integer(manifest, "input_base")
    weight_base = require_integer(manifest, "weight_base")
    work_base = require_integer(manifest, "work_base")
    output_base = require_integer(manifest, "output_base")
    kv_base = require_integer(manifest, "kv_base")
    m_axi_addr_base = require_integer(manifest, "m_axi_addr_base")
    m_axi_addr_limit = require_integer(manifest, "m_axi_addr_limit")
    l1_bytes = require_integer(manifest, "l1_bytes", 8)
    l1_allocation_end = require_integer(manifest, "l1_allocation_end")
    cpu_model_id = require_integer(manifest, "cpu_reference_model_id")
    direct_panel_output = manifest.get("direct_panel_output") is True
    output_dir.mkdir(parents=True, exist_ok=True)
    direct_packed_a_data = b""
    direct_packed_a_ddr = 0
    direct_packed_c_ddr = 0
    if direct_panel_output:
        direct_packed_a = copy_named_file(
            fixture_dir,
            manifest,
            "direct_packed_a_file",
            output_dir,
            "packed_a.hex",
        )
        direct_packed_a_data = read_hex_bytes(direct_packed_a)
        direct_packed_a_ddr = require_integer(manifest, "direct_packed_a_ddr")
        direct_packed_c_ddr = require_integer(manifest, "direct_packed_c_ddr")
        if (
            not direct_packed_a_data
            or direct_packed_a_ddr & 7
            or direct_packed_c_ddr & 7
        ):
            raise RuntimeError("Direct fixture panel address or data is invalid")
    if command_count > MAX_COMMANDS or batch_count > MAX_BATCHES:
        raise RuntimeError("TVM fixture exceeds UVM command or batch capacity")
    if (
        output_bytes > MAX_EXPECTED_BYTES
        or final_output_bytes > MAX_EXPECTED_BYTES
        or output_bytes % 4
        or final_output_bytes % 4
    ):
        raise RuntimeError("TVM fixture output size is incompatible with UVM")
    if (
        m_axi_addr_base > m_axi_addr_limit
        or any(address & 7 for address in (
            input_base,
            weight_base,
            work_base,
            output_base,
            kv_base,
            m_axi_addr_base,
            m_axi_addr_limit,
        ))
        or l1_allocation_end > l1_bytes
    ):
        raise RuntimeError("TVM fixture address or L1 configuration is invalid")

    commands = copy_named_file(
        fixture_dir, manifest, "commands_file", output_dir, "commands.hex"
    )
    batches = copy_named_file(
        fixture_dir, manifest, "batches_file", output_dir, "batches.hex"
    )
    weights = copy_named_file(
        fixture_dir, manifest, "weights_file", output_dir, "weights.hex"
    )
    input_file = copy_named_file(
        fixture_dir, manifest, "input_file", output_dir, "input.hex"
    )
    expected = copy_named_file(
        fixture_dir,
        manifest,
        "expected_partition_file",
        output_dir,
        "expected.hex",
    )
    expected_add = copy_named_file(
        fixture_dir,
        manifest,
        "expected_add_file",
        output_dir,
        "expected_add.hex",
    )
    cpu_reference = copy_named_file(
        fixture_dir,
        manifest,
        "cpu_reference_file",
        output_dir,
        "cpu_reference.bin",
    )
    expected_final = copy_named_file(
        fixture_dir,
        manifest,
        "expected_final_file",
        output_dir,
        "expected_final.hex",
    )
    reference_weight = copy_named_file(
        fixture_dir,
        manifest,
        "reference_weight_file",
        output_dir,
        "reference_weight.hex",
    )
    reference_bias = copy_named_file(
        fixture_dir,
        manifest,
        "reference_bias_file",
        output_dir,
        "reference_bias.hex",
    )

    command_rows = commands.read_text(encoding="ascii").splitlines()
    batch_bytes = read_hex_bytes(batches)
    weight_data = read_hex_bytes(weights)
    input_data = read_hex_bytes(input_file)
    expected_data = read_hex_bytes(expected)
    expected_add_data = read_hex_bytes(expected_add)
    expected_final_data = read_hex_bytes(expected_final)
    reference_weight_data = read_hex_bytes(reference_weight)
    reference_bias_data = read_hex_bytes(reference_bias)
    cpu_reference_data = cpu_reference.read_bytes()
    reference_weight_bytes = require_integer(
        manifest, "reference_weight_bytes", 1
    )
    reference_bias_bytes = require_integer(manifest, "reference_bias_bytes", 4)
    cpu_reference_bytes = require_integer(manifest, "cpu_reference_bytes", 1)
    if (
        len(command_rows) != command_count
        or len(batch_bytes) != batch_count
        or sum(batch_bytes) != command_count
        or len(weight_data) != weight_bytes
        or len(input_data) != input_bytes
        or len(expected_data) != output_bytes
        or len(expected_add_data) != output_bytes
        or len(expected_final_data) != final_output_bytes
        or len(reference_weight_data) != reference_weight_bytes
        or len(reference_bias_data) != reference_bias_bytes
        or len(cpu_reference_data) != cpu_reference_bytes
    ):
        raise RuntimeError("TVM fixture files disagree with their manifest")
    if any(size < 1 or size > 8 for size in batch_bytes):
        raise RuntimeError("TVM fixture batch size is outside 1..8")

    memory_regions = [(weight_ddr, weight_data), (input_ddr, input_data)]
    if direct_panel_output:
        memory_regions.append((direct_packed_a_ddr, direct_packed_a_data))
    write_sparse_hex(output_dir / "system_init.hex", memory_regions)
    (output_dir / "l1_trace_points.hex").write_text("", encoding="ascii")
    (output_dir / "l1_trace_expected.hex").write_text("", encoding="ascii")

    metadata = [0] * METADATA_WORDS
    metadata[0] = MAGIC
    metadata[1] = command_count
    metadata[2] = batch_count
    metadata[3] = output_bytes
    metadata[4] = 1
    metadata[5] = weight_ddr
    metadata[6] = weight_bytes
    metadata[7] = 1
    metadata[8] = (
        (weight_bytes + len(direct_packed_a_data) + 7) // 8
        if direct_panel_output
        else (input_bytes + 7) // 8 + (weight_bytes + 7) // 8
    )
    metadata[9] = (output_bytes + 7) // 8
    metadata[10] = 0
    metadata[11] = 0
    metadata[12] = output_bytes
    metadata[13] = VERSION
    metadata[14] = 0
    metadata[15] = 0
    metadata[16] = input_base
    metadata[17] = weight_base
    metadata[18] = work_base
    metadata[19] = output_base
    metadata[20] = kv_base
    metadata[21] = m_axi_addr_base
    metadata[22] = m_axi_addr_limit
    metadata[23] = l1_bytes
    metadata[24] = int(manifest["operation_counts"]["dma"])
    metadata[25] = 0
    metadata[26] = 0
    metadata[27] = 0
    metadata[28] = l1_allocation_end
    metadata[29] = final_output_bytes
    metadata[30] = cpu_model_id
    metadata[31] = cpu_reference_bytes
    metadata[32] = reference_bias_bytes
    metadata[33] = 1 if direct_panel_output else 0
    metadata[64] = direct_packed_c_ddr if direct_panel_output else output_ddr
    metadata[65] = output_bytes
    metadata[66] = 0
    metadata[96] = input_ddr
    metadata[97] = input_bytes
    (output_dir / "metadata.hex").write_text(
        "".join(f"{word:016x}\n" for word in metadata),
        encoding="ascii",
    )
    runtime_config = (
        RUNTIME_CONFIG_MAGIC,
        input_base,
        weight_base,
        work_base,
        output_base,
        kv_base,
        m_axi_addr_base,
        m_axi_addr_limit,
    )
    (output_dir / "runtime_address_config.hex").write_text(
        "".join(f"{word:016x}\n" for word in runtime_config),
        encoding="ascii",
    )
    uvm_manifest = {
        "artifact_version": VERSION,
        "model": model,
        "source": "TVM Relax",
        "codegen": "relax.ext.transformer_npu",
        "accelerated_partition": manifest["accelerated_partition"],
        "tvm_relax_cpu_operations": manifest["tvm_relax_cpu_operations"],
        "cpu_dpi_continuation_operations": manifest[
            "cpu_dpi_continuation_operations"
        ],
        "command_count": command_count,
        "batch_count": batch_count,
        "hardware_output_bytes": output_bytes,
        "tvm_relax_add_bytes": output_bytes,
        "reference_bias_bytes": reference_bias_bytes,
        "cpu_dpi_reference_bytes": cpu_reference_bytes,
        "cpu_dpi_final_output_bytes": final_output_bytes,
        "direct_panel_output": direct_panel_output,
        "metadata_file": "metadata.hex",
        "system_init_file": "system_init.hex",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(uvm_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return uvm_manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    result = build_artifacts(args.fixture_dir.resolve(), args.output_dir.resolve())
    print(
        "TVM_UVM_ARTIFACT "
        f"model={result['model']} commands={result['command_count']} "
        f"batches={result['batch_count']} "
        f"hardware_bytes={result['hardware_output_bytes']} "
        f"cpu_dpi_final_bytes={result['cpu_dpi_final_output_bytes']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
