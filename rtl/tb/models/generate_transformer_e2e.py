#!/usr/bin/env python3
"""Build and optionally run the Transformer RTL test fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
NPU_DIR = SCRIPT_DIR.parents[2]
COMPILER_DIR = NPU_DIR / "compiler"
sys.path.insert(0, str(COMPILER_DIR))

import npu_model_compiler as compiler  # noqa: E402


# These fixed vectors were independently checked with the NPU cycle C model.
MODEL_INPUT = (2, -1, 3, 0, -2, 4, 1, 3)
EXPECTED_SCORE = (14, -5, -5, 30)
EXPECTED_PROBABILITY = (4, 0, 0, 4)
EXPECTED_CONTEXT = MODEL_INPUT
EXPECTED_OUTPUT = (7, -8, 13, -14, -3, 4, 1, 5)
REQUIRED_LOWERED_OPERATIONS = {
    "attn_qk": ("matrix", "GEMM"),
    "attn_softmax": ("complex", "SOFTMAX"),
    "attn_attention_value": ("matrix", "GEMM"),
    "res1": ("vector", "ADD"),
    "norm1": ("complex", "NORM"),
    "ff1": ("matrix", "GEMM"),
    "gelu": ("complex", "ACT"),
    "ff2": ("matrix", "GEMM"),
    "res2": ("vector", "ADD"),
    "norm2": ("complex", "NORM"),
}
ADDRESS_CONFIG_MAGIC = 0x4E50554144445231


def byte_lines(values: bytes | tuple[int, ...]) -> str:
    return "".join(f"{int(value) & 0xff:02x}\n" for value in values)


def output_store_write_requests(result: object) -> int:
    """Count AXI write requests made by the generated output-store tasks."""

    elements_per_beat = {
        "int4": 16,
        "int8": 8,
        "int16": 4,
        "int32": 2,
    }
    bytes_per_element = {
        "int4": 0,
        "int8": 1,
        "int16": 2,
        "int32": 4,
    }
    writes = 0
    store_count = 0
    for task in result.tasks:
        if not task.name.startswith("__store_output_"):
            continue
        store_count += 1
        if task.engine != "dma" or task.opcode != "COPY_1D":
            raise RuntimeError(
                f"unsupported output store {task.name}: "
                f"{task.engine}/{task.opcode}"
            )
        common = task.descriptor["common"]
        dma = task.descriptor["dma"]
        source = common["src0"]
        destination = common["dst"]
        dtype = str(source["dtype"])
        if (
            source["space"] != "l1"
            or destination["space"] != "ddr"
            or str(destination["dtype"]) != dtype
            or int(dma["rank"]) != 1
            or len(dma["shape"]) != 1
            or dtype not in elements_per_beat
        ):
            raise RuntimeError(
                f"unsupported output store descriptor in {task.name}"
            )

        remaining = int(dma["shape"][0])
        source_addr = int(source["addr"])
        destination_addr = int(destination["addr"])
        source_nibble = int(dma.get("src_nibble", 0))
        destination_nibble = int(dma.get("dst_nibble", 0))
        per_beat = elements_per_beat[dtype]
        element_bytes = bytes_per_element[dtype]
        while remaining:
            can_use_full_beat = (
                source_addr % 8 == 0
                and destination_addr % 8 == 0
                and source_nibble == 0
                and destination_nibble == 0
                and remaining >= per_beat
            )
            if can_use_full_beat:
                remaining -= per_beat
                source_addr += 8
                destination_addr += 8
            else:
                remaining -= 1
                if dtype == "int4":
                    source_nibble ^= 1
                    destination_nibble ^= 1
                    if source_nibble == 0:
                        source_addr += 1
                    if destination_nibble == 0:
                        destination_addr += 1
                else:
                    source_addr += element_bytes
                    destination_addr += element_bytes
            writes += 1
    if store_count == 0:
        raise RuntimeError("fixture has no output-store task")
    return writes


def build_c_address_config(
    result: object,
    output_dir: Path,
) -> dict[str, object]:
    package_stem = "rtl_fixture_model"
    package_symbol = "rtl_fixture_model"
    package_upper = "RTL_FIXTURE_MODEL"
    header_path = output_dir / f"{package_stem}.h"
    source_path = output_dir / f"{package_stem}.c"
    reader_path = output_dir / "rtl_fixture_address_reader.c"
    executable_path = output_dir / "rtl_fixture_address_reader"
    config_header = SCRIPT_DIR / "npu_rtl_memory_config.h"

    if not config_header.is_file():
        raise RuntimeError(
            f"C memory configuration is missing: {config_header}"
        )
    header_path.write_bytes(
        compiler.model_artifacts.build_model_c_header(
            "rtl_fixture", result
        )
    )
    source_path.write_bytes(
        compiler.model_artifacts.build_model_c_source(
            "rtl_fixture", result
        )
    )
    reader_path.write_text(
        (
            '#include "rtl_fixture_model.h"\n'
            "#include <inttypes.h>\n"
            "#include <stdint.h>\n"
            "#include <stdio.h>\n\n"
            "int main(void)\n"
            "{\n"
            "    const uint64_t words[] = {\n"
            f"        UINT64_C(0x{ADDRESS_CONFIG_MAGIC:016x}),\n"
            f"        {package_symbol}_config.gaddr_bases[1],\n"
            f"        {package_symbol}_config.gaddr_bases[2],\n"
            f"        {package_symbol}_config.gaddr_bases[3],\n"
            f"        {package_symbol}_config.gaddr_bases[4],\n"
            f"        {package_symbol}_config.gaddr_bases[5],\n"
            f"        {package_symbol}_config.m_axi_addr_base,\n"
            f"        {package_symbol}_config.m_axi_addr_limit,\n"
            "    };\n"
            "    size_t index;\n\n"
            "    for (index = 0u; "
            "index < sizeof(words) / sizeof(words[0]); index++) {\n"
            '        (void)printf("%016" PRIx64 "\\n", words[index]);\n'
            "    }\n"
            "    return 0;\n"
            "}\n"
        ),
        encoding="ascii",
    )
    c_compiler = os.environ.get("CC", "cc")
    subprocess.run(
        [
            c_compiler,
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wpedantic",
            "-I",
            str(output_dir),
            "-include",
            str(config_header.resolve()),
            (
                f"-D{package_upper}_SYSTEM_MEMORY_BASE="
                "NPU_RTL_SYSTEM_MEMORY_BASE"
            ),
            str(source_path),
            str(reader_path),
            "-o",
            str(executable_path),
        ],
        check=True,
    )
    completed = subprocess.run(
        [str(executable_path.resolve())],
        check=True,
        capture_output=True,
    )
    executable_path.unlink()
    rows = completed.stdout.decode("ascii").splitlines()
    if len(rows) != 8:
        raise RuntimeError(
            f"C address configuration emitted {len(rows)} words"
        )
    words = [int(row, 16) for row in rows]
    if words[0] != ADDRESS_CONFIG_MAGIC:
        raise RuntimeError("C address configuration magic is invalid")
    (output_dir / "runtime_address_config.hex").write_bytes(
        completed.stdout
    )
    gaddr_bases = {
        "zero": 0,
        "input": words[1],
        "weight": words[2],
        "work": words[3],
        "output": words[4],
        "kv": words[5],
    }
    address_base = words[6]
    address_limit = words[7]
    region_bases = words[1:6]
    if (
        address_base > address_limit
        or address_limit >= (1 << 40)
        or any(value & 7 for value in words[1:])
        or any(
            value < address_base or value > address_limit
            for value in region_bases
        )
    ):
        raise RuntimeError(
            "C address configuration is outside the RTL address range"
        )
    return {
        "gaddr_bases": gaddr_bases,
        "m_axi_addr_base": address_base,
        "m_axi_addr_limit": address_limit,
        "source": str(config_header.resolve()),
    }


def compile_fixture(model_path: Path, output_dir: Path) -> dict[str, object]:
    document = json.loads(model_path.read_text(encoding="utf-8"))
    result = compiler.compile_model_document(
        document,
        compiler.TargetConfig(task_entries=8),
        source_name=str(model_path),
    )
    if result.runtime["command_format"] != "cmd128":
        raise RuntimeError("fixture requires the cmd128 command format")
    operations = {item.name: item for item in result.assembled_operations}
    for name, (engine, opcode_name) in REQUIRED_LOWERED_OPERATIONS.items():
        if name not in operations:
            raise RuntimeError(f"missing lowered operation {name}")
        operation = operations[name]
        expected_opcode = compiler.npu_assembler.OPCODE_FIELDS[
            (engine, opcode_name)
        ]
        if operation.engine != engine or operation.opcode != expected_opcode:
            raise RuntimeError(
                f"{name} was lowered as {operation.engine}/{operation.opcode}"
            )

    batches = result.runtime["batch_execution"]
    flattened_ids: list[int] = []
    for batch in batches:
        command_ids = [int(value) for value in batch["command_ids"]]
        if not 1 <= len(command_ids) <= 8:
            raise RuntimeError("each RTL command burst must contain 1..8 commands")
        flattened_ids.extend(command_ids)
    expected_ids = [
        int(operation.command_id)
        for operation in result.assembled_operations
    ]
    if flattened_ids != expected_ids:
        raise RuntimeError("compiler batches are not in command-image order")

    runtime_inputs = result.runtime["inputs"]
    runtime_outputs = result.runtime["outputs"]
    if len(runtime_inputs) != 1 or len(runtime_outputs) != 1:
        raise RuntimeError("fixture requires one input and one output")
    input_binding = runtime_inputs[0]
    output_binding = runtime_outputs[0]
    if int(input_binding["bytes"]) != len(MODEL_INPUT):
        raise RuntimeError("input fixture size does not match the compiled graph")
    if int(output_binding["bytes"]) != len(EXPECTED_OUTPUT):
        raise RuntimeError("output fixture size does not match the compiled graph")

    score_tensor = result.tensors["__attn_scores"]
    probability_tensor = result.tensors["__attn_probabilities"]
    context_tensor = result.tensors["__attn_attention_heads"]
    if (
        score_tensor.l1_addr is None
        or probability_tensor.l1_addr is None
        or context_tensor.l1_addr is None
    ):
        raise RuntimeError("attention intermediate tensor has no L1 address")
    output_dir.mkdir(parents=True, exist_ok=True)
    address_config = build_c_address_config(result, output_dir)
    gaddr_bases = address_config["gaddr_bases"]
    region_bytes = {
        name: int(region["bytes"])
        for name, region in result.runtime["ddr_regions"].items()
    }
    weight_address = (
        int(gaddr_bases["weight"]) +
        int(result.runtime["constant_region_offset"])
    )
    input_address = (
        int(gaddr_bases["input"]) +
        int(input_binding["region_offset"])
    )
    output_address = (
        int(gaddr_bases["output"]) +
        int(output_binding["region_offset"])
    )
    expected_master_writes = output_store_write_requests(result)

    command_path = output_dir / "commands.hex"
    weight_path = output_dir / "weights.hex"
    input_path = output_dir / "input.hex"
    expected_path = output_dir / "expected.hex"
    score_path = output_dir / "expected_score.hex"
    probability_path = output_dir / "expected_probability.hex"
    context_path = output_dir / "expected_context.hex"
    batch_path = output_dir / "batches.hex"

    command_path.write_text(
        "".join(
            f"{int.from_bytes(operation.command, 'little'):032x}\n"
            for operation in result.assembled_operations
        ),
        encoding="ascii",
    )
    weight_path.write_text(byte_lines(result.constant_image), encoding="ascii")
    input_path.write_text(byte_lines(MODEL_INPUT), encoding="ascii")
    expected_path.write_text(byte_lines(EXPECTED_OUTPUT), encoding="ascii")
    score_path.write_text(byte_lines(EXPECTED_SCORE), encoding="ascii")
    probability_path.write_text(
        byte_lines(EXPECTED_PROBABILITY), encoding="ascii"
    )
    context_path.write_text(byte_lines(EXPECTED_CONTEXT), encoding="ascii")
    batch_path.write_text(
        byte_lines(tuple(len(batch["command_ids"]) for batch in batches)),
        encoding="ascii",
    )

    manifest: dict[str, object] = {
        "fixture_version": 1,
        "model": result.model_name,
        "command_format": result.runtime["command_format"],
        "command_count": len(result.assembled_operations),
        "command_sha256": hashlib.sha256(result.command_image).hexdigest(),
        "batch_count": len(batches),
        "batch_sizes": [len(batch["command_ids"]) for batch in batches],
        "weight_bytes": len(result.constant_image),
        "weight_sha256": hashlib.sha256(result.constant_image).hexdigest(),
        "weight_ddr_addr": weight_address,
        "gaddr_bases": gaddr_bases,
        "gaddr_region_bytes": region_bytes,
        "m_axi_addr_base": int(address_config["m_axi_addr_base"]),
        "m_axi_addr_limit": int(address_config["m_axi_addr_limit"]),
        "physical_base_source": "c_memory_config",
        "address_config_source": str(address_config["source"]),
        "input": {
            "ddr_addr": input_address,
            "bytes": int(input_binding["bytes"]),
            "values": list(MODEL_INPUT),
        },
        "output": {
            "ddr_addr": output_address,
            "bytes": int(output_binding["bytes"]),
            "expected": list(EXPECTED_OUTPUT),
        },
        "expected_master_writes": expected_master_writes,
        "attention_score": {
            "l1_addr": int(score_tensor.l1_addr),
            "bytes": len(EXPECTED_SCORE),
            "expected": list(EXPECTED_SCORE),
        },
        "attention_probability": {
            "l1_addr": int(probability_tensor.l1_addr),
            "bytes": len(EXPECTED_PROBABILITY),
            "expected": list(EXPECTED_PROBABILITY),
        },
        "attention_context": {
            "l1_addr": int(context_tensor.l1_addr),
            "bytes": len(EXPECTED_CONTEXT),
            "expected": list(EXPECTED_CONTEXT),
        },
        "required_lowered_operations": sorted(REQUIRED_LOWERED_OPERATIONS),
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "manifest": manifest,
        "manifest_path": manifest_path,
        "command_path": command_path,
        "weight_path": weight_path,
        "input_path": input_path,
        "expected_path": expected_path,
        "score_path": score_path,
        "probability_path": probability_path,
        "context_path": context_path,
        "batch_path": batch_path,
    }


def run_simulator(binary: Path, artifacts: dict[str, object]) -> None:
    manifest = artifacts["manifest"]
    assert isinstance(manifest, dict)
    input_info = manifest["input"]
    output_info = manifest["output"]
    score_info = manifest["attention_score"]
    probability_info = manifest["attention_probability"]
    context_info = manifest["attention_context"]
    assert isinstance(input_info, dict)
    assert isinstance(output_info, dict)
    assert isinstance(score_info, dict)
    assert isinstance(probability_info, dict)
    assert isinstance(context_info, dict)
    arguments = [
        str(binary.resolve()),
        f"+COMMAND_HEX={Path(artifacts['command_path']).resolve()}",
        f"+COMMAND_COUNT={manifest['command_count']}",
        f"+BATCH_HEX={Path(artifacts['batch_path']).resolve()}",
        f"+BATCH_COUNT={manifest['batch_count']}",
        f"+WEIGHT_HEX={Path(artifacts['weight_path']).resolve()}",
        f"+WEIGHT_BYTES={manifest['weight_bytes']}",
        f"+WEIGHT_DDR={manifest['weight_ddr_addr']}",
        f"+INPUT_BASE={manifest['gaddr_bases']['input']}",
        f"+WEIGHT_BASE={manifest['gaddr_bases']['weight']}",
        f"+WORK_BASE={manifest['gaddr_bases']['work']}",
        f"+WORK_BYTES={manifest['gaddr_region_bytes']['work']}",
        f"+OUTPUT_BASE={manifest['gaddr_bases']['output']}",
        (
            "+OUTPUT_REGION_BYTES="
            f"{manifest['gaddr_region_bytes']['output']}"
        ),
        f"+KV_BASE={manifest['gaddr_bases']['kv']}",
        f"+KV_BYTES={manifest['gaddr_region_bytes']['kv']}",
        f"+M_AXI_ADDR_BASE={manifest['m_axi_addr_base']}",
        f"+M_AXI_ADDR_LIMIT={manifest['m_axi_addr_limit']}",
        f"+INPUT_HEX={Path(artifacts['input_path']).resolve()}",
        f"+INPUT_BYTES={input_info['bytes']}",
        f"+INPUT_DDR={input_info['ddr_addr']}",
        f"+EXPECTED_HEX={Path(artifacts['expected_path']).resolve()}",
        f"+OUTPUT_BYTES={output_info['bytes']}",
        f"+OUTPUT_DDR={output_info['ddr_addr']}",
        f"+EXPECTED_MASTER_WRITES={manifest['expected_master_writes']}",
        f"+SCORE_HEX={Path(artifacts['score_path']).resolve()}",
        f"+SCORE_BYTES={score_info['bytes']}",
        f"+SCORE_L1={score_info['l1_addr']}",
        (
            "+PROBABILITY_HEX="
            f"{Path(artifacts['probability_path']).resolve()}"
        ),
        f"+PROBABILITY_BYTES={probability_info['bytes']}",
        f"+PROBABILITY_L1={probability_info['l1_addr']}",
        f"+CONTEXT_HEX={Path(artifacts['context_path']).resolve()}",
        f"+CONTEXT_BYTES={context_info['bytes']}",
        f"+CONTEXT_L1={context_info['l1_addr']}",
    ]
    subprocess.run(arguments, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=Path,
        default=SCRIPT_DIR / "transformer_e2e_model.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    artifacts = compile_fixture(args.model, args.output_dir)
    manifest = artifacts["manifest"]
    assert isinstance(manifest, dict)
    print(
        "fixture="
        f"{manifest['model']} commands={manifest['command_count']} "
        f"batches={manifest['batch_count']} "
        f"weights={manifest['weight_bytes']}",
        flush=True,
    )
    print(f"manifest={artifacts['manifest_path']}", flush=True)
    if args.run is not None:
        run_simulator(args.run, artifacts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
