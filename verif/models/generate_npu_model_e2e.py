#!/usr/bin/env python3
"""Compile one model and create RTL/UVM deployment artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence


MODEL_NAMES = (
    "transformer",
    "rnn",
    "gru",
    "lstm",
    "cnn",
    "finite_l1_exchange",
)
MAGIC = 0x4E50554D4F444C31
METADATA_VERSION = 4
METADATA_WORDS = 128
MAX_OUTPUTS = 8
MAX_INPUTS = 8
MAX_COMMANDS = 256
MAX_BATCHES = 64
MAX_BATCH_COMMANDS = 8
MAX_EXPECTED_BYTES = 65536
MAX_TRACE_POINTS = 128
MAX_TRACE_EXPECTED_BYTES = 65536
OPCODE_MSB = 127
OPCODE_LSB = 122
COMMAND_ID_MSB = 121
COMMAND_ID_LSB = 112
MAX_LEGAL_OPCODE = 34
MAX_COMMAND_ID = 1023
DISABLED_OPCODES = frozenset((11, 29, 31))
SUPPORTED_DTYPE_CODES = frozenset((1, 2, 3))
DMA_COPY_OPCODES = frozenset((5, 6))
MATRIX_OPCODES = frozenset((12, 13, 14, 15, 33, 34))
SOFTWARE_ASSIST_NONE = 0
SOFTWARE_ASSIST_GRU = 1
SOFTWARE_ASSIST_LSTM = 2
FIXED_HARDWARE_EXPECTED: dict[str, tuple[int, ...]] = {
    "transformer": (7, -8, 13, -14, -3, 4, 1, 5),
    "rnn": (2, -2, 0),
    "gru": (
        87, 80, 109,
        105, 80, 64,
        2, -2, 2,
        -2, 1, -3,
    ),
    "lstm": (
        105, 56, 113,
        48, 48, 80,
        59, 59, 31,
        64, 41, 105,
    ),
    "cnn": (
        4, 6, 0, 0, 3, 0,
        5, 0, 3, 0, 0, 11,
        0, 4, 6, 10, 4, 0,
    ),
    "finite_l1_exchange": (
        -70, -38, -6, -16, -22, 10, -34, -2,
        -8, -18, 14, 46, -36, -4, 28, 18,
        -20, -22, -32, -38, -6, -16, 16, -24,
        -34, -2, 30, -18, 14, 12, 2, -4,
    ),
}
FIXED_SOFTWARE_EXPECTED: dict[str, tuple[int, ...]] = {
    "gru": (-1, 3, -2),
    "lstm": (2, 0, 3, 1, 0, 2),
}
EXPECTED_INPUT_ORDER: dict[str, tuple[str, ...]] = {
    "transformer": ("x",),
    "rnn": ("x", "h_prev"),
    "gru": ("x", "h_prev"),
    "lstm": ("x", "h_prev", "c_prev"),
    "cnn": ("image",),
    "finite_l1_exchange": ("a", "b", "c", "d"),
}
EXPECTED_OUTPUT_ORDER: dict[str, tuple[str, ...]] = {
    "transformer": ("y",),
    "rnn": ("h",),
    "gru": ("z", "r", "candidate_x", "candidate_h"),
    "lstm": ("i", "f", "g", "o"),
    "cnn": ("y",),
    "finite_l1_exchange": ("y",),
}

FINITE_L1_MODEL = "finite_l1_exchange"
FINITE_L1_BYTES = 256
RUNTIME_CONFIG_MAGIC = 0x4E50554346473100


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument(
        "--model-dir", type=Path, default=script_dir
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--reference-runner", required=True, type=Path)
    parser.add_argument(
        "--single-command-batches",
        action="store_true",
        help=(
            "submit and check one command at a time; intended for locating "
            "the first intermediate-result difference"
        ),
    )
    parser.add_argument(
        "--npu-root",
        type=Path,
        default=Path("/home/etc/FPGA/Transformer_NPU"),
    )
    return parser.parse_args(argv)


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def write_bytes_hex(path: Path, content: bytes) -> None:
    path.write_text(
        "".join(f"{value:02x}\n" for value in content),
        encoding="ascii",
    )


def write_sparse_hex(
    path: Path, regions: Sequence[tuple[int, bytes]]
) -> None:
    rows: list[str] = []
    occupied: list[tuple[int, int]] = []
    for address, content in sorted(regions):
        end = address + len(content)
        if any(address < other_end and end > other_start
               for other_start, other_end in occupied):
            raise RuntimeError(
                f"preload region 0x{address:x}..0x{end:x} overlaps"
            )
        occupied.append((address, end))
        rows.append(f"@{address:x}\n")
        rows.extend(f"{value:02x}\n" for value in content)
    path.write_text("".join(rows), encoding="ascii")


def flatten_fixture(
    value: Any, *, location: str
) -> list[int]:
    result: list[int] = []

    def visit(item: Any, item_location: str) -> None:
        if isinstance(item, list):
            for index, child in enumerate(item):
                visit(child, f"{item_location}[{index}]")
        elif isinstance(item, bool) or not isinstance(item, int):
            raise RuntimeError(
                f"{item_location} must be an integer fixture value"
            )
        else:
            result.append(item)

    visit(value, location)
    return result


def dtype_signed_values(content: bytes, dtype: str) -> list[int]:
    if dtype == "int8":
        return [
            value if value < 0x80 else value - 0x100 for value in content
        ]
    if dtype == "int16":
        if len(content) % 2:
            raise RuntimeError("INT16 output byte count is not even")
        return list(struct.unpack(f"<{len(content) // 2}h", content))
    if dtype == "int32":
        if len(content) % 4:
            raise RuntimeError("INT32 output byte count is not divisible by 4")
        return list(struct.unpack(f"<{len(content) // 4}i", content))
    raise RuntimeError(f"unsupported dtype {dtype}")


def validate_command_encoding(command: int, index: int) -> None:
    opcode = (
        command >> OPCODE_LSB
    ) & ((1 << (OPCODE_MSB - OPCODE_LSB + 1)) - 1)
    dtype_code = (command >> 80) & 0x3

    if dtype_code not in SUPPORTED_DTYPE_CODES:
        raise RuntimeError(
            f"command {index} uses reserved dtype code {dtype_code}"
        )
    if opcode in DMA_COPY_OPCODES and (command & 0x3):
        raise RuntimeError(
            f"command {index} sets DMA payload reserved bits [1:0]"
        )
    if opcode == 8 and ((command >> 4) & 0x3):
        raise RuntimeError(
            f"command {index} sets transpose payload reserved bits [5:4]"
        )
    if (
        opcode in MATRIX_OPCODES
        and opcode != 13
        and ((command >> 7) & 0x1)
    ):
        raise RuntimeError(
            f"command {index} sets Matrix payload reserved bit [7]"
        )
    if opcode == 13 and ((command >> 13) & 0x1):
        raise RuntimeError(
            f"command {index} sets BMM payload reserved bit [13]"
        )


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def f32_add(lhs: float, rhs: float) -> float:
    return f32(f32(lhs) + f32(rhs))


def f32_sub(lhs: float, rhs: float) -> float:
    return f32(f32(lhs) - f32(rhs))


def f32_mul(lhs: float, rhs: float) -> float:
    return f32(f32(lhs) * f32(rhs))


def f32_div(lhs: float, rhs: float) -> float:
    return f32(f32(lhs) / f32(rhs))


def encode_int8(value: float, scale: float) -> int:
    encoded = round(f32_div(value, scale))
    return min(127, max(-128, int(encoded)))


def int8_bytes(values: Sequence[int]) -> bytes:
    return bytes(value & 0xFF for value in values)


def engine_for_opcode(opcode: int) -> str:
    if opcode <= 4:
        return "control"
    if opcode <= 10:
        return "dma"
    if opcode <= 15 or opcode in (33, 34):
        return "matrix"
    if opcode <= 25:
        return "vector"
    return "complex"


def software_assist_reference(
    model: str,
    output_records: Sequence[dict[str, Any]],
    hardware_expected: bytes,
    input_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    output_values: dict[str, list[int]] = {}
    for record in output_records:
        begin = int(record["expected_offset"])
        end = begin + int(record["bytes"])
        output_values[str(record["name"])] = dtype_signed_values(
            hardware_expected[begin:end], str(record["dtype"])
        )
    input_values = {
        str(record["name"]): list(record["values"])
        for record in input_records
    }

    if model == "gru":
        z = output_values["z"]
        r = output_values["r"]
        candidate_x = output_values["candidate_x"]
        candidate_h = output_values["candidate_h"]
        h_previous = input_values["h_prev"]
        if not all(
            len(values) == 3
            for values in (z, r, candidate_x, candidate_h, h_previous)
        ):
            raise RuntimeError("GRU software assist requires three lanes")
        h_current: list[int] = []
        for lane in range(3):
            update_gate = f32_mul(float(z[lane]), 1.0 / 128.0)
            reset_gate = f32_mul(float(r[lane]), 1.0 / 128.0)
            candidate_argument = f32_add(
                float(candidate_x[lane]),
                f32_mul(reset_gate, float(candidate_h[lane])),
            )
            candidate_argument = f32_mul(candidate_argument, 0.25)
            candidate = f32(math.tanh(candidate_argument))
            previous_state = f32_mul(float(h_previous[lane]), 0.25)
            retained_state = f32_mul(update_gate, previous_state)
            candidate_state = f32_mul(
                f32_sub(1.0, update_gate), candidate
            )
            current_state = f32_add(retained_state, candidate_state)
            h_current.append(encode_int8(current_state, 0.25))
        return {
            "kind": SOFTWARE_ASSIST_GRU,
            "operation": (
                "GRU reset-gate candidate and update-gate hidden state"
            ),
            "content": int8_bytes(h_current),
            "outputs": [
                {
                    "name": "h_t",
                    "dtype": "int8",
                    "shape": [1, 3],
                    "expected_values": h_current,
                }
            ],
        }

    if model == "lstm":
        input_gate = output_values["i"]
        forget_gate = output_values["f"]
        candidate = output_values["g"]
        output_gate = output_values["o"]
        cell_previous = input_values["c_prev"]
        if not all(
            len(values) == 3
            for values in (
                input_gate,
                forget_gate,
                candidate,
                output_gate,
                cell_previous,
            )
        ):
            raise RuntimeError("LSTM software assist requires three lanes")
        cell_current: list[int] = []
        hidden_current: list[int] = []
        for lane in range(3):
            i_value = f32_mul(float(input_gate[lane]), 1.0 / 128.0)
            f_value = f32_mul(float(forget_gate[lane]), 1.0 / 128.0)
            g_value = f32_mul(float(candidate[lane]), 1.0 / 128.0)
            o_value = f32_mul(float(output_gate[lane]), 1.0 / 128.0)
            previous_cell = f32_mul(
                float(cell_previous[lane]), 0.25
            )
            retained_cell = f32_mul(f_value, previous_cell)
            candidate_cell = f32_mul(i_value, g_value)
            current_cell = f32_add(retained_cell, candidate_cell)
            current_hidden = f32_mul(
                o_value, f32(math.tanh(current_cell))
            )
            cell_current.append(encode_int8(current_cell, 0.25))
            hidden_current.append(encode_int8(current_hidden, 0.25))
        return {
            "kind": SOFTWARE_ASSIST_LSTM,
            "operation": "LSTM cell-state and hidden-state update",
            "content": int8_bytes(cell_current + hidden_current),
            "outputs": [
                {
                    "name": "c_t",
                    "dtype": "int8",
                    "shape": [1, 3],
                    "expected_values": cell_current,
                },
                {
                    "name": "h_t",
                    "dtype": "int8",
                    "shape": [1, 3],
                    "expected_values": hidden_current,
                },
            ],
        }

    return {
        "kind": SOFTWARE_ASSIST_NONE,
        "operation": "",
        "content": b"",
        "outputs": [],
    }


def target_for_model(
    compiler: Any, model_name: str
) -> Any:
    if model_name == FINITE_L1_MODEL:
        return compiler.TargetConfig(
            l1_base=0,
            l1_bytes=FINITE_L1_BYTES,
            ddr_bytes=2 * 1024 * 1024,
            task_entries=8,
        )
    return compiler.TargetConfig(task_entries=8)


def build_c_runtime_address_config(
    *,
    compiler: Any,
    result: Any,
    output_dir: Path,
    model_dir: Path,
) -> dict[str, Any]:
    package_stem = "deployment_model"
    package_symbol = "deployment_model"
    package_upper = "DEPLOYMENT_MODEL"
    header_path = output_dir / f"{package_stem}.h"
    source_path = output_dir / f"{package_stem}.c"
    reader_path = output_dir / "deployment_config_reader.c"
    executable_path = output_dir / "deployment_config_reader"
    config_header = model_dir / "npu_uvm_memory_config.h"

    if not config_header.is_file():
        raise RuntimeError(
            f"C runtime memory configuration is missing: {config_header}"
        )
    header_path.write_bytes(
        compiler.model_artifacts.build_model_c_header(
            "deployment", result
        )
    )
    source_path.write_bytes(
        compiler.model_artifacts.build_model_c_source(
            "deployment", result
        )
    )
    reader_path.write_text(
        (
            '#include "deployment_model.h"\n'
            "#include <inttypes.h>\n"
            "#include <stdint.h>\n"
            "#include <stdio.h>\n\n"
            "int main(void)\n"
            "{\n"
            "    const uint64_t words[] = {\n"
            f"        UINT64_C(0x{RUNTIME_CONFIG_MAGIC:016x}),\n"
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
    compiler_path = os.environ.get("CC", "cc")
    subprocess.run(
        [
            compiler_path,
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
                "NPU_UVM_SYSTEM_MEMORY_BASE"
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
            f"C runtime configuration emitted {len(rows)} words"
        )
    words = [int(row, 16) for row in rows]
    if words[0] != RUNTIME_CONFIG_MAGIC:
        raise RuntimeError("C runtime configuration magic is invalid")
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
    if (
        address_base == 0
        or address_base > address_limit
        or address_limit >= (1 << 20)
        or any(value & 7 for value in words[1:])
        or any(
            value < address_base or value > address_limit
            for value in words[1:6]
        )
    ):
        raise RuntimeError(
            "C runtime configuration does not fit the UVM system RAM"
        )
    return {
        "gaddr_bases": gaddr_bases,
        "m_axi_addr_base": address_base,
        "m_axi_addr_limit": address_limit,
        "source": str(config_header.resolve()),
        "words": words,
    }


def compile_model(args: argparse.Namespace) -> dict[str, Any]:
    compiler_dir = args.npu_root / "compiler" / "traditional"
    sys.path.insert(0, str(compiler_dir))
    import npu_model_compiler as compiler  # noqa: PLC0415

    model_path = args.model_dir / f"{args.model}.json"
    document = json.loads(model_path.read_text(encoding="utf-8"))
    target = target_for_model(compiler, args.model)
    result = compiler.compile_model_document(
        document,
        target,
        source_name=str(model_path),
    )
    if result.runtime["command_format"] != "cmd128":
        raise RuntimeError("compiler did not emit cmd128")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    address_config = build_c_runtime_address_config(
        compiler=compiler,
        result=result,
        output_dir=args.output_dir,
        model_dir=args.model_dir,
    )
    gaddr_bases = address_config["gaddr_bases"]
    selector_names = {
        selector: name
        for name, selector in compiler.DDR_REGION_SELECTORS.items()
    }

    def global_address(binding: dict[str, Any]) -> int:
        selector = int(binding["base_select"])
        if selector not in selector_names:
            raise RuntimeError(
                f"invalid relocatable selector {selector}"
            )
        return (
            int(gaddr_bases[selector_names[selector]]) +
            int(binding["region_offset"])
        )

    weight_address = (
        int(gaddr_bases["weight"]) +
        int(result.runtime["constant_region_offset"])
    )

    operations = result.assembled_operations
    if not operations:
        raise RuntimeError("compiler emitted no commands")
    if len(operations) > MAX_COMMANDS:
        raise RuntimeError(
            f"compiler emitted {len(operations)} commands; "
            f"the UVM fixture limit is {MAX_COMMANDS}"
        )
    command_values = [
        int.from_bytes(operation.command, "little")
        for operation in operations
    ]
    command_ids: list[int] = []
    opcode_values: list[int] = []
    for index, command in enumerate(command_values):
        validate_command_encoding(command, index)
        opcode = (
            command >> OPCODE_LSB
        ) & ((1 << (OPCODE_MSB - OPCODE_LSB + 1)) - 1)
        command_id = (
            command >> COMMAND_ID_LSB
        ) & ((1 << (COMMAND_ID_MSB - COMMAND_ID_LSB + 1)) - 1)
        if opcode > MAX_LEGAL_OPCODE or opcode in DISABLED_OPCODES:
            raise RuntimeError(
                f"command {index} uses illegal opcode {opcode}"
            )
        if command_id > MAX_COMMAND_ID:
            raise RuntimeError(
                f"command {index} uses invalid command_id {command_id}"
            )
        if command_id != int(operations[index].command_id):
            raise RuntimeError(
                f"command {index} identifier does not match compiler metadata"
            )
        if opcode != int(operations[index].opcode):
            raise RuntimeError(
                f"command {index} opcode does not match compiler metadata"
            )
        expected_engine = engine_for_opcode(opcode)
        if str(operations[index].engine) != expected_engine:
            raise RuntimeError(
                f"command {index} engine mismatch: "
                f"opcode={opcode} expects={expected_engine} "
                f"compiler={operations[index].engine}"
            )
        opcode_values.append(opcode)
        command_ids.append(command_id)

    compiler_batches = result.runtime["batch_execution"]
    flattened = [
        int(command_id)
        for batch in compiler_batches
        for command_id in batch["command_ids"]
    ]
    if flattened != command_ids:
        raise RuntimeError("compiler batches are not in command-image order")
    if args.single_command_batches or args.model == FINITE_L1_MODEL:
        batches = [
            {"command_ids": [command_id]}
            for command_id in command_ids
        ]
    else:
        batches = compiler_batches
    batch_sizes = [
        len(batch["command_ids"]) for batch in batches
    ]
    if not batch_sizes or len(batch_sizes) > MAX_BATCHES:
        raise RuntimeError(
            f"compiler emitted {len(batch_sizes)} batches; "
            f"the UVM fixture limit is 1..{MAX_BATCHES}"
        )
    if any(
        size < 1 or size > MAX_BATCH_COMMANDS
        for size in batch_sizes
    ):
        raise RuntimeError(
            f"a compiler batch is outside 1..{MAX_BATCH_COMMANDS} commands"
        )

    fixture_inputs = document.get("fixture_inputs")
    if not isinstance(fixture_inputs, dict):
        raise RuntimeError("model fixture_inputs must be an object")
    input_records: list[dict[str, Any]] = []
    preload_regions: list[tuple[int, bytes]] = [
        (
            weight_address,
            result.constant_image,
        )
    ]
    for binding in result.runtime["inputs"]:
        name = str(binding["name"])
        if name not in fixture_inputs:
            raise RuntimeError(f"fixture input {name} is missing")
        values = flatten_fixture(
            fixture_inputs[name], location=f"fixture_inputs.{name}"
        )
        tensor = result.tensors[name]
        content = compiler.pack_integer_values(values, tensor.dtype)
        if len(content) != int(binding["bytes"]):
            raise RuntimeError(
                f"fixture input {name} has {len(content)} bytes, "
                f"expected {binding['bytes']}"
            )
        record = {
            "name": name,
            "address": global_address(binding),
            "bytes": len(content),
            "dtype": tensor.dtype,
            "values": values,
            "content": content,
        }
        input_records.append(record)
        preload_regions.append((record["address"], content))
    if len(input_records) > MAX_INPUTS:
        raise RuntimeError("too many model inputs")
    actual_input_order = tuple(
        str(record["name"]) for record in input_records
    )
    if actual_input_order != EXPECTED_INPUT_ORDER[args.model]:
        raise RuntimeError(
            f"{args.model} input order changed: "
            f"expected={EXPECTED_INPUT_ORDER[args.model]} "
            f"actual={actual_input_order}"
        )

    output_records: list[dict[str, Any]] = []
    expected_offset = 0
    for binding in result.runtime["outputs"]:
        name = str(binding["name"])
        tensor = result.tensors[name]
        record = {
            "name": name,
            "address": global_address(binding),
            "bytes": int(binding["bytes"]),
            "dtype": tensor.dtype,
            "shape": list(binding["shape"]),
            "expected_offset": expected_offset,
        }
        output_records.append(record)
        expected_offset += record["bytes"]
    if not output_records or len(output_records) > MAX_OUTPUTS:
        raise RuntimeError("model output count is outside 1..8")
    actual_output_order = tuple(
        str(record["name"]) for record in output_records
    )
    if actual_output_order != EXPECTED_OUTPUT_ORDER[args.model]:
        raise RuntimeError(
            f"{args.model} output order changed: "
            f"expected={EXPECTED_OUTPUT_ORDER[args.model]} "
            f"actual={actual_output_order}"
        )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    commands_bin = output_dir / "commands.bin"
    batches_bin = output_dir / "batches.bin"
    weights_bin = output_dir / "weights.bin"
    system_init_hex = output_dir / "system_init.hex"
    expected_bin = output_dir / "expected.bin"
    l1_trace_full_path = output_dir / "l1_trace_full.bin"
    commands_bin.write_bytes(result.command_image)
    batches_bin.write_bytes(bytes(batch_sizes))
    weights_bin.write_bytes(result.constant_image)
    write_sparse_hex(system_init_hex, preload_regions)

    input_paths: list[Path] = []
    for index, record in enumerate(input_records):
        path = output_dir / f"input_{index}.bin"
        path.write_bytes(record["content"])
        input_paths.append(path)

    runner_command = [
        str(args.reference_runner.resolve()),
        "--l1-bytes",
        str(int(result.runtime["l1_bytes"])),
        "--commands",
        str(commands_bin.resolve()),
        "--batches",
        str(batches_bin.resolve()),
        "--weights",
        str(weights_bin.resolve()),
        "--weight-address",
        hex(weight_address),
        "--input-base",
        hex(int(gaddr_bases["input"])),
        "--weight-base",
        hex(int(gaddr_bases["weight"])),
        "--work-base",
        hex(int(gaddr_bases["work"])),
        "--output-base",
        hex(int(gaddr_bases["output"])),
        "--kv-base",
        hex(int(gaddr_bases["kv"])),
        "--address-base",
        hex(int(address_config["m_axi_addr_base"])),
        "--address-limit",
        hex(int(address_config["m_axi_addr_limit"])),
    ]
    for record, path in zip(input_records, input_paths):
        runner_command.extend(
            ["--input", f"{record['address']}:{path.resolve()}"]
        )
    for record in output_records:
        runner_command.extend(
            [
                "--output",
                f"{record['address']}:{record['bytes']}",
            ]
        )
    runner_command.extend(
        [
            "--expected",
            str(expected_bin.resolve()),
            "--l1-trace",
            str(l1_trace_full_path.resolve()),
        ]
    )
    subprocess.run(runner_command, check=True)
    l1_trace_full = l1_trace_full_path.read_bytes()
    l1_trace_full_path.unlink()
    model_l1_bytes = int(result.runtime["l1_bytes"])
    expected_l1_trace_bytes = len(batch_sizes) * model_l1_bytes
    if len(l1_trace_full) != expected_l1_trace_bytes:
        raise RuntimeError(
            f"reference emitted {len(l1_trace_full)} L1 trace bytes, "
            f"expected {expected_l1_trace_bytes}"
        )

    command_to_batch: dict[int, int] = {}
    for batch_index, batch in enumerate(batches):
        for command_id in batch["command_ids"]:
            command_to_batch[int(command_id)] = batch_index
    trace_records_by_region: dict[
        tuple[int, int, int], dict[str, Any]
    ] = {}
    finite_l1_schedule = (
        result.runtime.get("memory_schedule", {}).get("mode")
        == "task_streaming"
    )
    for index, (task, operation, low_operation) in enumerate(
        zip(result.tasks, operations, result.low_ir["operations"])
    ):
        command_id = int(operation.command_id)
        if command_id not in command_to_batch:
            raise RuntimeError(
                f"trace command {command_id} has no compiler batch"
            )
        batch_index = command_to_batch[command_id]
        if finite_l1_schedule:
            common = low_operation.get("fields", {}).get("common", {})
            destination = common.get("dst")
            if (
                not isinstance(destination, dict)
                or destination.get("space") != "l1"
            ):
                continue
            address = int(destination["addr"])
            byte_count = int(destination["region_bytes"])
            dtype = str(destination["dtype"])
            tensor_name = (
                str(task.writes[0])
                if task.writes
                else str(operation.name)
            )
            if (
                byte_count <= 0
                or byte_count > 0xFFFF
                or address < 0
                or address + byte_count > model_l1_bytes
            ):
                raise RuntimeError(
                    f"invalid L1 trace region for {tensor_name}: "
                    f"addr={address} bytes={byte_count}"
                )
            key = (batch_index, address, byte_count)
            trace_records_by_region[key] = {
                "batch": batch_index,
                "command_id": command_id,
                "opcode": int(operation.opcode),
                "operation": str(operation.name),
                "tensor": tensor_name,
                "dtype": dtype,
                "address": address,
                "bytes": byte_count,
            }
            continue
        for tensor_name in task.writes:
            tensor = result.tensors.get(tensor_name)
            if tensor is None or tensor.l1_addr is None:
                continue
            address = int(tensor.l1_addr)
            byte_count = int(tensor.storage_bytes)
            if (
                byte_count <= 0
                or byte_count > 0xFFFF
                or address < 0
                or address + byte_count > model_l1_bytes
            ):
                raise RuntimeError(
                    f"invalid L1 trace region for {tensor_name}: "
                    f"addr={address} bytes={byte_count}"
                )
            key = (batch_index, address, byte_count)
            trace_records_by_region[key] = {
                "batch": batch_index,
                "command_id": command_id,
                "opcode": int(operation.opcode),
                "operation": str(operation.name),
                "tensor": str(tensor_name),
                "dtype": str(tensor.dtype),
                "address": address,
                "bytes": byte_count,
            }
    trace_records = sorted(
        trace_records_by_region.values(),
        key=lambda record: (
            int(record["batch"]),
            int(record["command_id"]),
            int(record["address"]),
        ),
    )
    if len(trace_records) > MAX_TRACE_POINTS:
        raise RuntimeError(
            f"L1 trace has {len(trace_records)} points; "
            f"the UVM limit is {MAX_TRACE_POINTS}"
        )
    trace_expected = bytearray()
    trace_point_words: list[int] = []
    for record in trace_records:
        batch_index = int(record["batch"])
        address = int(record["address"])
        byte_count = int(record["bytes"])
        snapshot_offset = batch_index * model_l1_bytes + address
        content = l1_trace_full[
            snapshot_offset:snapshot_offset + byte_count
        ]
        if len(content) != byte_count:
            raise RuntimeError("L1 trace snapshot is truncated")
        record["expected_offset"] = len(trace_expected)
        record["expected_values"] = dtype_signed_values(
            content, str(record["dtype"])
        )
        trace_expected.extend(content)
        trace_point_words.append(
            (batch_index << 56)
            | (int(record["command_id"]) << 46)
            | (int(record["opcode"]) << 40)
            | (address << 22)
            | (byte_count << 6)
        )
    if len(trace_expected) > MAX_TRACE_EXPECTED_BYTES:
        raise RuntimeError(
            f"L1 trace expected image has {len(trace_expected)} bytes; "
            f"the UVM limit is {MAX_TRACE_EXPECTED_BYTES}"
        )
    (output_dir / "l1_trace_points.hex").write_text(
        "".join(f"{point:016x}\n" for point in trace_point_words),
        encoding="ascii",
    )
    write_bytes_hex(
        output_dir / "l1_trace_expected.hex", bytes(trace_expected)
    )

    hardware_expected = expected_bin.read_bytes()
    if len(hardware_expected) != expected_offset:
        raise RuntimeError(
            f"reference emitted {len(hardware_expected)} bytes, "
            f"expected {expected_offset}"
        )
    fixed_hardware_expected = int8_bytes(
        FIXED_HARDWARE_EXPECTED[args.model]
    )
    if hardware_expected != fixed_hardware_expected:
        raise RuntimeError(
            f"{args.model} CModel fixture changed: "
            f"expected={list(FIXED_HARDWARE_EXPECTED[args.model])} "
            f"actual={dtype_signed_values(hardware_expected, 'int8')}"
        )
    software_assist = software_assist_reference(
        args.model,
        output_records,
        hardware_expected,
        input_records,
    )
    software_expected = bytes(software_assist["content"])
    fixed_software_values = FIXED_SOFTWARE_EXPECTED.get(args.model, ())
    fixed_software_expected = int8_bytes(fixed_software_values)
    if software_expected != fixed_software_expected:
        raise RuntimeError(
            f"{args.model} software fixture changed: "
            f"expected={list(fixed_software_values)} "
            f"actual={dtype_signed_values(software_expected, 'int8')}"
        )
    expected = hardware_expected + software_expected
    if len(expected) > MAX_EXPECTED_BYTES:
        raise RuntimeError(
            f"expected image has {len(expected)} bytes; "
            f"the UVM fixture limit is {MAX_EXPECTED_BYTES}"
        )
    expected_bin.write_bytes(expected)

    command_hex = output_dir / "commands.hex"
    command_hex.write_text(
        "".join(f"{command:032x}\n" for command in command_values),
        encoding="ascii",
    )
    write_bytes_hex(output_dir / "batches.hex", bytes(batch_sizes))
    write_bytes_hex(output_dir / "expected.hex", expected)

    metadata = [0] * METADATA_WORDS
    metadata[0] = MAGIC
    metadata[1] = len(command_values)
    metadata[2] = len(batch_sizes)
    # Keep the hardware-written byte image separate from the software-assisted
    # recurrent state.  The UVM sequence compares metadata[3] against the NPU
    # output bindings, then starts the DPI result image at metadata[12].
    metadata[3] = len(hardware_expected)
    metadata[4] = len(output_records)
    metadata[5] = weight_address
    metadata[6] = len(result.constant_image)
    metadata[7] = len(input_records)
    metadata[8] = sum(
        (record["bytes"] + 7) // 8 for record in input_records
    ) + (len(result.constant_image) + 7) // 8
    metadata[9] = sum(
        (record["bytes"] + 7) // 8 for record in output_records
    )
    metadata[10] = int(software_assist["kind"])
    metadata[11] = len(software_expected)
    metadata[12] = len(hardware_expected)
    metadata[13] = METADATA_VERSION
    metadata[14] = len(trace_records)
    metadata[15] = len(trace_expected)
    metadata[16] = int(gaddr_bases["input"])
    metadata[17] = int(gaddr_bases["weight"])
    metadata[18] = int(gaddr_bases["work"])
    metadata[19] = int(gaddr_bases["output"])
    metadata[20] = int(gaddr_bases["kv"])
    metadata[21] = int(address_config["m_axi_addr_base"])
    metadata[22] = int(address_config["m_axi_addr_limit"])
    memory_schedule = result.runtime.get(
        "memory_schedule", {"mode": "resident"}
    )
    metadata[23] = model_l1_bytes
    metadata[24] = int(memory_schedule.get("load_task_count", 0))
    metadata[25] = int(memory_schedule.get("reload_task_count", 0))
    metadata[26] = int(memory_schedule.get("spill_task_count", 0))
    metadata[27] = int(
        memory_schedule.get("reused_l1_address_count", 0)
    )
    metadata[28] = int(result.runtime["l1_allocation_end"])
    for index, record in enumerate(output_records):
        base = 64 + index * 3
        metadata[base] = record["address"]
        metadata[base + 1] = record["bytes"]
        metadata[base + 2] = record["expected_offset"]
    for index, record in enumerate(input_records):
        base = 96 + index * 2
        metadata[base] = record["address"]
        metadata[base + 1] = record["bytes"]
    (output_dir / "metadata.hex").write_text(
        "".join(f"{word:016x}\n" for word in metadata),
        encoding="ascii",
    )

    for record in output_records:
        begin = record["expected_offset"]
        end = begin + record["bytes"]
        record["expected_values"] = dtype_signed_values(
            hardware_expected[begin:end], record["dtype"]
        )
    manifest = {
        "artifact_version": METADATA_VERSION,
        "model_kind": args.model,
        "model_name": result.model_name,
        "source": str(model_path),
        "source_sha256": sha256(
            model_path.read_bytes()
        ),
        "command_format": "cmd128",
        "header": {
            "opcode": [OPCODE_MSB, OPCODE_LSB],
            "command_id": [COMMAND_ID_MSB, COMMAND_ID_LSB],
            "wait0": [111, 104],
            "wait1": [103, 96],
            "signal": [95, 88],
            "flags": [87, 84],
            "timeout": [83, 82],
            "dtype": [81, 80],
            "payload": [79, 0],
            "legal_opcode_min": 0,
            "legal_opcode_max": MAX_LEGAL_OPCODE,
            "disabled_opcodes": sorted(DISABLED_OPCODES),
        },
        "command_count": len(command_values),
        "command_sha256": sha256(result.command_image),
        "command_ids": command_ids,
        "opcodes": opcode_values,
        "batch_sizes": batch_sizes,
        "weight_address": weight_address,
        "gaddr_bases": gaddr_bases,
        "m_axi_addr_base": int(address_config["m_axi_addr_base"]),
        "m_axi_addr_limit": int(address_config["m_axi_addr_limit"]),
        "runtime_address_config": {
            "producer": "generated C model configuration",
            "source": address_config["source"],
            "words": address_config["words"],
        },
        "l1_bytes": model_l1_bytes,
        "l1_allocation_end": int(result.runtime["l1_allocation_end"]),
        "memory_schedule": memory_schedule,
        "weight_bytes": len(result.constant_image),
        "weight_sha256": sha256(result.constant_image),
        "inputs": [
            {
                key: value
                for key, value in record.items()
                if key != "content"
            }
            for record in input_records
        ],
        "outputs": output_records,
        "expected_sha256": sha256(expected),
        "software_assist": {
            key: value
            for key, value in software_assist.items()
            if key != "content"
        },
        "l1_trace": trace_records,
        "lowered_operations": [
            {
                "name": operation.name,
                "command_id": operation.command_id,
                "engine": operation.engine,
                "opcode": operation.opcode,
            }
            for operation in operations
        ],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = compile_model(args)
    print(
        f"fixture_pass model={manifest['model_kind']} "
        f"commands={manifest['command_count']} "
        f"batches={len(manifest['batch_sizes'])} "
        f"weights={manifest['weight_bytes']} "
        f"outputs={manifest['outputs']} "
        f"software_outputs={manifest['software_assist']['outputs']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
