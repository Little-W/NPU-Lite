#!/usr/bin/env python3
"""Validate and optionally run the large Transformer RTL fixture."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


EXPECTED_L1_BYTES = 1 << 20
EXPECTED_SYSTEM_MEMORY_BYTES = 2 << 20


@dataclass(frozen=True)
class FixtureProfile:
    name: str
    command_count: int
    batch_count: int
    weight_bytes: int
    input_bytes: int
    probe_bytes: int
    logits_bytes: int
    command_id_reuse: bool
    estimated_macs: int


PROFILES = {
    "large": FixtureProfile(
        name="large",
        command_count=1003,
        batch_count=126,
        weight_bytes=230_976,
        input_bytes=256,
        probe_bytes=256,
        logits_bytes=64,
        command_id_reuse=False,
        estimated_macs=923_648,
    ),
    "million": FixtureProfile(
        name="million",
        command_count=3191,
        batch_count=400,
        weight_bytes=1_001_024,
        input_bytes=64,
        probe_bytes=64,
        logits_bytes=16,
        command_id_reuse=True,
        estimated_macs=1_000_576,
    ),
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture-dir", required=True, type=Path)
    parser.add_argument(
        "--profile",
        choices=tuple(PROFILES),
        default="large",
    )
    parser.add_argument("--run", type=Path)
    parser.add_argument("--perf-report", type=Path)
    return parser.parse_args(argv)


def load_manifest(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise RuntimeError("fixture manifest must contain a JSON object")
    return document


def read_hex_lines(path: Path, digits: int) -> list[int]:
    result: list[int] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="ascii").splitlines(), start=1
    ):
        line = raw_line.strip()
        if len(line) != digits:
            raise RuntimeError(
                f"{path}:{line_number}: expected {digits} hex digits"
            )
        try:
            result.append(int(line, 16))
        except ValueError as error:
            raise RuntimeError(
                f"{path}:{line_number}: invalid hex value"
            ) from error
    if not result:
        raise RuntimeError(f"{path} is empty")
    return result


def fnv1a64(values: list[int]) -> str:
    value = 0xCBF29CE484222325
    for item in values:
        value ^= item
        value = (value * 0x100000001B3) & 0xFFFF_FFFF_FFFF_FFFF
    return f"{value:016x}"


def fixture_path(
    fixture_dir: Path, manifest: dict[str, Any], key: str
) -> Path:
    name = manifest.get(key)
    if not isinstance(name, str) or not name:
        raise RuntimeError(f"manifest field {key} is missing")
    path = (fixture_dir / name).resolve()
    if path.parent != fixture_dir.resolve():
        raise RuntimeError(f"manifest field {key} leaves the fixture directory")
    return path


def validate_fixture(
    fixture_dir: Path,
    profile: FixtureProfile,
) -> tuple[dict[str, Any], dict[str, Path]]:
    manifest_path = fixture_dir / "manifest.json"
    manifest = load_manifest(manifest_path)
    required_values = {
        "format_version": 1,
        "command_bits": 128,
        "command_count": profile.command_count,
        "batch_count": profile.batch_count,
        "weight_bytes": profile.weight_bytes,
        "l1_bytes": EXPECTED_L1_BYTES,
        "system_memory_bytes": EXPECTED_SYSTEM_MEMORY_BYTES,
        "input_bytes": profile.input_bytes,
        "probe_bytes": profile.probe_bytes,
        "logits_bytes": profile.logits_bytes,
    }
    for key, expected in required_values.items():
        actual = int(manifest.get(key, -1))
        if actual != expected:
            raise RuntimeError(
                f"manifest {key} is {actual}, expected {expected}"
            )

    paths = {
        "commands": fixture_path(
            fixture_dir, manifest, "commands_file"
        ),
        "batches": fixture_path(
            fixture_dir, manifest, "batches_file"
        ),
        "weights": fixture_path(
            fixture_dir, manifest, "weights_file"
        ),
        "input": fixture_path(fixture_dir, manifest, "input_file"),
        "probe": fixture_path(fixture_dir, manifest, "probe_file"),
        "logits": fixture_path(fixture_dir, manifest, "logits_file"),
    }
    commands = read_hex_lines(paths["commands"], 32)
    batches = read_hex_lines(paths["batches"], 2)
    weights = read_hex_lines(paths["weights"], 2)
    inputs = read_hex_lines(paths["input"], 2)
    probe = read_hex_lines(paths["probe"], 2)
    logits = read_hex_lines(paths["logits"], 2)
    if len(commands) != profile.command_count:
        raise RuntimeError("command file count is incorrect")
    if len(batches) != profile.batch_count:
        raise RuntimeError("batch file count is incorrect")
    if len(weights) != profile.weight_bytes:
        raise RuntimeError("weight file count is incorrect")
    if len(inputs) != profile.input_bytes:
        raise RuntimeError("input file count is incorrect")
    if len(probe) != profile.probe_bytes:
        raise RuntimeError("encoder output file count is incorrect")
    if len(logits) != profile.logits_bytes:
        raise RuntimeError("logits file count is incorrect")
    if any(size < 1 or size > 8 for size in batches):
        raise RuntimeError("each command batch must contain 1..8 commands")
    if sum(batches) != profile.command_count:
        raise RuntimeError("batch sizes do not cover every command")

    command_ids = [(command >> 112) & 0x3FF for command in commands]
    expected_ids = [index & 0x3FF for index in range(profile.command_count)]
    if command_ids != expected_ids:
        raise RuntimeError(
            "command identifiers do not follow the compiler allocation order"
        )
    command_offset = 0
    for batch_index, batch_size in enumerate(batches):
        batch_ids = command_ids[command_offset : command_offset + batch_size]
        if len(set(batch_ids)) != batch_size:
            raise RuntimeError(
                f"batch {batch_index} repeats a live command identifier"
            )
        command_offset += batch_size
    distinct_ids = set(command_ids)
    if profile.command_id_reuse:
        if distinct_ids != set(range(1024)):
            raise RuntimeError(
                "million fixture does not exercise all 10-bit command identifiers"
            )
        if len(command_ids) == len(distinct_ids):
            raise RuntimeError(
                "million fixture does not exercise command identifier reuse"
            )
    elif len(command_ids) != len(distinct_ids):
        raise RuntimeError(
            "large fixture unexpectedly repeats a command identifier"
        )
    if any(((command >> 122) & 0x3F) == 0 for command in commands):
        raise RuntimeError("command file contains opcode zero")
    command_bytes = [
        byte
        for command in commands
        for byte in command.to_bytes(16, byteorder="little")
    ]
    if fnv1a64(command_bytes) != str(manifest["commands_fnv1a64"]):
        raise RuntimeError("command digest does not match the manifest")
    if fnv1a64(weights) != str(manifest["weights_fnv1a64"]):
        raise RuntimeError("weight digest does not match the manifest")
    if fnv1a64(inputs) != str(manifest["input_fnv1a64"]):
        raise RuntimeError("input digest does not match the manifest")
    if fnv1a64(probe) != str(manifest["probe_fnv1a64"]):
        raise RuntimeError("encoder output digest does not match the manifest")
    if fnv1a64(logits) != str(manifest["logits_fnv1a64"]):
        raise RuntimeError("logits output digest does not match the manifest")

    system_memory_bytes = int(manifest["system_memory_bytes"])
    regions: list[tuple[int, int, str]] = []
    for name, address_key, bytes_key in (
        ("weights", "weight_ddr", "weight_bytes"),
        ("input", "input_ddr", "input_bytes"),
        ("encoder output", "probe_ddr", "probe_bytes"),
        ("logits output", "logits_ddr", "logits_bytes"),
    ):
        address = int(manifest[address_key])
        byte_count = int(manifest[bytes_key])
        if (
            address < 0
            or byte_count <= 0
            or address + byte_count > system_memory_bytes
        ):
            raise RuntimeError(f"{name} address range exceeds system memory")
        if (address % 8) != 0 or (byte_count % 8) != 0:
            raise RuntimeError(f"{name} address range is not 8-byte aligned")
        regions.append((address, address + byte_count, name))
    regions.sort()
    for previous, current in zip(regions, regions[1:]):
        if current[0] < previous[1]:
            raise RuntimeError(
                f"{previous[2]} and {current[2]} address ranges overlap"
            )
    return manifest, paths


def parse_counter_line(
    line: str, prefix: str
) -> dict[str, int] | None:
    if not line.startswith(prefix):
        return None
    counters: dict[str, int] = {}
    for name, value in re.findall(r"([a-z0-9_]+)=([0-9]+)", line):
        counters[name] = int(value)
    if not counters:
        raise RuntimeError(f"{prefix} did not contain counters")
    return counters


def safe_ratio(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def build_performance_report(
    lines: Sequence[str], profile: FixtureProfile
) -> dict[str, Any]:
    prefixes = {
        "window": "TB_LARGE_TRANSFORMER_PERF_WINDOW",
        "engines": "TB_LARGE_TRANSFORMER_PERF_ENGINES",
        "l1": "TB_LARGE_TRANSFORMER_PERF_L1",
        "dma": "TB_LARGE_TRANSFORMER_PERF_DMA",
        "complex": "TB_LARGE_TRANSFORMER_PERF_COMPLEX",
        "matrix": "TB_LARGE_TRANSFORMER_PERF_MATRIX",
        "outer": "TB_LARGE_TRANSFORMER_PERF_OUTER",
        "epilogue": "TB_LARGE_TRANSFORMER_PERF_EPILOGUE",
        "result": (
            "TB_MILLION_TRANSFORMER_E2E_PASS"
            if profile.name == "million"
            else "TB_LARGE_TRANSFORMER_E2E_PASS"
        ),
    }
    counters: dict[str, dict[str, int]] = {}
    for line in lines:
        for section, prefix in prefixes.items():
            parsed = parse_counter_line(line, prefix)
            if parsed is not None:
                counters[section] = parsed
                break
    missing = sorted(set(prefixes) - set(counters))
    if missing:
        raise RuntimeError(
            "simulator output is missing performance sections: "
            + ", ".join(missing)
        )

    window = counters["window"]
    engines = counters["engines"]
    l1 = counters["l1"]
    dma = counters["dma"]
    complex_states = counters["complex"]
    matrix = counters["matrix"]
    outer = counters["outer"]
    epilogue = counters["epilogue"]
    cycles = window["cycles"]
    matrix_active = engines["matrix"]
    scalar_cycles = matrix["scalar_path"]
    operand_read_cycles = sum(
        matrix[name]
        for name in ("a_req", "a_rsp", "b_req", "b_rsp")
    )
    scalar_mac_cycles = matrix["mac_mul"] + matrix["mac_acc"]
    scalar_address_cycles = sum(
        matrix[name]
        for name in ("start_output", "addr_prep", "output_check")
    )
    scalar_epilogue_cycles = sum(
        value
        for name, value in epilogue.items()
        if name
        not in {
            "write_req",
            "write_rsp",
            "done",
        }
    )
    matrix_l1_requests = l1["matrix_req"]
    matrix_l1_waits = l1["matrix_wait"]
    outer_operand_read_cycles = sum(
        outer[name]
        for name in ("a_req", "a_rsp", "b_req", "b_rsp")
    )
    outer_c_access_cycles = sum(
        outer[name]
        for name in (
            "c_read_req",
            "c_read_rsp",
            "c_write_req",
            "c_write_rsp",
        )
    )
    outer_control_cycles = sum(
        outer[name]
        for name in ("start_tile", "next_tile", "done")
    )
    dma_setup_cycles = sum(
        dma[name]
        for name in (
            "check",
            "shape_load",
            "shape_mul",
            "region_check",
            "cursor_init",
        )
    )
    dma_data_cycles = sum(
        dma[name]
        for name in (
            "prep",
            "read_req",
            "read_rsp",
            "convert",
            "rmw_req",
            "rmw_rsp",
            "write_req",
            "write_rsp",
            "advance",
        )
    )
    complex_address_cycles = sum(
        complex_states[name]
        for name in ("element_begin", "addr_prep", "vlen_check")
    )
    complex_operand_cycles = sum(
        complex_states[name]
        for name in (
            "vlen_req",
            "vlen_rsp",
            "mask_req",
            "mask_rsp",
            "src0_req",
            "src0_rsp",
            "src1_req",
            "src1_rsp",
            "src2_req",
            "src2_rsp",
        )
    )
    complex_math_cycles = sum(
        complex_states[name]
        for name in (
            "compute",
            "stat_square",
            "stat_accum",
            "math_req",
            "math_rsp",
            "f2i_round",
            "f2i_mag",
            "f2i_sign",
            "f2i_offset",
            "f2i_finish",
        )
    )
    complex_output_cycles = sum(
        complex_states[name]
        for name in (
            "rmw_req",
            "rmw_rsp",
            "write_req",
            "write_rsp",
            "advance",
        )
    )
    estimated_macs = profile.estimated_macs

    return {
        "format_version": 1,
        "raw_counters": counters,
        "ratios": {
            "any_engine_active": safe_ratio(
                window["any_engine"], cycles
            ),
            "two_or_more_engines_active": safe_ratio(
                window["engine_overlap"], cycles
            ),
            "pending_task_without_active_engine": safe_ratio(
                window["pending_without_engine"], cycles
            ),
            "no_pending_task": safe_ratio(
                window["no_pending_task"], cycles
            ),
            "dma_active": safe_ratio(engines["dma"], cycles),
            "matrix_active": safe_ratio(matrix_active, cycles),
            "vector_active": safe_ratio(engines["vector"], cycles),
            "complex_active": safe_ratio(
                engines["complex"], cycles
            ),
            "matrix_scalar_path_of_matrix_active": safe_ratio(
                scalar_cycles, matrix_active
            ),
            "matrix_outer_path_of_matrix_active": safe_ratio(
                matrix["outer_path"], matrix_active
            ),
            "matrix_l1_request_wait": safe_ratio(
                matrix_l1_waits, matrix_l1_requests
            ),
            "dma_setup_of_dma_active": safe_ratio(
                dma_setup_cycles, engines["dma"]
            ),
            "dma_data_loop_of_dma_active": safe_ratio(
                dma_data_cycles, engines["dma"]
            ),
            "complex_address_of_complex_active": safe_ratio(
                complex_address_cycles, engines["complex"]
            ),
            "complex_operand_read_of_complex_active": safe_ratio(
                complex_operand_cycles, engines["complex"]
            ),
            "complex_math_of_complex_active": safe_ratio(
                complex_math_cycles, engines["complex"]
            ),
            "complex_output_of_complex_active": safe_ratio(
                complex_output_cycles, engines["complex"]
            ),
            "scalar_address_of_scalar_path": safe_ratio(
                scalar_address_cycles, scalar_cycles
            ),
            "scalar_operand_read_of_scalar_path": safe_ratio(
                operand_read_cycles, scalar_cycles
            ),
            "scalar_mac_of_scalar_path": safe_ratio(
                scalar_mac_cycles, scalar_cycles
            ),
            "scalar_epilogue_of_scalar_path": safe_ratio(
                scalar_epilogue_cycles, scalar_cycles
            ),
            "outer_operand_read_of_outer_path": safe_ratio(
                outer_operand_read_cycles, matrix["outer_path"]
            ),
            "outer_mac_of_outer_path": safe_ratio(
                outer["mac"], matrix["outer_path"]
            ),
            "outer_epilogue_of_outer_path": safe_ratio(
                outer["epilogue"], matrix["outer_path"]
            ),
            "outer_c_access_of_outer_path": safe_ratio(
                outer_c_access_cycles, matrix["outer_path"]
            ),
            "outer_control_of_outer_path": safe_ratio(
                outer_control_cycles, matrix["outer_path"]
            ),
        },
        "derived_cycles": {
            "scalar_address": scalar_address_cycles,
            "scalar_operand_read": operand_read_cycles,
            "scalar_multiply_accumulate": scalar_mac_cycles,
            "scalar_epilogue": scalar_epilogue_cycles,
            "outer_operand_read": outer_operand_read_cycles,
            "outer_multiply_accumulate": outer["mac"],
            "outer_epilogue": outer["epilogue"],
            "outer_c_access": outer_c_access_cycles,
            "outer_control": outer_control_cycles,
            "dma_setup": dma_setup_cycles,
            "dma_data_loop": dma_data_cycles,
            "complex_address": complex_address_cycles,
            "complex_operand_read": complex_operand_cycles,
            "complex_math": complex_math_cycles,
            "complex_output": complex_output_cycles,
        },
        "throughput": {
            "estimated_model_macs": estimated_macs,
            "estimated_macs_per_profile_cycle": safe_ratio(
                estimated_macs, cycles
            ),
        },
    }


def write_performance_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    )
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def run_simulator(
    binary: Path,
    manifest: dict[str, Any],
    paths: dict[str, Path],
    perf_report: Path | None,
    profile: FixtureProfile,
) -> None:
    arguments = [
        str(binary.resolve()),
        f"+COMMAND_HEX={paths['commands']}",
        f"+COMMAND_COUNT={manifest['command_count']}",
        f"+BATCH_HEX={paths['batches']}",
        f"+BATCH_COUNT={manifest['batch_count']}",
        f"+WEIGHT_HEX={paths['weights']}",
        f"+WEIGHT_BYTES={manifest['weight_bytes']}",
        f"+WEIGHT_DDR={manifest['weight_ddr']}",
        f"+INPUT_BASE={manifest['input_base']}",
        f"+WEIGHT_BASE={manifest['weight_base']}",
        f"+WORK_BASE={manifest['work_base']}",
        f"+OUTPUT_BASE={manifest['output_base']}",
        f"+KV_BASE={manifest['kv_base']}",
        f"+M_AXI_ADDR_BASE={manifest['m_axi_addr_base']}",
        f"+M_AXI_ADDR_LIMIT={manifest['m_axi_addr_limit']}",
        f"+INPUT_HEX={paths['input']}",
        f"+INPUT_BYTES={manifest['input_bytes']}",
        f"+INPUT_DDR={manifest['input_ddr']}",
        f"+PROBE_HEX={paths['probe']}",
        f"+PROBE_BYTES={manifest['probe_bytes']}",
        f"+PROBE_DDR={manifest['probe_ddr']}",
        f"+PROBE_FNV={manifest['probe_fnv1a64']}",
        f"+LOGITS_HEX={paths['logits']}",
        f"+LOGITS_BYTES={manifest['logits_bytes']}",
        f"+LOGITS_DDR={manifest['logits_ddr']}",
        f"+LOGITS_FNV={manifest['logits_fnv1a64']}",
    ]
    process = subprocess.Popen(
        arguments,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    output_lines: list[str] = []
    assert process.stdout is not None
    for raw_line in process.stdout:
        line = raw_line.rstrip("\n")
        print(line, flush=True)
        output_lines.append(line)
    return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, arguments)
    if perf_report is not None:
        report = build_performance_report(output_lines, profile)
        write_performance_report(perf_report, report)
        ratios = report["ratios"]
        throughput = report["throughput"]
        print(
            f"{profile.name}_transformer_profile "
            f"engine_active={ratios['any_engine_active']:.6f} "
            f"matrix_active={ratios['matrix_active']:.6f} "
            "pending_without_engine="
            f"{ratios['pending_task_without_active_engine']:.6f} "
            "matrix_l1_wait="
            f"{ratios['matrix_l1_request_wait']:.6f} "
            "mac_per_cycle="
            f"{throughput['estimated_macs_per_profile_cycle']:.6f} "
            f"report={perf_report}",
            flush=True,
        )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    fixture_dir = args.fixture_dir.resolve()
    profile = PROFILES[args.profile]
    manifest, paths = validate_fixture(fixture_dir, profile)
    print(
        f"{profile.name}_rtl_fixture "
        f"commands={manifest['command_count']} "
        f"batches={manifest['batch_count']} "
        f"weights={manifest['weight_bytes']} "
        f"input={manifest['input_bytes']} "
        f"encoder={manifest['probe_bytes']} "
        f"logits={manifest['logits_bytes']}",
        flush=True,
    )
    if args.run is not None:
        run_simulator(
            args.run, manifest, paths, args.perf_report, profile
        )
    elif args.perf_report is not None:
        raise RuntimeError("--perf-report requires --run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
