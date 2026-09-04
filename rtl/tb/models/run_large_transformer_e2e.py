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


@dataclass(frozen=True)
class FixtureProfile:
    name: str
    command_minimum: int
    command_capacity: int
    batch_capacity: int
    weight_bytes: int
    input_bytes: int
    probe_bytes: int
    logits_bytes: int
    command_id_reuse: bool
    parameters: int
    tokens: int
    width: int
    heads: int
    head_width: int
    ffn_width: int
    estimated_macs: int
    l1_bytes: int
    system_memory_bytes: int
    result_prefix: str
    dma_command_count: int | None = None
    l1_load_task_count: int | None = None
    l1_reload_task_count: int | None = None
    l1_spill_task_count: int | None = None
    require_nonzero_system_base: bool = False
    allow_output_alias: bool = False


PROFILES = {
    "large": FixtureProfile(
        name="large",
        command_minimum=900,
        command_capacity=1024,
        batch_capacity=128,
        weight_bytes=230_976,
        input_bytes=256,
        probe_bytes=256,
        logits_bytes=64,
        command_id_reuse=True,
        parameters=230_672,
        tokens=4,
        width=64,
        heads=4,
        head_width=16,
        ffn_width=1664,
        estimated_macs=923_648,
        l1_bytes=1 << 20,
        system_memory_bytes=2 << 20,
        result_prefix="TB_LARGE_TRANSFORMER_E2E_PASS",
    ),
    "million": FixtureProfile(
        name="million",
        command_minimum=1025,
        command_capacity=4096,
        batch_capacity=512,
        weight_bytes=1_001_024,
        input_bytes=128,
        probe_bytes=128,
        logits_bytes=32,
        command_id_reuse=False,
        parameters=1_000_720,
        tokens=2,
        width=64,
        heads=4,
        head_width=16,
        ffn_width=7680,
        estimated_macs=2_001_408,
        l1_bytes=1 << 20,
        system_memory_bytes=2 << 20,
        result_prefix="TB_MILLION_TRANSFORMER_E2E_PASS",
    ),
    "finite-l1": FixtureProfile(
        name="finite_l1",
        command_minimum=950,
        command_capacity=950,
        batch_capacity=119,
        weight_bytes=230_976,
        input_bytes=256,
        probe_bytes=256,
        logits_bytes=64,
        command_id_reuse=False,
        parameters=230_672,
        tokens=4,
        width=64,
        heads=4,
        head_width=16,
        ffn_width=1664,
        estimated_macs=923_648,
        l1_bytes=32 << 10,
        system_memory_bytes=1 << 20,
        result_prefix="TB_LARGE_TRANSFORMER_FINITE_L1_E2E_PASS",
        dma_command_count=840,
        l1_load_task_count=33,
        l1_reload_task_count=215,
        l1_spill_task_count=110,
        require_nonzero_system_base=True,
    ),
    "large_matrix": FixtureProfile(
        name="large_matrix",
        command_minimum=1025,
        command_capacity=16_384,
        batch_capacity=2_048,
        weight_bytes=1_001_024,
        input_bytes=2_048,
        probe_bytes=2_048,
        logits_bytes=512,
        command_id_reuse=True,
        parameters=1_000_720,
        tokens=32,
        width=64,
        heads=4,
        head_width=16,
        ffn_width=7680,
        estimated_macs=32_145_408,
        l1_bytes=1 << 20,
        system_memory_bytes=2 << 20,
        result_prefix="TB_LARGE_MATRIX_TRANSFORMER_E2E_PASS",
    ),
    "tvm_large_matrix": FixtureProfile(
        name="tvm_large_matrix",
        command_minimum=19,
        command_capacity=19,
        batch_capacity=8,
        weight_bytes=65600,
        input_bytes=131072,
        probe_bytes=16384,
        logits_bytes=512,
        command_id_reuse=False,
        parameters=4194304,
        tokens=64,
        width=64,
        heads=1,
        head_width=64,
        ffn_width=1024,
        estimated_macs=4194304,
        l1_bytes=1 << 20,
        system_memory_bytes=2 << 20,
        result_prefix="TB_TVM_LARGE_MATRIX_E2E_PASS",
        allow_output_alias=True,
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
    parser.add_argument("--dpi-reference-only", action="store_true")
    parser.add_argument("--vcs-lxc", action="store_true")
    parser.add_argument("--vcs-lxc-name", default="almalinux8")
    parser.add_argument("--vcs-lxc-user", default="yusen")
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
        "parameters": profile.parameters,
        "tokens": profile.tokens,
        "width": profile.width,
        "heads": profile.heads,
        "head_width": profile.head_width,
        "ffn_width": profile.ffn_width,
        "estimated_macs": profile.estimated_macs,
        "weight_bytes": profile.weight_bytes,
        "l1_bytes": profile.l1_bytes,
        "system_memory_bytes": profile.system_memory_bytes,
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
    expected_model_profile = (
        "large" if profile.name == "finite_l1" else profile.name
    )
    if str(manifest.get("model_profile", "")) != expected_model_profile:
        raise RuntimeError(
            "manifest model_profile does not match the selected profile"
        )
    command_count = int(manifest.get("command_count", -1))
    batch_count = int(manifest.get("batch_count", -1))
    if not (
        profile.command_minimum
        <= command_count
        <= profile.command_capacity
    ):
        raise RuntimeError(
            f"manifest command_count is {command_count}, expected "
            f"{profile.command_minimum}..{profile.command_capacity}"
        )
    if batch_count < 1 or batch_count > profile.batch_capacity:
        raise RuntimeError(
            f"manifest batch_count is {batch_count}, expected "
            f"1..{profile.batch_capacity}"
        )
    operation_counts = {
        name: int(manifest.get(f"{name}_operations", -1))
        for name in ("dma", "matrix", "vector", "complex", "control")
    }
    if (
        any(count < 0 for count in operation_counts.values())
        or sum(operation_counts.values()) != command_count
    ):
        raise RuntimeError(
            "manifest operation counts do not cover every command"
        )
    for key, expected in (
        ("dma_command_count", profile.dma_command_count),
        ("l1_load_task_count", profile.l1_load_task_count),
        ("l1_reload_task_count", profile.l1_reload_task_count),
        ("l1_spill_task_count", profile.l1_spill_task_count),
    ):
        if expected is not None and int(manifest.get(key, -1)) != expected:
            raise RuntimeError(
                f"manifest {key} is {manifest.get(key)}, expected {expected}"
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
    if len(commands) != command_count:
        raise RuntimeError("command file count is incorrect")
    if len(batches) != batch_count:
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
    if sum(batches) != command_count:
        raise RuntimeError("batch sizes do not cover every command")

    command_ids = [(command >> 112) & 0x3FF for command in commands]
    expected_ids = [index & 0x3FF for index in range(command_count)]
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
    dma_command_count = sum(
        5 <= ((command >> 122) & 0x3F) <= 11
        for command in commands
    )
    if "dma_command_count" in manifest and (
        int(manifest["dma_command_count"]) != dma_command_count
    ):
        raise RuntimeError(
            "DMA command count does not match the command image"
        )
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
    master_base = int(manifest["m_axi_addr_base"])
    master_limit = int(manifest["m_axi_addr_limit"])
    if (
        master_base < 0
        or master_base >= master_limit
        or master_limit + 8 > system_memory_bytes
        or (master_base % 8) != 0
        or (master_limit % 8) != 0
    ):
        raise RuntimeError("AXI Master address interval is invalid")
    if (
        profile.require_nonzero_system_base
        and master_base == 0
    ):
        raise RuntimeError(
            "finite-L1 fixture did not use its generated C base config"
        )
    if manifest.get("physical_base_source") != "generated_c_config":
        raise RuntimeError("fixture physical address source is missing")

    l1_allocation_end = int(manifest.get("l1_allocation_end", -1))
    l1_headroom_bytes = int(manifest.get("l1_headroom_bytes", -1))
    if (
        l1_allocation_end < 0
        or l1_allocation_end > profile.l1_bytes
        or l1_headroom_bytes
        != profile.l1_bytes - l1_allocation_end
    ):
        raise RuntimeError("finite L1 allocation metadata is invalid")
    regions: list[tuple[int, int, str]] = []
    region_by_name: dict[str, tuple[int, int]] = {}
    for name, address_key, bytes_key, allow_empty in (
        ("input", "input_base", "input_region_bytes", False),
        ("weight", "weight_base", "weight_region_bytes", False),
        ("work", "work_base", "work_region_bytes", True),
        (
            "output",
            "output_base",
            "output_region_bytes",
            False,
        ),
        ("kv", "kv_base", "kv_region_bytes", True),
    ):
        address = int(manifest[address_key])
        byte_count = int(manifest[bytes_key])
        if (
            address < 0
            or byte_count < 0
            or (byte_count == 0 and not allow_empty)
            or address + byte_count > system_memory_bytes
            or address < master_base
            or address + byte_count > master_limit + 8
        ):
            raise RuntimeError(
                f"{name} region is outside the configured memory interval"
            )
        if (address % 8) != 0 or (byte_count % 8) != 0:
            raise RuntimeError(f"{name} region is not 8-byte aligned")
        region_by_name[name] = (address, address + byte_count)
        if byte_count != 0:
            regions.append((address, address + byte_count, name))
    regions.sort()
    for previous, current in zip(regions, regions[1:]):
        if current[0] < previous[1]:
            raise RuntimeError(
                f"{previous[2]} and {current[2]} regions overlap"
            )

    tensor_regions = (
        (
            "weights",
            "weight_ddr",
            "weight_bytes",
            "weight",
        ),
        (
            "input",
            "input_ddr",
            "input_bytes",
            "work" if profile.name == "tvm_large_matrix" else "input",
        ),
        (
            "encoder output",
            "probe_ddr",
            "probe_bytes",
            "work" if profile.name == "tvm_large_matrix" else "output",
        ),
        (
            "logits output",
            "logits_ddr",
            "logits_bytes",
            "work" if profile.name == "tvm_large_matrix" else "output",
        ),
    )
    for name, address_key, bytes_key, region_name in tensor_regions:
        address = int(manifest[address_key])
        byte_count = int(manifest[bytes_key])
        region_begin, region_end = region_by_name[region_name]
        if (
            byte_count <= 0
            or address < region_begin
            or address + byte_count > region_end
            or (address % 8) != 0
            or (byte_count % 8) != 0
        ):
            raise RuntimeError(
                f"{name} tensor is outside its configured region"
            )
    probe_begin = int(manifest["probe_ddr"])
    probe_end = probe_begin + int(manifest["probe_bytes"])
    logits_begin = int(manifest["logits_ddr"])
    logits_end = logits_begin + int(manifest["logits_bytes"])
    if (
        not profile.allow_output_alias
        and probe_begin < logits_end
        and logits_begin < probe_end
    ):
        raise RuntimeError("encoder and logits output tensors overlap")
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
    lines: Sequence[str],
    profile: FixtureProfile,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    prefixes = {
        "window": "TB_LARGE_TRANSFORMER_PERF_WINDOW",
        "engines": "TB_LARGE_TRANSFORMER_PERF_ENGINES",
        "l1": "TB_LARGE_TRANSFORMER_PERF_L1",
        "dma": "TB_LARGE_TRANSFORMER_PERF_DMA",
        "complex": "TB_LARGE_TRANSFORMER_PERF_COMPLEX",
        "matrix": "TB_LARGE_TRANSFORMER_PERF_MATRIX",
        "pe_array": "TB_LARGE_TRANSFORMER_PERF_PE_ARRAY",
        "outer": "TB_LARGE_TRANSFORMER_PERF_OUTER",
        "epilogue": "TB_LARGE_TRANSFORMER_PERF_EPILOGUE",
        "result": profile.result_prefix,
    }
    if profile.name == "finite_l1":
        prefixes["finite_l1_addresses"] = (
            "TB_FINITE_L1_ADDRESS_CHECK"
        )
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
    result = counters["result"]
    expected_result = {
        "commands": int(manifest["command_count"]),
        "batches": int(manifest["batch_count"]),
        "weights": int(manifest["weight_bytes"]),
        "encoder_bytes": int(manifest["probe_bytes"]),
        "logits_bytes": int(manifest["logits_bytes"]),
    }
    for name, expected in expected_result.items():
        if result.get(name) != expected:
            raise RuntimeError(
                f"simulator result {name} does not match the fixture"
            )
    digest_pattern = re.compile(
        r"^TB_LARGE_TRANSFORMER_DIGEST "
        r"encoder=([0-9a-fA-F]{16}) "
        r"logits=([0-9a-fA-F]{16})$"
    )
    output_hashes: dict[str, str] | None = None
    for line in lines:
        match = digest_pattern.match(line)
        if match is not None:
            output_hashes = {
                "encoder_fnv1a64": match.group(1).lower(),
                "logits_fnv1a64": match.group(2).lower(),
            }
    if output_hashes is None:
        raise RuntimeError("simulator output digest is missing")
    if (
        output_hashes["encoder_fnv1a64"]
        != str(manifest["probe_fnv1a64"]).lower()
        or output_hashes["logits_fnv1a64"]
        != str(manifest["logits_fnv1a64"]).lower()
    ):
        raise RuntimeError("simulator output digest does not match fixture")
    if result.get("cycles", 0) <= 0:
        raise RuntimeError("simulator did not report a positive cycle count")
    if profile.name == "finite_l1":
        addresses = counters["finite_l1_addresses"]
        if (
            addresses.get("l1_bytes") != profile.l1_bytes
            or addresses.get("allocation_end", profile.l1_bytes + 1)
            > profile.l1_bytes
            or addresses.get("max_l1_word", profile.l1_bytes) + 8
            > addresses.get("allocation_end", 0)
            or addresses.get("system_base", -1)
            > addresses.get("observed_min", -2)
            or addresses.get("observed_max", profile.system_memory_bytes)
            > addresses.get("system_limit", -1)
            or addresses.get("observed_max", profile.system_memory_bytes)
            >= profile.system_memory_bytes
            or addresses.get("dma_commands")
            != profile.dma_command_count
            or addresses.get("dma_read_bursts", 0) <= 0
        ):
            raise RuntimeError(
                "finite-L1 simulator address or DMA checks are invalid"
            )

    window = counters["window"]
    engines = counters["engines"]
    l1 = counters["l1"]
    dma = counters["dma"]
    complex_states = counters["complex"]
    matrix = counters["matrix"]
    pe_array = counters["pe_array"]
    outer = counters["outer"]
    epilogue = counters["epilogue"]
    cycles = window["cycles"]
    if pe_array["e2e_cycles"] != cycles:
        raise RuntimeError("PE array profile window does not match E2E window")
    if (
        pe_array["compute_cycles"] > pe_array["task_cycles"]
        or pe_array["task_cycles"] > cycles
        or pe_array["active_pe_slots"]
        > pe_array["available_pe_slots"]
        or pe_array["dispatches"]
        > int(manifest["matrix_operations"])
    ):
        raise RuntimeError("PE array counters are inconsistent")
    for engine_name in ("dma", "matrix", "vector", "complex"):
        expected_dispatches = int(
            manifest[f"{engine_name}_operations"]
        )
        observed_dispatches = engines[f"dispatch_{engine_name}"]
        if observed_dispatches != expected_dispatches:
            raise RuntimeError(
                f"{engine_name} dispatch count does not match the fixture"
            )
    for engine_name in ("dma", "matrix", "vector", "complex"):
        if engines[engine_name] > cycles:
            raise RuntimeError(
                f"{engine_name} active cycles exceed the profile window"
            )
        if l1[f"{engine_name}_wait"] > l1[f"{engine_name}_req"]:
            raise RuntimeError(
                f"{engine_name} L1 wait cycles exceed request cycles"
            )
    if (
        window["any_engine"] > cycles
        or window["engine_overlap"] > window["any_engine"]
        or window["pending_without_engine"] > cycles
        or window["no_pending_task"] > cycles
    ):
        raise RuntimeError("performance window counters are inconsistent")
    scheduled_work_cycles = (
        window["any_engine"] + window["pending_without_engine"]
    )
    if (
        scheduled_work_cycles + window["no_pending_task"]
        != cycles
    ):
        raise RuntimeError(
            "performance cycle classes do not cover the profile window"
        )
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
    outer_operand_read_cycles = outer["load"]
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
        for name in ("start_tile", "load_drain", "next_tile", "done")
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
    outer_shared_mac_slots = outer["mac"] * 64
    outer_shared_mac_utilization = safe_ratio(
        estimated_macs, outer_shared_mac_slots
    )
    direct_array_mac_slots = pe_array["available_pe_slots"] * 4
    direct_array_mac_slot_utilization = safe_ratio(
        estimated_macs, direct_array_mac_slots
    )
    if profile.name == "tvm_large_matrix":
        if pe_array["dispatches"] != int(manifest["matrix_operations"]):
            raise RuntimeError(
                "TVM large MatMul did not dispatch every Matrix command "
                "to the Direct Matrix Array"
            )
        if matrix_l1_waits != 0:
            raise RuntimeError(
                "TVM large MatMul stalled on Matrix L1 arbitration"
            )
        if direct_array_mac_slot_utilization < 0.95:
            raise RuntimeError(
                "TVM large MatMul uses less than 95% of Direct Array MAC "
                "slots while issuing arithmetic work"
            )
        direct_compute_fraction = safe_ratio(
            pe_array["compute_cycles"], pe_array["task_cycles"]
        )
        if direct_compute_fraction < 0.90:
            raise RuntimeError(
                "TVM large MatMul keeps the Direct Array computing for less "
                "than 90% of its Matrix-task window"
            )
        if scalar_cycles != 0 or pe_array["compute_cycles"] == 0:
            raise RuntimeError(
                "TVM large MatMul unexpectedly used the Scalar Matrix path"
            )

    return {
        "format_version": 1,
        "fixture": {
            "profile": profile.name,
            "parameters": int(manifest["parameters"]),
            "tokens": int(manifest["tokens"]),
            "width": int(manifest["width"]),
            "heads": int(manifest["heads"]),
            "head_width": int(manifest["head_width"]),
            "ffn_width": int(manifest["ffn_width"]),
            "estimated_macs": int(manifest["estimated_macs"]),
            "command_count": int(manifest["command_count"]),
            "batch_count": int(manifest["batch_count"]),
            "weight_bytes": int(manifest["weight_bytes"]),
            "input_bytes": int(manifest["input_bytes"]),
            "probe_bytes": int(manifest["probe_bytes"]),
            "logits_bytes": int(manifest["logits_bytes"]),
            "commands_fnv1a64": str(
                manifest["commands_fnv1a64"]
            ),
            "weights_fnv1a64": str(manifest["weights_fnv1a64"]),
            "input_fnv1a64": str(manifest["input_fnv1a64"]),
            "operation_counts": {
                "dma": int(manifest["dma_operations"]),
                "matrix": int(manifest["matrix_operations"]),
                "vector": int(manifest["vector_operations"]),
                "complex": int(manifest["complex_operations"]),
                "control": int(manifest["control_operations"]),
            },
            "adjacent_matrix_pairs": int(
                manifest["adjacent_matrix_pairs"]
            ),
            "longest_matrix_run": int(
                manifest["longest_matrix_run"]
            ),
        },
        "outputs": output_hashes,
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
            "engine_active_while_task_scheduled": safe_ratio(
                window["any_engine"], scheduled_work_cycles
            ),
            "scheduled_task_without_active_engine": safe_ratio(
                window["pending_without_engine"],
                scheduled_work_cycles,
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
            "pe_compute_of_complete_e2e": safe_ratio(
                pe_array["compute_cycles"], cycles
            ),
            "pe_active_slots_of_complete_e2e_capacity": safe_ratio(
                pe_array["active_pe_slots"], cycles * 256
            ),
            "pe_compute_of_direct_matrix_task": safe_ratio(
                pe_array["compute_cycles"], pe_array["task_cycles"]
            ),
            "pe_spatial_utilization_while_computing": safe_ratio(
                pe_array["active_pe_slots"],
                pe_array["available_pe_slots"],
            ),
            "direct_array_mac_slot_utilization_while_issuing": (
                direct_array_mac_slot_utilization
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
            "outer_shared_mac_slot_utilization_while_issuing": (
                outer_shared_mac_utilization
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
            "scheduled_work": scheduled_work_cycles,
            "no_pending_task_cycles": window["no_pending_task"],
            "scalar_address": scalar_address_cycles,
            "scalar_operand_read": operand_read_cycles,
            "scalar_multiply_accumulate": scalar_mac_cycles,
            "scalar_epilogue": scalar_epilogue_cycles,
            "outer_operand_read": outer_operand_read_cycles,
            "outer_multiply_accumulate": outer["mac"],
            "outer_shared_mac_product_slots": outer_shared_mac_slots,
            "outer_epilogue": outer["epilogue"],
            "outer_c_access": outer_c_access_cycles,
            "outer_control": outer_control_cycles,
            "pe_array_task": pe_array["task_cycles"],
            "pe_array_compute": pe_array["compute_cycles"],
            "pe_array_active_slots": pe_array["active_pe_slots"],
            "pe_array_available_slots": pe_array[
                "available_pe_slots"
            ],
            "pe_array_available_mac_slots": direct_array_mac_slots,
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
            "estimated_macs_per_scheduled_work_cycle": safe_ratio(
                estimated_macs, scheduled_work_cycles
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
    dpi_reference_only: bool,
    vcs_lxc: bool,
    vcs_lxc_name: str,
    vcs_lxc_user: str,
) -> None:
    simulator_arguments = [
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
        f"+WORK_BYTES={manifest['work_region_bytes']}",
        f"+OUTPUT_BASE={manifest['output_base']}",
        f"+OUTPUT_REGION_BYTES={manifest['output_region_bytes']}",
        f"+KV_BASE={manifest['kv_base']}",
        f"+KV_BYTES={manifest['kv_region_bytes']}",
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
        f"+DMA_COMMAND_COUNT={manifest['dma_command_count']}",
        f"+L1_ALLOCATION_END={manifest['l1_allocation_end']}",
    ]
    if dpi_reference_only:
        simulator_arguments.append("+TVM_DPI_REFERENCE_ONLY")
    if vcs_lxc:
        simulator_arguments[1:1] = ["+vcs+lic+wait", "+vcs+initreg+0"]
        arguments = [
            "sudo",
            "lxc-attach",
            "-n",
            vcs_lxc_name,
            "--clear-env",
            "--",
            "/usr/sbin/runuser",
            "-u",
            vcs_lxc_user,
            "--",
            *simulator_arguments,
        ]
    else:
        arguments = simulator_arguments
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
    if dpi_reference_only:
        marker = "TB_TVM_DPI_REFERENCE_PREFLIGHT_PASS checked_outputs=8"
        if marker not in output_lines:
            raise RuntimeError("simulator did not run the TVM DPI preflight")
        return
    if perf_report is not None:
        report = build_performance_report(
            output_lines, profile, manifest
        )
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
            "shared_mac_slots="
            f"{ratios['outer_shared_mac_slot_utilization_while_issuing']:.6f} "
            "mac_per_cycle="
            f"{throughput['estimated_macs_per_profile_cycle']:.6f} "
            f"report={perf_report}",
            flush=True,
        )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    fixture_dir = args.fixture_dir.resolve()
    profile = PROFILES[args.profile]
    if args.dpi_reference_only and profile.name != "tvm_large_matrix":
        raise RuntimeError(
            "--dpi-reference-only is available only for tvm_large_matrix"
        )
    if args.dpi_reference_only and args.perf_report is not None:
        raise RuntimeError(
            "--dpi-reference-only cannot write a performance report"
        )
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
            args.run,
            manifest,
            paths,
            args.perf_report,
            profile,
            args.dpi_reference_only,
            args.vcs_lxc,
            args.vcs_lxc_name,
            args.vcs_lxc_user,
        )
    elif args.perf_report is not None:
        raise RuntimeError("--perf-report requires --run")
    elif args.dpi_reference_only:
        raise RuntimeError("--dpi-reference-only requires --run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
