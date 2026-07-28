#!/usr/bin/env python3
"""Validate and optionally run the large Transformer RTL fixture."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any, Sequence


EXPECTED_COMMANDS = 1003
EXPECTED_BATCHES = 126
EXPECTED_WEIGHT_BYTES = 230_976
EXPECTED_INPUT_BYTES = 256
EXPECTED_PROBE_BYTES = 256
EXPECTED_LOGITS_BYTES = 64
EXPECTED_L1_BYTES = 1 << 20
EXPECTED_SYSTEM_MEMORY_BYTES = 2 << 20


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture-dir", required=True, type=Path)
    parser.add_argument("--run", type=Path)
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
) -> tuple[dict[str, Any], dict[str, Path]]:
    manifest_path = fixture_dir / "manifest.json"
    manifest = load_manifest(manifest_path)
    required_values = {
        "format_version": 1,
        "command_bits": 128,
        "command_count": EXPECTED_COMMANDS,
        "batch_count": EXPECTED_BATCHES,
        "weight_bytes": EXPECTED_WEIGHT_BYTES,
        "l1_bytes": EXPECTED_L1_BYTES,
        "system_memory_bytes": EXPECTED_SYSTEM_MEMORY_BYTES,
        "input_bytes": EXPECTED_INPUT_BYTES,
        "probe_bytes": EXPECTED_PROBE_BYTES,
        "logits_bytes": EXPECTED_LOGITS_BYTES,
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
    if len(commands) != EXPECTED_COMMANDS:
        raise RuntimeError("command file count is incorrect")
    if len(batches) != EXPECTED_BATCHES:
        raise RuntimeError("batch file count is incorrect")
    if len(weights) != EXPECTED_WEIGHT_BYTES:
        raise RuntimeError("weight file count is incorrect")
    if len(inputs) != EXPECTED_INPUT_BYTES:
        raise RuntimeError("input file count is incorrect")
    if len(probe) != EXPECTED_PROBE_BYTES:
        raise RuntimeError("encoder output file count is incorrect")
    if len(logits) != EXPECTED_LOGITS_BYTES:
        raise RuntimeError("logits file count is incorrect")
    if any(size < 1 or size > 8 for size in batches):
        raise RuntimeError("each command batch must contain 1..8 commands")
    if sum(batches) != EXPECTED_COMMANDS:
        raise RuntimeError("batch sizes do not cover every command")

    command_ids = [(command >> 112) & 0x3FF for command in commands]
    if sorted(command_ids) != list(range(EXPECTED_COMMANDS)):
        raise RuntimeError("command identifiers do not cover 0..1002")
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


def run_simulator(
    binary: Path, manifest: dict[str, Any], paths: dict[str, Path]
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
    subprocess.run(arguments, check=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    fixture_dir = args.fixture_dir.resolve()
    manifest, paths = validate_fixture(fixture_dir)
    print(
        "large_rtl_fixture "
        f"commands={manifest['command_count']} "
        f"batches={manifest['batch_count']} "
        f"weights={manifest['weight_bytes']} "
        f"input={manifest['input_bytes']} "
        f"encoder={manifest['probe_bytes']} "
        f"logits={manifest['logits_bytes']}",
        flush=True,
    )
    if args.run is not None:
        run_simulator(args.run, manifest, paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
