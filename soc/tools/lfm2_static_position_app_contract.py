#!/usr/bin/env python3
"""Check the bounded LFM2 position package used by the bare-metal app.

The app is deliberately stricter than the generic position packager.  Its
one-time runner initialization clears the ShortConv L1 state, so a stream must
begin at position zero and use one complete contiguous prefix.  This checker
also makes the generated selector, runner header, shared DDR layout, and
package manifest one build-time contract before the RV64 image is linked.

It validates metadata and generated C only.  Boot/DPI code remains responsible
for mapping the immutable DDR payload and command bank at the physical
addresses in the manifest; this tool never copies model tensors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


PACKAGE_FORMAT = "lfm2_static_decode_position_package_v1"
LAYOUT_FORMAT = "lfm2_soc_ddr_layout_v1"
CMD128_BYTES = 16


class ContractError(ValueError):
    """Raised when independently generated deployment inputs disagree."""


def _mapping(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{location} must be an object")
    return value


def _integer(value: Any, location: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ContractError(f"{location} must be an integer >= {minimum}")
    return value


def _boolean(value: Any, location: str) -> bool:
    if not isinstance(value, bool):
        raise ContractError(f"{location} must be a boolean")
    return value


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ContractError(f"cannot read {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise ContractError(f"cannot parse {path}: {error}") from error
    return _mapping(document, str(path))


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="ascii")
    except OSError as error:
        raise ContractError(f"cannot read {path}: {error}") from error
    except UnicodeDecodeError as error:
        raise ContractError(f"{path} is not generated ASCII C: {error}") from error


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as source:
            while True:
                block = source.read(1 << 20)
                if not block:
                    break
                digest.update(block)
    except OSError as error:
        raise ContractError(f"cannot hash {path}: {error}") from error
    return digest.hexdigest()


def _macro_uint(text: str, name: str, bits: int) -> int:
    match = re.search(
        rf"^#define[ \t]+{re.escape(name)}[ \t]+UINT{bits}_C\((\d+)\)[ \t]*$",
        text,
        flags=re.MULTILINE,
    )
    if match is None:
        raise ContractError(f"generated header is missing {name}")
    return int(match.group(1), 10)


def _macro_literal(text: str, name: str) -> int:
    match = re.search(
        rf"^#define[ \t]+{re.escape(name)}[ \t]+(\d+)[ \t]*$",
        text,
        flags=re.MULTILINE,
    )
    if match is None:
        raise ContractError(f"runner header is missing {name}")
    return int(match.group(1), 10)


def _expect_equal(actual: int, expected: int, description: str) -> None:
    if actual != expected:
        raise ContractError(f"{description} is {actual}, expected {expected}")


def _validate_manifest(
    manifest: Mapping[str, Any], layout: Mapping[str, Any], manifest_path: Path
) -> tuple[list[Mapping[str, Any]], int, int, int, int, Mapping[str, Any]]:
    if manifest.get("format") != PACKAGE_FORMAT:
        raise ContractError(f"manifest.format must be {PACKAGE_FORMAT}")
    bounds = _mapping(manifest.get("bounded_position_range"), "manifest.bounds")
    first = _integer(bounds.get("first"), "manifest.bounds.first")
    last = _integer(bounds.get("last"), "manifest.bounds.last")
    count = _integer(bounds.get("count"), "manifest.bounds.count", minimum=1)
    if first != 0:
        raise ContractError(
            "bare-metal stream requires manifest.bounds.first == 0 because "
            "runner initialization resets the persistent ShortConv state"
        )
    if last != first + count - 1:
        raise ContractError("manifest bounds are not contiguous")
    if bounds.get("selection") != "position_exact_static_cmd128":
        raise ContractError("manifest bounds must select exact static cmd128 programs")

    variants_value = manifest.get("variants")
    if not isinstance(variants_value, list) or len(variants_value) != count:
        raise ContractError("manifest variants do not match manifest.bounds.count")
    variants = [_mapping(item, f"manifest.variants[{index}]")
                for index, item in enumerate(variants_value)]

    ddr = _mapping(manifest.get("ddr"), "manifest.ddr")
    base = _integer(ddr.get("physical_base"), "manifest.ddr.physical_base")
    extended_limit = _integer(
        ddr.get("extended_m_axi_limit"), "manifest.ddr.extended_m_axi_limit"
    )
    if base & 7 or extended_limit & 7 or base > extended_limit:
        raise ContractError("manifest M_AXI aperture must be ordered and 8-byte aligned")
    shared_layout = _mapping(ddr.get("shared_layout"), "manifest.ddr.shared_layout")
    shared_limit = _integer(
        shared_layout.get("shared_m_axi_limit"),
        "manifest.ddr.shared_layout.shared_m_axi_limit",
    )

    if layout.get("format") != LAYOUT_FORMAT:
        raise ContractError(f"layout.format must be {LAYOUT_FORMAT}")
    layout_m_axi = _mapping(layout.get("m_axi"), "layout.m_axi")
    _expect_equal(
        _integer(layout_m_axi.get("base"), "layout.m_axi.base"),
        base,
        "shared layout M_AXI base",
    )
    layout_limit = _integer(layout_m_axi.get("limit"), "layout.m_axi.limit")
    _expect_equal(layout_limit, shared_limit, "shared layout M_AXI limit")
    if layout_limit > extended_limit:
        raise ContractError("shared layout M_AXI limit exceeds package extension")
    if _integer(layout.get("maximum_new_tokens"), "layout.maximum_new_tokens") != 1:
        raise ContractError(
            "the underlying fixed-position runner layout must retain maximum_new_tokens=1"
        )

    command_bank = _mapping(manifest.get("command_bank"), "manifest.command_bank")
    bank_address = _integer(
        command_bank.get("physical_address"), "manifest.command_bank.physical_address"
    )
    bank_bytes = _integer(command_bank.get("bytes"), "manifest.command_bank.bytes", minimum=1)
    bank_file = command_bank.get("file")
    if not isinstance(bank_file, str) or not bank_file:
        raise ContractError("manifest.command_bank.file must be a non-empty string")
    bank_path = (manifest_path.parent / bank_file).resolve()
    try:
        bank_size = bank_path.stat().st_size
    except OSError as error:
        raise ContractError(f"cannot stat manifest command bank {bank_path}: {error}") from error
    _expect_equal(bank_size, bank_bytes, "manifest command-bank file size")
    expected_bank_sha = command_bank.get("sha256")
    if not isinstance(expected_bank_sha, str) or len(expected_bank_sha) != 64:
        raise ContractError("manifest.command_bank.sha256 must be a SHA-256 string")
    if _sha256(bank_path) != expected_bank_sha:
        raise ContractError("manifest command-bank SHA-256 differs from the package")
    if bank_address & (CMD128_BYTES - 1) or bank_bytes & (CMD128_BYTES - 1):
        raise ContractError("command bank must be cmd128 aligned")
    if bank_address < base or bank_address + bank_bytes - 1 > extended_limit:
        raise ContractError("command bank falls outside the extended M_AXI aperture")

    next_offset = 0
    for index, variant in enumerate(variants):
        position = _integer(variant.get("position"), f"manifest.variants[{index}].position")
        _expect_equal(position, first + index, f"manifest variant {index} position")
        _expect_equal(
            _integer(variant.get("valid_tokens"), f"manifest.variants[{index}].valid_tokens"),
            position + 1,
            f"manifest variant {index} valid_tokens",
        )
        command_count = _integer(
            variant.get("command_count"), f"manifest.variants[{index}].command_count", minimum=1
        )
        command_bytes = _integer(
            variant.get("command_bytes"), f"manifest.variants[{index}].command_bytes", minimum=CMD128_BYTES
        )
        _expect_equal(
            command_bytes, command_count * CMD128_BYTES,
            f"manifest variant {index} command byte count",
        )
        offset = _integer(
            variant.get("storage_offset"), f"manifest.variants[{index}].storage_offset"
        )
        _expect_equal(offset, next_offset, f"manifest variant {index} command-bank offset")
        _expect_equal(
            _integer(
                variant.get("program_physical_address"),
                f"manifest.variants[{index}].program_physical_address",
            ),
            bank_address + offset,
            f"manifest variant {index} program address",
        )
        next_offset += command_bytes
    if next_offset > bank_bytes:
        raise ContractError("manifest command variants exceed the contiguous command bank")

    runtime = _mapping(manifest.get("runtime"), "manifest.runtime")
    required_order = runtime.get("required_init_order")
    if not isinstance(required_order, list):
        raise ContractError("manifest.runtime.required_init_order must be an array")
    expected_order = [
        "extend_m_axi_limit_before_soc_runner_init",
        "soc_runner_init_runs_npu_state_init_once",
        "select_exact_position_and_launch",
    ]
    if required_order != expected_order:
        raise ContractError("manifest runtime initialization order differs from the app contract")
    _expect_equal(
        _integer(runtime.get("cpu_scalar_bytes_per_token"), "manifest.runtime.cpu_scalar_bytes_per_token"),
        8,
        "manifest CPU scalar bytes per token",
    )
    _expect_equal(
        _integer(
            runtime.get("cpu_large_tensor_copy_bytes_per_token"),
            "manifest.runtime.cpu_large_tensor_copy_bytes_per_token",
        ),
        0,
        "manifest CPU large-copy bytes per token",
    )
    if _boolean(runtime.get("cpu_float_math"), "manifest.runtime.cpu_float_math"):
        raise ContractError("manifest must not require CPU floating-point math")
    return variants, first, last, base, extended_limit, runtime


def _validate_generated_c(
    selector_header: str,
    selector_source: str,
    runner_header: str,
    variants: Sequence[Mapping[str, Any]],
    first: int,
    last: int,
    extended_limit: int,
    runtime: Mapping[str, Any],
) -> None:
    _expect_equal(
        _macro_uint(selector_header, "LFM2_350M_STATIC_POSITION_FIRST", 32),
        first,
        "selector first position",
    )
    _expect_equal(
        _macro_uint(selector_header, "LFM2_350M_STATIC_POSITION_LAST", 32),
        last,
        "selector last position",
    )
    _expect_equal(
        _macro_uint(selector_header, "LFM2_350M_STATIC_POSITION_VARIANT_COUNT", 32),
        len(variants),
        "selector position count",
    )
    _expect_equal(
        _macro_uint(selector_header, "LFM2_350M_STATIC_POSITION_M_AXI_LIMIT", 64),
        extended_limit,
        "selector M_AXI limit",
    )
    for selector_name, runner_name, runtime_name in (
        (
            "LFM2_350M_STATIC_POSITION_INPUT_L1_ADDRESS",
            "LFM2_350M_DECODE_SOC_INPUT_TOKEN_L1_ADDRESS",
            "input_token_l1_address",
        ),
        (
            "LFM2_350M_STATIC_POSITION_OUTPUT_L1_ADDRESS",
            "LFM2_350M_DECODE_SOC_OUTPUT_TOKEN_L1_ADDRESS",
            "output_token_l1_address",
        ),
    ):
        value = _integer(runtime.get(runtime_name), f"manifest.runtime.{runtime_name}")
        _expect_equal(_macro_uint(selector_header, selector_name, 32), value, selector_name)
        _expect_equal(
            _macro_uint(runner_header, runner_name, 32),
            value,
            f"runner {selector_name}",
        )
    if _macro_literal(runner_header, "LFM2_350M_DECODE_SOC_FIXED_POSITION") != 1:
        raise ContractError("runner must remain a fixed-position command runner")

    expected_records = [
        (
            _integer(variant.get("position"), "manifest variant.position"),
            _integer(variant.get("command_count"), "manifest variant.command_count"),
            _integer(
                variant.get("program_physical_address"),
                "manifest variant.program_physical_address",
            ),
        )
        for variant in variants
    ]
    actual_records = [
        tuple(int(value, 10) for value in match)
        for match in re.findall(
            r"\{UINT32_C\((\d+)\), UINT32_C\((\d+)\), UINT64_C\((\d+)\)\},",
            selector_source,
        )
    ]
    if actual_records != expected_records:
        raise ContractError("selector program table differs from the package manifest")
    for required in (
        "l1_state_initialized",
        "npu_drv_l1_write64",
        "npu_drv_program_launch",
        "npu_drv_l1_read64",
    ):
        if required not in selector_source:
            raise ContractError(f"selector source is missing required operation {required}")


def validate(
    manifest_path: Path,
    selector_header_path: Path,
    selector_source_path: Path,
    layout_path: Path,
    runner_header_path: Path,
) -> tuple[int, int]:
    manifest = _read_json(manifest_path)
    layout = _read_json(layout_path)
    variants, first, last, _base, extended_limit, runtime = _validate_manifest(
        manifest, layout, manifest_path
    )
    _validate_generated_c(
        _read_text(selector_header_path),
        _read_text(selector_source_path),
        _read_text(runner_header_path),
        variants,
        first,
        last,
        extended_limit,
        runtime,
    )
    return first, last


def _parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--selector-header", required=True, type=Path)
    parser.add_argument("--selector-source", required=True, type=Path)
    parser.add_argument("--layout", required=True, type=Path)
    parser.add_argument("--runner-header", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    try:
        first, last = validate(
            arguments.manifest,
            arguments.selector_header,
            arguments.selector_source,
            arguments.layout,
            arguments.runner_header,
        )
    except ContractError as error:
        print(f"lfm2_static_position_app_contract: {error}", file=sys.stderr)
        return 2
    print(f"LFM2_STATIC_POSITION_APP_CONTRACT_PASS positions={first}..{last}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
