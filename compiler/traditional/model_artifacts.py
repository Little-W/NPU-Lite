#!/usr/bin/env python3
"""Artifact, C-package, manifest, JSON I/O, and CLI support for model compile.

This module deliberately depends only on the assembler and on values supplied
by the high-level compiler.  Keeping graph analysis and operator lowering out
of this file avoids an import cycle while preserving ``npu_model_compiler`` as
the public entry point.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import npu_assembler


MAX_MODEL_RANK = 5


def _artifact_integer(value: Any, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{location} must be an integer")
    return value


def _check_relocatable_region(
    selector: Any,
    offset: Any,
    size: Any,
    location: str,
) -> None:
    parsed_selector = _artifact_integer(
        selector, f"{location}.base_select"
    )
    parsed_offset = _artifact_integer(
        offset, f"{location}.region_offset"
    )
    parsed_size = _artifact_integer(size, f"{location}.bytes")
    if parsed_selector < 1 or parsed_selector > 5:
        raise ValueError(
            f"{location}.base_select must be in 1..5 for a relocatable "
            "model object"
        )
    if parsed_offset < 0 or parsed_offset >= 1 << 24:
        raise ValueError(
            f"{location}.region_offset must fit 24 bits"
        )
    if parsed_size < 0:
        raise ValueError(f"{location}.bytes must be nonnegative")
    if parsed_size > (1 << 24) - parsed_offset:
        raise ValueError(
            f"{location} exceeds the selected region's 24-bit offset "
            "range"
        )


def validate_model_global_addresses(result: Any) -> None:
    runtime = result.runtime
    bits = _artifact_integer(
        runtime.get("axi_addr_bits"), "runtime.axi_addr_bits"
    )
    if bits != npu_assembler.AXI_ADDR_BITS:
        raise ValueError(
            "runtime.axi_addr_bits must equal "
            f"{npu_assembler.AXI_ADDR_BITS}"
        )
    capacity = _artifact_integer(
        runtime.get("ddr_region_capacity_bytes"),
        "runtime.ddr_region_capacity_bytes",
    )
    if capacity <= 0 or capacity > 1 << 24:
        raise ValueError(
            "runtime.ddr_region_capacity_bytes must be in 1..2^24"
        )
    regions = runtime.get("ddr_regions")
    if not isinstance(regions, dict):
        raise ValueError("runtime.ddr_regions must be an object")
    expected_regions = {
        name: selector
        for name, selector in npu_assembler.GADDR_BASE_CODES.items()
        if selector != 0
    }
    if set(regions) != set(expected_regions):
        raise ValueError(
            "runtime.ddr_regions must contain input, weight, work, "
            "output, and kv"
        )
    for name, selector in expected_regions.items():
        region = regions[name]
        if not isinstance(region, dict):
            raise ValueError(f"runtime.ddr_regions.{name} must be an object")
        observed_selector = _artifact_integer(
            region.get("selector"),
            f"runtime.ddr_regions.{name}.selector",
        )
        observed_bytes = _artifact_integer(
            region.get("bytes"),
            f"runtime.ddr_regions.{name}.bytes",
        )
        if observed_selector != selector:
            raise ValueError(
                f"runtime.ddr_regions.{name}.selector must be {selector}"
            )
        if observed_bytes < 0 or observed_bytes > capacity:
            raise ValueError(
                f"runtime.ddr_regions.{name}.bytes exceeds the configured "
                "region capacity"
            )

    _check_relocatable_region(
        runtime["constant_base_select"],
        runtime["constant_region_offset"],
        runtime["constant_bytes"],
        "runtime.constants",
    )
    for group_name in ("inputs", "outputs"):
        for index, binding in enumerate(runtime[group_name]):
            _check_relocatable_region(
                binding["base_select"],
                binding["region_offset"],
                binding["bytes"],
                f"runtime.{group_name}[{index}]",
            )
    for index, entry in enumerate(runtime.get("memory_plan", [])):
        if entry.get("region_offset") is None:
            continue
        _check_relocatable_region(
            entry["base_select"],
            entry["region_offset"],
            entry["bytes"],
            f"runtime.memory_plan[{index}]",
        )


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def canonical_json(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def c_identifier(value: str) -> str:
    result = "".join(
        character if character.isalnum() else "_" for character in value
    )
    if not result or result[0].isdigit():
        result = f"model_{result}"
    return result


def c_package_stem(value: str) -> str:
    """Return a readable C package name without a repeated model suffix."""

    return value if value.lower().endswith("_model") else f"{value}_model"


def c_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=True)


def c_byte_array(content: bytes, name: str) -> str:
    return npu_assembler.c_array(content, name)


def _storage_count(logical_count: int) -> int:
    """Return a standard-C array extent for a possibly empty logical array."""

    return max(1, logical_count)


def _byte_initializer(content: bytes, *, indent: str = "    ") -> str:
    if not content:
        return f"{indent}0x00,"
    rows: list[str] = []
    for start in range(0, len(content), 12):
        values = ", ".join(
            f"0x{value:02x}" for value in content[start : start + 12]
        )
        rows.append(f"{indent}{values},")
    return "\n".join(rows)


def _command_rows(content: bytes) -> str:
    if len(content) % 16 != 0:
        raise ValueError(
            "The instruction image size must be an integer multiple of 16 bytes"
        )
    if not content:
        return "    {UINT64_C(0), UINT64_C(0)},"
    rows: list[str] = []
    for offset in range(0, len(content), 16):
        low, high = struct.unpack_from("<QQ", content, offset)
        rows.append(
            "    {"
            f"UINT64_C(0x{low:016x}), UINT64_C(0x{high:016x})"
            "},"
        )
    return "\n".join(rows)


def _binding_rows(
    values: Sequence[Mapping[str, Any]],
    *,
    max_rank: int,
    upper: str,
) -> str:
    if not values:
        return "    {0},"
    rows: list[str] = []
    for value in values:
        value_shape = list(value["shape"])
        if len(value_shape) > max_rank:
            raise ValueError(
                f"tensor {value['name']!r} rank {len(value_shape)} "
                f"exceeds generated C rank limit {max_rank}"
            )
        shape = value_shape + [0] * (max_rank - len(value_shape))
        selector = int(value["base_select"])
        selector_name = next(
            name
            for name, code in npu_assembler.GADDR_BASE_CODES.items()
            if code == selector
        )
        offset = int(value["region_offset"])
        l1_addr = value.get("l1_addr")
        l1_value = 0 if l1_addr is None else int(l1_addr)
        rows.append(
            "    {"
            + f"{c_string(str(value['name']))}, "
            + f"{selector}u, "
            + f"UINT32_C(0x{offset:x}), "
            + f"{upper}_{selector_name.upper()}_BASE + "
            + f"UINT64_C(0x{offset:x}), "
            + f"UINT64_C(0x{l1_value:x}), "
            + f"{int(value['bytes'])}u, "
            + f"{npu_assembler.DTYPE_CODES[str(value['dtype'])]}u, "
            + f"{len(value_shape)}u, "
            + "{"
            + ", ".join(f"{int(item)}u" for item in shape)
            + "}},"
        )
    return "\n".join(rows)


def _operation_rows(values: Sequence[Mapping[str, Any]]) -> str:
    if not values:
        return "    {0},"
    return "\n".join(
        "    {"
        + f"{c_string(str(item['name']))}, "
        + f"{c_string(str(item['high_level_node']))}, "
        + f"{c_string(str(item['engine']))}, "
        + f"{c_string(str(item['opcode']))}, "
        + f"{int(item['command_id'])}u"
        + "},"
        for item in values
    )


def _batch_metadata(
    batches: Sequence[Sequence[int]],
    execution: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[tuple[int, int, int, int, int]], list[int]]:
    rows: list[tuple[int, int, int, int, int]] = []
    command_ids: list[int] = []
    if execution is not None and len(execution) != len(batches):
        raise ValueError("batch execution metadata length mismatch")
    for index, batch in enumerate(batches):
        offset = len(command_ids)
        command_ids.extend(int(value) for value in batch)
        metadata = {} if execution is None else execution[index]
        rows.append(
            (
                offset,
                len(batch),
                int(bool(metadata.get("host_sync_before", index != 0))),
                int(bool(metadata.get("host_sync_after", True))),
                int(bool(metadata.get("contains_event_rearm", False))),
            )
        )
    return rows, command_ids


def _region_layout(
    result: Any,
) -> tuple[list[tuple[str, int, int]], dict[str, int], int]:
    regions = result.runtime["ddr_regions"]
    ordered = [
        (name, selector, int(regions[name]["bytes"]))
        for name, selector in sorted(
            (
                (name, selector)
                for name, selector in npu_assembler.GADDR_BASE_CODES.items()
                if selector != 0
            ),
            key=lambda item: item[1],
        )
    ]
    offsets: dict[str, int] = {}
    cursor = 0
    for name, _selector, size in ordered:
        cursor = (cursor + 255) & ~255
        offsets[name] = cursor
        cursor += max(8, (size + 7) & ~7)
    total_bytes = max(8, (cursor + 7) & ~7)
    return ordered, offsets, total_bytes


def build_model_c_header(
    stem: str,
    result: Any,
    *,
    max_rank: int = MAX_MODEL_RANK,
    embed_weights: bool = True,
) -> bytes:
    validate_model_global_addresses(result)
    package_stem = c_package_stem(stem)
    symbol = c_identifier(package_stem)
    upper = symbol.upper()
    guard = f"NPU_COMPILED_MODEL_{upper}_H"
    inputs = result.runtime["inputs"]
    outputs = result.runtime["outputs"]
    operations = result.runtime["operations"]
    batches = result.runtime["batches"]
    batch_execution = result.runtime["batch_execution"]
    command_count = len(result.command_image) // 16
    weight_bytes = len(result.constant_image)
    regions, default_region_offsets, default_total_bytes = _region_layout(
        result
    )
    _batch_rows, batch_ids = _batch_metadata(batches, batch_execution)
    memory_macros = (
        f"#ifdef {upper}_MEMORY_CONFIG_HEADER\n"
        f"#include {upper}_MEMORY_CONFIG_HEADER\n"
        "#endif\n\n"
        f"#ifndef {upper}_SYSTEM_MEMORY_BASE\n"
        f"#define {upper}_SYSTEM_MEMORY_BASE UINT64_C(0)\n"
        "#endif\n"
    )
    for name, selector, region_bytes in regions:
        name_upper = name.upper()
        memory_macros += (
            f"#define {upper}_{name_upper}_BASE_SELECT {selector}u\n"
            f"#define {upper}_{name_upper}_REGION_BYTES "
            f"{region_bytes}u\n"
            f"#ifndef {upper}_{name_upper}_BASE\n"
            f"#define {upper}_{name_upper}_BASE "
            f"({upper}_SYSTEM_MEMORY_BASE + "
            f"UINT64_C(0x{default_region_offsets[name]:x}))\n"
            "#endif\n"
        )
    memory_macros += (
        f"#ifndef {upper}_SYSTEM_MEMORY_BYTES\n"
        f"#define {upper}_SYSTEM_MEMORY_BYTES {default_total_bytes}u\n"
        "#endif\n"
        f"#ifndef {upper}_M_AXI_ADDR_BASE\n"
        f"#define {upper}_M_AXI_ADDR_BASE {upper}_SYSTEM_MEMORY_BASE\n"
        "#endif\n"
        f"#ifndef {upper}_M_AXI_ADDR_LIMIT\n"
        f"#define {upper}_M_AXI_ADDR_LIMIT "
        f"({upper}_SYSTEM_MEMORY_BASE + "
        f"UINT64_C(0x{default_total_bytes - 8:x}))\n"
        "#endif\n\n"
    )
    weight_declaration = (
        f"extern const uint8_t {symbol}_weights"
        f"[{upper}_WEIGHT_STORAGE_BYTES];\n"
        if embed_weights
        else ""
    )
    content = (
        f"#ifndef {guard}\n#define {guard}\n\n"
        "#include <stdint.h>\n\n"
        + memory_macros
        +
        "#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n"
        "typedef struct {\n"
        "    uint64_t low;\n"
        "    uint64_t high;\n"
        f"}} {symbol}_cmd128_t;\n\n"
        "typedef struct {\n"
        "    const char *name;\n"
        "    uint8_t base_select;\n"
        "    uint32_t region_offset;\n"
        "    uint64_t ddr_addr;\n"
        "    uint64_t l1_addr;\n"
        "    uint32_t bytes;\n"
        "    uint8_t dtype;\n"
        "    uint8_t rank;\n"
        f"    uint32_t shape[{max_rank}];\n"
        f"}} {symbol}_binding_t;\n\n"
        "typedef struct {\n"
        "    const char *name;\n"
        "    const char *high_level_node;\n"
        "    const char *engine;\n"
        "    const char *opcode;\n"
        "    uint16_t command_id;\n"
        f"}} {symbol}_operation_t;\n\n"
        "typedef struct {\n"
        "    uint32_t command_id_offset;\n"
        "    uint32_t command_count;\n"
        "    uint8_t host_sync_before;\n"
        "    uint8_t host_sync_after;\n"
        "    uint8_t contains_event_rearm;\n"
        "    uint8_t reserved;\n"
        f"}} {symbol}_command_batch_t;\n\n"
        "typedef struct {\n"
        "    const char *model_name;\n"
        "    const char *command_format;\n"
        "    const "
        f"{symbol}_cmd128_t *commands;\n"
        "    uint32_t command_count;\n"
        "    const uint8_t *weights;\n"
        "    uint32_t weight_bytes;\n"
        "    uint8_t weight_base_select;\n"
        "    uint32_t weight_region_offset;\n"
        "    uint64_t weight_base_l1;\n"
        "    uint64_t gaddr_bases[6];\n"
        "    uint32_t gaddr_region_bytes[6];\n"
        "    uint64_t m_axi_addr_base;\n"
        "    uint64_t m_axi_addr_limit;\n"
        "    uint8_t axi_addr_bits;\n"
        "    uint64_t l1_base;\n"
        "    uint32_t l1_bytes;\n"
        "    uint32_t l1_banks;\n"
        "    uint32_t ddr_bytes;\n"
        "    uint16_t task_entries;\n"
        "    uint8_t mt;\n"
        "    uint8_t kt;\n"
        "    uint8_t nt;\n"
        "    uint8_t base_mul_rows;\n"
        "    uint8_t base_mul_cols;\n"
        "    uint8_t arithmetic_group_rows;\n"
        "    uint8_t arithmetic_group_columns;\n"
        "    uint8_t arithmetic_group_count;\n"
        "    uint16_t outer_pe_count;\n"
        "    uint16_t outer_base_multiplier_count;\n"
        f"    const {symbol}_binding_t *inputs;\n"
        "    uint32_t input_count;\n"
        f"    const {symbol}_binding_t *outputs;\n"
        "    uint32_t output_count;\n"
        f"    const {symbol}_operation_t *operations;\n"
        "    uint32_t operation_count;\n"
        f"    const {symbol}_command_batch_t *command_batches;\n"
        "    uint32_t command_batch_count;\n"
        "    const uint16_t *batch_command_ids;\n"
        "    uint32_t batch_command_id_count;\n"
        f"}} {symbol}_config_t;\n\n"
        f"#define {upper}_COMMAND_BITS 128u\n"
        f"#define {upper}_AXI_ADDR_BITS "
        f"{npu_assembler.AXI_ADDR_BITS}u\n"
        f"#define {upper}_COMMAND_COUNT {command_count}u\n"
        f"#define {upper}_COMMAND_ID_CAPACITY "
        f"{int(result.runtime['command_id_capacity'])}u\n"
        f"#define {upper}_COMMAND_IDS_REUSED_AFTER_HOST_ACK "
        f"{int(bool(result.runtime['command_ids_reused_after_host_ack']))}u\n"
        f"#define {upper}_L1_BASE "
        f"{int(result.runtime['l1_base'])}u\n"
        f"#define {upper}_L1_BYTES "
        f"{int(result.runtime['l1_bytes'])}u\n"
        f"#define {upper}_L1_BANKS "
        f"{int(result.runtime['l1_banks'])}u\n"
        f"#define {upper}_L1_WORD_BYTES "
        f"{int(result.runtime['l1_bank_statistics']['word_bytes'])}u\n"
        f"#define {upper}_L1_WORDS_PER_BANK "
        f"{int(result.runtime['l1_bank_statistics']['words_per_bank'])}u\n"
        f"#define {upper}_L1_COMPILER_SELECTS_BANK "
        f"{int(bool(result.runtime['l1_bank_statistics']['compiler_selects_bank']))}u\n"
        f"#define {upper}_DDR_BYTES "
        f"{int(result.runtime['ddr_bytes'])}u\n"
        f"#define {upper}_L1_ALLOCATION_END "
        f"{int(result.runtime['l1_allocation_end'])}u\n"
        f"#define {upper}_L1_HEADROOM_BYTES "
        f"{int(result.runtime['l1_headroom_bytes'])}u\n"
        f"#define {upper}_TASK_ENTRIES "
        f"{int(result.runtime['task_entries'])}u\n"
        f"#define {upper}_MT {int(result.runtime['mt'])}u\n"
        f"#define {upper}_KT {int(result.runtime['kt'])}u\n"
        f"#define {upper}_NT {int(result.runtime['nt'])}u\n"
        f"#define {upper}_BASE_MUL_ROWS "
        f"{int(result.runtime['base_mul_rows'])}u\n"
        f"#define {upper}_BASE_MUL_COLS "
        f"{int(result.runtime['base_mul_cols'])}u\n"
        f"#define {upper}_ARITHMETIC_GROUP_ROWS "
        f"{int(result.runtime['arithmetic_group_rows'])}u\n"
        f"#define {upper}_ARITHMETIC_GROUP_COLUMNS "
        f"{int(result.runtime['arithmetic_group_columns'])}u\n"
        f"#define {upper}_ARITHMETIC_GROUP_COUNT "
        f"{int(result.runtime['arithmetic_group_count'])}u\n"
        f"#define {upper}_OUTER_PE_COUNT "
        f"{int(result.runtime['outer_pe_count'])}u\n"
        f"#define {upper}_OUTER_BASE_MULTIPLIER_COUNT "
        f"{int(result.runtime['outer_base_multiplier_count'])}u\n"
        f"#define {upper}_COMMAND_STORAGE_COUNT "
        f"{_storage_count(command_count)}u\n"
        f"#define {upper}_WEIGHT_BYTES {weight_bytes}u\n"
        f"#define {upper}_WEIGHTS_EMBEDDED {int(embed_weights)}u\n"
        f"#define {upper}_WEIGHT_STORAGE_BYTES "
        f"{_storage_count(weight_bytes)}u\n"
        f"#define {upper}_WEIGHT_REGION_OFFSET "
        f"UINT32_C(0x{int(result.runtime['constant_region_offset']):x})\n"
        f"#define {upper}_WEIGHT_BASE_DDR "
        f"({upper}_WEIGHT_BASE + {upper}_WEIGHT_REGION_OFFSET)\n"
        f"#define {upper}_WEIGHT_BASE_L1 "
        f"UINT64_C(0x{int(result.runtime['constant_base_l1']):x})\n"
        f"#define {upper}_INPUT_COUNT {len(inputs)}u\n"
        f"#define {upper}_INPUT_STORAGE_COUNT "
        f"{_storage_count(len(inputs))}u\n"
        f"#define {upper}_OUTPUT_COUNT {len(outputs)}u\n"
        f"#define {upper}_OUTPUT_STORAGE_COUNT "
        f"{_storage_count(len(outputs))}u\n"
        f"#define {upper}_OPERATION_COUNT {len(operations)}u\n"
        f"#define {upper}_OPERATION_STORAGE_COUNT "
        f"{_storage_count(len(operations))}u\n"
        f"#define {upper}_COMMAND_BATCH_COUNT {len(batches)}u\n"
        f"#define {upper}_COMMAND_BATCH_STORAGE_COUNT "
        f"{_storage_count(len(batches))}u\n"
        f"#define {upper}_BATCH_COMMAND_ID_COUNT {len(batch_ids)}u\n"
        f"#define {upper}_BATCH_COMMAND_ID_STORAGE_COUNT "
        f"{_storage_count(len(batch_ids))}u\n\n"
        f"extern const {symbol}_cmd128_t {symbol}_commands"
        f"[{upper}_COMMAND_STORAGE_COUNT];\n"
        + weight_declaration
        +
        f"extern const {symbol}_binding_t {symbol}_inputs"
        f"[{upper}_INPUT_STORAGE_COUNT];\n"
        f"extern const {symbol}_binding_t {symbol}_outputs"
        f"[{upper}_OUTPUT_STORAGE_COUNT];\n"
        f"extern const {symbol}_operation_t {symbol}_operations"
        f"[{upper}_OPERATION_STORAGE_COUNT];\n"
        f"extern const {symbol}_command_batch_t {symbol}_command_batches"
        f"[{upper}_COMMAND_BATCH_STORAGE_COUNT];\n"
        f"extern const uint16_t {symbol}_batch_command_ids"
        f"[{upper}_BATCH_COMMAND_ID_STORAGE_COUNT];\n"
        f"extern const {symbol}_config_t {symbol}_config;\n\n"
        "#ifdef __cplusplus\n}\n#endif\n\n"
        + f"#endif /* {guard} */\n"
    )
    return content.encode("ascii")


def build_model_c_source(
    stem: str,
    result: Any,
    *,
    max_rank: int = MAX_MODEL_RANK,
    include_header: bool = True,
    embed_weights: bool = True,
) -> bytes:
    validate_model_global_addresses(result)
    package_stem = c_package_stem(stem)
    symbol = c_identifier(package_stem)
    upper = symbol.upper()
    inputs = result.runtime["inputs"]
    outputs = result.runtime["outputs"]
    operations = result.runtime["operations"]
    batches = result.runtime["batches"]
    batch_execution = result.runtime["batch_execution"]
    batch_rows, batch_ids = _batch_metadata(batches, batch_execution)
    regions, _default_offsets, _default_total_bytes = _region_layout(result)
    gaddr_bases = ["UINT64_C(0)"] + [
        f"{upper}_{name.upper()}_BASE"
        for name, _selector, _bytes in regions
    ]
    gaddr_region_bytes = ["0u"] + [
        f"{upper}_{name.upper()}_REGION_BYTES"
        for name, _selector, _bytes in regions
    ]
    gaddr_base_row = (
        "    {"
        + ", ".join(gaddr_bases)
        + "},\n"
    )
    gaddr_region_bytes_row = (
        "    {"
        + ", ".join(gaddr_region_bytes)
        + "},\n"
    )
    command_batches = (
        "\n".join(
            (
                f"    {{{offset}u, {count}u, {sync_before}u, "
                f"{sync_after}u, {contains_rearm}u, 0u}},"
            )
            for (
                offset,
                count,
                sync_before,
                sync_after,
                contains_rearm,
            ) in batch_rows
        )
        if batch_rows
        else "    {0},"
    )
    batch_id_rows = (
        "    " + ", ".join(f"{value}u" for value in batch_ids) + ","
        if batch_ids
        else "    0u,"
    )
    header_name = f"{package_stem}.h"
    header_include = (
        f"#include {c_string(header_name)}\n\n"
        if include_header
        else ""
    )
    weight_definition = (
        f"NPU_MODEL_ALIGN(256) NPU_MODEL_DMA_CONSTANT "
        f"const uint8_t {symbol}_weights"
        f"[{upper}_WEIGHT_STORAGE_BYTES] = {{\n"
        + _byte_initializer(result.constant_image)
        + "\n};\n\n"
        if embed_weights
        else ""
    )
    weight_pointer = (
        f"    {symbol}_weights,\n"
        if embed_weights
        else "    (const uint8_t *)0,\n"
    )
    content = (
        header_include
        + "#if defined(_MSC_VER)\n"
        "#define NPU_MODEL_ALIGN(bytes) __declspec(align(bytes))\n"
        "#elif defined(__GNUC__) || defined(__clang__)\n"
        "#define NPU_MODEL_ALIGN(bytes) "
        "__attribute__((aligned(bytes)))\n"
        "#else\n"
        "#define NPU_MODEL_ALIGN(bytes) _Alignas(bytes)\n"
        "#endif\n"
        "#if defined(__GNUC__) || defined(__clang__)\n"
        "#define NPU_MODEL_DMA_COMMAND "
        "__attribute__((section(\".npu_model_commands\")))\n"
        "#define NPU_MODEL_DMA_CONSTANT "
        "__attribute__((section(\".npu_model_weights\")))\n"
        "#else\n"
        "#define NPU_MODEL_DMA_COMMAND\n"
        "#define NPU_MODEL_DMA_CONSTANT\n"
        "#endif\n\n"
        f"NPU_MODEL_ALIGN(16) NPU_MODEL_DMA_COMMAND "
        f"const {symbol}_cmd128_t {symbol}_commands"
        f"[{upper}_COMMAND_STORAGE_COUNT] = {{\n"
        + _command_rows(result.command_image)
        + "\n};\n\n"
        + weight_definition
        +
        f"const {symbol}_binding_t {symbol}_inputs"
        f"[{upper}_INPUT_STORAGE_COUNT] = {{\n"
        + _binding_rows(inputs, max_rank=max_rank, upper=upper)
        + "\n};\n\n"
        f"const {symbol}_binding_t {symbol}_outputs"
        f"[{upper}_OUTPUT_STORAGE_COUNT] = {{\n"
        + _binding_rows(outputs, max_rank=max_rank, upper=upper)
        + "\n};\n\n"
        f"const {symbol}_operation_t {symbol}_operations"
        f"[{upper}_OPERATION_STORAGE_COUNT] = {{\n"
        + _operation_rows(operations)
        + "\n};\n\n"
        f"const {symbol}_command_batch_t {symbol}_command_batches"
        f"[{upper}_COMMAND_BATCH_STORAGE_COUNT] = {{\n"
        + command_batches
        + "\n};\n\n"
        f"const uint16_t {symbol}_batch_command_ids"
        f"[{upper}_BATCH_COMMAND_ID_STORAGE_COUNT] = {{\n"
        + batch_id_rows
        + "\n};\n\n"
        f"const {symbol}_config_t {symbol}_config = {{\n"
        f"    {c_string(str(result.model_name))},\n"
        f"    {c_string(str(result.runtime['command_format']))},\n"
        f"    {symbol}_commands,\n"
        f"    {upper}_COMMAND_COUNT,\n"
        + weight_pointer
        +
        f"    {upper}_WEIGHT_BYTES,\n"
        f"    {upper}_WEIGHT_BASE_SELECT,\n"
        f"    {upper}_WEIGHT_REGION_OFFSET,\n"
        f"    {upper}_WEIGHT_BASE_L1,\n"
        + gaddr_base_row
        + gaddr_region_bytes_row
        + f"    {upper}_M_AXI_ADDR_BASE,\n"
        + f"    {upper}_M_AXI_ADDR_LIMIT,\n"
        + f"    {upper}_AXI_ADDR_BITS,\n"
        + f"    {upper}_L1_BASE,\n"
        + f"    {upper}_L1_BYTES,\n"
        + f"    {upper}_L1_BANKS,\n"
        + f"    {upper}_DDR_BYTES,\n"
        + f"    {upper}_TASK_ENTRIES,\n"
        + f"    {upper}_MT,\n"
        + f"    {upper}_KT,\n"
        + f"    {upper}_NT,\n"
        + f"    {upper}_BASE_MUL_ROWS,\n"
        + f"    {upper}_BASE_MUL_COLS,\n"
        + f"    {upper}_ARITHMETIC_GROUP_ROWS,\n"
        + f"    {upper}_ARITHMETIC_GROUP_COLUMNS,\n"
        + f"    {upper}_ARITHMETIC_GROUP_COUNT,\n"
        + f"    {upper}_OUTER_PE_COUNT,\n"
        + f"    {upper}_OUTER_BASE_MULTIPLIER_COUNT,\n"
        +
        f"    {symbol}_inputs,\n"
        f"    {upper}_INPUT_COUNT,\n"
        f"    {symbol}_outputs,\n"
        f"    {upper}_OUTPUT_COUNT,\n"
        f"    {symbol}_operations,\n"
        f"    {upper}_OPERATION_COUNT,\n"
        f"    {symbol}_command_batches,\n"
        f"    {upper}_COMMAND_BATCH_COUNT,\n"
        f"    {symbol}_batch_command_ids,\n"
        f"    {upper}_BATCH_COMMAND_ID_COUNT,\n"
        "};\n"
    )
    return content.encode("ascii")


def build_model_c_translation_unit(
    stem: str,
    result: Any,
    *,
    max_rank: int = MAX_MODEL_RANK,
    embed_weights: bool = True,
) -> bytes:
    """Return the generated header and definitions as one C source file.

    External source-module compilers, including TVM's C source module, receive
    source text without an accompanying generated-header search path.  The
    normal two-file package remains the default deployment format; this helper
    emits the same declarations and definitions without a local ``#include``.
    """

    header = build_model_c_header(
        stem, result, max_rank=max_rank, embed_weights=embed_weights
    )
    source = build_model_c_source(
        stem,
        result,
        max_rank=max_rank,
        include_header=False,
        embed_weights=embed_weights,
    )
    return header + b"\n" + source


def build_model_manifest_from_source(
    source_name: str,
    source_content: bytes,
    result: Any,
    file_contents: Mapping[str, bytes],
) -> bytes:
    validate_model_global_addresses(result)
    return canonical_json(
        {
            "artifact_version": 4,
            "model_name": result.model_name,
            "source": source_name,
            "source_sha256": sha256_bytes(source_content),
            "deployment_format": "c-model-package-v2",
            "pipeline": [
                "high-level-model",
                "low-level-json-ir",
                "npu-assembler",
                "cmd128",
                "c-model-package",
            ],
            "command_format": npu_assembler.COMMAND_FORMAT,
            "axi_addr_bits": result.runtime["axi_addr_bits"],
            "relocatable_global_addresses": True,
            "ddr_region_capacity_bytes": result.runtime[
                "ddr_region_capacity_bytes"
            ],
            "ddr_regions": result.runtime["ddr_regions"],
            "l1_base": result.runtime["l1_base"],
            "l1_bytes": result.runtime["l1_bytes"],
            "l1_banks": result.runtime["l1_banks"],
            "l1_bank_statistics": result.runtime[
                "l1_bank_statistics"
            ],
            "l1_allocation_end": result.runtime[
                "l1_allocation_end"
            ],
            "l1_headroom_bytes": result.runtime[
                "l1_headroom_bytes"
            ],
            "target_config": {
                "l1_base": result.runtime["l1_base"],
                "l1_bytes": result.runtime["l1_bytes"],
                "l1_banks": result.runtime["l1_banks"],
                "ddr_bytes": result.runtime["ddr_bytes"],
                "axi_addr_bits": result.runtime["axi_addr_bits"],
                "mt": result.runtime["mt"],
                "kt": result.runtime["kt"],
                "nt": result.runtime["nt"],
                "base_mul_rows": result.runtime["base_mul_rows"],
                "base_mul_cols": result.runtime["base_mul_cols"],
                "arithmetic_group_rows": result.runtime[
                    "arithmetic_group_rows"
                ],
                "arithmetic_group_columns": result.runtime[
                    "arithmetic_group_columns"
                ],
                "arithmetic_group_count": result.runtime[
                    "arithmetic_group_count"
                ],
                "outer_pe_count": result.runtime["outer_pe_count"],
                "outer_base_multiplier_count": result.runtime[
                    "outer_base_multiplier_count"
                ],
                "task_entries": result.runtime["task_entries"],
            },
            "command_count": len(result.assembled_operations),
            "command_id_capacity": result.runtime[
                "command_id_capacity"
            ],
            "command_ids_reused_after_host_ack": result.runtime[
                "command_ids_reused_after_host_ack"
            ],
            "external_descriptor_bytes": 0,
            "weight_bytes": len(result.constant_image),
            "memory_schedule": result.runtime.get(
                "memory_schedule", {"mode": "resident"}
            ),
            "command_batches": result.runtime["batches"],
            "batch_execution": result.runtime["batch_execution"],
            "artifacts": {
                name: {
                    "bytes": len(content),
                    "sha256": sha256_bytes(content),
                }
                for name, content in sorted(file_contents.items())
            },
            "high_level_operators": [
                {
                    "name": operator.name,
                    "type": operator.op_type,
                    "inputs": list(operator.inputs),
                    "outputs": list(operator.outputs),
                }
                for operator in result.operators
            ],
            "lowered_operations": result.runtime["operations"],
        }
    )


def build_model_manifest(
    source_path: Path,
    result: Any,
    file_contents: Mapping[str, bytes],
) -> bytes:
    return build_model_manifest_from_source(
        source_path.name,
        source_path.read_bytes(),
        result,
        file_contents,
    )


def output_artifacts(
    input_path: Path,
    target: Any,
    emit_raw: bool,
    *,
    load_document: Callable[[Path], Mapping[str, Any]],
    compile_document: Callable[..., Any],
    max_rank: int = MAX_MODEL_RANK,
) -> tuple[dict[str, bytes], Any]:
    document = load_document(input_path)
    result = compile_document(
        document, target, source_name=input_path.name
    )
    stem = input_path.stem
    package_stem = c_package_stem(stem)
    files: dict[str, bytes] = {
        f"{package_stem}.h": build_model_c_header(
            stem, result, max_rank=max_rank
        ),
        f"{package_stem}.c": build_model_c_source(
            stem, result, max_rank=max_rank
        ),
    }
    if emit_raw:
        files.update(
            {
                f"{stem}.npuasm.json": canonical_json(result.low_ir),
                f"{stem}.cmd.bin": result.command_image,
                f"{stem}.const.bin": result.constant_image,
                f"{stem}.runtime.json": canonical_json(result.runtime),
            }
        )
    files[f"{stem}.manifest.json"] = build_model_manifest(
        input_path, result, files
    )
    return files, result


def unique_object(
    pairs: list[tuple[str, Any]],
    *,
    error_type: type[Exception] = ValueError,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in pairs:
        if name in result:
            raise error_type(f"duplicate JSON key {name!r}")
        result[name] = value
    return result


def load_json_document(
    path: Path,
    *,
    error_type: type[Exception] = ValueError,
) -> Mapping[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=lambda pairs: unique_object(
                pairs, error_type=error_type
            ),
        )
    except json.JSONDecodeError as error:
        raise error_type(
            f"{path}:{error.lineno}:{error.colno}: {error.msg}"
        ) from error
    if not isinstance(value, dict):
        raise error_type("document: must be a JSON object")
    return value


def parse_cli_int(value: str) -> int:
    try:
        return int(value, 0)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"invalid integer {value!r}"
        ) from error


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compile Keras, PyTorch, TFLite, ONNX, or high-level JSON input "
            "through low-level JSON IR and the 128-bit instruction assembler, then "
            "generate a deployable C model package."
        )
    )
    parser.add_argument("input", type=Path, help="model file")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        required=True,
        help="artifact directory",
    )
    parser.add_argument(
        "--emit-raw",
        action="store_true",
        help=(
            "also emit low-level JSON IR and raw command, weight, and "
            "runtime files for debugging"
        ),
    )
    parser.add_argument(
        "--input-format",
        choices=("auto", "json", "keras", "pytorch", "tflite", "onnx"),
        default="auto",
        help="input format; auto uses the file suffix",
    )
    parser.add_argument(
        "--model-dtype",
        choices=("int4", "int8", "int16"),
        default="int8",
        help="integer tensor type used for imported framework models",
    )
    parser.add_argument(
        "--fraction-bits",
        type=int,
        default=6,
        help="fractional bits used for imported framework tensors",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="value used for a dynamic leading model dimension",
    )
    parser.add_argument(
        "--input-shape",
        action="append",
        default=[],
        metavar="NAME=D0,D1,...",
        help=(
            "replace one dynamic input shape; may be repeated, and a numeric "
            "NAME selects the input by zero-based order"
        ),
    )
    parser.add_argument(
        "--pytorch-format",
        choices=("auto", "torchscript", "exported"),
        default="auto",
        help="PyTorch container kind",
    )
    parser.add_argument(
        "--trust-model",
        action="store_true",
        help="permit deserialization of a trusted PyTorch model",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="recompile and compare every requested artifact without writing",
    )
    parser.add_argument(
        "--target-config",
        type=Path,
        help=(
            "JSON file containing TargetConfig field values; explicitly "
            "provided command-line target options take precedence"
        ),
    )
    parser.add_argument(
        "--l1-base",
        type=parse_cli_int,
        help="first byte address available to compiler-managed L1 storage",
    )
    parser.add_argument(
        "--l1-bytes",
        type=parse_cli_int,
        help="total L1 capacity in bytes",
    )
    parser.add_argument(
        "--l1-banks",
        type=parse_cli_int,
        help=(
            "hardware L1 bank count used for compatibility checks and "
            "statistics; RTL selects a bank from the word address"
        ),
    )
    parser.add_argument(
        "--ddr-bytes",
        type=parse_cli_int,
        help=(
            "maximum bytes allocated inside each relocatable DDR region; "
            "must not exceed 2^24"
        ),
    )
    parser.add_argument(
        "--mt",
        type=parse_cli_int,
        help=(
            "M dimension of a data tile; this is not the INT8 "
            "multiplier scheduling-area row count"
        ),
    )
    parser.add_argument(
        "--kt",
        type=parse_cli_int,
        help=(
            "K dimension of a data tile; the current Matrix-B format "
            "requires 16"
        ),
    )
    parser.add_argument(
        "--nt",
        type=parse_cli_int,
        help=(
            "N dimension of a data tile; this is not the INT8 "
            "multiplier scheduling-area column count, and the current Matrix-B "
            "format requires 8"
        ),
    )
    parser.add_argument(
        "--base-mul-rows",
        type=parse_cli_int,
        help=(
            "row count of the INT8 multiplier scheduling area; "
            "separate from the mt data-tile dimension"
        ),
    )
    parser.add_argument(
        "--base-mul-cols",
        type=parse_cli_int,
        help=(
            "column count of the INT8 multiplier scheduling area; "
            "separate from the nt data-tile dimension"
        ),
    )
    parser.add_argument(
        "--task-entries",
        type=parse_cli_int,
        help="hardware Task Table capacity used to split host submissions",
    )
    return parser.parse_args(argv)


_TARGET_CLI_FIELDS = (
    "l1_base",
    "l1_bytes",
    "l1_banks",
    "ddr_bytes",
    "mt",
    "kt",
    "nt",
    "base_mul_rows",
    "base_mul_cols",
    "task_entries",
)


def target_from_namespace(
    args: argparse.Namespace,
    *,
    target_type: Callable[..., Any],
    error_type: type[Exception],
) -> Any:
    default_target = target_type()
    if dataclasses.is_dataclass(default_target):
        field_names = tuple(
            field.name
            for field in dataclasses.fields(default_target)
            if field.init
        )
    else:
        field_names = tuple(vars(default_target))
    values = {
        name: getattr(default_target, name)
        for name in field_names
    }

    target_config_path = args.target_config
    if target_config_path is not None:
        if not target_config_path.is_file():
            raise error_type(
                f"target config is not a file: {target_config_path}"
            )
        configured = load_json_document(
            target_config_path, error_type=error_type
        )
        unknown = sorted(set(configured) - set(field_names))
        if unknown:
            raise error_type(
                "target config contains unknown field(s): "
                + ", ".join(unknown)
            )
        values.update(configured)

    for name in _TARGET_CLI_FIELDS:
        value = getattr(args, name)
        if value is not None:
            values[name] = value
    return target_type(**values)


def run_cli(
    argv: Sequence[str] | None,
    *,
    target_type: Callable[..., Any],
    output_artifacts_fn: Callable[
        [Path, Any, bool, argparse.Namespace],
        tuple[dict[str, bytes], Any],
    ],
    error_type: type[Exception],
) -> int:
    args = parse_args(argv)
    if not args.input.is_file():
        raise error_type(f"input is not a file: {args.input}")
    if args.output_dir.exists() and not args.output_dir.is_dir():
        raise error_type(
            f"output path is not a directory: {args.output_dir}"
        )
    target = target_from_namespace(
        args,
        target_type=target_type,
        error_type=error_type,
    )
    files, result = output_artifacts_fn(
        args.input, target, args.emit_raw, args
    )
    if args.check:
        for name, content in files.items():
            path = args.output_dir / name
            if not path.is_file():
                raise error_type(f"missing artifact: {path}")
            if path.read_bytes() != content:
                raise error_type(f"artifact differs: {path}")
        action = "verified"
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            npu_assembler.atomic_write(args.output_dir / name, content)
        action = "wrote"
    print(
        f"model={result.model_name} high_ops={len(result.operators)} "
        f"low_ops={len(result.assembled_operations)} "
        f"format={npu_assembler.COMMAND_FORMAT}"
    )
    for name, content in files.items():
        print(
            f"{action}={args.output_dir / name} bytes={len(content)} "
            f"sha256={sha256_bytes(content)}"
        )
    return 0
