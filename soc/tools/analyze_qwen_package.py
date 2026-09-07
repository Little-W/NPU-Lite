#!/usr/bin/env python3
"""Report exact Qwen linear work and storage from a deployment package."""

from __future__ import annotations

import argparse
import mmap
import re
import struct
from collections import defaultdict
from pathlib import Path


MAGIC = b"QNPUAOT\0"
HEADER_BYTES = 192
TENSOR_RECORD_BYTES = 112
DIRECT_INT8 = 6
DIRECT_INT4 = 7
FLOAT32 = 3
MACS_PER_CYCLE = {DIRECT_INT4: 256, DIRECT_INT8: 64}
DTYPE_NAMES = {DIRECT_INT4: "INT4", DIRECT_INT8: "INT8"}


def u32(data: mmap.mmap, offset: int) -> int:
    return struct.unpack_from("<I", data, offset)[0]


def u64(data: mmap.mmap, offset: int) -> int:
    return struct.unpack_from("<Q", data, offset)[0]


def align64(value: int) -> int:
    return (value + 63) & ~63


def template_arena_bytes(data: mmap.mmap, block: int) -> int:
    total = 0
    for selector in range(1, 6):
        span = u32(data, block + 96 + selector * 4)
        total += align64(span if span else 1)
    return total


def direct_panel_offset(data: mmap.mmap, block: int) -> int:
    cursor = align64(block + 128)
    cursor = align64(cursor + u32(data, block + 28) * 16)
    cursor = align64(cursor + u32(data, block + 32) * 2)
    cursor = align64(
        cursor + (u32(data, block + 36) + u32(data, block + 40)) * 32
    )
    cursor = align64(cursor + u32(data, block + 44) * 16)
    cursor = align64(cursor + u32(data, block + 48) * 8)
    return align64(cursor + u32(data, block + 52) * 8)


def operator_group(name: str) -> str:
    if name.startswith("lm_head."):
        return "lm_head"
    match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)\.weight", name)
    if not match:
        return "other"
    layer, suffix = match.groups()
    return f"layer.{layer}.{suffix}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    args = parser.parse_args()
    with args.package.open("rb") as stream, mmap.mmap(
        stream.fileno(), 0, access=mmap.ACCESS_READ
    ) as data:
        if data[:8] != MAGIC or u32(data, 8) != HEADER_BYTES:
            parser.error("invalid Qwen deployment package")
        tensor_count = u32(data, 96)
        table_offset = u64(data, 112)
        tensors: dict[str, tuple[int, tuple[int, ...], int]] = {}
        for index in range(tensor_count):
            offset = table_offset + index * TENSOR_RECORD_BYTES
            raw_name = data[offset:offset + 72].split(b"\0", 1)[0]
            name = raw_name.decode("ascii")
            kind = u32(data, offset + 72)
            rank = u32(data, offset + 76)
            shape = tuple(u32(data, offset + 80 + axis * 4) for axis in range(rank))
            tensors[name] = (kind, shape, u64(data, offset + 104))
        template_count = u32(data, 108)
        template_table = u64(data, 136)
        matrix_arena_bytes: dict[tuple[int, int, int], int] = {}
        fp32_mac_arena_bytes: dict[tuple[int, int], int] = {}
        matrix_commands: dict[tuple[int, int, int], int] = {}
        fp32_mac_commands: dict[tuple[int, int], int] = {}
        for index in range(template_count):
            entry = template_table + index * 32
            rows = u32(data, entry)
            columns = u32(data, entry + 8)
            operation_kind = u32(data, entry + 12)
            block = u64(data, entry + 16)
            arena_bytes = template_arena_bytes(data, block)
            if operation_kind == 0 and u32(data, block + 120):
                dtype_code = data[direct_panel_offset(data, block) + 12]
                kind = {0: DIRECT_INT4, 1: DIRECT_INT8}.get(dtype_code)
                if kind is not None:
                    matrix_arena_bytes[(rows, columns, kind)] = arena_bytes
                    matrix_commands[(rows, columns, kind)] = u32(
                        data, block + 28
                    )
            elif operation_kind == 9:
                fp32_mac_arena_bytes[(rows, columns)] = arena_bytes
                fp32_mac_commands[(rows, columns)] = u32(data, block + 28)

    rows = []
    for name, (kind, shape, weight_bytes) in tensors.items():
        if kind not in MACS_PER_CYCLE:
            continue
        if len(shape) != 2:
            parser.error(f"linear tensor {name} does not have rank 2")
        scale_name = name + ":scale"
        if scale_name not in tensors or tensors[scale_name][0] != FLOAT32:
            parser.error(f"linear tensor {name} has no FP32 scale tensor")
        output, inner = shape
        scale_bytes = tensors[scale_name][2]
        macs = output * inner
        cycles = (macs + MACS_PER_CYCLE[kind] - 1) // MACS_PER_CYCLE[kind]
        if inner % 32:
            parser.error(f"linear tensor {name} is not divisible by K=32")
        groups = inner // 32
        column_blocks = []
        remaining_columns = output
        while remaining_columns:
            block = min(3072, remaining_columns)
            column_blocks.append(block)
            remaining_columns -= block
        matrix_invocations = groups * len(column_blocks)
        if kind == DIRECT_INT4 and inner % 2:
            parser.error(f"linear tensor {name} has a partial packed byte")
        packed_input_bytes = inner if kind == DIRECT_INT8 else inner // 2
        matrix_input_bytes = packed_input_bytes * len(column_blocks)
        row_scale_bytes = matrix_invocations * 16
        matrix_clear_per_k_group = 0
        fp32_mac_clear_per_k_group = 0
        accepted_commands_per_k_group = 0
        for block in column_blocks:
            matrix_key = (1, block, kind)
            fp32_mac_key = (1, block)
            if matrix_key not in matrix_arena_bytes:
                parser.error(f"no decode Matrix template for {name}, N={block}")
            if fp32_mac_key not in fp32_mac_arena_bytes:
                parser.error(f"no decode FP32MAC template for {name}, N={block}")
            matrix_clear_per_k_group += matrix_arena_bytes[matrix_key]
            fp32_mac_clear_per_k_group += fp32_mac_arena_bytes[fp32_mac_key]
            accepted_commands_per_k_group += (
                matrix_commands[matrix_key] + fp32_mac_commands[fp32_mac_key]
            )
        # Current software invokes Matrix and FP32MAC independently for every
        # K group. Matrix moves packed A, B, and an INT32 result. FP32MAC then
        # moves that result, feature scales, row scales, the accumulator, and
        # its output. One FP32 scale tensor element exists per group/output.
        staged_npu_bytes = (
            matrix_input_bytes + weight_bytes + 5 * scale_bytes
            + row_scale_bytes
        )
        # CPU copies package weights into a temporary constant image and then
        # into the runtime region (4*B), stages Matrix A (2*A), and stages the
        # Matrix result plus four FP32MAC streams (10*scale).
        staged_cpu_copy_bytes = (
            4 * weight_bytes + 2 * matrix_input_bytes + 10 * scale_bytes
            + 2 * row_scale_bytes
        )
        staged_cpu_clear_bytes = groups * (
            matrix_clear_per_k_group + fp32_mac_clear_per_k_group
        )
        staged_shared_bus_bytes = (
            staged_npu_bytes + staged_cpu_copy_bytes
            + staged_cpu_clear_bytes
        )
        staged_accepted_commands = groups * accepted_commands_per_k_group
        rows.append((operator_group(name), kind, output, inner, macs,
                     weight_bytes, scale_bytes, cycles, matrix_invocations,
                     staged_npu_bytes, staged_cpu_copy_bytes,
                     staged_cpu_clear_bytes, staged_shared_bus_bytes,
                     staged_accepted_commands))

    layer_zero = sorted(row for row in rows if row[0].startswith("layer.0."))
    print(
        "operator dtype output inner macs weight_bytes scale_bytes "
        "ideal_cycles runtime_calls staged_bus_bytes accepted_commands"
    )
    for (group, kind, output, inner, macs, weight_bytes, scale_bytes,
         cycles, groups, _npu_bytes, _cpu_copy_bytes, _cpu_clear_bytes,
         shared_bus_bytes, accepted_commands) in layer_zero:
        print(group.removeprefix("layer.0."), DTYPE_NAMES[kind], output, inner,
              macs, weight_bytes, scale_bytes, cycles, 2 * groups,
              shared_bus_bytes, accepted_commands)

    totals = defaultdict(int)
    for (_, _, _, _, macs, weight_bytes, scale_bytes, cycles, groups,
         npu_bytes, cpu_copy_bytes, cpu_clear_bytes,
         shared_bus_bytes, accepted_commands) in rows:
        totals["macs"] += macs
        totals["weight_bytes"] += weight_bytes
        totals["scale_bytes"] += scale_bytes
        totals["ideal_cycles"] += cycles
        totals["matrix_group_invocations"] += groups
        totals["staged_runtime_calls"] += 2 * groups
        totals["staged_npu_bytes"] += npu_bytes
        totals["staged_cpu_copy_bytes"] += cpu_copy_bytes
        totals["staged_cpu_clear_bytes"] += cpu_clear_bytes
        totals["staged_shared_bus_bytes"] += shared_bus_bytes
        totals["staged_accepted_commands"] += accepted_commands
    layer_totals = defaultdict(int)
    for (_, _, _, _, macs, weight_bytes, scale_bytes, cycles, groups,
         npu_bytes, cpu_copy_bytes, cpu_clear_bytes,
         shared_bus_bytes, accepted_commands) in layer_zero:
        layer_totals["macs"] += macs
        layer_totals["weight_bytes"] += weight_bytes
        layer_totals["scale_bytes"] += scale_bytes
        layer_totals["ideal_cycles"] += cycles
        layer_totals["matrix_group_invocations"] += groups
        layer_totals["staged_runtime_calls"] += 2 * groups
        layer_totals["staged_npu_bytes"] += npu_bytes
        layer_totals["staged_cpu_copy_bytes"] += cpu_copy_bytes
        layer_totals["staged_cpu_clear_bytes"] += cpu_clear_bytes
        layer_totals["staged_shared_bus_bytes"] += shared_bus_bytes
        layer_totals["staged_accepted_commands"] += accepted_commands

    print("\nmetric per_transformer_layer per_decode_token")
    for key in (
        "macs", "weight_bytes", "scale_bytes", "ideal_cycles",
        "matrix_group_invocations", "staged_runtime_calls",
        "staged_npu_bytes", "staged_cpu_copy_bytes",
        "staged_cpu_clear_bytes", "staged_shared_bus_bytes",
        "staged_accepted_commands",
    ):
        print(key, layer_totals[key], totals[key])
    minimum_bytes = totals["weight_bytes"] + totals["scale_bytes"]
    print("minimum_linear_bytes", layer_totals["weight_bytes"] +
          layer_totals["scale_bytes"], minimum_bytes)
    print("ideal_matrix_time_100mhz_ms", "-", f"{totals['ideal_cycles'] / 100_000:.3f}")
    print("linear_bandwidth_ceiling_token_s", "-", f"{800_000_000 / minimum_bytes:.3f}")
    print("bus_utilization_for_2_token_s", "-", f"{2 * minimum_bytes / 800_000_000:.3%}")
    print("staged_bandwidth_ceiling_token_s", "-",
          f"{800_000_000 / totals['staged_shared_bus_bytes']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
