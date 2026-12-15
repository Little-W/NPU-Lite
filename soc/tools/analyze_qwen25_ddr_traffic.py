#!/usr/bin/env python3
"""Audit Qwen2.5 static-program DDR traffic and SoC utilization.

The static command JSON records DMA counts in elements.  This tool resolves
their source dtype, follows address-window commands, and separates transferred
bytes from unique physical source intervals.  It therefore detects both true
re-reads and the common error of supplying a byte count with a wide dtype.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping


DTYPE_BITS = {"int4": 4, "int8": 8, "int16": 16, "int32": 32}


def _tensor(value: Any, tensors: Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(value, str):
        value = tensors.get(value, {})
    return value if isinstance(value, Mapping) else {}


def _payload_bytes(operation: Mapping[str, Any], source: Mapping[str, Any]) -> int | None:
    dma = operation.get("fields", {}).get("dma", {})
    opcode = str(operation.get("opcode", ""))
    if opcode in ("COPY_1D", "COPY_ND"):
        count = int(dma.get("count", 0))
        bits = DTYPE_BITS.get(str(source.get("dtype", "")))
        return None if bits is None else (count * bits + 7) // 8
    if opcode == "GATHER_ND":
        return int(dma.get("block_count", 0)) * int(dma.get("block_bytes", 0))
    return None


def _merge_size(intervals: list[tuple[int, int]]) -> int:
    merged: list[list[int]] = []
    for start, stop in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], stop)
        else:
            merged.append([start, stop])
    return sum(stop - start for start, stop in merged)


def audit_document(document: Mapping[str, Any]) -> dict[str, Any]:
    tensors = document.get("tensors", {})
    current_weight_window = 0
    current_kv_window = 0
    transferred = Counter()
    transferred_by_role = Counter()
    intervals: dict[tuple[str, int], list[tuple[int, int]]] = defaultdict(list)
    role_intervals: dict[tuple[str, int], list[tuple[int, int]]] = defaultdict(list)
    wide_count_errors: list[dict[str, Any]] = []
    external_operations = 0

    for operation in document.get("operations", []):
        opcode = str(operation.get("opcode", ""))
        if opcode == "SET_WEIGHT_WINDOW":
            current_weight_window = int(
                operation.get("fields", {}).get("control", {}).get("weight_window", 0)
            )
            continue
        if opcode == "SET_KV_WINDOW":
            current_kv_window = int(
                operation.get("fields", {}).get("control", {}).get("kv_window", 0)
            )
            continue
        if operation.get("engine") != "dma":
            continue
        common = operation.get("fields", {}).get("common", {})
        source_ref = common.get("src0")
        source = _tensor(source_ref, tensors)
        if source.get("space") != "ddr":
            continue
        payload = _payload_bytes(operation, source)
        if payload is None:
            continue
        external_operations += 1
        selector = str(source.get("base_select", "unselected"))
        # Reusable Q25FUL2 images use the same ``kv`` selector for immutable
        # parameter records and the actual KV ring.  Keep selector accounting
        # for ABI diagnostics, but expose a semantic role as well so a report
        # cannot mistake profile/state traffic for context traffic.
        source_name = str(source_ref) if isinstance(source_ref, str) else ""
        role = (
            "kv_ring"
            if "kv_ring" in source_name or source.get("kv_layer_offset") is not None
            else selector
        )
        window = (
            current_weight_window if selector == "weight"
            else current_kv_window if selector == "kv"
            else 0
        )
        transferred[selector] += payload
        transferred_by_role[role] += payload
        start = int(source.get("addr", 0))
        intervals[(selector, window)].append((start, start + payload))
        role_intervals[(role, window)].append((start, start + payload))

        region = source.get("region_bytes")
        if region is not None and payload > int(region):
            wide_count_errors.append({
                "operation": str(operation.get("name", "")),
                "dtype": str(source.get("dtype", "")),
                "count": int(operation.get("fields", {}).get("dma", {}).get("count", 0)),
                "transfer_bytes": payload,
                "declared_region_bytes": int(region),
                "overrun_bytes": payload - int(region),
            })

    by_window = []
    by_role = []
    unique_total = 0
    transferred_total = 0
    for (selector, window), spans in sorted(intervals.items()):
        total = sum(stop - start for start, stop in spans)
        unique = _merge_size(spans)
        transferred_total += total
        unique_total += unique
        by_window.append({
            "selector": selector,
            "window": window,
            "transferred_bytes": total,
            "unique_interval_bytes": unique,
            "reread_bytes": total - unique,
        })
    role_unique_total = Counter()
    for (role, window), spans in sorted(role_intervals.items()):
        total = sum(stop - start for start, stop in spans)
        unique = _merge_size(spans)
        role_unique_total[role] += unique
        by_role.append({
            "role": role,
            "window": window,
            "transferred_bytes": total,
            "unique_interval_bytes": unique,
            "reread_bytes": total - unique,
        })
    return {
        "external_dma_operations": external_operations,
        "external_dma_bytes": transferred_total,
        "external_dma_unique_interval_bytes": unique_total,
        "external_dma_reread_bytes": transferred_total - unique_total,
        "bytes_by_selector": dict(sorted(transferred.items())),
        "bytes_by_role": dict(sorted(transferred_by_role.items())),
        "windows": by_window,
        "role_windows": by_role,
        "kv_ring_bytes": int(transferred_by_role.get("kv_ring", 0)),
        "kv_ring_unique_interval_bytes": int(role_unique_total.get("kv_ring", 0)),
        "kv_ring_reread_bytes": int(
            transferred_by_role.get("kv_ring", 0)
            - role_unique_total.get("kv_ring", 0)
        ),
        "wide_dtype_byte_count_errors": wide_count_errors,
        "wide_dtype_byte_count_overrun_bytes": sum(
            item["overrun_bytes"] for item in wide_count_errors
        ),
    }


def _last_key_values(text: str, marker: str) -> dict[str, int | float]:
    line = next((line for line in reversed(text.splitlines()) if marker in line), "")
    result: dict[str, int | float] = {}
    for key, value in re.findall(r"([A-Za-z0-9_]+)=([0-9]+(?:\.[0-9]+)?)", line):
        result[key] = float(value) if "." in value else int(value)
    return result


def _progress_rows(text: str) -> list[dict[str, int | float]]:
    markers = (
        "VERILATOR_SOC_QWEN25_CHAT_PROGRESS",
        "VERILATOR_SOC_QWEN25_FULL_PROGRESS",
    )
    rows: list[dict[str, int | float]] = []
    for line in text.splitlines():
        if not any(marker in line for marker in markers):
            continue
        row: dict[str, int | float] = {}
        for key, value in re.findall(
            r"([A-Za-z0-9_]+)=([0-9]+(?:\.[0-9]+)?)", line
        ):
            row[key] = float(value) if "." in value else int(value)
        if "sim_cycles" not in row:
            continue
        # The UART monitor may mirror the same line. Keep one snapshot per
        # cycle count so interval deltas do not collapse to zero.
        if rows and row["sim_cycles"] == rows[-1]["sim_cycles"]:
            rows[-1] = row
        else:
            rows.append(row)
    return rows


def _progress_interval_diagnostics(
    text: str, *, bus_bits: int = 64
) -> dict[str, Any] | None:
    rows = _progress_rows(text)
    if not rows:
        return None
    after = rows[-1]
    before = rows[-2] if len(rows) >= 2 else {"sim_cycles": 0}

    def delta(name: str) -> int:
        return int(after.get(name, 0)) - int(before.get(name, 0))

    cycles = delta("sim_cycles")
    if cycles <= 0:
        return None
    mif_active = delta("mif_active")
    # Prefer the external AXI handshakes, which count the exact data beats
    # seen by the simulated DDR port. Keep the older MIF read counter as a
    # fallback for historical logs that did not expose AXI beat totals.
    npu_read_beats = (
        delta("axi_read_beats") if "axi_read_beats" in after
        else delta("mif_r_beats")
    )
    npu_write_beats = delta("axi_write_beats")
    if "soc_ddr_read_beats" in after:
        read_beats = delta("soc_ddr_read_beats")
        write_beats = delta("soc_ddr_write_beats")
        overlap_cycles = delta("soc_ddr_read_write_overlap_cycles")
        traffic_scope = "soc_ddr_controller"
    else:
        read_beats = npu_read_beats
        write_beats = npu_write_beats
        overlap_cycles = delta("axi_read_write_overlap_cycles")
        traffic_scope = "npu_axi_fallback"
    pe_available = delta("matrix_available_pe_slots")
    pe_active = delta("matrix_active_pe_slots")
    no_request_engine_mask = {
        mask: delta(f"mif_no_req_mask{mask}") for mask in range(8)
    }
    return {
        "traffic_scope": traffic_scope,
        "from_sim_cycles": int(before["sim_cycles"]),
        "to_sim_cycles": int(after["sim_cycles"]),
        "interval_cycles": cycles,
        "mif_active_cycles": mif_active,
        "mif_inter_request_idle_cycles": delta("mif_inter_request_idle"),
        # These client-valid counters can overlap when DMA and program fetch
        # are both requesting while the MIF is between bursts.
        "mif_dma_valid_idle_cycles": delta("mif_dma_valid_idle"),
        "mif_program_valid_idle_cycles": delta("mif_program_valid_idle"),
        "mif_no_request_idle_cycles": delta("mif_no_request_idle"),
        # Bit 0=DMA active, bit 1=Matrix active, bit 2=Complex active.
        # Buckets are disjoint and sum to no-request idle when the simulator
        # emits the host-side engine mask counters.
        "mif_no_request_engine_mask_cycles": no_request_engine_mask,
        "mif_dma_valid_idle_fraction": delta("mif_dma_valid_idle") / cycles,
        "mif_program_valid_idle_fraction": delta("mif_program_valid_idle") / cycles,
        "mif_no_request_idle_fraction": delta("mif_no_request_idle") / cycles,
        "ddr_read_beats": read_beats,
        "ddr_read_bytes": read_beats * (bus_bits // 8),
        "ddr_write_beats": write_beats,
        "ddr_write_bytes": write_beats * (bus_bits // 8),
        "ddr_read_write_overlap_cycles": overlap_cycles,
        "ddr_read_bus_fraction_of_peak": read_beats / cycles,
        "ddr_write_bus_fraction_of_peak": write_beats / cycles,
        "ddr_full_duplex_fraction_of_peak": (
            (read_beats + write_beats) / (2 * cycles)
        ),
        "ddr_read_write_overlap_fraction": overlap_cycles / cycles,
        "ddr_read_fraction_while_mif_active": (
            npu_read_beats / mif_active if mif_active > 0 else None
        ),
        "ddr_write_fraction_while_mif_active": (
            npu_write_beats / mif_active if mif_active > 0 else None
        ),
        "ddr_full_duplex_fraction_while_mif_active": (
            (npu_read_beats + npu_write_beats) / (2 * mif_active)
            if mif_active > 0 else None
        ),
        "ddr_read_write_overlap_fraction_while_mif_active": (
            delta("axi_read_write_overlap_cycles") / mif_active
            if mif_active > 0 else None
        ),
        "npu_axi_read_beats": npu_read_beats,
        "npu_axi_write_beats": npu_write_beats,
        "npu_axi_read_bytes": npu_read_beats * (bus_bits // 8),
        "npu_axi_write_bytes": npu_write_beats * (bus_bits // 8),
        "dma_active_cycles": delta("dma_active"),
        "matrix_active_cycles": delta("matrix_active"),
        "complex_active_cycles": delta("complex_active"),
        "dma_matrix_overlap_cycles": delta("dma_matrix_overlap_cycles"),
        "matrix_compute_window_cycles": delta("matrix_compute_window_cycles"),
        "matrix_pe_active_slots": pe_active,
        "matrix_pe_available_slots": pe_available,
        "matrix_pe_utilization": (
            pe_active / pe_available if pe_available > 0 else None
        ),
    }


def audit_log(
    path: Path, *, bus_bits: int = 64, clock_hz: float = 100_000_000.0
) -> dict[str, Any]:
    if bus_bits <= 0 or (bus_bits % 8) != 0:
        raise ValueError(f"bus_bits must be a positive multiple of 8, got {bus_bits}")
    if not math.isfinite(clock_hz) or clock_hz <= 0:
        raise ValueError(f"clock_hz must be finite and positive, got {clock_hz}")
    text = path.read_text(encoding="utf-8", errors="replace")
    phase = _last_key_values(text, "VERILATOR_SOC_QWEN25_FULL_PHASE_COUNTERS")
    passed = _last_key_values(text, "SOC_QWEN25_FULL_PASS")
    # The interactive SoC chat test uses a different terminal marker than
    # the older full-phase benchmark.  Keep both formats accepted so a
    # completed one-token chat run produces real utilization numbers instead
    # of silently falling back to zero cycles.
    if not passed:
        passed = _last_key_values(text, "VERILATOR_SOC_QWEN25_CHAT_PASS")
        if "sim_cycles" in passed and "program_cycles" not in phase:
            phase = {"program_cycles": int(passed["sim_cycles"])}
    cycles = int(phase.get("program_cycles", 0))
    read_bytes = int(phase.get("ddr_read_bytes", passed.get("ddr_read_bytes", 0)))
    write_bytes = int(phase.get("ddr_write_bytes", passed.get("ddr_write_bytes", 0)))
    soc_read_bytes = int(passed.get("soc_ddr_read_bytes", read_bytes))
    soc_write_bytes = int(passed.get("soc_ddr_write_bytes", write_bytes))
    mif_active = int(passed.get("mif_active", 0))
    width_bytes = bus_bits // 8
    return {
        "program_cycles": cycles,
        "ddr_read_bytes": read_bytes,
        "ddr_write_bytes": write_bytes,
        "soc_ddr_read_bytes": soc_read_bytes,
        "soc_ddr_write_bytes": soc_write_bytes,
        "ddr_traffic_scope": (
            "soc_ddr_controller" if "soc_ddr_read_bytes" in passed
            else "npu_axi_fallback"
        ),
        "mif_active_cycles": mif_active,
        "mif_inter_request_idle_cycles": int(passed.get("mif_inter_request_idle", 0)),
        "whole_token_read_utilization": (
            soc_read_bytes / (cycles * width_bytes) if cycles else None
        ),
        "whole_token_write_utilization": (
            soc_write_bytes / (cycles * width_bytes) if cycles else None
        ),
        "whole_token_full_duplex_utilization": (
            (soc_read_bytes + soc_write_bytes) / (cycles * width_bytes * 2)
            if cycles else None
        ),
        "whole_token_read_write_overlap_fraction": (
            int(passed["soc_ddr_read_write_overlap_cycles"]) / cycles
            if cycles and "soc_ddr_read_write_overlap_cycles" in passed
            else None
        ),
        "active_window_read_utilization": (
            read_bytes / (mif_active * width_bytes) if mif_active else None
        ),
        "active_window_write_utilization": (
            write_bytes / (mif_active * width_bytes) if mif_active else None
        ),
        "active_window_full_duplex_utilization": (
            (read_bytes + write_bytes) / (mif_active * width_bytes * 2)
            if mif_active else None
        ),
        "bus_bits": bus_bits,
        "clock_hz": clock_hz,
        "token_per_second_at_100mhz": 100_000_000 / cycles if cycles else None,
        "token_per_second_at_clock": clock_hz / cycles if cycles else None,
        "latest_progress_interval": _progress_interval_diagnostics(
            text, bus_bits=bus_bits
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("document", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--soc-log", type=Path)
    parser.add_argument("--bus-bits", type=int, default=64,
                        help="DDR/AXI bus width in bits (default: 64)")
    parser.add_argument("--clock-hz", type=float, default=100_000_000.0,
                        help="Clock frequency in Hz for token/s calculation (default: 100e6)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.bus_bits <= 0 or (args.bus_bits % 8) != 0:
        parser.error("--bus-bits must be a positive multiple of 8")
    if not math.isfinite(args.clock_hz) or args.clock_hz <= 0:
        parser.error("--clock-hz must be finite and positive")

    report = {"document": audit_document(json.loads(args.document.read_text()))}
    if args.manifest:
        manifest = json.loads(args.manifest.read_text())
        command_bytes = int(manifest.get("artifacts", {}).get("commands", {}).get("bytes", 0))
        descriptor_bytes = int(
            manifest.get("main_graph_mqr4_v2", {}).get("descriptor_bytes", 0)
        )
        report["program_fetch"] = {
            "command_bytes": command_bytes,
            "descriptor_bytes": descriptor_bytes,
            "total_bytes": command_bytes + descriptor_bytes,
        }
        report["predicted_total_read_bytes"] = (
            report["document"]["external_dma_bytes"] + command_bytes + descriptor_bytes
        )
    if args.soc_log:
        report["soc"] = audit_log(
            args.soc_log, bus_bits=args.bus_bits, clock_hz=args.clock_hz
        )
        if "predicted_total_read_bytes" in report:
            report["observed_minus_predicted_read_bytes"] = (
                report["soc"]["ddr_read_bytes"] - report["predicted_total_read_bytes"]
            )
    output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
