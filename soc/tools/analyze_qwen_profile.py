#!/usr/bin/env python3
"""Summarize Qwen host or bare-metal SoC per-layer profiling records."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


COUNTER_PREFIX = "VERILATOR_SOC_QWEN_LAYER_COUNTERS "
PROGRESS_PREFIX = "VERILATOR_SOC_QWEN_CHAT_PROGRESS "
HOST_PREFIX = "QWEN3_LAYER_PROFILE "
STAGE_KEYS = (
    "input_norm",
    "q",
    "k",
    "v",
    "q_norm_rope",
    "k_norm_rope",
    "kv_store",
    "attention_core",
    "o",
    "residual1",
    "post_norm",
    "gate",
    "up",
    "swiglu",
    "down",
    "residual2",
)


def parse_record(line: str) -> dict[str, int]:
    if not line.startswith(COUNTER_PREFIX):
        return {}
    return {
        key: int(value)
        for key, value in re.findall(r"([a-zA-Z0-9_]+)=([0-9]+)", line)
    }


def parse_host_record(line: str) -> dict[str, int | str]:
    position = line.find(HOST_PREFIX)
    if position < 0:
        return {}
    fields: dict[str, int | str] = {}
    for key, value in re.findall(
        r"([a-zA-Z0-9_]+)=([^ ]+)", line[position + len(HOST_PREFIX):]
    ):
        fields[key] = int(value) if value.isdigit() else value
    return fields


def parse_progress_record(line: str) -> dict[str, int]:
    if not line.startswith(PROGRESS_PREFIX):
        return {}
    return {
        key: int(value)
        for key, value in re.findall(r"([a-zA-Z0-9_]+)=([0-9]+)", line)
    }


def percentage(value: int, total: int) -> str:
    return f"{100.0 * value / total:.2f}%" if total else "0.00%"


def report_host(records: list[dict[str, int | str]]) -> None:
    stage_keys = (
        "input_norm_us", "attention_us", "residual1_us", "post_norm_us",
        "mlp_us", "residual2_us",
    )
    print("rows layers layer_total_ms mean_layer_ms min_layer_ms max_layer_ms")
    for rows in sorted({int(record["rows"]) for record in records}):
        selected = [record for record in records if int(record["rows"]) == rows]
        total = sum(int(record["total_us"]) for record in selected)
        minimum = min(int(record["total_us"]) for record in selected)
        maximum = max(int(record["total_us"]) for record in selected)
        print(
            rows, len(selected), f"{total / 1000:.3f}",
            f"{total / len(selected) / 1000:.3f}",
            f"{minimum / 1000:.3f}", f"{maximum / 1000:.3f}",
        )
        print("stage time_ms percent")
        for key in stage_keys:
            value = sum(int(record[key]) for record in selected)
            print(key.removesuffix("_us"), f"{value / 1000:.3f}",
                  percentage(value, total))
        print()


def report_progress(records: list[dict[str, int]]) -> None:
    latest = records[-1]
    cycles = latest["sim_cycles"]
    engine_busy = latest.get("npu_any_active", 0)
    session = latest.get("npu_session_active", engine_busy)
    matrix_active = latest.get("matrix_active", 0)
    print("metric cumulative percent")
    for key in (
        "accepted", "dma_done", "matrix_done", "complex_done",
        "dma_active", "matrix_active", "complex_active",
        "npu_any_active", "npu_session_active", "pe_issues",
        "cpu_instructions",
    ):
        value = latest.get(key, 0)
        percent = percentage(value, cycles) if key.endswith("active") else "-"
        print(key, value, percent)
    print("sim_cycles", cycles, "100.00%")
    print("time_at_100mhz_ms", f"{cycles / 100_000:.3f}", "-")
    print("npu_control_gap", max(0, session - engine_busy),
          percentage(max(0, session - engine_busy), cycles))
    print("cpu_side", max(0, cycles - session),
          percentage(max(0, cycles - session), cycles))
    print("cpu_ipc", f"{latest.get('cpu_instructions', 0) / cycles:.4f}", "-")
    print("matrix_issue_utilization", latest.get("pe_issues", 0),
          percentage(latest.get("pe_issues", 0), matrix_active))
    if len(records) >= 2:
        previous = records[-2]
        window_cycles = cycles - previous["sim_cycles"]
        print("\nlast_window metric delta percent")
        for key in (
            "accepted", "dma_done", "matrix_done", "complex_done",
            "dma_active", "matrix_active", "complex_active",
            "npu_any_active", "npu_session_active", "pe_issues",
            "cpu_instructions",
        ):
            delta = latest.get(key, 0) - previous.get(key, 0)
            percent = percentage(delta, window_cycles) \
                if key.endswith("active") else "-"
            print(key, delta, percent)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    text = args.log.read_text(errors="replace")
    records = [
        parsed
        for line in text.splitlines()
        if (parsed := parse_record(line))
    ]
    if not records:
        host_records = [
            parsed for line in text.splitlines()
            if (parsed := parse_host_record(line))
        ]
        if host_records:
            report_host(host_records)
            return 0
        progress_records = [
            parsed for line in text.splitlines()
            if (parsed := parse_progress_record(line))
        ]
        if not progress_records:
            parser.error("log has no supported Qwen profiling records")
        report_progress(progress_records)
        return 0

    print(
        "layer rows cycles time_ms npu_session engine_busy "
        "npu_control_gap cpu_side matrix_active complex_active"
    )
    for record in records:
        total = record["total"]
        npu_busy = min(total, record["npu_any_active"])
        npu_session = min(total, record.get("npu_session_active", npu_busy))
        print(
            record["layer"], record["rows"], total, f"{total / 100_000:.3f}",
            percentage(npu_session, total),
            percentage(npu_busy, total),
            percentage(npu_session - npu_busy, total),
            percentage(total - npu_session, total),
            percentage(record["matrix_active"], total),
            percentage(record["complex_active"], total),
        )

    total_cycles = sum(record["total"] for record in records)
    stage_totals = {
        key: sum(record.get(key, 0) for record in records) for key in STAGE_KEYS
    }
    print("\nstage cycles percent")
    for key, value in sorted(stage_totals.items(), key=lambda item: -item[1]):
        print(key, value, percentage(value, total_cycles))

    counter_keys = (
        "commands", "dma_done", "matrix_done", "complex_done",
        "npu_axi_read_bytes", "npu_axi_write_bytes",
        "cpu_ddr_read_bytes", "cpu_ddr_write_bytes", "pe_issues",
        "panel_stalls", "matrix_l1_stalls", "complex_l1_stalls",
        "dma_l1_stalls", "cpu_instructions", "soc_dma_copy_bytes",
        "soc_dma_fill_bytes", "cpu_copy_bytes", "cpu_fill_bytes",
        "dma_large_fallbacks",
    )
    print("\ncounter total per_layer")
    for key in counter_keys:
        value = sum(record.get(key, 0) for record in records)
        print(key, value, f"{value / len(records):.2f}")

    read_beats = sum(record.get("npu_axi_read_bytes", 0) for record in records) // 8
    write_beats = sum(record.get("npu_axi_write_bytes", 0) for record in records) // 8
    print("\nmetric value")
    print("profiled_layers", len(records))
    print("cycles", total_cycles)
    print("time_at_100mhz_s", f"{total_cycles / 100_000_000:.9f}")
    print("npu_axi_read_beat_utilization", percentage(read_beats, total_cycles))
    print("npu_axi_write_beat_utilization", percentage(write_beats, total_cycles))
    npu_session = sum(record.get("npu_session_active", 0) for record in records)
    npu_busy = sum(record.get("npu_any_active", 0) for record in records)
    print("npu_session_utilization", percentage(npu_session, total_cycles))
    print("npu_engine_busy_utilization", percentage(npu_busy, total_cycles))
    print("npu_control_gap_utilization", percentage(max(0, npu_session - npu_busy), total_cycles))
    print("cpu_side_utilization", percentage(max(0, total_cycles - npu_session), total_cycles))
    cpu_instructions = sum(record.get("cpu_instructions", 0) for record in records)
    print("cpu_ipc", f"{cpu_instructions / total_cycles:.4f}" if total_cycles else "0.0000")
    command_count = sum(record.get("commands", 0) for record in records)
    print(
        "cycles_per_accepted_command",
        f"{total_cycles / command_count:.2f}" if command_count else "0.00",
    )
    matrix_active = sum(record.get("matrix_active", 0) for record in records)
    pe_issues = sum(record.get("pe_issues", 0) for record in records)
    print(
        "matrix_issue_utilization",
        percentage(pe_issues, matrix_active),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
