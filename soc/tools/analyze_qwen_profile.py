#!/usr/bin/env python3
"""Summarize Qwen host or bare-metal SoC per-layer profiling records."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path


COUNTER_PREFIX = "VERILATOR_SOC_QWEN_LAYER_COUNTERS "
PROGRESS_PREFIX = "VERILATOR_SOC_QWEN_CHAT_PROGRESS "
QWEN25_STAGED_PROGRESS_PREFIX = "VERILATOR_SOC_QWEN25_STAGED_PROGRESS "
QWEN25_STAGED_PASS_PREFIX = "VERILATOR_SOC_QWEN25_STAGED_PASS "
QWEN25_STAGED_TOKEN_PREFIX = "SOC_QWEN25_STAGED_TOKEN "
SNAPSHOT_PREFIXES = (
    PROGRESS_PREFIX,
    QWEN25_STAGED_PROGRESS_PREFIX,
    QWEN25_STAGED_PASS_PREFIX,
)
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


class ProfileError(ValueError):
    """Raised when counters cannot describe a consistent utilization sample."""


@dataclass(frozen=True)
class MatrixUtilization:
    """Derived 8-PE utilization counters for one cumulative snapshot."""

    physical_pe_count: int
    physical_slot_utilization: float
    logical_step_to_compute_window: float
    matrix_active_to_total: float
    dma_overlap_to_matrix_active: float
    compute_window_to_matrix_active: float
    global_physical_slot_utilization: float
    global_cycle_count: int
    pe_idle_window_cycles: int
    pe_idle_slots: int
    global_pe_idle_slots: int


@dataclass(frozen=True)
class CompositionMacUtilization:
    """Padding efficiency derived from a Qwen2.5 AWQ composition manifest."""

    linear_count: int
    segment_count: int
    matrix_command_count: int
    valid_macs: int
    scheduled_macs: int
    efficiency: float
    aligned_linears: int
    aligned_segments: int
    k_values: tuple[int, ...]
    n_values: tuple[int, ...]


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
    if not line.startswith(SNAPSHOT_PREFIXES):
        return {}
    return {
        key: int(value)
        for key, value in re.findall(r"([a-zA-Z0-9_]+)=([0-9]+)", line)
    }


def parse_staged_token_cycles(line: str) -> int | None:
    """Extract the bare-metal token interval from a staged UART record."""

    if not line.startswith(QWEN25_STAGED_TOKEN_PREFIX):
        return None
    match = re.search(r"(?:^|\s)cycles=([0-9]+)(?:\s|$)", line)
    return int(match.group(1)) if match else None


def matrix_utilization(record: dict[str, int]) -> MatrixUtilization | None:
    """Return matrix utilization, or ``None`` for legacy logs without telemetry.

    ``active_step_cycles`` counts accepted logical 16-lane steps.  The 8-PE
    array executes each full logical step in two physical phases, so its ratio
    to ``compute_window_cycles`` is expected to be 50%.  Physical utilization
    is instead ``active_pe_slots / available_pe_slots``.
    """

    telemetry_keys = {
        "matrix_compute_window_cycles",
        "matrix_active_step_cycles",
        "matrix_active_pe_slots",
        "matrix_available_pe_slots",
        "dma_matrix_overlap_cycles",
    }
    present = telemetry_keys.intersection(record)
    if not present:
        return None
    keys = telemetry_keys | {"sim_cycles", "matrix_active"}
    missing = keys.difference(record)
    if missing:
        raise ProfileError(
            "incomplete matrix utilization telemetry: " + ", ".join(sorted(missing))
        )

    cycles = record["sim_cycles"]
    matrix_active = record["matrix_active"]
    compute_window = record["matrix_compute_window_cycles"]
    active_steps = record["matrix_active_step_cycles"]
    active_slots = record["matrix_active_pe_slots"]
    available_slots = record["matrix_available_pe_slots"]
    overlap = record["dma_matrix_overlap_cycles"]
    global_cycles = record.get("token_cycles", cycles)
    if min(
        cycles,
        matrix_active,
        compute_window,
        active_steps,
        active_slots,
        available_slots,
        overlap,
        global_cycles,
    ) < 0:
        raise ProfileError("matrix utilization counters must be nonnegative")
    if matrix_active > cycles:
        raise ProfileError("matrix_active exceeds sim_cycles")
    if compute_window > matrix_active:
        raise ProfileError("matrix_compute_window_cycles exceeds matrix_active")
    if active_steps > compute_window:
        raise ProfileError("matrix_active_step_cycles exceeds compute window")
    if active_slots > available_slots:
        raise ProfileError("matrix_active_pe_slots exceeds available PE slots")
    if overlap > matrix_active:
        raise ProfileError("DMA/Matrix overlap exceeds matrix_active")
    if compute_window == 0:
        if available_slots != 0 or active_slots != 0 or active_steps != 0:
            raise ProfileError("zero compute window has nonzero PE telemetry")
        physical_pes = 0
    else:
        if available_slots % compute_window:
            raise ProfileError("available PE slots are not an integer per compute cycle")
        physical_pes = available_slots // compute_window

    global_slot_capacity = global_cycles * physical_pes

    def ratio(value: int, total: int) -> float:
        return value / total if total else 0.0

    return MatrixUtilization(
        physical_pe_count=physical_pes,
        physical_slot_utilization=ratio(active_slots, available_slots),
        logical_step_to_compute_window=ratio(active_steps, compute_window),
        matrix_active_to_total=ratio(matrix_active, cycles),
        dma_overlap_to_matrix_active=ratio(overlap, matrix_active),
        compute_window_to_matrix_active=ratio(compute_window, matrix_active),
        global_physical_slot_utilization=ratio(active_slots, global_slot_capacity),
        global_cycle_count=global_cycles,
        pe_idle_window_cycles=matrix_active - compute_window,
        pe_idle_slots=available_slots - active_slots,
        global_pe_idle_slots=max(0, global_slot_capacity - active_slots),
    )


def load_composition_mac_utilization(path: Path) -> CompositionMacUtilization:
    """Validate Qwen2.5 decode tiling and derive non-padding MAC efficiency."""

    manifest_path = path / "composition.json" if path.is_dir() else path
    try:
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ProfileError(f"cannot load composition: {error}") from error
    if not isinstance(document, dict):
        raise ProfileError("composition root must be an object")
    if document.get("format") != "transformer_npu.qwen25_awq_w4a8_composition.v1":
        raise ProfileError("composition is not Qwen2.5 AWQ W4A8 v1")
    linears = document.get("linears")
    segments = document.get("segments")
    coverage = document.get("coverage")
    if not isinstance(linears, list) or not linears:
        raise ProfileError("composition has no linears")
    if not isinstance(segments, list) or not segments:
        raise ProfileError("composition has no segments")
    if not isinstance(coverage, dict):
        raise ProfileError("composition has no coverage object")

    valid_macs = 0
    scheduled_macs = 0
    aligned_linears = 0
    k_values: set[int] = set()
    n_values: set[int] = set()
    referenced_segments: set[int] = set()
    for linear_index, linear in enumerate(linears):
        if not isinstance(linear, dict):
            raise ProfileError(f"linear[{linear_index}] must be an object")
        try:
            k = int(linear["k"])
            n = int(linear["n"])
            group_size = int(linear["group_size"])
            group_count = int(linear["group_count"])
            tile_count = int(linear["tile_count"])
            segment_indices = [int(value) for value in linear["segments"]]
        except (KeyError, TypeError, ValueError) as error:
            raise ProfileError(f"linear[{linear_index}] has invalid shape fields") from error
        if min(k, n, group_size, group_count, tile_count) <= 0:
            raise ProfileError(f"linear[{linear_index}] shape fields must be positive")
        if k % group_size or group_count != k // group_size:
            raise ProfileError(f"linear[{linear_index}] K/AWQ group contract is invalid")
        if tile_count != (n + 15) // 16:
            raise ProfileError(f"linear[{linear_index}] N/tile_count contract is invalid")
        if not segment_indices:
            raise ProfileError(f"linear[{linear_index}] has no segments")

        expected_column = 0
        for segment_index in segment_indices:
            if segment_index < 0 or segment_index >= len(segments):
                raise ProfileError(f"linear[{linear_index}] references an invalid segment")
            if segment_index in referenced_segments:
                raise ProfileError(f"segment[{segment_index}] is referenced more than once")
            referenced_segments.add(segment_index)
            segment = segments[segment_index]
            if not isinstance(segment, dict) or segment.get("linear_index") != linear_index:
                raise ProfileError(f"segment[{segment_index}] linear_index mismatch")
            columns = segment.get("columns")
            if (
                not isinstance(columns, list)
                or len(columns) != 2
                or not all(isinstance(value, int) for value in columns)
            ):
                raise ProfileError(f"segment[{segment_index}] has invalid columns")
            first, stop = columns
            if first != expected_column or stop <= first or stop > n:
                raise ProfileError(f"segment[{segment_index}] columns are not contiguous")
            expected_column = stop
        if expected_column != n:
            raise ProfileError(f"linear[{linear_index}] segments do not cover N")

        k_values.add(k)
        n_values.add(n)
        valid_macs += k * n
        scheduled_macs += ((k + 7) // 8) * 8 * ((n + 15) // 16) * 16
        if k % 8 == 0 and group_size % 8 == 0 and n % 16 == 0:
            aligned_linears += 1

    if referenced_segments != set(range(len(segments))):
        raise ProfileError("composition contains unreferenced segments")
    aligned_segments = sum(
        1
        for segment in segments
        if segment["columns"][0] % 16 == 0
        and segment["columns"][1] % 16 == 0
    )
    try:
        matrix_commands = int(coverage["matrix_command_count"])
    except (KeyError, TypeError, ValueError) as error:
        raise ProfileError("coverage.matrix_command_count is invalid") from error
    if matrix_commands <= 0:
        raise ProfileError("coverage.matrix_command_count must be positive")
    return CompositionMacUtilization(
        linear_count=len(linears),
        segment_count=len(segments),
        matrix_command_count=matrix_commands,
        valid_macs=valid_macs,
        scheduled_macs=scheduled_macs,
        efficiency=valid_macs / scheduled_macs,
        aligned_linears=aligned_linears,
        aligned_segments=aligned_segments,
        k_values=tuple(sorted(k_values)),
        n_values=tuple(sorted(n_values)),
    )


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


def _print_matrix_utilization(record: dict[str, int]) -> None:
    utilization = matrix_utilization(record)
    if utilization is None:
        return
    matrix_active = record["matrix_active"]
    print("\nmatrix_8pe_utilization value percent denominator")
    print("physical_pe_count", utilization.physical_pe_count, "-", "-")
    print(
        "physical_pe_slot_utilization",
        f'{record["matrix_active_pe_slots"]}/{record["matrix_available_pe_slots"]}',
        f"{100.0 * utilization.physical_slot_utilization:.2f}%",
        "available_pe_slots",
    )
    print(
        "global_physical_pe_slot_utilization",
        f'{record["matrix_active_pe_slots"]}/'
        f"({utilization.global_cycle_count}*{utilization.physical_pe_count})",
        f"{100.0 * utilization.global_physical_slot_utilization:.4f}%",
        "token_cycles*physical_pe_count"
        if "token_cycles" in record else "sim_cycles*physical_pe_count",
    )
    print(
        "logical_step_to_compute_window_two_phase_ratio",
        f'{record["matrix_active_step_cycles"]}/{record["matrix_compute_window_cycles"]}',
        f"{100.0 * utilization.logical_step_to_compute_window:.2f}%",
        "compute_window (8-PE two-phase ratio; not bubble rate)",
    )
    print(
        "matrix_active_to_total",
        f'{matrix_active}/{record["sim_cycles"]}',
        f"{100.0 * utilization.matrix_active_to_total:.2f}%",
        "sim_cycles",
    )
    print(
        "dma_matrix_overlap_to_matrix_active",
        f'{record["dma_matrix_overlap_cycles"]}/{matrix_active}',
        f"{100.0 * utilization.dma_overlap_to_matrix_active:.2f}%",
        "matrix_active",
    )
    print(
        "matrix_compute_window_to_matrix_active",
        f'{record["matrix_compute_window_cycles"]}/{matrix_active}',
        f"{100.0 * utilization.compute_window_to_matrix_active:.2f}%",
        "matrix_active",
    )
    print(
        "pe_idle_window_cycles",
        utilization.pe_idle_window_cycles,
        percentage(utilization.pe_idle_window_cycles, matrix_active),
        "matrix_active outside compute window",
    )
    print(
        "pe_idle_slots_inside_compute_window",
        utilization.pe_idle_slots,
        percentage(utilization.pe_idle_slots,
                   record["matrix_available_pe_slots"]),
        "available_pe_slots",
    )
    print(
        "global_pe_idle_slots",
        utilization.global_pe_idle_slots,
        percentage(
            utilization.global_pe_idle_slots,
            utilization.global_cycle_count * utilization.physical_pe_count,
        ),
        "global physical PE slot capacity",
    )


def _print_composition_mac_utilization(
    utilization: CompositionMacUtilization,
) -> None:
    print("\ncomposition_effective_mac_utilization value percent")
    print("decode_rows", 1, "-")
    print("linear_count", utilization.linear_count, "-")
    print("segment_count", utilization.segment_count, "-")
    print("matrix_command_count", utilization.matrix_command_count, "-")
    print("k_values", ",".join(map(str, utilization.k_values)), "-")
    print("n_values", ",".join(map(str, utilization.n_values)), "-")
    print(
        "aligned_linears",
        f"{utilization.aligned_linears}/{utilization.linear_count}",
        percentage(utilization.aligned_linears, utilization.linear_count),
    )
    print(
        "aligned_column_segments",
        f"{utilization.aligned_segments}/{utilization.segment_count}",
        percentage(utilization.aligned_segments, utilization.segment_count),
    )
    print("valid_macs", utilization.valid_macs, "-")
    print("scheduled_macs", utilization.scheduled_macs, "-")
    print(
        "nonpadding_effective_mac_utilization",
        f"{utilization.valid_macs}/{utilization.scheduled_macs}",
        f"{100.0 * utilization.efficiency:.4f}%",
    )


def report_progress(records: list[dict[str, int]]) -> MatrixUtilization | None:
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
        if key not in latest:
            print(key, "-", "-")
            continue
        value = latest[key]
        percent = percentage(value, cycles) if key.endswith("active") else "-"
        print(key, value, percent)
    print("sim_cycles", cycles, "100.00%")
    print("time_at_100mhz_ms", f"{cycles / 100_000:.3f}", "-")
    print("npu_control_gap", max(0, session - engine_busy),
          percentage(max(0, session - engine_busy), cycles))
    print("cpu_side", max(0, cycles - session),
          percentage(max(0, cycles - session), cycles))
    read_beats = latest.get("axi_read_beats")
    write_beats = latest.get("axi_write_beats")
    if read_beats is not None:
        print("npu_axi_read_beat_utilization", read_beats,
              percentage(read_beats, cycles))
    if write_beats is not None:
        print("npu_axi_write_beat_utilization", write_beats,
              percentage(write_beats, cycles))
    if read_beats is not None and write_beats is not None:
        # AXI read and write data channels can transfer independently in one
        # cycle.  Divide by both channel capacities; reporting their sum over
        # one cycle would incorrectly exceed 100% under full-duplex traffic.
        print("npu_axi_full_duplex_beat_utilization",
              read_beats + write_beats,
              percentage(read_beats + write_beats, 2 * cycles))
    if "cpu_instructions" in latest:
        print("cpu_ipc", f"{latest['cpu_instructions'] / cycles:.4f}", "-")
    else:
        print("cpu_ipc", "-", "-")
    if "pe_issues" in latest:
        print("matrix_issue_utilization", latest["pe_issues"],
              percentage(latest["pe_issues"], matrix_active))
    else:
        print("matrix_issue_utilization", "-", "-")
    _print_matrix_utilization(latest)
    if len(records) >= 2:
        previous = records[-2]
        window_cycles = cycles - previous["sim_cycles"]
        print("\nlast_window metric delta percent")
        for key in (
            "accepted", "dma_done", "matrix_done", "complex_done",
            "dma_active", "matrix_active", "complex_active",
            "npu_any_active", "npu_session_active", "pe_issues",
            "axi_read_requests", "axi_read_beats",
            "axi_write_requests", "axi_write_beats",
            "panel_stalls", "dma_l1_stalls", "matrix_l1_stalls",
            "complex_l1_stalls", "cpu_instructions",
        ):
            if key not in latest or key not in previous:
                print(key, "-", "-")
                continue
            delta = latest[key] - previous[key]
            percent = percentage(delta, window_cycles) \
                if key.endswith("active") else "-"
            print(key, delta, percent)
    return matrix_utilization(latest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument(
        "--expected-physical-pes",
        type=int,
        help="fail if PE telemetry does not describe this physical PE count",
    )
    parser.add_argument(
        "--min-physical-slot-utilization",
        type=float,
        help="fail if active/available physical PE slots is below this percent",
    )
    parser.add_argument(
        "--min-global-pe-slot-utilization",
        type=float,
        help=(
            "fail if active slots divided by token_cycles*physical PEs is below "
            "this percent; comparison uses the displayed four-decimal precision"
        ),
    )
    parser.add_argument(
        "--composition",
        type=Path,
        help="Qwen2.5 composition.json or its containing directory",
    )
    parser.add_argument(
        "--min-effective-mac-utilization",
        type=float,
        help="fail if composition non-padding MAC efficiency is below this percent",
    )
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
        token_cycles = [
            parsed for line in text.splitlines()
            if (parsed := parse_staged_token_cycles(line)) is not None
        ]
        if token_cycles:
            progress_records[-1]["token_cycles"] = token_cycles[-1]
        try:
            utilization = report_progress(progress_records)
        except ProfileError as error:
            parser.error(str(error))
        if args.expected_physical_pes is not None:
            if utilization is None:
                parser.error("log has no matrix PE utilization telemetry")
            if utilization.physical_pe_count != args.expected_physical_pes:
                parser.error(
                    "physical PE count "
                    f"{utilization.physical_pe_count} does not match expected "
                    f"{args.expected_physical_pes}"
                )
        if args.min_physical_slot_utilization is not None:
            if utilization is None:
                parser.error("log has no matrix PE utilization telemetry")
            measured = 100.0 * utilization.physical_slot_utilization
            if measured + 1e-12 < args.min_physical_slot_utilization:
                parser.error(
                    f"physical PE slot utilization {measured:.6f}% is below "
                    f"{args.min_physical_slot_utilization:.6f}%"
                )
        if args.min_global_pe_slot_utilization is not None:
            if utilization is None:
                parser.error("log has no matrix PE utilization telemetry")
            if "token_cycles" not in progress_records[-1]:
                parser.error(
                    "global PE slot gate requires a completed staged token cycle marker"
                )
            measured = round(
                100.0 * utilization.global_physical_slot_utilization, 4
            )
            if measured < args.min_global_pe_slot_utilization:
                parser.error(
                    f"global PE slot utilization {measured:.4f}% is below "
                    f"{args.min_global_pe_slot_utilization:.4f}%"
                )
        if args.min_effective_mac_utilization is not None and args.composition is None:
            parser.error("effective MAC utilization gate requires --composition")
        if args.composition is not None:
            try:
                mac_utilization = load_composition_mac_utilization(args.composition)
            except ProfileError as error:
                parser.error(str(error))
            _print_composition_mac_utilization(mac_utilization)
            if args.min_effective_mac_utilization is not None:
                measured = 100.0 * mac_utilization.efficiency
                if measured + 1e-12 < args.min_effective_mac_utilization:
                    parser.error(
                        f"non-padding effective MAC utilization {measured:.6f}% "
                        f"is below {args.min_effective_mac_utilization:.6f}%"
                    )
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
