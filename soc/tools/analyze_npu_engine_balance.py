#!/usr/bin/env python3
"""Analyze measured SoC engine residency without adding overlapping counters.

Progress snapshots are cumulative. A live prefix is deliberately reported as
incomplete, never as a completed token or a measured decode throughput.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re


FIELDS = re.compile(r"\b([a-z_][a-z_0-9]*)=(0x[0-9a-fA-F]+|\d+(?:\.\d+)?)\b")
COMPLEX_PARTITION = (
    "complex_requant", "complex_fp32_requant", "complex_norm",
    "complex_dynamic_a8", "complex_fp32_scale", "complex_other",
)
GROUP_DETAIL = (
    "group_requant_accum_cycles", "group_requant_reduce_cycles",
    "group_requant_final_cycles", "group_requant_profile_cycles",
    "group_requant_activation_cycles", "group_requant_direct_wait_cycles",
    "group_requant_accum_epilogue_cycles",
    "group_requant_reduce_datapath_cycles", "group_requant_final_datapath_cycles",
)
COMPLEX_DETAIL = (
    "complex_online_softmax_pv", "complex_fp32_add", "complex_fp32_sum",
    "complex_fp32_mac", "complex_fp32_reduce_mac", "complex_mixed_fma",
    "complex_fp32_mul_scale_opcode", "complex_act", "complex_softmax",
    "complex_rope", "complex_f2i", "complex_add_rescale",
    "complex_mul_rescale", "complex_argmax",
)
INTERVAL_COUNTERS = (
    "sim_cycles", "dma_active", "matrix_active", "complex_active",
    "matrix_complex_overlap_cycles", "dma_matrix_overlap_cycles",
    "matrix_compute_window_cycles", "matrix_active_pe_slots",
    "matrix_available_pe_slots", "soc_ddr_read_beats", "soc_ddr_write_beats",
    "dma_l1_l1_copy_active_cycles", *GROUP_DETAIL, *COMPLEX_PARTITION,
    *COMPLEX_DETAIL,
)


def fields(line: str) -> dict[str, int | float]:
    return {k: float(v) if "." in v else int(v, 16 if v.startswith("0x") else 10)
            for k, v in FIELDS.findall(line)}


def ratio(numerator: int | float, denominator: int | float) -> float | None:
    return numerator / denominator if denominator else None


def measure(snapshot: dict, *, axi_width: int, clock_mhz: float) -> dict:
    if axi_width not in (64, 128, 256):
        raise ValueError("AXI width must be 64, 128 or 256")
    if not math.isfinite(clock_mhz) or clock_mhz <= 0:
        raise ValueError("clock must be positive and finite")
    total = int(snapshot["sim_cycles"])
    if total <= 0:
        raise ValueError("snapshot must contain a positive observation interval")
    dma, matrix, complex_ = (int(snapshot[k]) for k in
                              ("dma_active", "matrix_active", "complex_active"))
    overlap = int(snapshot["matrix_complex_overlap_cycles"])
    if min(dma, matrix, complex_, overlap) < 0 or max(dma, matrix, complex_) > total:
        raise ValueError("engine counters do not fit the observed interval")
    if overlap > min(matrix, complex_) or matrix + complex_ - overlap > total:
        raise ValueError("Matrix/Complex overlap counters are inconsistent")
    # This partition is mutually exclusive with respect to Matrix/Complex
    # only. DMA can be active in any category, including 'neither'.
    partition = {
        "matrix_without_complex": matrix - overlap,
        "complex_without_matrix": complex_ - overlap,
        "matrix_and_complex": overlap,
        "neither_matrix_nor_complex": total - matrix - complex_ + overlap,
    }
    result = {
        "sim_cycles": total,
        "simulated_seconds": total / (clock_mhz * 1_000_000),
        "host_wall_seconds": snapshot.get("host_wall_seconds"),
        "engine_residency_fraction": {
            "dma": dma / total, "matrix": matrix / total,
            "complex": complex_ / total,
        },
        "matrix_complex_partition_cycles": partition,
        "matrix_complex_partition_fraction": {k: v / total for k, v in partition.items()},
        "overlap_fraction": {
            "matrix_complex_of_total": overlap / total,
            "complex_hidden_by_matrix": ratio(overlap, complex_),
            "dma_matrix_of_total": ratio(snapshot.get("dma_matrix_overlap_cycles", 0), total),
        },
        "matrix_work": {
            "compute_window_fraction_of_total": ratio(snapshot.get("matrix_compute_window_cycles", 0), total),
            "compute_window_fraction_of_matrix_residency": ratio(snapshot.get("matrix_compute_window_cycles", 0), matrix),
            "pe_slot_utilization_inside_retired_compute_windows": ratio(
                snapshot.get("matrix_active_pe_slots", 0),
                snapshot.get("matrix_available_pe_slots", 0)),
        },
        "group_requant_fraction_of_total_not_additive": {
            k: snapshot[k] / total for k in GROUP_DETAIL if k in snapshot
        },
        "complex_opcode_fraction_of_total": {
            k: snapshot[k] / total for k in COMPLEX_PARTITION if k in snapshot
        },
        "complex_opcode_fraction_of_complex_residency": {
            k: ratio(snapshot[k], complex_) for k in COMPLEX_PARTITION if k in snapshot
        },
        "complex_opcode_detail_fraction_of_total_not_additive_with_partition": {
            k: snapshot[k] / total for k in COMPLEX_DETAIL if k in snapshot
        },
        "ddr": {},
    }
    for direction in ("read", "write"):
        beat_key = f"soc_ddr_{direction}_beats"
        if beat_key in snapshot:
            beats = int(snapshot[beat_key])
            if not 0 <= beats <= total:
                raise ValueError(f"{beat_key} exceeds one physical beat per cycle")
            result["ddr"][f"{direction}_beat_occupancy"] = beats / total
            result["ddr"][f"{direction}_allocated_bus_bytes"] = beats * axi_width // 8
            result["ddr"][f"{direction}_allocated_GB_per_s"] = (
                beats / total * axi_width / 8 * clock_mhz / 1000)
    # DMA residency includes copies wholly within L1. It is not a DDR busy
    # counter, even if the scheduler labels all these commands as DMA work.
    copy_key = "dma_l1_l1_copy_active_cycles"
    if copy_key in snapshot:
        copies = int(snapshot[copy_key])
        if not 0 <= copies <= total:
            raise ValueError("L1 copy residency does not fit the observed interval")
        result["dma_internal"] = {
            "l1_copy_active_cycles": copies,
            "l1_copy_fraction_of_total": copies / total,
            "l1_copy_fraction_of_dma_residency": ratio(copies, dma),
        }
    if all(k in snapshot for k in COMPLEX_PARTITION):
        result["complex_partition_residual_cycles"] = complex_ - sum(
            int(snapshot[k]) for k in COMPLEX_PARTITION)
    result["counter_semantics"] = [
        "Engine residency includes reads, waits, arithmetic, stores and task control; it is not arithmetic utilization.",
        "The four Matrix/Complex categories sum to total; DMA may overlap any category.",
        "Group phase/detail counters are nested; never sum this table as exclusive stages.",
        "PE window counters accumulate at Matrix completion and exclude unfinished commands.",
        "DDR occupancy counts physical beats, not useful payload bytes of narrow CPU transfers.",
        "DMA L1-to-L1 copies consume local memory service, not DDR payload bandwidth.",
    ]
    return result


def interval_measure(start: dict, end: dict, *, axi_width: int, clock_mhz: float) -> dict:
    """Subtract only known cumulative counters, never a PC or current state.

    Exact sampled endpoints make the interval reproducible. An interval may
    cross tasks or prompt tokens and does not by itself measure a decode token.
    """
    if end["sim_cycles"] <= start["sim_cycles"]:
        raise ValueError("interval end must follow its start")
    delta = {}
    for key in INTERVAL_COUNTERS:
        if (key in start) != (key in end):
            raise ValueError(f"interval counter is missing at one endpoint: {key}")
        if key in start:
            delta[key] = end[key] - start[key]
            if delta[key] < 0:
                raise ValueError(f"interval counter decreased: {key}")
    if "host_wall_seconds" in start and "host_wall_seconds" in end:
        delta["host_wall_seconds"] = end["host_wall_seconds"] - start["host_wall_seconds"]
        if delta["host_wall_seconds"] < 0:
            raise ValueError("interval host clock decreased")
    return dict(start_sim_cycle=start["sim_cycles"], end_sim_cycle=end["sim_cycles"],
                measurement=measure(delta, axi_width=axi_width, clock_mhz=clock_mhz),
                scope="sampled counter interval; not necessarily a complete token")


def audit(text: str, *, axi_width: int, clock_mhz: float,
          start_cycle: int | None = None, end_cycle: int | None = None) -> dict:
    snapshots = []
    turns = {}
    tokens = {}
    input_boundaries = []
    previous_input = None
    # A concurrently running writer may be partway through its last record.
    # Never treat a half-written progress line as a complete snapshot.
    lines = text.splitlines()
    if text and not text.endswith("\n"):
        lines = lines[:-1]
    for line in lines:
        if "_PROGRESS sim_cycles=" in line:
            snapshot = fields(line)
            if snapshots and snapshot["sim_cycles"] <= snapshots[-1]["sim_cycles"]:
                raise ValueError("log has repeated/reset progress clocks; split runs before analysis")
            snapshots.append(snapshot)
        elif line.startswith("SOC_QWEN25_CHAT_INPUT_READY "):
            marker = fields(line)
            # UART can mirror a line. Do not double count its index.
            if marker != previous_input:
                lower = int(snapshots[-1]["sim_cycles"]) if snapshots else 0
                input_boundaries.append(dict(index=marker["index"], lower_cycle_bound=lower))
                previous_input = marker
        elif line.startswith("SOC_QWEN25_CHAT_TOKEN "):
            token = fields(line)
            key = (token["turn"], token["index"])
            if key in tokens and tokens[key] != token:
                raise ValueError("conflicting mirrored token record")
            tokens[key] = token
        elif line.startswith("SOC_QWEN25_CHAT_TURN_END "):
            turn = fields(line)
            key = turn["turn"]
            if key in turns and turns[key] != turn:
                raise ValueError("conflicting mirrored turn record")
            turns[key] = turn
    if not snapshots:
        raise ValueError("no cumulative RTL chat progress snapshots found")
    measurements = measure(snapshots[-1], axi_width=axi_width, clock_mhz=clock_mhz)
    completed = []
    for turn in turns.values():
        cycles = int(turn["wall_cycles"])
        completed.append(dict(turn, uart_turn_token_per_s=(
            turn["generated_tokens"] * clock_mhz * 1_000_000 / cycles if cycles else None)))
    report = {
        "schema": "transformer_npu.engine_balance.v1",
        "scope": "completed turns plus current live prefix" if turns else "incomplete live prefill/decode prefix",
        "axi_width_bits": axi_width,
        "clock_mhz": clock_mhz,
        "cumulative": measurements,
        "completed_uart_turns": completed,
        "generated_token_records": len(tokens),
        "input_boundaries_bracketed_not_exact": input_boundaries,
        "acceptance_complete": False,
        "notes": [
            "No token/s is inferred from INPUT_READY counts or an unfinished progress window.",
            "UART turn rate includes prompt prefill and UART drain; generated count may include EOS.",
            "A completed performance counter interval alone does not prove semantic correctness.",
        ],
    }
    if end_cycle is not None and start_cycle is None:
        raise ValueError("end cycle requires a start cycle")
    if start_cycle is not None:
        endpoints = {int(s["sim_cycles"]): s for s in snapshots}
        end_cycle = end_cycle if end_cycle is not None else int(snapshots[-1]["sim_cycles"])
        if start_cycle not in endpoints or end_cycle not in endpoints:
            raise ValueError("interval endpoints must be exact complete progress snapshots")
        report["interval"] = interval_measure(endpoints[start_cycle], endpoints[end_cycle],
                                               axi_width=axi_width, clock_mhz=clock_mhz)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--axi-width", type=int, required=True, choices=(64, 128, 256))
    parser.add_argument("--clock-mhz", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-cycle", type=int, help="exact sampled interval start")
    parser.add_argument("--end-cycle", type=int, help="exact sampled end; defaults to last snapshot")
    args = parser.parse_args()
    report = audit(args.log.read_text(errors="replace"), axi_width=args.axi_width,
                   clock_mhz=args.clock_mhz, start_cycle=args.start_cycle, end_cycle=args.end_cycle)
    report["log_path"] = str(args.log.resolve())
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    summary = {"output": str(args.output), "cycles": report["cumulative"]["sim_cycles"],
               "cumulative_cycles": report["cumulative"]["sim_cycles"],
               "completed_turns": len(report["completed_uart_turns"])}
    if "interval" in report:
        summary["interval_cycles"] = report["interval"]["measurement"]["sim_cycles"]
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
