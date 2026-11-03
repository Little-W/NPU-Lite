#!/usr/bin/env python3
"""Measure UART-visible decode latency and bounded performance-counter windows.

Stage counters can overlap; their shares are not an additive time breakdown.
Only samples strictly inside a turn's decode window are differenced. No
prefill/previous-turn counters are charged to that window.
"""
from __future__ import annotations

import argparse
import codecs
import json
import re
from pathlib import Path

PREFIX = "SOC_QWEN25_CHAT_TOKEN "
PROGRESS = "VERILATOR_SOC_QWEN25_CHAT_PROGRESS "
COUNTERS = (
    "dma_active", "matrix_active", "complex_active",
    "matrix_complex_overlap_cycles", "soc_ddr_read_bytes", "soc_ddr_write_bytes",
    "group_requant_accum_cycles", "group_requant_reduce_cycles",
    "group_requant_final_cycles", "group_requant_profile_cycles",
    "group_requant_accum_epilogue_cycles", "matrix_compute_window_cycles",
    "matrix_active_pe_slots", "matrix_available_pe_slots",
)


def fields(line: str) -> dict[str, int]:
    return {k: int(v) for k, v in re.findall(r"\b([a-z_]+)=(\d+)\b", line)}


def analyze(lines, clock_hz: int = 200_000_000, target_tps: float = 10,
            data_bytes: int = 32) -> dict:
    if clock_hz <= 0 or target_tps <= 0 or data_bytes <= 0:
        raise ValueError("clock, target and bus bytes must be positive")
    turns: dict[int, dict] = {}
    samples: list[dict[str, int]] = []
    errors = []
    for line in lines:
        if line.startswith(PROGRESS):
            row = fields(line)
            if "sim_cycles" in row:
                samples.append(row)
        elif line.startswith(PREFIX):
            row = fields(line)
            turn = row.get("turn", 0)
            state = turns.setdefault(turn, {"events": [], "text": "",
                "decoder": codecs.getincrementaldecoder("utf-8")("strict"),
                "next_index": 0, "payload_tokens": 0, "visible": []})
            index = row.get("index", -1)
            if index < state["next_index"]:
                continue
            if index != state["next_index"]:
                errors.append(f"turn {turn}: token gap at {index}")
            state["next_index"] = index + 1
            state["events"].append(row)
            match = re.search(r"\btext_hex=([0-9a-f]*)(?: |$)", line)
            if row.get("uart_text") != 1 or match is None:
                errors.append(f"turn {turn}: missing UART bytes")
                continue
            raw = bytes.fromhex(match[1])
            if len(raw) != row.get("text_bytes"):
                errors.append(f"turn {turn}: byte count mismatch")
                continue
            if raw:
                state["payload_tokens"] += 1
            try:
                piece = state["decoder"].decode(raw)
            except UnicodeDecodeError:
                errors.append(f"turn {turn}: invalid UTF-8")
                continue
            state["text"] += piece
            if piece:
                state["visible"].append((row, state["payload_tokens"]))
        elif line.startswith("SOC_QWEN25_CHAT_TURN_END "):
            row = fields(line)
            state = turns.get(row.get("turn", 0))
            if state is not None:
                state["summary"] = row
                if row.get("generated_tokens") != len(state["events"]):
                    errors.append(f"turn {row.get('turn')}: incomplete TURN_END")
        elif "SOC_QWEN25_CHAT_FAIL" in line or "PROTOCOL_FAIL" in line:
            errors.append(line.strip())
    result = {"clock_hz": clock_hz, "target_token_s": target_tps,
              "budget_cycles_per_token": clock_hz / target_tps,
              "turns": {}, "errors": errors}
    for turn, state in turns.items():
        item = {"generated_tokens": len(state["events"]), "text": state["text"],
                "turn_ended": "summary" in state}
        if len(state["visible"]) >= 2:
            (first, n0), (last, n1) = state["visible"][0], state["visible"][-1]
            elapsed = last["text_complete_cycle"] - first["text_complete_cycle"]
            if elapsed > 0:
                cycles = elapsed / (n1 - n0)
                item.update(decode_token_s=clock_hz / cycles,
                            cycles_per_token=cycles,
                            required_cycle_reduction=max(0., 1. - clock_hz / target_tps / cycles))
            # Conservative inner interval: no interpolation across token boundaries.
            inner = [s for s in samples
                     if first["text_complete_cycle"] <= s["sim_cycles"] <= last["text_complete_cycle"]]
            if len(inner) >= 2:
                a, b = inner[0], inner[-1]
                duration = b["sim_cycles"] - a["sim_cycles"]
                delta = {k: b[k]-a[k] for k in COUNTERS if k in a and k in b}
                if duration > 0 and all(v >= 0 for v in delta.values()):
                    item["counter_window_cycles"] = duration
                    item["counter_deltas"] = delta
                    item["overlapping_stage_shares"] = {
                        k: v / duration for k, v in delta.items()
                        if k.endswith("cycles") or k.endswith("active")}
                    item["ddr_payload_utilization"] = (
                        delta.get("soc_ddr_read_bytes", 0) + delta.get("soc_ddr_write_bytes", 0)) / (duration * data_bytes)
                    if delta.get("matrix_available_pe_slots", 0):
                        item["matrix_window_pe_utilization"] = delta.get("matrix_active_pe_slots", 0) / delta["matrix_available_pe_slots"]
        result["turns"][str(turn)] = item
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--clock-mhz", type=int, default=200)
    parser.add_argument("--target-token-s", type=float, default=10)
    parser.add_argument("--bus-bytes", type=int, default=32)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with args.log.open(errors="replace") as source:
        result = analyze(source, args.clock_mhz * 1_000_000, args.target_token_s, args.bus_bytes)
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
