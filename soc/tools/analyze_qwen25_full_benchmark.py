#!/usr/bin/env python3
"""Validate and summarize a completed Q25FUL1 three-turn SoC log."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path


CLOCK_HZ = 200_000_000
_FIELD = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")


class BenchmarkError(ValueError):
    """The log does not contain a complete full-graph benchmark."""


def _fields(line: str) -> dict[str, str]:
    return dict(_FIELD.findall(line))


def _integer(row: dict[str, str], name: str, *, minimum: int = 0) -> int:
    try:
        value = int(row[name], 0)
    except (KeyError, ValueError) as error:
        raise BenchmarkError(f"missing or invalid {name}") from error
    if value < minimum:
        raise BenchmarkError(f"{name} must be >= {minimum}")
    return value


def analyze(text: str, *, clock_hz: int = CLOCK_HZ) -> dict[str, object]:
    if clock_hz <= 0:
        raise BenchmarkError("clock_hz must be positive")
    lines = text.splitlines()
    if any("SOC_QWEN25_FULL_FAIL" in line for line in lines):
        raise BenchmarkError("SoC application reported failure")
    if not any(line.startswith("SOC_QWEN25_FULL_PASS ") for line in lines):
        raise BenchmarkError("missing Q25FUL1 application pass marker")
    if not any(line.startswith("VERILATOR_SOC_QWEN25_FULL_PASS ") for line in lines):
        raise BenchmarkError("missing completed DDR SoC simulation marker")

    phases: dict[tuple[int, str], dict[str, str]] = {}
    turn_ends: dict[int, dict[str, str]] = {}
    samples: dict[int, list[dict[str, str]]] = {}
    text_samples: dict[int, list[dict[str, str]]] = {}
    for line in lines:
        if line.startswith("SOC_QWEN25_FULL_PHASE_END "):
            row = _fields(line)
            phases[(_integer(row, "turn", minimum=1), row.get("phase", ""))] = row
        elif line.startswith("SOC_QWEN25_FULL_TOKEN_PERF "):
            row = _fields(line)
            samples.setdefault(_integer(row, "turn", minimum=1), []).append(row)
        elif line.startswith("VERILATOR_SOC_QWEN25_FULL_TEXT_TOKEN "):
            row = _fields(line)
            text_samples.setdefault(
                _integer(row, "turn", minimum=1), []
            ).append(row)
        elif line.startswith("SOC_QWEN25_FULL_TURN_END "):
            row = _fields(line)
            turn_ends[_integer(row, "turn", minimum=1)] = row

    if set(turn_ends) != {1, 2, 3}:
        raise BenchmarkError("benchmark must contain exactly three completed turns")

    turns: list[dict[str, object]] = []
    total_generated = 0
    total_generation_cycles = 0
    total_npu_generation_cycles = 0
    total_decode_tokens = 0
    total_decode_cycles = 0
    total_program_cycles = 0
    for turn in (1, 2, 3):
        prefill = phases.get((turn, "prefill"))
        decode = phases.get((turn, "decode"))
        if prefill is None or decode is None:
            raise BenchmarkError(f"turn {turn} is missing prefill/decode phase data")
        end = turn_ends[turn]
        generated = _integer(end, "generated_tokens", minimum=1)
        first_cycles = _integer(end, "first_token_cycles", minimum=1)
        decode_cycles = _integer(end, "decode_cycles")
        generation_cycles = _integer(end, "generation_cycles", minimum=1)
        if generation_cycles != first_cycles + decode_cycles:
            raise BenchmarkError(f"turn {turn} generation cycle accounting is inconsistent")
        if decode_cycles != _integer(decode, "program_cycles"):
            raise BenchmarkError(f"turn {turn} decode phase cycle accounting is inconsistent")
        token_samples = samples.get(turn, [])
        if len(token_samples) != generated:
            raise BenchmarkError(f"turn {turn} lacks per-token performance samples")
        indexes = [_integer(sample, "index") for sample in token_samples]
        if indexes != list(range(generated)):
            raise BenchmarkError(f"turn {turn} token samples are not contiguous")
        sample_cycles = [
            _integer(sample, "program_cycles", minimum=1) for sample in token_samples
        ]
        if sum(sample_cycles) != generation_cycles:
            raise BenchmarkError(f"turn {turn} token samples do not sum to generation cycles")
        contexts = [_integer(sample, "context_length", minimum=1) for sample in token_samples]
        if contexts != sorted(contexts) or len(set(contexts)) != len(contexts):
            raise BenchmarkError(f"turn {turn} context lengths are not increasing")
        visible_samples = text_samples.get(turn, [])
        if len(visible_samples) != generated:
            raise BenchmarkError(
                f"turn {turn} lacks completed UART text-token samples"
            )
        visible_indexes = [_integer(sample, "index") for sample in visible_samples]
        if visible_indexes != list(range(generated)):
            raise BenchmarkError(f"turn {turn} UART text-token samples are not contiguous")
        visible_cycles = [
            _integer(sample, "interval_cycles", minimum=1)
            for sample in visible_samples
        ]
        complete_cycles = [
            _integer(sample, "text_complete_cycle", minimum=1)
            for sample in visible_samples
        ]
        if (complete_cycles != sorted(complete_cycles) or
                len(set(complete_cycles)) != len(complete_cycles)):
            raise BenchmarkError(f"turn {turn} UART text completion times are not increasing")
        visible_generation_cycles = sum(visible_cycles)
        prefill_cycles = _integer(prefill, "program_cycles", minimum=1)
        program_cycles = prefill_cycles + decode_cycles
        decode_tokens = generated - 1
        turns.append(
            {
                "turn": turn,
                "generated_tokens": generated,
                "prefill_cycles": prefill_cycles,
                "first_token_cycles": first_cycles,
                "decode_cycles": decode_cycles,
                "npu_generation_cycles": generation_cycles,
                "npu_program_generation_token_per_s": (
                    generated * clock_hz / generation_cycles
                ),
                "generation_cycles": visible_generation_cycles,
                "generation_token_per_s": (
                    generated * clock_hz / visible_generation_cycles
                ),
                "steady_decode_token_per_s": (
                    decode_tokens * clock_hz / sum(visible_cycles[1:])
                    if decode_tokens and sum(visible_cycles[1:])
                    else None
                ),
                "end_to_end_token_per_s_including_prefill": (
                    generated * clock_hz / program_cycles
                ),
                "first_context_length": contexts[0],
                "last_context_length": contexts[-1],
                "minimum_token_per_s": clock_hz / max(visible_cycles),
                "maximum_token_per_s": clock_hz / min(visible_cycles),
                "uart_text_bytes": sum(
                    _integer(sample, "text_bytes") for sample in visible_samples
                ),
                "last_text_complete_cycle": complete_cycles[-1],
            }
        )
        total_generated += generated
        total_generation_cycles += visible_generation_cycles
        total_npu_generation_cycles += generation_cycles
        total_decode_tokens += decode_tokens
        total_decode_cycles += sum(visible_cycles[1:])
        total_program_cycles += program_cycles

    return {
        "format": "transformer_npu.qwen25_full_soc_benchmark.v2",
        "clock_hz": clock_hz,
        "validation_scope": "complete Q25FUL1 three-turn DDR SoC conversation",
        "turns": turns,
        "aggregate": {
            "generated_tokens": total_generated,
            "generation_cycles": total_generation_cycles,
            "generation_token_per_s": total_generated * clock_hz / total_generation_cycles,
            "npu_generation_cycles": total_npu_generation_cycles,
            "npu_program_generation_token_per_s": (
                total_generated * clock_hz / total_npu_generation_cycles
            ),
            "steady_decode_tokens": total_decode_tokens,
            "steady_decode_cycles": total_decode_cycles,
            "steady_decode_token_per_s": (
                total_decode_tokens * clock_hz / total_decode_cycles
                if total_decode_tokens and total_decode_cycles
                else None
            ),
            "program_cycles_including_prefill": total_program_cycles,
            "npu_program_token_per_s_including_prefill": (
                total_generated * clock_hz / total_program_cycles
            ),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--clock-hz", type=int, default=CLOCK_HZ)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-generation-tps", type=float)
    args = parser.parse_args(argv)
    report = analyze(args.log.read_text(encoding="utf-8"), clock_hz=args.clock_hz)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    required = args.require_generation_tps
    observed = report["aggregate"]["generation_token_per_s"]
    if required is not None and observed < required:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
