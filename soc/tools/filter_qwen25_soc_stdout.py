#!/usr/bin/env python3
"""Create a readable stdout view from a Qwen2.5 SoC raw simulator log.

The Verilator chat harness writes one very wide progress record for every
sample.  This filter keeps protocol/chat records verbatim, deduplicates
adjacent UART mirrors, and reduces progress records to the fields useful for
tracking completion and interrupt delivery.  With ``--follow`` it can be run
beside a still-running simulation.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path


PROGRESS_PREFIX = "VERILATOR_SOC_QWEN25_CHAT_PROGRESS "
KEEP_PREFIXES = (
    "SOC_QWEN25_CHAT_READY ",
    "SOC_DDR_MODEL ",
    "SOC_QWEN25_CHAT_TURN_BEGIN ",
    "SOC_QWEN25_CHAT_INPUT_READY ",
    "SOC_QWEN25_CHAT_TOKEN ",
    "SOC_QWEN25_CHAT_TURN_END ",
    "SOC_QWEN25_CHAT_CLEARED",
    "SOC_QWEN25_CHAT_EXIT",
    "SOC_QWEN25_CHAT_FAIL",
    "SOC_QWEN25_PROGRAM_FAIL",
    "VERILATOR_SOC_QWEN25_CHAT_PASS ",
    "VERILATOR_SOC_QWEN25_CHAT_TIMEOUT ",
    "VERILATOR_SOC_QWEN25_CHAT_FAIL ",
    "VERILATOR_SOC_QWEN25_CHAT_PROTOCOL_FAIL ",
)
PROGRESS_FIELDS = (
    "sim_cycles",
    "host_wall_seconds",
    "program_fetched",
    "program_processed",
    "program_submitted",
    "program_completed",
    "program_state",
    "program_outstanding",
    "completion",
    "npu_irq",
    "plic_irq",
    "npu_irq_status",
    "program_error_status",
    "pc",
)
FIELD_RE = re.compile(r"(?:^| )([a-z_]+)=([^ ]+)")


def compact_progress(line: str) -> str:
    values = dict(FIELD_RE.findall(line))
    return "[PROGRESS] " + " ".join(
        f"{field}={values[field]}" for field in PROGRESS_FIELDS if field in values
    )


def filtered_line(line: str) -> str | None:
    line = line.rstrip("\n")
    if line.startswith(PROGRESS_PREFIX):
        return compact_progress(line)
    if line.startswith(KEEP_PREFIXES):
        return "[CHAT] " + line
    return None


def write_filtered(source: Path, output: Path, follow: bool, poll_seconds: float) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open("r", encoding="utf-8", errors="replace") as input_stream, \
         output.open("w", encoding="utf-8", buffering=1) as output_stream:
        output_stream.write("===== QWEN25 SOC FILTERED STDOUT =====\n")
        output_stream.write(
            "[CHAT] protocol and token records; [PROGRESS] compact execution state\n"
        )
        output_stream.flush()
        previous: str | None = None
        while True:
            raw = input_stream.readline()
            if raw:
                rendered = filtered_line(raw)
                if rendered is not None and rendered != previous:
                    output_stream.write(rendered + "\n")
                    output_stream.flush()
                    previous = rendered
                continue
            if not follow:
                break
            time.sleep(poll_seconds)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="raw SoC simulator log")
    parser.add_argument("output", type=Path, help="filtered stdout log")
    parser.add_argument("--follow", action="store_true", help="follow a growing log")
    parser.add_argument("--poll-seconds", type=float, default=0.5)
    args = parser.parse_args()
    if args.poll_seconds <= 0:
        parser.error("--poll-seconds must be positive")
    write_filtered(args.source, args.output, args.follow, args.poll_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
