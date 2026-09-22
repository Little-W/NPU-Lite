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
import json
import re
import time
from pathlib import Path
from typing import Any


PROGRESS_PREFIX = "VERILATOR_SOC_QWEN25_CHAT_PROGRESS "
TOKEN_PREFIX = "SOC_QWEN25_CHAT_TOKEN "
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


class IncrementalDecoder:
    def __init__(self, tokenizer: Any | None) -> None:
        self.tokenizer = tokenizer
        self.turn: int | None = None
        self.ids: list[int] = []
        self.text = ""

    def push(self, line: str) -> str:
        if self.tokenizer is None:
            return ""
        values = dict(FIELD_RE.findall(line))
        try:
            turn = int(values["turn"])
            index = int(values["index"])
            token = int(values["token"])
        except (KeyError, ValueError):
            return ""
        if self.turn != turn or index == 0:
            self.turn = turn
            self.ids = []
            self.text = ""
        if index != len(self.ids):
            return ""
        self.ids.append(token)
        decoded = self.tokenizer.decode(
            self.ids, skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        suffix = decoded[len(self.text):] if decoded.startswith(self.text) else decoded
        self.text = decoded
        return suffix


def write_filtered(
    source: Path,
    output: Path,
    follow: bool,
    poll_seconds: float,
    tokenizer: Any | None,
    uart_only: bool,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open("r", encoding="utf-8", errors="replace") as input_stream, \
         output.open("w", encoding="utf-8", buffering=1) as output_stream:
        if uart_only:
            output_stream.write(
                "Qwen2.5-0.5B-Instruct INT4 SoC UART 输出（实时重建）\n"
            )
        else:
            output_stream.write("===== QWEN25 SOC FILTERED STDOUT =====\n")
            output_stream.write(
                "[CHAT] protocol and token records; [PROGRESS] compact execution state\n"
            )
        output_stream.flush()
        previous: str | None = None
        decoder = IncrementalDecoder(tokenizer)
        while True:
            raw = input_stream.readline()
            if raw:
                rendered = filtered_line(raw)
                if uart_only:
                    rendered = None
                    line = raw.rstrip("\n")
                    if line.startswith("SOC_QWEN25_CHAT_READY "):
                        rendered = "[UART] " + line
                    elif line.startswith("SOC_QWEN25_CHAT_TURN_BEGIN "):
                        rendered = "\nQwen> "
                    elif line.startswith(TOKEN_PREFIX):
                        piece = decoder.push(line)
                        rendered = piece if piece else ""
                    elif line.startswith("SOC_QWEN25_CHAT_TURN_END "):
                        rendered = "\n[SoC] " + line
                    elif line.startswith("SOC_QWEN25_CHAT_FAIL"):
                        rendered = "\n[SoC][FAIL] " + line
                    elif line.startswith("SOC_QWEN25_CHAT_EXIT"):
                        rendered = "\n[SoC] " + line
                    if rendered == "":
                        continue
                if rendered is not None and raw.startswith(TOKEN_PREFIX):
                    if not uart_only:
                        piece = decoder.push(raw.rstrip("\n"))
                        if piece:
                            rendered += " text=" + json.dumps(piece, ensure_ascii=False)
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
    parser.add_argument(
        "--tokenizer", type=Path,
        help="optional local HuggingFace tokenizer for decoded token text",
    )
    parser.add_argument(
        "--uart-only", action="store_true",
        help="emit terminal-style UART text without progress telemetry",
    )
    args = parser.parse_args()
    if args.poll_seconds <= 0:
        parser.error("--poll-seconds must be positive")
    tokenizer = None
    if args.tokenizer is not None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer, local_files_only=True
        )
    write_filtered(
        args.source, args.output, args.follow, args.poll_seconds, tokenizer,
        args.uart_only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
