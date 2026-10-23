#!/usr/bin/env python3
"""Compare RTL residual checkpoints with a complete CModel prefill-position run.

The input trace must select only the final residual chunks for each layer.
This is a numerical diagnostic; it neither accepts a chat package nor measures
generation throughput.  The .info file is written after its RAM snapshot and
serves as the completion marker, so a live writer cannot look like a mismatch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import time


def compare(prefix: Path, expected: bytes, layers: int, elements: int,
            base: int, chunks: int) -> dict:
    width = elements * 2
    if len(expected) != 4 + layers * width:
        raise ValueError("CModel file must contain token-u32 and every INT16 layer")
    results = []
    for layer in range(layers):
        records = [Path(f"{prefix}.{layer * chunks + chunk:04d}")
                   for chunk in range(chunks)]
        if not all(Path(str(record) + ".info").is_file() for record in records):
            break
        covered = bytearray(width)
        progress = 0
        for record in records:
            info = Path(str(record) + ".info").read_bytes()
            desc = Path(str(record) + ".desc").read_bytes()
            if len(info) != 20 or len(desc) != 256:
                raise ValueError(f"invalid completed trace record: {record}")
            opcode, command, status, lo, hi = struct.unpack("<5I", info)
            rows, length = struct.unpack_from("<2I", desc, 0x40)
            address = struct.unpack_from("<Q", desc, 0x20)[0]
            numeric = struct.unpack_from("<I", desc, 0x38)[0]
            # These checkpoints are contiguous, one-row INT16 residual outputs.
            if status or rows != 1 or (numeric >> 6) & 3 != 3:
                raise ValueError(f"invalid residual task {command}, opcode {opcode:#x}")
            first = address - base
            stop = first + length * 2
            if first < 0 or stop > width or any(covered[first:stop]):
                raise ValueError("residual chunks overlap or exceed the layer output")
            covered[first:stop] = b"\x01" * (stop - first)
            progress += lo | hi << 32
        if not all(covered) or progress != elements:
            raise ValueError("residual chunks do not cover the complete layer")
        actual = Path(str(records[-1]) + ".after").read_bytes()
        if len(actual) != 2 * 1024 * 1024 or base + width > len(actual):
            raise ValueError("completed L1 snapshot must cover the configured 2 MiB")
        actual = actual[base:base + width]
        teacher = expected[4 + layer * width:4 + (layer + 1) * width]
        mismatches = [i for i in range(elements)
                      if actual[i * 2:i * 2 + 2] != teacher[i * 2:i * 2 + 2]]
        row = dict(layer=layer, elements=elements,
                   mismatched_elements=len(mismatches), exact_match=not mismatches)
        if mismatches:
            first = mismatches[0]
            row.update(first_element=first,
                       expected=struct.unpack_from("<h", teacher, first * 2)[0],
                       actual=struct.unpack_from("<h", actual, first * 2)[0])
        results.append(row)
        if mismatches:
            break
    failed = any(not row["exact_match"] for row in results)
    return dict(diagnostic_only=True, completed_layers=len(results),
                required_layers=layers, elements_per_layer=elements,
                first_mismatching_layer=next((r["layer"] for r in results
                                              if not r["exact_match"]), None),
                complete=len(results) == layers and not failed,
                layers=results)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-prefix", type=Path, required=True)
    parser.add_argument("--cmodel-output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=24)
    parser.add_argument("--elements", type=int, default=896)
    parser.add_argument("--output-base", type=lambda x: int(x, 0), default=883712)
    parser.add_argument("--chunks-per-layer", type=int, default=4)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--sim-pid-file", type=Path)
    args = parser.parse_args()
    if min(args.layers, args.elements, args.chunks_per_layer) < 1:
        parser.error("layer, element and chunk counts must be positive")
    expected = args.cmodel_output.read_bytes()
    previous = -1
    while True:
        report = compare(args.trace_prefix, expected, args.layers, args.elements,
                         args.output_base, args.chunks_per_layer)
        report["cmodel_output_sha256"] = hashlib.sha256(expected).hexdigest()
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        if report["completed_layers"] != previous:
            print(json.dumps(report, ensure_ascii=False), flush=True)
            previous = report["completed_layers"]
        if report["first_mismatching_layer"] is not None:
            return 1
        if report["complete"]:
            return 0
        if not args.watch:
            return 2
        if args.sim_pid_file and args.sim_pid_file.is_file():
            pid = int(args.sim_pid_file.read_text().strip())
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                print("simulation ended before all layer checkpoints", flush=True)
                return 2
        time.sleep(10)


if __name__ == "__main__":
    raise SystemExit(main())
