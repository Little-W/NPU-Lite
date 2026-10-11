#!/usr/bin/env python3
"""Count non-comment source lines in synthesizable SystemVerilog modules."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


def without_comments(source: str) -> str:
    """Remove SV comments while preserving strings and physical newlines."""
    out: list[str] = []
    i = 0
    state = "code"
    while i < len(source):
        ch = source[i]
        nxt = source[i + 1] if i + 1 < len(source) else ""
        if state == "code":
            if ch == '"':
                out.append(ch)
                state = "string"
            elif ch == "/" and nxt == "/":
                out.extend("  ")
                i += 1
                state = "line_comment"
            elif ch == "/" and nxt == "*":
                out.extend("  ")
                i += 1
                state = "block_comment"
            else:
                out.append(ch)
        elif state == "string":
            out.append(ch)
            if ch == "\\" and nxt:
                out.append(nxt)
                i += 1
            elif ch == '"':
                state = "code"
        elif state == "line_comment":
            if ch == "\n":
                out.append(ch)
                state = "code"
            else:
                out.append(" ")
        else:  # block_comment
            if ch == "*" and nxt == "/":
                out.extend("  ")
                i += 1
                state = "code"
            else:
                out.append("\n" if ch == "\n" else " ")
        i += 1
    return "".join(out)


def module_counts(root: Path) -> list[tuple[int, str, Path]]:
    results: list[tuple[int, str, Path]] = []
    excluded = {"tb", "build_npu_rtl_verilator_gen", ".work"}
    for path in sorted(root.rglob("*.sv")):
        if path.name.startswith("tb_") or any(part in excluded for part in path.parts):
            continue
        source = without_comments(path.read_text(errors="replace"))
        for match in re.finditer(
            r"\bmodule\s+([A-Za-z_$][\w$]*)\b.*?\bendmodule\b",
            source,
            flags=re.DOTALL,
        ):
            body = match.group(0)
            count = sum(bool(line.strip()) for line in body.splitlines())
            results.append((count, match.group(1), path))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args()
    rows = module_counts(args.root)
    over = sorted((row for row in rows if row[0] > args.limit), reverse=True)
    for count, name, path in sorted(rows, key=lambda row: (row[1], str(row[2]))):
        mark = "OVER" if count > args.limit else "OK"
        print(f"{mark:5} {count:5} {name:40} {path.relative_to(args.root)}")
    print(f"modules={len(rows)} over_limit={len(over)} limit={args.limit}")
    return 1 if over else 0


if __name__ == "__main__":
    sys.exit(main())
