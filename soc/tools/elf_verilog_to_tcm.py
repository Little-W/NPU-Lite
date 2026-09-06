#!/usr/bin/env python3
"""Split GNU objcopy Verilog bytes into RV64 little-endian TCM words."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

REGIONS = {
    "itcm": (0x80000000, 128 * 1024),
    "dtcm": (0x80100000, 64 * 1024),
}
HEX_BYTE = re.compile(r"^[0-9a-fA-F]{2}$")


def parse_verilog(path: Path) -> dict[int, int]:
    result: dict[int, int] = {}
    address: int | None = None
    for line_number, raw in enumerate(path.read_text(encoding="ascii").splitlines(), 1):
        for token in raw.split():
            if token.startswith("@"):
                address = int(token[1:], 16)
            elif HEX_BYTE.fullmatch(token):
                if address is None:
                    raise ValueError(f"{path}:{line_number}: byte before address")
                if address in result:
                    raise ValueError(f"{path}:{line_number}: duplicate byte 0x{address:x}")
                result[address] = int(token, 16)
                address += 1
            else:
                raise ValueError(f"{path}:{line_number}: invalid token {token!r}")
    return result


def region_for(address: int) -> str | None:
    for name, (base, size) in REGIONS.items():
        if base <= address < base + size:
            return name
    return None


def write_region(path: Path, memory: dict[int, int], name: str) -> dict[str, object]:
    base, size = REGIONS[name]
    selected = {address: value for address, value in memory.items()
                if base <= address < base + size}
    last = max(selected, default=base)
    word_count = max(1, (last - base + 8) // 8)
    lines = []
    for word in range(word_count):
        address = base + word * 8
        bytes_le = [selected.get(address + lane, 0) for lane in range(8)]
        lines.append("".join(f"{value:02x}" for value in reversed(bytes_le)))
    content = "\n".join(lines) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="ascii")
    return {
        "base": f"0x{base:08x}",
        "capacity_bytes": size,
        "loaded_bytes": len(selected),
        "emitted_words": word_count,
        "sha256": hashlib.sha256(content.encode("ascii")).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--itcm", type=Path, required=True)
    parser.add_argument("--dtcm", type=Path, required=True)
    arguments = parser.parse_args()
    memory = parse_verilog(arguments.input)
    outside = sorted(address for address in memory if region_for(address) is None)
    if outside:
        raise SystemExit(f"load byte outside TCM map: 0x{outside[0]:x}")
    report = {
        "source": str(arguments.input),
        "source_sha256": hashlib.sha256(arguments.input.read_bytes()).hexdigest(),
        "regions": {
            "itcm": write_region(arguments.itcm, memory, "itcm"),
            "dtcm": write_region(arguments.dtcm, memory, "dtcm"),
        },
    }
    report_path = arguments.itcm.with_name("npu_soc_smoke_memory.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
