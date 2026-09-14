#!/usr/bin/env python3
"""Fail-fast capability check for the Qwen2.5 32K SoC path.

This check deliberately runs before a long RTL simulation.  A 32K-capable
package must contain a reusable command graph (Q25FUL2, or a future package
with the same contract) and the Complex RTL must expose the online
Softmax/PV operation.  A large position-specialized Q25FUL1 image is not
accepted because it still requires one command range per absolute position.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path
from typing import Any


Q25FUL1_MAGIC = b"Q25FUL1\0"
Q25FUL2_MAGIC = b"Q25FUL2\0"
HEADER_BYTES = 256
MAX_CONTEXT_TOKENS = 1 << 18
REUSABLE_FLAG = 1 << 2


def _package_info(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
        "format": None,
        "version": None,
        "position_count": None,
        "kv_capacity_tokens": None,
        "flags": None,
        "reusable_context": False,
        "valid_header": False,
    }
    if not info["exists"]:
        return info
    with path.open("rb") as stream:
        header = stream.read(HEADER_BYTES)
    if len(header) < 24:
        return info
    magic, version, header_bytes, _record_bytes, positions = struct.unpack(
        "<8s4I", header[:24]
    )
    info["format"] = magic.rstrip(b"\0").decode("ascii", errors="replace")
    info["version"] = version
    info["position_count"] = positions
    info["kv_capacity_tokens"] = (
        struct.unpack_from("<I", header, 28)[0] if len(header) >= 32 else None
    )
    info["flags"] = struct.unpack_from("<I", header, 64)[0] if len(header) >= 68 else 0
    info["reusable_context"] = bool(info["flags"] & REUSABLE_FLAG)
    info["valid_header"] = (
        magic in (Q25FUL1_MAGIC, Q25FUL2_MAGIC)
        and header_bytes == HEADER_BYTES
        and version in (1, 2)
        and 0 < positions <= MAX_CONTEXT_TOKENS
        and info["kv_capacity_tokens"] is not None
        and 0 < info["kv_capacity_tokens"] <= MAX_CONTEXT_TOKENS
    )
    return info


def _rtl_info(rtl_root: Path) -> dict[str, Any]:
    complex_root = rtl_root / "engines" / "complex"
    controller_path = complex_root / "npu_complex_controller.sv"
    engine_path = complex_root / "npu_complex_engine.sv"
    controller = controller_path.read_text(encoding="utf-8") if controller_path.is_file() else ""
    engine = engine_path.read_text(encoding="utf-8") if engine_path.is_file() else ""
    sources = [path for path in complex_root.glob("*.sv") if path.is_file()]
    source_text = "\n".join(path.read_text(encoding="utf-8") for path in sources)

    # Require the opcode in both controller validation functions.  Looking at
    # npu_engine_pkg alone is insufficient: that file already lists the
    # opcode while the execution controller still rejects it.
    controller_decoder = (
        "NPU_COMPLEX_ONLINE_SOFTMAX_PV" in controller
        and re.search(r"function\s+automatic\s+logic\s+function_matches", controller)
        is not None
        and "NPU_COMPLEX_ONLINE_SOFTMAX_PV:" in controller
    )
    engine_route = "online_softmax_pv" in engine.lower()
    implementation_module = re.search(
        r"\bmodule\s+npu_complex_online_softmax_pv\b", source_text, re.IGNORECASE
    ) is not None
    return {
        "rtl_root": str(rtl_root),
        "controller_exists": controller_path.is_file(),
        "engine_exists": engine_path.is_file(),
        "controller_decoder": controller_decoder,
        "engine_route": engine_route,
        "implementation_module": implementation_module,
        "online_softmax_pv": bool(
            controller_decoder and engine_route and implementation_module
        ),
    }


def check_32k(
    package: Path, rtl_root: Path, requested_context_tokens: int
) -> dict[str, Any]:
    if not 1 <= requested_context_tokens <= MAX_CONTEXT_TOKENS:
        raise ValueError(
            f"requested context must be in [1, {MAX_CONTEXT_TOKENS}]"
        )
    package_info = _package_info(package)
    rtl_info = _rtl_info(rtl_root)
    checks = {
        "package_present": package_info["exists"],
        "package_header": package_info["valid_header"],
        "reusable_package": bool(
            package_info["valid_header"]
            and package_info["format"] == "Q25FUL2"
            and package_info["reusable_context"]
        ),
        "context_capacity": bool(
            package_info["valid_header"]
            and package_info["kv_capacity_tokens"] >= requested_context_tokens
        ),
        "rtl_online_softmax_pv": rtl_info["online_softmax_pv"],
    }
    blockers: list[str] = []
    if not checks["package_present"]:
        blockers.append("32K reusable package is missing")
    elif not checks["package_header"]:
        blockers.append("package header is invalid or uses an unsupported format")
    elif not checks["reusable_package"]:
        blockers.append(
            "package is position-specialized Q25FUL1; a reusable Q25FUL2 graph is required"
        )
    if checks["package_header"] and not checks["context_capacity"]:
        blockers.append(
            f"package KV capacity is below requested {requested_context_tokens} tokens"
        )
    if not checks["rtl_online_softmax_pv"]:
        blockers.append(
            "Complex RTL has no validated ONLINE_SOFTMAX_PV decoder, route, and datapath"
        )
    return {
        "requested_context_tokens": requested_context_tokens,
        "package": package_info,
        "rtl": rtl_info,
        "checks": checks,
        "ready": not blockers,
        "blocking_reasons": blockers,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--rtl-root", type=Path, default=Path("rtl"))
    parser.add_argument(
        "--requested-context-tokens", type=int, default=32768
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    result = check_32k(args.package, args.rtl_root, args.requested_context_tokens)
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(encoded, encoding="utf-8")
    sys.stdout.write(encoded)
    return 0 if result["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
