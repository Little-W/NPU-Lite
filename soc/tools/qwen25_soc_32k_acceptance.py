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
KV_RING_FLAG = 1 << 1
ONLINE_FLAG = 1 << 3
DESCRIPTOR_BYTES = 256
DESCRIPTOR_MAGIC = b"Q25CTX2\0"
DESCRIPTOR_CONTEXT_PATCHED = 1 << 0
DESCRIPTOR_KV_RING = 1 << 1
DESCRIPTOR_ONLINE = 1 << 2
CONTEXT_META_FIELD = 53
ONLINE_SOFTMAX_PV_FIELD = 49
INT16_DTYPE_CODE = 3
CONTEXT_PATCH_MAGIC = 0x00C025A7
CONTEXT_LOOP_MAGIC = 0x00C025B0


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
        "reusable_command_graph": False,
        "context_patch_count": 0,
        "context_loop_count": 0,
        "online_softmax_pv_count": 0,
        "valid_header": False,
    }
    if not info["exists"]:
        return info
    raw = path.read_bytes()
    header = raw[:HEADER_BYTES]
    if len(header) < 24:
        return info
    magic, version, header_bytes, record_bytes, positions = struct.unpack(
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
        and record_bytes == (DESCRIPTOR_BYTES if magic == Q25FUL2_MAGIC else 64)
        and 0 < positions <= MAX_CONTEXT_TOKENS
        and info["kv_capacity_tokens"] is not None
        and 0 < info["kv_capacity_tokens"] <= MAX_CONTEXT_TOKENS
    )
    if info["valid_header"] and magic == Q25FUL2_MAGIC:
        total_bytes = struct.unpack_from("<Q", header, 72)[0]
        descriptor_offset = struct.unpack_from("<Q", header, 80)[0]
        command_offset = struct.unpack_from("<Q", header, 88)[0]
        if (
            total_bytes <= len(raw)
            and descriptor_offset + DESCRIPTOR_BYTES <= total_bytes
            and command_offset <= total_bytes
            and descriptor_offset + DESCRIPTOR_BYTES <= len(raw)
        ):
            descriptor = raw[descriptor_offset:descriptor_offset + DESCRIPTOR_BYTES]
            dmagic, dversion, dbytes, dflags = struct.unpack_from(
                "<8s3I", descriptor, 0
            )
            command_count = struct.unpack_from("<I", descriptor, 52)[0]
            descriptor_command_offset = struct.unpack_from("<Q", descriptor, 64)[0]
            descriptor_command_bytes = struct.unpack_from("<Q", descriptor, 72)[0]
            command_end = descriptor_command_offset + descriptor_command_bytes
            if (
                dmagic == DESCRIPTOR_MAGIC
                and dversion == 2
                and dbytes == DESCRIPTOR_BYTES
                and dflags & (
                    DESCRIPTOR_CONTEXT_PATCHED
                    | DESCRIPTOR_KV_RING
                    | DESCRIPTOR_ONLINE
                ) == (
                    DESCRIPTOR_CONTEXT_PATCHED
                    | DESCRIPTOR_KV_RING
                    | DESCRIPTOR_ONLINE
                )
                and command_count > 0
                and descriptor_command_bytes == command_count * 16
                and descriptor_command_offset == command_offset
                and command_end <= total_bytes
                and command_end <= len(raw)
            ):
                patch_count = 0
                online_count = 0
                loop_count = 0
                loop_end_index: int | None = None
                graph_valid = True
                command_count = int(descriptor_command_bytes // 16)
                for command_index in range(command_count):
                    offset = int(descriptor_command_offset) + command_index * 16
                    low, high = struct.unpack_from("<QQ", raw, offset)
                    field = (high >> 58) & 0x3F
                    if field == CONTEXT_META_FIELD:
                        marker = (high >> 16) & 0xFF
                        if marker == 0x01:
                            if (
                                ((low >> 48) & 0xFFFF) == 0
                                or ((low >> 32) & 0xFFFF) != 0
                                or (high & 0x3FFF) != 0
                                or ((high >> 24) & 0xFFFFFF) != 0
                            ):
                                graph_valid = False
                                break
                        elif marker == 0x02:
                            encoded_wrap_log2 = (low >> 32) & 0xFF
                            wrap_log2 = encoded_wrap_log2 & 0x7F
                            stride_bytes = (low >> 48) & 0xFFFF
                            if (
                                low & 0xFFFFFF != CONTEXT_PATCH_MAGIC
                                or (low >> 24) & 0xFF
                                or (high >> 24) & 0xFFFFFF
                                or (high & 0x3) > 2
                                or wrap_log2 > 18
                                or (
                                    encoded_wrap_log2 & 0x80
                                    and loop_end_index is None
                                )
                                or (stride_bytes == 0 and (high & 0x3) != 2)
                            ):
                                graph_valid = False
                                break
                            if (high & 0x3) == 2:
                                if command_index + 1 >= command_count:
                                    graph_valid = False
                                    break
                                next_low, next_high = struct.unpack_from(
                                    "<QQ", raw, offset + 16
                                )
                                if (
                                    ((next_high >> 58) & 0x3F) != ONLINE_SOFTMAX_PV_FIELD
                                    or ((next_high >> 16) & 0x3) != INT16_DTYPE_CODE
                                    or (next_low & 0x1) == 0
                                ):
                                    graph_valid = False
                                    break
                            patch_count += 1
                        elif marker == 0x03:
                            body_commands = (low >> 48) & 0xFFFF
                            chunk_log2 = (low >> 32) & 0xFF
                            if (
                                loop_end_index is not None
                                or low & 0xFFFFFF != CONTEXT_LOOP_MAGIC
                                or body_commands == 0
                                or not 1 <= chunk_log2 <= 18
                                or (low >> 24) & 0xFF
                                or high & 0xFFFF
                                or (high >> 24) & 0xFFFFFF
                                or command_index + body_commands + 1 >= command_count
                            ):
                                graph_valid = False
                                break
                            loop_end_index = command_index + body_commands + 1
                            loop_count += 1
                        elif marker == 0x04:
                            if (
                                loop_end_index != command_index
                                or low & 0xFFFFFF != CONTEXT_LOOP_MAGIC
                                or low >> 24
                                or high & 0xFFFF
                                or (high >> 24) & 0xFFFFFF
                            ):
                                graph_valid = False
                                break
                            loop_end_index = None
                        else:
                            graph_valid = False
                            break
                    elif field == ONLINE_SOFTMAX_PV_FIELD:
                        online_count += 1
                info["context_patch_count"] = patch_count
                info["context_loop_count"] = loop_count
                info["online_softmax_pv_count"] = online_count
                info["reusable_command_graph"] = (
                    graph_valid and loop_end_index is None and patch_count > 0
                    and online_count > 0
                )
    return info


def _runtime_manifest_info(package: Path) -> dict[str, Any]:
    """Read the exporter manifest that states whether a graph is runnable.

    The Q25FUL2 header proves that a reusable context ring is encoded, but it
    cannot prove that the static graph has passed the full 24-layer numerical
    contract.  The exporter records that separate fact in its sibling
    ``manifest.json``.  Treat an absent or malformed manifest as unready: a
    multi-day SoC dialogue run is not an appropriate way to discover that an
    image was intentionally emitted for structural diagnostics only.
    """
    manifest_path = package.parent / "manifest.json"
    result: dict[str, Any] = {
        "path": str(manifest_path),
        "exists": manifest_path.is_file(),
        "valid": False,
        "structural_compile_only": None,
        "whole_token_executable": None,
        "release_sampling_executable": None,
        "fail_closed_at": None,
        "long_dialogue_executable": False,
    }
    if not manifest_path.is_file():
        return result
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return result
    if not isinstance(data, dict):
        return result
    result["valid"] = True
    for key in (
        "structural_compile_only",
        "whole_token_executable",
        "release_sampling_executable",
        "fail_closed_at",
    ):
        result[key] = data.get(key)
    result["long_dialogue_executable"] = bool(
        data.get("structural_compile_only") is False
        and data.get("whole_token_executable") is True
        and data.get("release_sampling_executable") is True
        and not data.get("fail_closed_at")
    )
    return result


def _rtl_info(rtl_root: Path) -> dict[str, Any]:
    complex_root = rtl_root / "engines" / "complex"
    controller_path = complex_root / "control" / "npu_complex_controller.sv"
    if not controller_path.is_file():
        controller_path = complex_root / "npu_complex_controller.sv"
    engine_path = complex_root / "npu_complex_engine.sv"
    controller = controller_path.read_text(encoding="utf-8") if controller_path.is_file() else ""
    engine = engine_path.read_text(encoding="utf-8") if engine_path.is_file() else ""
    package_path = complex_root / "control" / "npu_complex_controller_pkg.sv"
    validation_path = complex_root / "descriptor" / "npu_complex_descriptor_validation.sv"
    package = package_path.read_text(encoding="utf-8") if package_path.is_file() else ""
    validation = validation_path.read_text(encoding="utf-8") if validation_path.is_file() else ""
    sources = [path for path in complex_root.rglob("*.sv") if path.is_file()]
    source_text = "\n".join(path.read_text(encoding="utf-8") for path in sources)

    # 兼容旧单文件和拆分后的实际校验模块；只有 package 常量存在并不足以通过。
    decoder = package if package else controller
    decoder_wired = not package or (
        controller_path.is_file()
        and "npu_complex_descriptor_validation" in source_text
        and "opcode_known(req_i.opcode" in validation
        and "function_matches(req_i.opcode" in validation
    )
    controller_decoder = bool(
        decoder_wired
        and "NPU_COMPLEX_ONLINE_SOFTMAX_PV" in decoder
        and re.search(r"function\s+automatic\s+logic\s+function_matches", decoder)
        and "NPU_COMPLEX_ONLINE_SOFTMAX_PV:" in decoder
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
    runtime_info = _runtime_manifest_info(package)
    rtl_info = _rtl_info(rtl_root)
    checks = {
        "package_present": package_info["exists"],
        "package_header": package_info["valid_header"],
        "reusable_package": bool(
            package_info["valid_header"]
            and package_info["format"] == "Q25FUL2"
            and package_info["reusable_context"]
            and package_info["flags"] is not None
            and package_info["flags"] & (REUSABLE_FLAG | KV_RING_FLAG | ONLINE_FLAG)
            == (REUSABLE_FLAG | KV_RING_FLAG | ONLINE_FLAG)
        ),
        "reusable_command_graph": bool(
            package_info["valid_header"]
            and package_info["format"] == "Q25FUL2"
            and package_info["reusable_command_graph"]
        ),
        "context_capacity": bool(
            package_info["valid_header"]
            and package_info["kv_capacity_tokens"] >= requested_context_tokens
        ),
        "long_dialogue_image": runtime_info["long_dialogue_executable"],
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
    elif not checks["reusable_command_graph"]:
        blockers.append(
            "Q25FUL2 descriptor/command image lacks CONTEXT_PATCH and ONLINE_SOFTMAX_PV"
        )
    if checks["package_header"] and not checks["context_capacity"]:
        blockers.append(
            f"package KV capacity is below requested {requested_context_tokens} tokens"
        )
    if not checks["long_dialogue_image"]:
        if not runtime_info["exists"]:
            blockers.append("package has no exporter manifest proving long-dialogue execution")
        elif not runtime_info["valid"]:
            blockers.append("package exporter manifest is unreadable")
        elif runtime_info["structural_compile_only"] is True:
            blockers.append("package is structural-compile-only, not a numerical dialogue image")
        elif runtime_info["fail_closed_at"]:
            blockers.append(
                "package is fail-closed before numerical execution at "
                f"{runtime_info['fail_closed_at']}"
            )
        else:
            blockers.append("package has not enabled whole-token release sampling")
    if not checks["rtl_online_softmax_pv"]:
        blockers.append(
            "Complex RTL has no validated ONLINE_SOFTMAX_PV decoder, route, and datapath"
        )
    return {
        "requested_context_tokens": requested_context_tokens,
        "package": package_info,
        "runtime_manifest": runtime_info,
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
