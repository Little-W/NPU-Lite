#!/usr/bin/env python3
"""Build one executable Qwen2.5 MQR4-v2 Linear DDR smoke package.

The package is deliberately separate from Q25FUL1.  It proves the final-link
boundary that the full-token producer still lacks: real composition W4 bytes,
real fixed W-scale profiles, FP32 source data, mutable M4TS/work storage and
the INT16 result all occupy one DDR image.  External command fields 48 and 50
contain absolute 40-bit descriptor pointers relocated for the requested load
address.

MQR4-v2 currently forbids bias in its Matrix descriptor.  Consequently this
producer rejects biased Q/K/V projections instead of silently omitting their
post-FINAL Complex add.  The output edge consists of INT16 values plus the
four-byte dynamic scale written by REDUCE; both are copied back to DDR so a
following scale-aware Complex/residual stage can consume the exact result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from compiler.traditional import npu_assembler
from compiler.traditional.npu_model_compiler import pack_direct_panel_b_values
from compiler.tvm_backend.awq_w4a8_lowering import (
    AwqGemmWeights,
    MQR4_TILED_WIDE_BYTES,
    MQR4_V2_STATE_BYTES,
    MQR4_V3_ENTRY_BYTES,
    pack_m4ts_v2_initial_state,
    pack_mqr4_v3_tiled_profiles,
    build_mqr4_v2_tiled_document,
    load_awq_gemm_safetensors,
)
from compiler.tvm_backend.qwen25_awq_compositor import FORMAT as COMPOSITION_FORMAT
from compiler.tvm_backend.quantization_contract import matrix_fixed_point
from compiler.tvm_backend.qwen25_mqr4_v2_linear_graph import L1_LAYOUT


MAGIC = b"Q25M4S1\0"
FORMAT = "transformer_npu.qwen25_mqr4_v2_soc_smoke.v1"
VERSION = 1
HEADER_BYTES = 256
ALIGNMENT = 64
FLAG_ABSOLUTE_DESCRIPTOR_POINTERS = 1 << 0
FLAG_DYNAMIC_OUTPUT_SCALE = 1 << 1
FLAG_EMBEDDED_CPU_GOLDEN = 1 << 2

# magic, 11 uint32 fields, 14 uint64 fields and the package digest.  The
# remaining bytes up to HEADER_BYTES are reserved and must be zero.
HEADER = struct.Struct("<8s11I14Q32s")
HEADER_FIELDS = (
    "magic", "version", "header_bytes", "flags", "linear_index", "k", "n",
    "groups", "tiles", "command_count", "descriptor_count", "reserved",
    "ddr_base", "total_bytes", "descriptor_offset", "descriptor_bytes",
    "source_offset", "source_bytes", "weight_offset", "weight_bytes",
    "work_offset", "work_bytes", "output_offset", "output_bytes",
    "command_offset", "command_bytes", "sha256",
)

SELECTORS = {"source": 1, "weight": 2, "work": 3, "output": 4}


class Qwen25Mqr4V2SocPackageError(ValueError):
    """The input artifacts cannot form an executable MQR4-v2 smoke image."""


def _align(value: int) -> int:
    return (value + ALIGNMENT - 1) & -ALIGNMENT


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_padding(stream: BinaryIO, target: int) -> None:
    if stream.tell() > target:
        raise Qwen25Mqr4V2SocPackageError("internal package section overlap")
    stream.write(bytes(target - stream.tell()))


def _mapping(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise Qwen25Mqr4V2SocPackageError(f"{location} must be an object")
    return value


def _integer(value: Any, location: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise Qwen25Mqr4V2SocPackageError(
            f"{location} must be an integer >= {minimum}"
        )
    return value


def _inside(root: Path, filename: Any, location: str) -> Path:
    if not isinstance(filename, str) or not filename:
        raise Qwen25Mqr4V2SocPackageError(f"{location}.file is invalid")
    result = (root / filename).resolve()
    try:
        result.relative_to(root.resolve())
    except ValueError as error:
        raise Qwen25Mqr4V2SocPackageError(
            f"{location}.file escapes the composition directory"
        ) from error
    if not result.is_file():
        raise Qwen25Mqr4V2SocPackageError(f"{location}.file is missing")
    return result


def _composition_weight_panel(
    composition_directory: Path, linear_name: str,
) -> tuple[Mapping[str, Any], int, bytes]:
    root = composition_directory.resolve()
    try:
        document = json.loads((root / "composition.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise Qwen25Mqr4V2SocPackageError(
            f"cannot read composition manifest: {error}"
        ) from error
    document = _mapping(document, "composition")
    if document.get("format") != COMPOSITION_FORMAT:
        raise Qwen25Mqr4V2SocPackageError("unsupported composition format")
    raw_linears = document.get("linears")
    if not isinstance(raw_linears, list):
        raise Qwen25Mqr4V2SocPackageError("composition has no linears array")
    matches = [
        (index, item) for index, item in enumerate(raw_linears)
        if isinstance(item, Mapping) and item.get("name") == linear_name
    ]
    if len(matches) != 1:
        raise Qwen25Mqr4V2SocPackageError(
            f"composition must contain exactly one {linear_name!r}"
        )
    linear_index, linear = matches[0]
    if linear.get("has_bias") is True:
        raise Qwen25Mqr4V2SocPackageError(
            "MQR4-v2 biased Linear requires a post-FINAL Complex bias add"
        )
    artifacts = _mapping(document.get("artifacts"), "composition.artifacts")
    weight_artifact = _mapping(artifacts.get("weights"), "artifacts.weights")
    weight_path = _inside(root, weight_artifact.get("file"), "artifacts.weights")
    artifact_bytes = _integer(
        weight_artifact.get("size_bytes"), "artifacts.weights.size_bytes", minimum=1
    )
    artifact_sha = weight_artifact.get("sha256")
    if (
        weight_path.stat().st_size != artifact_bytes
        or not isinstance(artifact_sha, str)
        or len(artifact_sha) != 64
        or _sha256_file(weight_path) != artifact_sha
    ):
        raise Qwen25Mqr4V2SocPackageError(
            "composition weights bytes or SHA-256 mismatch"
        )
    ranges = _mapping(linear.get("artifact_ranges"), f"{linear_name}.artifact_ranges")
    weight_range = _mapping(ranges.get("weights"), f"{linear_name}.weights")
    offset = _integer(weight_range.get("offset"), f"{linear_name}.weights.offset")
    size = _integer(
        weight_range.get("size_bytes"), f"{linear_name}.weights.size_bytes", minimum=1
    )
    if offset > artifact_bytes or size > artifact_bytes - offset:
        raise Qwen25Mqr4V2SocPackageError("Linear weight range exceeds composition image")
    with weight_path.open("rb") as stream:
        stream.seek(offset)
        payload = stream.read(size)
    if len(payload) != size:
        raise Qwen25Mqr4V2SocPackageError("cannot read complete Linear weight range")
    return linear, linear_index, payload


def _expected_tile_major_panel(weights: AwqGemmWeights) -> bytes:
    result = bytearray()
    signed = weights.signed_codes
    for column_base in range(0, weights.n, 16):
        columns = min(16, weights.n - column_base)
        for group in range(weights.group_count):
            first = group * weights.group_size
            stop = first + weights.group_size
            tile = np.ascontiguousarray(
                signed[first:stop, column_base:column_base + columns], dtype=np.int8
            )
            result.extend(pack_direct_panel_b_values(
                tile.reshape(-1).tolist(), weights.group_size, columns,
                "int4", "int8",
            ))
    return bytes(result)


def _round_shift_nearest_even(value: int, shift: int) -> int:
    magnitude = abs(value)
    quotient, remainder = divmod(magnitude, 1 << shift)
    halfway = 1 << (shift - 1)
    if remainder > halfway or (remainder == halfway and quotient & 1):
        quotient += 1
    return -quotient if value < 0 else quotient


def _mqr4_cpu_golden(
    weights: AwqGemmWeights, source: np.ndarray, clipping_ratio: float,
) -> tuple[bytes, bytes]:
    """Evaluate the frozen integer MQR4-v2 contract without CModel calls."""

    maximum = max(abs(float(value)) for value in source)
    activation_scale = np.float32(max(
        maximum * float(np.float32(clipping_ratio)) / 127.0, 2.0 ** -24
    ))
    activation_multiplier, activation_shift = matrix_fixed_point(
        float(activation_scale)
    )
    activation = np.rint(source.astype(np.float64) / float(activation_scale))
    activation = np.clip(activation, -128, 127).astype(np.int16)
    multipliers = np.empty(weights.scales.shape, dtype=np.int64)
    shifts = np.empty(weights.scales.shape, dtype=np.uint8)
    for group in range(weights.group_count):
        for column in range(weights.n):
            multiplier, shift = matrix_fixed_point(
                float(weights.scales[group, column])
            )
            multipliers[group, column] = multiplier
            shifts[group, column] = shift
    wide: list[int] = []
    common_shifts: list[int] = []
    for column in range(weights.n):
        common_shift = int(np.max(shifts[:, column]))
        accumulated = 0
        for group in range(weights.group_count):
            first = group * weights.group_size
            stop = first + weights.group_size
            partial = int(np.dot(
                activation[first:stop].astype(np.int64),
                (weights.signed_codes[first:stop, column].astype(np.int64) -
                 int(weights.signed_zero_points[group, column])),
            ))
            accumulated += partial * int(multipliers[group, column]) << (
                common_shift - int(shifts[group, column])
            )
        wide.append(accumulated)
        common_shifts.append(common_shift)
    row_shift = max(common_shifts)
    maximum_wide = max(
        abs(value << (row_shift - shift))
        for value, shift in zip(wide, common_shifts, strict=True)
    )
    scaled_maximum = maximum_wide * activation_multiplier
    output_shift = 0
    while output_shift < 126 and scaled_maximum > 32767 << output_shift:
        output_shift += 1
    if scaled_maximum > 32767 << output_shift:
        raise Qwen25Mqr4V2SocPackageError(
            "MQR4-v2 CPU golden requires output_shift above the RTL limit"
        )
    output = np.empty(weights.n, dtype="<i2")
    for column, (value, shift) in enumerate(zip(wide, common_shifts, strict=True)):
        scaled = (value << (row_shift - shift)) * activation_multiplier
        rounded = _round_shift_nearest_even(scaled, output_shift)
        output[column] = max(-32768, min(32767, rounded))
    output_scale = np.float32(math.ldexp(
        1.0, output_shift - (row_shift + activation_shift)
    ))
    return output.tobytes(), output_scale.tobytes()


def _ordered_document(document: dict[str, Any]) -> dict[str, Any]:
    result = dict(document)
    result["target"] = {
        "axi_addr_bits": 40,
        "relocatable_gaddr": True,
        "compiler_managed_command_id_reuse": True,
    }
    operations: list[dict[str, Any]] = []
    for index, original in enumerate(document["operations"]):
        operation = dict(original)
        operation.pop("depends_on", None)
        flags = dict(operation.get("flags", {}))
        flags["ordered"] = True
        operation["flags"] = flags
        operation["command_id"] = index % 1024
        operations.append(operation)
    result["operations"] = operations
    return result


def _bind_ddr_selectors(document: dict[str, Any]) -> None:
    for name, tensor in document["tensors"].items():
        if tensor.get("space") != "ddr":
            continue
        if name.startswith("source_ddr_"):
            selector = "input"
        elif name.startswith("weight_ddr_"):
            selector = "weight"
        elif name.startswith("output_ddr_"):
            selector = "output"
        elif name.startswith(("profile_ddr_", "state_ddr_", "wide_ddr_", "shifts_ddr_")):
            selector = "work"
        else:
            raise Qwen25Mqr4V2SocPackageError(
                f"unclassified external tensor {name!r}"
            )
        tensor["base_select"] = selector


def build_composition_linear_soc_package(
    composition_directory: str | Path,
    linear_name: str,
    awq_weights: AwqGemmWeights,
    source_fp32: np.ndarray | Sequence[float],
    output_path: str | Path,
    *,
    ddr_base: int,
    clipping_ratio: float = 1.0,
) -> dict[str, Any]:
    """Link one real composition Linear into an executable DDR image."""

    if (
        isinstance(ddr_base, bool) or not isinstance(ddr_base, int)
        or ddr_base < 0 or ddr_base % ALIGNMENT
    ):
        raise Qwen25Mqr4V2SocPackageError("ddr_base must be a 64-byte aligned integer")
    linear, linear_index, composition_panel = _composition_weight_panel(
        Path(composition_directory), linear_name
    )
    k = _integer(linear.get("k"), f"{linear_name}.k", minimum=1)
    n = _integer(linear.get("n"), f"{linear_name}.n", minimum=1)
    group_size = _integer(
        linear.get("group_size"), f"{linear_name}.group_size", minimum=1
    )
    groups = _integer(
        linear.get("group_count"), f"{linear_name}.group_count", minimum=1
    )
    if (
        group_size != 128 or k != awq_weights.k or n != awq_weights.n
        or groups != awq_weights.group_count or awq_weights.group_size != 128
    ):
        raise Qwen25Mqr4V2SocPackageError(
            "composition and AWQ checkpoint geometry do not share W4 group-128"
        )
    expected_panel = _expected_tile_major_panel(awq_weights)
    if composition_panel != expected_panel:
        raise Qwen25Mqr4V2SocPackageError(
            "composition W4 panel differs from the selected AWQ code/zero layout"
        )

    source = np.ascontiguousarray(np.asarray(source_fp32, dtype="<f4").reshape(-1))
    if source.shape != (k,) or not np.all(np.isfinite(source)):
        raise Qwen25Mqr4V2SocPackageError(
            f"source_fp32 must contain exactly {k} finite values"
        )
    source_bytes = source.tobytes()
    golden_output, golden_scale = _mqr4_cpu_golden(
        awq_weights, source, clipping_ratio
    )
    profile, _profile_offsets = pack_mqr4_v3_tiled_profiles(
        awq_weights.scales, awq_weights.signed_zero_points
    )
    tiles = (n + 15) // 16
    state = pack_m4ts_v2_initial_state(
        total_tiles=tiles, clipping_ratio=clipping_ratio
    )
    # The single-row stream now materializes DYNAMIC_A8 and the first ACCUM
    # only; subsequent tiles/phases use CONTINUE/INLINE cached templates.
    descriptor_count = 2
    descriptor_bytes = descriptor_count * 256

    descriptor_offset = HEADER_BYTES
    source_offset = _align(descriptor_offset + descriptor_bytes)
    weight_offset = _align(source_offset + len(source_bytes))
    work_offset = _align(weight_offset + len(composition_panel))
    work_profile = 0
    work_state = _align(work_profile + len(profile))
    work_wide = _align(work_state + len(state))
    work_shift = _align(work_wide + n * MQR4_TILED_WIDE_BYTES)
    work_output_scale = _align(work_shift + n)
    work_bytes = _align(work_output_scale + 4)
    output_offset = _align(work_offset + work_bytes)
    command_offset = _align(output_offset + n * 2)
    descriptor_physical = ddr_base + descriptor_offset
    if descriptor_physical + descriptor_bytes > (1 << 40):
        raise Qwen25Mqr4V2SocPackageError("relocated descriptor section exceeds 40 bits")

    document = build_mqr4_v2_tiled_document(
        name="soc_smoke", k=k, n=n,
        source_ddr=0, weight_ddr=0, profile_ddr=work_profile,
        state_ddr=work_state, output_ddr=0,
        descriptor_ddr=descriptor_physical,
        wide_spill_ddr=work_wide, shift_spill_ddr=work_shift,
        source_l1=L1_LAYOUT["source"], weight_l1=L1_LAYOUT["weight"],
        profile_l1=L1_LAYOUT["profile"], state_l1=L1_LAYOUT["state"],
        codes_l1=L1_LAYOUT["codes"], wide_l1=L1_LAYOUT["wide"],
        shifts_l1=L1_LAYOUT["shift"], summaries_l1=L1_LAYOUT["summary"],
        output_l1=L1_LAYOUT["output"],
        output_scale_l1=L1_LAYOUT["output_scale"],
        profile_entry_bytes=MQR4_V3_ENTRY_BYTES,
    )
    _bind_ddr_selectors(document)
    document["tensors"]["output_scale_ddr"] = {
        "addr": work_output_scale, "space": "ddr", "dtype": "int8",
        "region_bytes": 4, "base_select": "work",
    }
    document["tensors"]["output_scale_l1_bytes"] = {
        "addr": L1_LAYOUT["output_scale"], "space": "l1", "dtype": "int8",
        "region_bytes": 4,
    }
    document["operations"].append({
        "name": "soc_smoke_dma_output_scale", "engine": "dma",
        "opcode": "COPY_1D",
        "fields": {
            "common": {
                "src0": "output_scale_l1_bytes", "dst": "output_scale_ddr"
            },
            "dma": {"shape": [4], "count": 4},
        },
    })
    document = _ordered_document(document)
    compiled, command_image = npu_assembler.compile_document(document)
    descriptor_operations = [item for item in compiled if item.descriptor]
    descriptor_image = bytearray()
    expected_pointer = descriptor_physical
    for operation in descriptor_operations:
        if operation.descriptor_addr != expected_pointer or len(operation.descriptor) != 256:
            raise Qwen25Mqr4V2SocPackageError(
                "external descriptors are not contiguous after final relocation"
            )
        descriptor_image.extend(operation.descriptor)
        expected_pointer += 256
    if len(descriptor_operations) != descriptor_count:
        raise Qwen25Mqr4V2SocPackageError("descriptor count changed during assembly")
    command_bytes = len(command_image)
    golden_offset = _align(command_offset + command_bytes)
    golden_bytes = len(golden_output) + len(golden_scale)
    total_bytes = _align(golden_offset + golden_bytes)
    if ddr_base + total_bytes > (1 << 40):
        raise Qwen25Mqr4V2SocPackageError("package exceeds the 40-bit AXI address space")

    flags = (FLAG_ABSOLUTE_DESCRIPTOR_POINTERS |
             FLAG_DYNAMIC_OUTPUT_SCALE | FLAG_EMBEDDED_CPU_GOLDEN)
    header_values = (
        MAGIC, VERSION, HEADER_BYTES, flags, linear_index, k, n, groups, tiles,
        len(compiled), descriptor_count, 0,
        ddr_base, total_bytes, descriptor_offset, descriptor_bytes,
        source_offset, len(source_bytes), weight_offset, len(composition_panel),
        work_offset, work_bytes, output_offset, n * 2,
        command_offset, command_bytes, bytes(32),
    )
    header = HEADER.pack(*header_values)
    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    try:
        with temporary.open("wb+") as stream:
            stream.write(header)
            _write_padding(stream, descriptor_offset)
            stream.write(descriptor_image)
            _write_padding(stream, source_offset)
            stream.write(source_bytes)
            _write_padding(stream, weight_offset)
            stream.write(composition_panel)
            _write_padding(stream, work_offset + work_profile)
            stream.write(profile)
            _write_padding(stream, work_offset + work_state)
            stream.write(state)
            _write_padding(stream, output_offset)
            stream.write(bytes(n * 2))
            _write_padding(stream, command_offset)
            stream.write(command_image)
            _write_padding(stream, golden_offset)
            stream.write(golden_output)
            stream.write(golden_scale)
            _write_padding(stream, total_bytes)
            stream.flush()
            stream.seek(0)
            digest = hashlib.sha256(stream.read()).digest()
            stream.seek(HEADER.size - 32)
            stream.write(digest)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()

    manifest = {
        "format": FORMAT,
        "package": str(output),
        "package_bytes": total_bytes,
        "package_sha256": _sha256_file(output),
        "q25ful1_execution_capability": False,
        "linear": {
            "index": linear_index, "name": linear_name, "k": k, "n": n,
            "groups": groups, "tiles": tiles, "has_bias": False,
        },
        "load_contract": {
            "exact_ddr_base": ddr_base,
            "descriptor_pointers": "absolute_40_bit",
            "gaddr_selectors": dict(SELECTORS),
            "roots": {
                "source": ddr_base + source_offset,
                "weight": ddr_base + weight_offset,
                "work": ddr_base + work_offset,
                "output": ddr_base + output_offset,
            },
        },
        "sections": {
            "descriptors": {"offset": descriptor_offset, "bytes": descriptor_bytes},
            "source_fp32": {"offset": source_offset, "bytes": len(source_bytes)},
            "weight_w4": {"offset": weight_offset, "bytes": len(composition_panel)},
            "work": {"offset": work_offset, "bytes": work_bytes},
            "output_int16": {"offset": output_offset, "bytes": n * 2},
            "commands": {"offset": command_offset, "bytes": command_bytes},
            "cpu_golden": {"offset": golden_offset, "bytes": golden_bytes},
        },
        "work_layout": {
            "profile": {"offset": work_profile, "bytes": len(profile)},
            "state": {"offset": work_state, "bytes": MQR4_V2_STATE_BYTES},
            "wide_spill": {
                "offset": work_wide,
                "bytes": n * MQR4_TILED_WIDE_BYTES,
            },
            "shift_spill": {"offset": work_shift, "bytes": n},
            "output_scale_fp32": {"offset": work_output_scale, "bytes": 4},
        },
        "edge_contract": {
            "input": "preceding Complex/nonlinear FP32 row -> source section -> L1 source",
            "output": "L1 dynamic INT16 row and REDUCE FP32 scale -> DDR output/work sections",
            "following_consumer": "scale-aware Complex/residual stage",
        },
        "command_count": len(compiled),
        "descriptor_count": descriptor_count,
        "command_field_counts": {
            "48": sum(item.opcode == 48 for item in compiled),
            "50": sum(item.opcode == 50 for item in compiled),
        },
    }
    manifest_path = output.with_suffix(output.suffix + ".json")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def decode_header(payload: bytes) -> dict[str, Any]:
    """Decode the fixed binary header for tests and SoC smoke loaders."""

    if len(payload) < HEADER_BYTES:
        raise Qwen25Mqr4V2SocPackageError("package header is truncated")
    values = HEADER.unpack_from(payload)
    result = dict(zip(HEADER_FIELDS, values, strict=True))
    if result["magic"] != MAGIC or result["version"] != VERSION:
        raise Qwen25Mqr4V2SocPackageError("package magic or version is invalid")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--composition", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--linear", required=True)
    parser.add_argument("--source-fp32", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ddr-base", type=lambda text: int(text, 0), required=True)
    parser.add_argument("--clipping-ratio", type=float, default=1.0)
    args = parser.parse_args(argv)
    source = np.load(args.source_fp32)
    weights = load_awq_gemm_safetensors(args.checkpoint, args.linear, group_size=128)
    result = build_composition_linear_soc_package(
        args.composition, args.linear, weights, source, args.output,
        ddr_base=args.ddr_base, clipping_ratio=args.clipping_ratio,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "FORMAT", "HEADER", "HEADER_BYTES", "MAGIC", "SELECTORS", "VERSION",
    "Qwen25Mqr4V2SocPackageError", "build_composition_linear_soc_package",
    "decode_header",
]
