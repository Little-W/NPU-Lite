#!/usr/bin/env python3
"""Build a bounded Qwen2.5 full-token package for a persistent SoC session.

This package format is intentionally separate from ``Q25STG1``.  A producer
may enter this format only when one command image executes the complete
numerical token graph, including embedding, transformer blocks, KV update,
LM head and Argmax.  Captured per-Linear activations are forbidden.

The first implementation uses position-specialized programs.  This makes the
causal length, RoPE position and a wrapped KV-ring view auditable without
claiming that the current ISA supports an unbounded dynamic context.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO


MAGIC = b"Q25FUL1\0"
FORMAT = "transformer_npu.qwen25_static_full_soc_package.v1"
TOKEN_ARTIFACT_FORMAT = "transformer_npu.qwen25_static_full_token.v1"
VERSION = 1
HEADER_BYTES = 256
POSITION_RECORD_BYTES = 64
ALIGNMENT = 64
HARDWARE_CONTEXT_MAX_TOKENS = 1 << 18
GADDR_WINDOW_BYTES = 1 << 24
# Q25FUL2's reusable command graph writes the final vocabulary argmax result
# through the streaming LM-head path at this dedicated L1 word.  Q25FUL1 has
# a legacy scalar interface at 0x17fc0; keep that value in the bounded
# package builder, but do not carry it into the reusable graph ABI.
REUSABLE_OUTPUT_TOKEN_L1 = 0xE0000

# magic, version through flags, total/section offsets and package digest input.
HEADER = struct.Struct("<8s16I8Q32s")
POSITION_RECORD = struct.Struct("<IIQIIQ32s")

FLAG_POSITION_SPECIALIZED = 1 << 0
FLAG_KV_RING = 1 << 1
# Q25FUL1 intentionally never sets this bit; Q25FUL2 sets it when one
# position-independent command range is reused by the runtime.
FLAG_REUSABLE_CONTEXT = 1 << 2

# Q25FUL2 keeps the same 256-byte package header, but replaces the position
# table with one reusable context descriptor.  The existing Q25FUL1 builder
# and its validation rules are unchanged.
REUSABLE_MAGIC = b"Q25FUL2\0"
REUSABLE_VERSION = 2
REUSABLE_DESCRIPTOR_BYTES = 256
FLAG_ONLINE_SOFTMAX_PV = 1 << 3
CONTEXT_META_FIELD = 53
ONLINE_SOFTMAX_PV_FIELD = 49
INT16_DTYPE_CODE = 3
CONTEXT_PATCH_MAGIC = 0x00C025A7
CONTEXT_LOOP_MAGIC = 0x00C025B0
CONTEXT_PATCH_MARKER = 0x02
CONTEXT_LOOP_BEGIN_MARKER = 0x03
CONTEXT_LOOP_END_MARKER = 0x04

REQUIRED_NPU_OPERATORS = frozenset(
    {
        "embedding",
        "rmsnorm",
        "qkv_projection",
        "rope",
        "kv_update",
        "attention_qk",
        "softmax",
        "attention_pv",
        "output_projection",
        "residual",
        "swiglu",
        "mlp_projection",
        "lm_head",
        "token_sampling",
    }
)
QWEN25_05B_MODEL_GEOMETRY = {
    "vocabulary": 151936,
    "hidden_size": 896,
    "layers": 24,
    "attention_heads": 14,
    "kv_heads": 2,
    "head_dim": 64,
}
GLOBAL_ADDRESS_SELECTORS = {
    "1": "embedding",
    "2": "weights",
    "3": "constants",
    "4": "initial_kv",
    "5": "tokenizer",
}
OFFICIAL_SAMPLING_POLICY = {
    "mode": "top_k_top_p",
    "temperature_q20": 734003,  # round(0.7 * 2^20)
    "top_p_q20": 838861,  # round(0.8 * 2^20)
    "top_k": 20,
    "repetition_penalty_q20": 1153434,  # round(1.1 * 2^20)
    "seed": 42,
    "candidate_executor": "npu_complex_topk",
    "selection_executor": "rv64_fixed_point",
    "candidate_record_bytes": 8,
    "cpu_candidate_bytes_per_token": 160,
    "cpu_reads_full_logits": False,
    "overlap": "next_token_invariant_prefetch",
}


class Qwen25StaticFullPackageError(ValueError):
    """A candidate image does not satisfy the full-token deployment ABI."""


def validate_reusable_command_image(command_image: bytes) -> dict[str, int]:
    """Validate the minimum executable Q25FUL2 command contract.

    A reusable header alone is insufficient: the sequencer must receive at
    least one runtime AREF patch and the graph must actually enter the online
    Softmax/PV Complex route.  This check mirrors the fail-closed SoC and
    firmware checks and intentionally leaves normal engine descriptor
    validation to the command assembler/frontend.
    """

    if not command_image or len(command_image) % 16:
        raise Qwen25StaticFullPackageError(
            "reusable command image must contain complete 128-bit records"
        )
    patch_count = 0
    online_count = 0
    loop_count = 0
    loop_end_index: int | None = None
    command_count = len(command_image) // 16
    for command_index in range(command_count):
        offset = command_index * 16
        low, high = struct.unpack_from("<QQ", command_image, offset)
        field = (high >> 58) & 0x3F
        if field == CONTEXT_META_FIELD:
            marker = (high >> 16) & 0xFF
            if marker == 0x01:  # CONTEXT_GUARD remains valid metadata.
                if (
                    (low >> 48) & 0xFFFF == 0
                    or (low >> 32) & 0xFFFF
                    or high & 0x3FFF
                    or (high >> 24) & 0xFFFFFF
                ):
                    raise Qwen25StaticFullPackageError(
                        f"reusable command {offset // 16} has malformed CONTEXT_GUARD fields"
                    )
                continue
            if marker == CONTEXT_LOOP_BEGIN_MARKER:
                body_commands = (low >> 48) & 0xFFFF
                chunk_log2 = (low >> 32) & 0xFF
                if (
                    loop_end_index is not None
                    or low & 0xFFFFFF != CONTEXT_LOOP_MAGIC
                    or (low >> 24) & 0xFF
                    or (low >> 40) & 0xFF
                    or high & 0x0000FFFFFF00FFFF
                    or body_commands == 0
                    or not 1 <= chunk_log2 <= 18
                    or command_index + body_commands + 1 >= command_count
                ):
                    raise Qwen25StaticFullPackageError(
                        f"reusable command {command_index} has malformed CONTEXT_LOOP_BEGIN"
                    )
                loop_end_index = command_index + body_commands + 1
                loop_count += 1
                continue
            if marker == CONTEXT_LOOP_END_MARKER:
                if (
                    loop_end_index != command_index
                    or low & 0xFFFFFF != CONTEXT_LOOP_MAGIC
                    or (low >> 24) & 0xFFFFFFFFFF
                    or high & 0x0000FFFFFF00FFFF
                ):
                    raise Qwen25StaticFullPackageError(
                        f"reusable command {command_index} has malformed CONTEXT_LOOP_END"
                    )
                loop_end_index = None
                continue
            if marker != CONTEXT_PATCH_MARKER:
                raise Qwen25StaticFullPackageError(
                    f"reusable command {offset // 16} has an unknown context metadata marker"
                )
            target = high & 0x3
            encoded_wrap_log2 = (low >> 32) & 0xFF
            wrap_log2 = encoded_wrap_log2 & 0x7F
            loop_relative = bool(encoded_wrap_log2 & 0x80)
            stride_bytes = (low >> 48) & 0xFFFF
            # [47:40] and command-high [79:66] carry a signed 22-bit
            # position bias.  It is intentionally not range-checked here;
            # the assembler and sequencer validate its signed range.
            if (
                low & 0xFFFFFF != CONTEXT_PATCH_MAGIC
                or (low >> 24) & 0xFF
                or (high >> 24) & 0xFFFFFF
                or target > 2
                or wrap_log2 > 18
                or (stride_bytes == 0 and target != 2)
                or (loop_relative and loop_end_index is None)
            ):
                raise Qwen25StaticFullPackageError(
                    f"reusable command {offset // 16} has malformed CONTEXT_PATCH fields"
                )
            if target == 2:
                # target=2 patches only the packed valid-length metadata of
                # the immediately following INT16 ONLINE_SOFTMAX_PV command.
                # Check the real cmd128 header beat here so a package cannot
                # pass Python/SoC preflight and then be rejected by the RTL
                # sequencer after a long launch.
                if command_index + 1 >= command_count:
                    raise Qwen25StaticFullPackageError(
                        f"reusable command {offset // 16} online length patch has no successor"
                    )
                next_low, next_high = struct.unpack_from(
                    "<QQ", command_image, offset + 16
                )
                if (
                    ((next_high >> 58) & 0x3F) != ONLINE_SOFTMAX_PV_FIELD
                    or ((next_high >> 16) & 0x3) != INT16_DTYPE_CODE
                ):
                    raise Qwen25StaticFullPackageError(
                        f"reusable command {offset // 16} online length patch must precede INT16 ONLINE_SOFTMAX_PV"
                    )
            else:
                # AREF patches also apply only to their direct successor.
                # Reject event-lifetime barriers and other context metadata
                # here; accepting them silently drops the address update and
                # makes every later position read position zero (or an
                # unrelated constants record).
                if command_index + 1 >= command_count:
                    raise Qwen25StaticFullPackageError(
                        f"reusable command {offset // 16} AREF patch has no successor"
                    )
                _next_low, next_high = struct.unpack_from(
                    "<QQ", command_image, offset + 16
                )
                next_field = (next_high >> 58) & 0x3F
                if next_field in (CONTEXT_META_FIELD, 52):
                    raise Qwen25StaticFullPackageError(
                        f"reusable command {offset // 16} AREF patch must directly precede an address-bearing command"
                    )
            patch_count += 1
        elif field == ONLINE_SOFTMAX_PV_FIELD:
            online_count += 1
    if patch_count == 0:
        raise Qwen25StaticFullPackageError(
            "reusable command image has no CONTEXT_PATCH AREF relocation"
        )
    if online_count == 0:
        raise Qwen25StaticFullPackageError(
            "reusable command image has no ONLINE_SOFTMAX_PV operation"
        )
    if loop_end_index is not None:
        raise Qwen25StaticFullPackageError(
            "reusable command image has unterminated CONTEXT_LOOP_BEGIN"
        )
    return {
        "context_patch_count": patch_count,
        "context_loop_count": loop_count,
        "online_softmax_pv_count": online_count,
    }


def _mapping(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise Qwen25StaticFullPackageError(f"{location} must be an object")
    return value


def validate_prefill_command_prefix(command_image: bytes, count: int) -> dict[str, Any]:
    """A shared prefix ends in zero-window controls and a drained all-engine FENCE."""
    if (isinstance(count, bool) or not isinstance(count, int)
            or not 3 <= count < len(command_image) // 16):
        raise Qwen25StaticFullPackageError("prefill entry must be a proper command prefix")
    prefix = command_image[:count * 16]
    validate_reusable_command_image(prefix)
    footer = ((44, 0), (46, 0), (4, 0xF000))
    for index, (opcode, payload_high) in enumerate(footer, count - 3):
        low, high = struct.unpack_from("<QQ", prefix, index * 16)
        if (low != 0 or high >> 58 != opcode
                or (high & 0xFFFFFFFFFFFF) != (0xFFFFFF110000 | payload_high)):
            raise Qwen25StaticFullPackageError(
                "prefill footer must restore both address windows and fence all engines")
    for offset in range(0, len(prefix), 16):
        low, high = struct.unpack_from("<QQ", prefix, offset)
        if high >> 58 == CONTEXT_META_FIELD and (high >> 16) & 0xFF == 1:
            if offset // 16 + 1 + (low >> 48) > count:
                raise Qwen25StaticFullPackageError("prefill entry cuts a context guard")
    return dict(command_count=count, command_bytes=count * 16,
                sha256=hashlib.sha256(prefix).hexdigest(),
                completion="all_engine_global_fence", prefix_exit_windows={"weight": 0, "kv": 0})


def _array(value: Any, location: str) -> list[Any]:
    if not isinstance(value, list):
        raise Qwen25StaticFullPackageError(f"{location} must be an array")
    return value


def _integer(value: Any, location: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise Qwen25StaticFullPackageError(f"{location} must be an integer >= {minimum}")
    return value


def _boolean(value: Any, location: str) -> bool:
    if not isinstance(value, bool):
        raise Qwen25StaticFullPackageError(f"{location} must be boolean")
    return value


def _string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value:
        raise Qwen25StaticFullPackageError(f"{location} must be a non-empty string")
    return value


def _align(value: int) -> int:
    return (value + ALIGNMENT - 1) & -ALIGNMENT


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        return _mapping(json.loads(path.read_text(encoding="utf-8")), str(path))
    except (OSError, json.JSONDecodeError) as error:
        raise Qwen25StaticFullPackageError(f"cannot read {path}: {error}") from error


def _inside(root: Path, filename: Any, location: str) -> Path:
    path = (root / _string(filename, f"{location}.file")).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise Qwen25StaticFullPackageError(f"{location} escapes its artifact directory") from error
    if not path.is_file() or path.stat().st_size <= 0:
        raise Qwen25StaticFullPackageError(f"{location} is missing or empty: {path}")
    return path


def _artifact(root: Path, value: Any, location: str) -> tuple[Path, int, str]:
    descriptor = _mapping(value, location)
    path = _inside(root, descriptor.get("file"), location)
    bytes_ = _integer(descriptor.get("bytes"), f"{location}.bytes", minimum=1)
    digest = _string(descriptor.get("sha256"), f"{location}.sha256")
    if len(digest) != 64 or path.stat().st_size != bytes_ or _sha256_file(path) != digest:
        raise Qwen25StaticFullPackageError(f"{location} bytes or SHA-256 mismatch")
    return path, bytes_, digest


def _write_padding(stream: BinaryIO, target: int) -> None:
    if stream.tell() > target:
        raise Qwen25StaticFullPackageError("internal package layout overlap")
    stream.write(bytes(target - stream.tell()))


def _validate_full_token(path: Path) -> dict[str, Any]:
    document = _read_json(path)
    if document.get("format") != TOKEN_ARTIFACT_FORMAT:
        raise Qwen25StaticFullPackageError(
            f"{path} is not a Qwen2.5 static full-token artifact"
        )
    for key in (
        "whole_token_executable",
        "npu_updates_kv",
        "npu_topk",
        "position_specialized",
    ):
        if not _boolean(document.get(key), f"{path}.{key}"):
            raise Qwen25StaticFullPackageError(f"{path}.{key} must be true")
    for key in (
        "activation_replay",
        "oracle_activation_input",
        "runtime_cpu_tensor_math",
        "runtime_cpu_float_math",
    ):
        if _boolean(document.get(key), f"{path}.{key}"):
            raise Qwen25StaticFullPackageError(f"{path} has forbidden {key}")
    if _integer(
        document.get("runtime_cpu_large_tensor_bytes_per_token"),
        f"{path}.runtime_cpu_large_tensor_bytes_per_token",
    ) != 0:
        raise Qwen25StaticFullPackageError(f"{path} requires CPU tensor transfer")
    if _integer(document.get("runtime_cpu_scalar_bytes_per_token"),
                f"{path}.runtime_cpu_scalar_bytes_per_token") != 8:
        raise Qwen25StaticFullPackageError(
            f"{path} must expose only one uint32 input and one uint32 output"
        )

    operators = set(_array(document.get("npu_operator_coverage"),
                           f"{path}.npu_operator_coverage"))
    missing = sorted(REQUIRED_NPU_OPERATORS - operators)
    if missing:
        raise Qwen25StaticFullPackageError(
            f"{path} lacks required NPU operators: {', '.join(missing)}"
        )
    sampling = _mapping(document.get("generation_policy"), f"{path}.generation_policy")
    if dict(sampling) != OFFICIAL_SAMPLING_POLICY:
        raise Qwen25StaticFullPackageError(
            f"{path} does not use the fixed official Qwen2.5 sampling policy"
        )
    if "execution_capabilities" in document:
        raise Qwen25StaticFullPackageError(
            f"{path} claims an unverified MQR4 v2 execution capability"
        )

    position = _integer(document.get("position"), f"{path}.position")
    valid_tokens = _integer(document.get("valid_tokens"), f"{path}.valid_tokens", minimum=1)
    kv = _mapping(document.get("kv_ring"), f"{path}.kv_ring")
    capacity = _integer(kv.get("capacity_tokens"), f"{path}.kv_ring.capacity_tokens", minimum=1)
    expected_valid = min(position + 1, capacity)
    if valid_tokens != expected_valid:
        raise Qwen25StaticFullPackageError(
            f"{path}.valid_tokens must equal min(position + 1, KV capacity)"
        )
    if _integer(kv.get("write_slot"), f"{path}.kv_ring.write_slot") != position % capacity:
        raise Qwen25StaticFullPackageError(f"{path} has the wrong KV write slot")
    if _integer(kv.get("logical_first_position"),
                f"{path}.kv_ring.logical_first_position") != position + 1 - expected_valid:
        raise Qwen25StaticFullPackageError(f"{path} has the wrong KV logical start")
    command_path, command_bytes, command_sha = _artifact(
        path.parent, document.get("command"), f"{path}.command"
    )
    command_count = _integer(document.get("command_count"), f"{path}.command_count", minimum=1)
    if command_bytes != command_count * 16:
        raise Qwen25StaticFullPackageError(f"{path} command bytes must equal count * 16")
    return {
        "document": document,
        "position": position,
        "valid_tokens": valid_tokens,
        "command_path": command_path,
        "command_bytes": command_bytes,
        "command_count": command_count,
        "command_sha256": command_sha,
        "kv": kv,
    }


def build_static_full_package(
    variant_paths: Sequence[Path],
    output_path: Path,
    *,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Pack consecutive, full-token position images into one DDR blob."""

    if not variant_paths:
        raise Qwen25StaticFullPackageError("at least one full-token variant is required")
    variants = [_validate_full_token(Path(path).resolve()) for path in variant_paths]
    variants.sort(key=lambda item: item["position"])
    positions = [item["position"] for item in variants]
    if positions[0] != 0:
        raise Qwen25StaticFullPackageError(
            "a new persistent session must include position zero"
        )
    if positions != list(range(positions[0], positions[0] + len(positions))):
        raise Qwen25StaticFullPackageError("full-token positions must be contiguous")

    first_document = variants[0]["document"]
    generation_policy = _mapping(
        first_document.get("generation_policy"), "generation_policy"
    )
    model = _mapping(first_document.get("model"), "model")
    for name, expected in QWEN25_05B_MODEL_GEOMETRY.items():
        if _integer(model.get(name), f"model.{name}", minimum=1) != expected:
            raise Qwen25StaticFullPackageError(
                f"model.{name} does not match Qwen2.5-0.5B ({expected})"
            )
    kv = variants[0]["kv"]
    capacity = _integer(kv.get("capacity_tokens"), "kv_ring.capacity_tokens", minimum=1)
    if capacity > HARDWARE_CONTEXT_MAX_TOKENS:
        raise Qwen25StaticFullPackageError(
            f"kv_ring.capacity_tokens exceeds {HARDWARE_CONTEXT_MAX_TOKENS}"
        )
    layers = _integer(model.get("layers"), "model.layers", minimum=1)
    kv_heads = _integer(model.get("kv_heads"), "model.kv_heads", minimum=1)
    head_dim = _integer(model.get("head_dim"), "model.head_dim", minimum=1)
    element_bytes = _integer(kv.get("element_bytes"), "kv_ring.element_bytes", minimum=1)
    token_stride = _integer(kv.get("token_stride_bytes"), "kv_ring.token_stride_bytes", minimum=1)
    expected_stride = layers * 2 * kv_heads * head_dim * element_bytes
    if token_stride != expected_stride:
        raise Qwen25StaticFullPackageError(
            f"KV token stride {token_stride} does not match model geometry {expected_stride}"
        )
    scalar = _mapping(first_document.get("scalar_interface"), "scalar_interface")
    input_l1 = _integer(scalar.get("input_token_l1"), "scalar_interface.input_token_l1")
    output_l1 = _integer(scalar.get("output_token_l1"), "scalar_interface.output_token_l1")
    vocabulary = _integer(model.get("vocabulary"), "model.vocabulary", minimum=1)
    selectors = _mapping(
        first_document.get("global_address_selectors"), "global_address_selectors"
    )
    if dict(selectors) != GLOBAL_ADDRESS_SELECTORS:
        raise Qwen25StaticFullPackageError(
            "full-token artifact uses an unsupported global address selector ABI"
        )

    shared_names = ("embedding", "weights", "constants", "tokenizer", "initial_kv")
    shared = _mapping(first_document.get("shared_artifacts"), "shared_artifacts")
    shared_files: list[tuple[str, Path, int, str]] = []
    shared_fingerprint: dict[str, tuple[int, str]] = {}
    for name in shared_names:
        path, bytes_, digest = _artifact(
            Path(variant_paths[0]).resolve().parent, shared.get(name), f"shared_artifacts.{name}"
        )
        shared_files.append((name, path, bytes_, digest))
        shared_fingerprint[name] = (bytes_, digest)
    if shared_fingerprint["initial_kv"][0] != capacity * token_stride:
        raise Qwen25StaticFullPackageError(
            "initial_kv bytes must equal KV capacity * token stride"
        )
    initial_kv_path = next(path for name, path, _bytes, _digest in shared_files
                           if name == "initial_kv")
    with initial_kv_path.open("rb") as initial_kv_stream:
        if any(
            any(block)
            for block in iter(lambda: initial_kv_stream.read(8 * 1024 * 1024), b"")
        ):
            raise Qwen25StaticFullPackageError("position-zero initial_kv must be all zero")

    for item in variants:
        document = item["document"]
        if _mapping(document.get("model"), "model") != model:
            raise Qwen25StaticFullPackageError("position variants describe different models")
        if _mapping(document.get("scalar_interface"), "scalar_interface") != scalar:
            raise Qwen25StaticFullPackageError("position variants use different scalar interfaces")
        if _mapping(document.get("global_address_selectors"),
                    "global_address_selectors") != selectors:
            raise Qwen25StaticFullPackageError(
                "position variants use different global address selectors"
            )
        if _mapping(document.get("generation_policy"), "generation_policy") != generation_policy:
            raise Qwen25StaticFullPackageError(
                "position variants use different generation policies"
            )
        if dict(item["kv"]) != dict(kv):
            # Per-position ring fields are allowed to differ.
            stable_keys = ("capacity_tokens", "element_bytes", "token_stride_bytes", "layout")
            if any(item["kv"].get(key) != kv.get(key) for key in stable_keys):
                raise Qwen25StaticFullPackageError("position variants use different KV layouts")
        current_shared = _mapping(document.get("shared_artifacts"), "shared_artifacts")
        for name in shared_names:
            descriptor = _mapping(current_shared.get(name), f"shared_artifacts.{name}")
            if (_integer(descriptor.get("bytes"), f"{name}.bytes"),
                    _string(descriptor.get("sha256"), f"{name}.sha256")) != shared_fingerprint[name]:
                raise Qwen25StaticFullPackageError("position variants do not share identical artifacts")

    table_offset = HEADER_BYTES
    commands_offset = _align(table_offset + len(variants) * POSITION_RECORD_BYTES)
    cursor = commands_offset
    position_records = bytearray()
    command_layout: list[dict[str, Any]] = []
    for item in variants:
        command_offset = cursor
        position_records.extend(
            POSITION_RECORD.pack(
                item["position"], item["valid_tokens"], command_offset,
                item["command_count"], item["position"] % capacity,
                _integer(item["document"].get("max_cycles"), "max_cycles", minimum=1),
                bytes.fromhex(item["command_sha256"]),
            )
        )
        command_layout.append(
            {
                "position": item["position"],
                "valid_tokens": item["valid_tokens"],
                "kv_write_slot": item["position"] % capacity,
                "offset": command_offset,
                "bytes": item["command_bytes"],
                "command_count": item["command_count"],
                "sha256": item["command_sha256"],
            }
        )
        cursor = _align(cursor + item["command_bytes"])

    shared_layout: dict[str, dict[str, Any]] = {}
    for name, _path, bytes_, digest in shared_files:
        shared_layout[name] = {"offset": cursor, "bytes": bytes_, "sha256": digest}
        cursor = _align(cursor + bytes_)
    total_bytes = cursor
    flags = FLAG_POSITION_SPECIALIZED | FLAG_KV_RING
    header = HEADER.pack(
        MAGIC, VERSION, HEADER_BYTES, POSITION_RECORD_BYTES, len(variants),
        positions[0], capacity, vocabulary, layers, kv_heads, head_dim,
        element_bytes, token_stride, input_l1, output_l1, flags, 0,
        total_bytes, table_offset, commands_offset,
        shared_layout["embedding"]["offset"], shared_layout["weights"]["offset"],
        shared_layout["constants"]["offset"], shared_layout["tokenizer"]["offset"],
        shared_layout["initial_kv"]["offset"], bytes(32),
    )
    if len(header) > HEADER_BYTES:
        raise AssertionError("Qwen2.5 full package header exceeds reserved space")

    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    try:
        with temporary.open("wb+") as stream:
            stream.write(header)
            _write_padding(stream, HEADER_BYTES)
            stream.write(position_records)
            for item, layout in zip(variants, command_layout, strict=True):
                _write_padding(stream, layout["offset"])
                stream.write(item["command_path"].read_bytes())
            for (name, path, _bytes, _digest) in shared_files:
                _write_padding(stream, shared_layout[name]["offset"])
                with path.open("rb") as source:
                    while block := source.read(8 * 1024 * 1024):
                        stream.write(block)
            _write_padding(stream, total_bytes)
            # The digest covers the complete package with this field zeroed.
            stream.flush()
            stream.seek(0)
            digest = hashlib.sha256(stream.read()).digest()
            digest_offset = HEADER.size - 32
            stream.seek(digest_offset)
            stream.write(digest)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()

    result = {
        "format": FORMAT,
        "package": str(output_path),
        "package_bytes": total_bytes,
        "package_sha256": _sha256_file(output_path),
        "validation_scope": "complete numerical token graph; no activation replay",
        "staged_activation_replay": False,
        "bounded_position_range": {"first": positions[0], "last": positions[-1]},
        "context_capacity_tokens": capacity,
        "position_program_count": len(variants),
        "execution_context_limit_tokens": min(capacity, len(variants)),
        "model": dict(model),
        "kv_ring": {
            "capacity_tokens": capacity,
            "token_stride_bytes": token_stride,
            "element_bytes": element_bytes,
            "layout": kv.get("layout"),
            "wrap_rule": "write_slot = absolute_position % capacity_tokens",
            "retention_rule": "retain [position + 1 - valid_tokens, position]",
        },
        "scalar_interface": dict(scalar),
        "global_address_selectors": dict(selectors),
        "generation_policy": dict(generation_policy),
        "runtime": {
            "persistent_session": True,
            "address_roots_configured_once": True,
            "cpu_scalar_bytes_per_token": 8,
            "cpu_candidate_bytes_per_token": generation_policy[
                "cpu_candidate_bytes_per_token"
            ],
            "cpu_large_tensor_bytes_per_token": 0,
            "cpu_tensor_math": False,
            "cpu_fixed_point_candidate_sampling": True,
            "sampling_overlap": generation_policy["overlap"],
            "uart_token_after_each_completed_program": True,
        },
        "positions": command_layout,
        "shared_artifacts": shared_layout,
    }
    if manifest_path is None:
        manifest_path = output_path.with_suffix(output_path.suffix + ".json")
    manifest_path.resolve().write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def build_reusable_context_package(
    command_path: Path,
    output_path: Path,
    *,
    command_count: int,
    capacity_tokens: int,
    shared_artifacts: Mapping[str, Mapping[str, Any]],
    model: Mapping[str, Any] | None = None,
    scalar_interface: Mapping[str, Any] | None = None,
    kv_element_bytes: int = 2,
    kv_layout: str = "layer-major-token-kv-head-dimension",
    manifest_path: Path | None = None,
    max_cycles: int = 1,
    prefill_command_count: int = 0,
) -> dict[str, Any]:
    """Pack one position-independent Q25FUL2 command graph.

    The source command artifact must already use PROGRAM_CONTEXT and the
    online attention descriptor contract.  This function only packages and
    validates that graph; it never turns a position-specialized image into a
    reusable one by inference.
    """

    from compiler.tvm_backend import qwen25_reusable_context_abi as reusable

    command_path = command_path.resolve()
    if not command_path.is_file() or command_path.stat().st_size <= 0:
        raise Qwen25StaticFullPackageError("reusable command image is missing")
    if command_count <= 0 or command_path.stat().st_size != command_count * 16:
        raise Qwen25StaticFullPackageError("reusable command bytes must equal count * 16")
    command_image = command_path.read_bytes()
    command_contract = validate_reusable_command_image(command_image)
    prefill_entry = (validate_prefill_command_prefix(command_image, prefill_command_count)
                     if prefill_command_count else None)
    if capacity_tokens <= 0 or capacity_tokens > HARDWARE_CONTEXT_MAX_TOKENS:
        raise Qwen25StaticFullPackageError("reusable KV capacity is outside the hardware limit")
    if max_cycles <= 0:
        raise Qwen25StaticFullPackageError("reusable command max_cycles must be positive")

    default_model = {
        "name": "Qwen2.5-0.5B-Instruct-AWQ",
        **QWEN25_05B_MODEL_GEOMETRY,
    }
    model_data = dict(default_model if model is None else model)
    for name, expected in QWEN25_05B_MODEL_GEOMETRY.items():
        if _integer(model_data.get(name), f"model.{name}", minimum=1) != expected:
            raise Qwen25StaticFullPackageError(
                f"model.{name} does not match Qwen2.5-0.5B ({expected})"
            )
    scalar = dict(scalar_interface or {
        "input_token_l1": 0,
        "output_token_l1": REUSABLE_OUTPUT_TOKEN_L1,
    })
    input_l1 = _integer(scalar.get("input_token_l1"), "scalar_interface.input_token_l1")
    output_l1 = _integer(scalar.get("output_token_l1"), "scalar_interface.output_token_l1")

    shared_names = ("embedding", "weights", "constants", "tokenizer", "initial_kv")
    shared_files: list[tuple[str, Path, int, str]] = []
    for name in shared_names:
        path, bytes_, digest = _artifact(
            command_path.parent, shared_artifacts.get(name),
            f"shared_artifacts.{name}"
        )
        shared_files.append((name, path, bytes_, digest))
    token_stride = QWEN25_05B_MODEL_GEOMETRY["layers"] * 2 * \
        QWEN25_05B_MODEL_GEOMETRY["kv_heads"] * \
        QWEN25_05B_MODEL_GEOMETRY["head_dim"] * kv_element_bytes
    if shared_files[-1][2] != capacity_tokens * token_stride:
        raise Qwen25StaticFullPackageError(
            "initial_kv bytes must equal capacity * model KV token stride"
        )
    with shared_files[-1][1].open("rb") as initial_kv:
        while block := initial_kv.read(8 * 1024 * 1024):
            if any(block):
                raise Qwen25StaticFullPackageError("initial_kv must be zero-filled")

    descriptor_offset = HEADER_BYTES
    command_offset = _align(descriptor_offset + REUSABLE_DESCRIPTOR_BYTES)
    shared_offset = _align(command_offset + command_path.stat().st_size)
    shared_layout: dict[str, dict[str, Any]] = {}
    cursor = shared_offset
    constants_offset: int | None = None
    for name, path, bytes_, digest in shared_files:
        if name == "initial_kv":
            # AREF windows are 16 MiB relative to the selector base.  Q25FUL2
            # roots selector 5 at ``constants`` (which need not itself be
            # package-aligned), so align the ring relative to that base.  An
            # absolute package alignment would still leave a shifted window
            # boundary and let a fixed 128-token chunk cross it.
            if constants_offset is None:
                raise Qwen25StaticFullPackageError(
                    "initial_kv must follow the constants section"
                )
            relative = cursor - constants_offset
            cursor = constants_offset + (
                (relative + GADDR_WINDOW_BYTES - 1) & -GADDR_WINDOW_BYTES
            )
        shared_layout[name] = {"offset": cursor, "bytes": bytes_, "sha256": digest}
        if name == "constants":
            constants_offset = cursor
        cursor = _align(cursor + bytes_)
    total_bytes = cursor
    descriptor = reusable.for_reusable_capacity(
        capacity_tokens, command_offset=command_offset,
        command_count=command_count, max_cycles=max_cycles,
        context_patch_count=command_contract["context_patch_count"],
        online_softmax_pv_count=command_contract["online_softmax_pv_count"],
        prefill_command_count=prefill_command_count,
    ).pack()
    header = HEADER.pack(
        REUSABLE_MAGIC, REUSABLE_VERSION, HEADER_BYTES,
        REUSABLE_DESCRIPTOR_BYTES, 1, 0, capacity_tokens,
        int(model_data["vocabulary"]), int(model_data["layers"]),
        int(model_data["kv_heads"]), int(model_data["head_dim"]),
        kv_element_bytes, token_stride, input_l1, output_l1,
        FLAG_REUSABLE_CONTEXT | FLAG_KV_RING | FLAG_ONLINE_SOFTMAX_PV,
        command_count,
        total_bytes, descriptor_offset, command_offset,
        shared_layout["embedding"]["offset"], shared_layout["weights"]["offset"],
        shared_layout["constants"]["offset"], shared_layout["tokenizer"]["offset"],
        shared_layout["initial_kv"]["offset"], bytes(32),
    )
    if len(header) > HEADER_BYTES:
        raise AssertionError("Q25FUL2 header exceeds reserved space")
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    try:
        with temporary.open("wb+") as stream:
            stream.write(header)
            _write_padding(stream, descriptor_offset)
            stream.write(descriptor)
            _write_padding(stream, command_offset)
            stream.write(command_image)
            for name, path, _bytes, _digest in shared_files:
                _write_padding(stream, shared_layout[name]["offset"])
                with path.open("rb") as source:
                    while block := source.read(8 * 1024 * 1024):
                        stream.write(block)
            _write_padding(stream, total_bytes)
            stream.flush()
            stream.seek(0)
            digest = hashlib.sha256(stream.read()).digest()
            stream.seek(HEADER.size - 32)
            stream.write(digest)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    result = {
        "format": "transformer_npu.qwen25_static_full_soc_package.v2",
        "package": str(output_path),
        "package_bytes": total_bytes,
        "package_sha256": _sha256_file(output_path),
        "reusable_context": True,
        "context_capacity_tokens": capacity_tokens,
        "command_offset": command_offset,
        "command_count": command_count,
        "command_contract": command_contract,
        "prefill_entry": prefill_entry,
        "max_cycles": max_cycles,
        "model": model_data,
        "scalar_interface": scalar,
        "kv_ring": {
            "capacity_tokens": capacity_tokens,
            "token_stride_bytes": token_stride,
            "element_bytes": kv_element_bytes,
            "layout": kv_layout,
        },
        "shared_artifacts": shared_layout,
        "runtime": {
            "persistent_session": True,
            "position_program_count": 1,
            "context_descriptor_bytes": REUSABLE_DESCRIPTOR_BYTES,
            "cpu_large_tensor_bytes_per_token": 0,
        },
    }
    if manifest_path is None:
        manifest_path = output_path.with_suffix(output_path.suffix + ".json")
    manifest_path.resolve().write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    result = build_static_full_package(args.variant, args.output, manifest_path=args.manifest)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
