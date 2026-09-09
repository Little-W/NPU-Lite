#!/usr/bin/env python3
"""Package a bounded set of fixed-position LFM2 static token programs.

The current LFM2 decoder has a correct cmd128 image for one *fixed* causal
position.  Its position value is encoded both in the RoPE/KV DMA fill and in
the Attention valid-length commands, so reusing one image for a later token
would be incorrect.  This module turns a finite set of such images into one
deployment contract:

* embedding, patched weights, KV/RoPE, tokenizer, and the NPU-only ShortConv
  state-init image remain shared immutable artifacts;
* each position gets one entry in a contiguous command-bank file and an
  independently launchable physical program address; and
* a small generated C selector launches the matching program through the
  existing driver-only SoC session without CPU tensor math or copying.

Because that selector keeps one hardware session alive, each image must leave
the mutable weight-window selector at window zero.  The position-image exporter
therefore emits these package variants with
``restore_final_weight_window=True``.  This is an artifact ABI requirement,
not a request for the selector to reset architectural state between tokens.

It intentionally solves only a bounded prefix (for example positions 0..31).
It does not claim dynamic causal-mask semantics, arbitrary context length, or
an unbounded chat loop.  Those require a later ISA/RTL change.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


CMD128_BYTES = 16
AREF_WINDOW_BYTES = 1 << 24
COPY_CHUNK_BYTES = 1 << 20
MAX_STATIC_POSITION = 4095
NPU_PHYS_ADDR_LIMIT = 1 << 40
PACKAGE_FORMAT = "lfm2_static_decode_position_package_v1"
LAYOUT_FORMAT = "lfm2_soc_ddr_layout_v1"
TOKEN_ARTIFACT_KIND = "lfm2_static_decode_token_cmd128"
STATE_INIT_ARTIFACT_KIND = "lfm2_static_decode_state_init_cmd128"
CONTROLLER_HEADER = "lfm2_350m_static_position_dispatch.h"
CONTROLLER_SOURCE = "lfm2_350m_static_position_dispatch.c"


class LFM2StaticPositionPackageError(ValueError):
    """Raised when fixed-position artifacts cannot share one deployment."""


@dataclass(frozen=True)
class SharedArtifact:
    """One immutable data-plane artifact reused by all command variants."""

    name: str
    file: Path
    bytes: int
    sha256: str
    physical_address: int
    aref_window_bytes: int | None = None


@dataclass(frozen=True)
class StateInitArtifact:
    """The NPU-only, once-per-session ShortConv state initializer."""

    file: Path
    bytes: int
    sha256: str
    command_count: int
    physical_address: int


@dataclass(frozen=True)
class PositionVariant:
    """One complete cmd128 program tied to one causal position."""

    position: int
    valid_tokens: int
    file: Path
    command_bytes: int
    command_count: int
    sha256: str
    input_token_l1_address: int
    output_token_l1_address: int
    effective_final_weight_window: int
    state_init_sha256: str
    state_init_bytes: int
    state_init_command_count: int


@dataclass(frozen=True)
class SharedDdrLayout:
    """The existing data-plane addresses preserved by a command-bank extension."""

    path: Path
    base: int
    limit: int
    input: SharedArtifact
    weight: SharedArtifact
    kv: SharedArtifact
    tokenizer: SharedArtifact
    state_init: StateInitArtifact


def _mapping(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise LFM2StaticPositionPackageError(f"{location} must be an object")
    return value


def _integer(value: Any, location: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise LFM2StaticPositionPackageError(f"{location} must be an integer >= {minimum}")
    return value


def _boolean(value: Any, location: str) -> bool:
    if not isinstance(value, bool):
        raise LFM2StaticPositionPackageError(f"{location} must be a boolean")
    return value


def _string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value:
        raise LFM2StaticPositionPackageError(f"{location} must be a non-empty string")
    return value


def _sha256(value: Path) -> str:
    digest = hashlib.sha256()
    try:
        with value.open("rb") as source:
            while True:
                block = source.read(COPY_CHUNK_BYTES)
                if not block:
                    break
                digest.update(block)
    except OSError as error:
        raise LFM2StaticPositionPackageError(f"cannot hash {value}: {error}") from error
    return digest.hexdigest()


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise LFM2StaticPositionPackageError(f"cannot read {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise LFM2StaticPositionPackageError(f"{path} is not valid JSON") from error
    return _mapping(document, str(path))


def _resolve_file(root: Path, filename: str, location: str) -> Path:
    path = (root / filename).resolve()
    try:
        status = path.stat()
    except OSError as error:
        raise LFM2StaticPositionPackageError(f"{location} does not exist: {path}") from error
    if not path.is_file() or status.st_size <= 0:
        raise LFM2StaticPositionPackageError(f"{location} must be a non-empty regular file")
    return path


def _relative_path(path: Path, destination_parent: Path) -> str:
    return os.path.relpath(path.resolve(), destination_parent.resolve())


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 0 or alignment & (alignment - 1):
        raise AssertionError("alignment must be a power of two")
    return (value + alignment - 1) & -alignment


def _span_end(address: int, bytes_: int, location: str) -> int:
    if address < 0 or bytes_ <= 0:
        raise LFM2StaticPositionPackageError(f"{location} must be a non-empty span")
    end = address + bytes_
    if end <= address:
        raise LFM2StaticPositionPackageError(f"{location} overflows")
    return end


def _check_span(address: int, bytes_: int, base: int, limit: int, location: str) -> None:
    end = _span_end(address, bytes_, location)
    if address < base or end - 1 > limit:
        raise LFM2StaticPositionPackageError(f"{location} lies outside M_AXI aperture")


def _artifact_from_document(document: Mapping[str, Any]) -> Mapping[str, Any]:
    """Find the flattened token-image artifact in an image or export plan."""

    candidates: list[Any] = [document, document.get("static_decode_token_artifact")]
    deployment = document.get("deployment_artifacts")
    if isinstance(deployment, Mapping):
        candidates.append(deployment.get("command"))
    for candidate in candidates:
        if isinstance(candidate, Mapping) and candidate.get("artifact_kind") == TOKEN_ARTIFACT_KIND:
            return candidate
    raise LFM2StaticPositionPackageError(
        "document does not contain an lfm2_static_decode_token_cmd128 artifact"
    )


def _state_init_from_document(document: Mapping[str, Any], artifact: Mapping[str, Any]) -> Mapping[str, Any]:
    candidates: list[Any] = [
        artifact.get("shortconv_l1_state_init_artifact"),
        document.get("static_decode_state_init_artifact"),
    ]
    deployment = document.get("deployment_artifacts")
    if isinstance(deployment, Mapping):
        command = deployment.get("command")
        if isinstance(command, Mapping):
            candidates.append(command.get("shortconv_l1_state_init_artifact"))
    for candidate in candidates:
        if isinstance(candidate, Mapping) and candidate.get("artifact_kind") == STATE_INIT_ARTIFACT_KIND:
            return candidate
    raise LFM2StaticPositionPackageError("token artifact lacks a state-init artifact")


def _artifact_scalar_address(
    artifact: Mapping[str, Any], name: str, aliases: Sequence[str]
) -> int:
    for key in aliases:
        value = artifact.get(key)
        if value is not None:
            return _integer(value, f"token artifact.{key}")
    scalar = artifact.get("host_l1_scalar_interface")
    if isinstance(scalar, Mapping):
        for key in aliases:
            value = scalar.get(key)
            if value is not None:
                return _integer(value, f"token artifact.host_l1_scalar_interface.{key}")
    raise LFM2StaticPositionPackageError(f"token artifact lacks {name}")


def _parse_position_variant(path: Path) -> PositionVariant:
    document = _read_json(path)
    artifact = _artifact_from_document(document)
    position = _integer(artifact.get("position"), "token artifact.position")
    if position > MAX_STATIC_POSITION:
        raise LFM2StaticPositionPackageError("token artifact position exceeds ISA limit")
    valid_tokens = _integer(artifact.get("valid_tokens"), "token artifact.valid_tokens", minimum=1)
    if valid_tokens != position + 1:
        raise LFM2StaticPositionPackageError("token artifact valid_tokens must equal position + 1")
    if not _boolean(artifact.get("fixed_position"), "token artifact.fixed_position"):
        raise LFM2StaticPositionPackageError("token artifact must be position-specialized")
    if _boolean(
        artifact.get("persistent_long_context_deployment_ready"),
        "token artifact.persistent_long_context_deployment_ready",
    ):
        raise LFM2StaticPositionPackageError("bounded package cannot claim dynamic long context")
    if not _boolean(
        artifact.get("whole_token_executable"), "token artifact.whole_token_executable"
    ):
        raise LFM2StaticPositionPackageError("token artifact must be whole-token executable")
    if not _boolean(
        artifact.get("shortconv_l1_state_init_required"),
        "token artifact.shortconv_l1_state_init_required",
    ):
        raise LFM2StaticPositionPackageError("token artifact must require NPU state init")
    effective_final_weight_window = _integer(
        artifact.get("effective_final_weight_window"),
        "token artifact.effective_final_weight_window",
    )
    if effective_final_weight_window != 0:
        raise LFM2StaticPositionPackageError(
            "token artifact must restore effective_final_weight_window to 0"
        )

    command_count = _integer(
        artifact.get("command_count", artifact.get("commands")),
        "token artifact.command_count",
        minimum=1,
    )
    command_bytes = _integer(
        artifact.get("command_bytes", artifact.get("bytes")),
        "token artifact.command_bytes",
        minimum=CMD128_BYTES,
    )
    if command_bytes != command_count * CMD128_BYTES:
        raise LFM2StaticPositionPackageError(
            "token artifact command bytes must equal command_count * 16"
        )
    command_file = _resolve_file(
        path.parent,
        _string(artifact.get("file"), "token artifact.file"),
        "token command image",
    )
    if command_file.stat().st_size != command_bytes:
        raise LFM2StaticPositionPackageError("token command image byte count differs from artifact")
    expected_sha = _string(artifact.get("sha256"), "token artifact.sha256")
    actual_sha = _sha256(command_file)
    if actual_sha != expected_sha:
        raise LFM2StaticPositionPackageError("token command image SHA-256 differs from artifact")

    cpu_bytes = _integer(
        artifact.get("runtime_cpu_bytes_per_token"),
        "token artifact.runtime_cpu_bytes_per_token",
    )
    token_bytes = _integer(
        artifact.get("runtime_cpu_scalar_token_bytes_per_token"),
        "token artifact.runtime_cpu_scalar_token_bytes_per_token",
    )
    result_bytes = _integer(
        artifact.get("runtime_cpu_scalar_result_bytes_per_token"),
        "token artifact.runtime_cpu_scalar_result_bytes_per_token",
    )
    if (cpu_bytes, token_bytes, result_bytes) != (8, 4, 4):
        raise LFM2StaticPositionPackageError(
            "token artifact must retain the 4-byte input plus 4-byte output ABI"
        )
    if _integer(
        artifact.get("runtime_cpu_large_tensor_bytes_per_token"),
        "token artifact.runtime_cpu_large_tensor_bytes_per_token",
    ) != 0 or _integer(
        artifact.get("intermediate_cpu_copy_bytes"),
        "token artifact.intermediate_cpu_copy_bytes",
    ) != 0:
        raise LFM2StaticPositionPackageError("token artifact has forbidden CPU tensor copies")
    for key in (
        "runtime_cpu_vector_math",
        "runtime_cpu_float_math",
        "runtime_cpu_floating_point_math",
    ):
        if _boolean(artifact.get(key), f"token artifact.{key}"):
            raise LFM2StaticPositionPackageError(f"token artifact has forbidden {key}")

    state = _state_init_from_document(document, artifact)
    state_count = _integer(
        state.get("command_count", state.get("commands")),
        "state init command_count",
        minimum=1,
    )
    state_bytes = _integer(
        state.get("command_bytes", state.get("bytes")),
        "state init command bytes",
        minimum=CMD128_BYTES,
    )
    if state_bytes != state_count * CMD128_BYTES:
        raise LFM2StaticPositionPackageError("state init bytes must equal command_count * 16")
    return PositionVariant(
        position=position,
        valid_tokens=valid_tokens,
        file=command_file,
        command_bytes=command_bytes,
        command_count=command_count,
        sha256=actual_sha,
        input_token_l1_address=_artifact_scalar_address(
            artifact, "input token L1 address", ("input_token_l1_address", "input_token_l1_addr")
        ),
        output_token_l1_address=_artifact_scalar_address(
            artifact, "output token L1 address", ("output_token_l1_address", "next_token_l1_addr")
        ),
        effective_final_weight_window=effective_final_weight_window,
        state_init_sha256=_string(state.get("sha256"), "state init sha256"),
        state_init_bytes=state_bytes,
        state_init_command_count=state_count,
    )


def _deployment_artifact(document: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    deployment = _mapping(document.get("deployment_artifacts"), "export plan.deployment_artifacts")
    return _mapping(deployment.get(name), f"export plan.deployment_artifacts.{name}")


def _metadata_file_bytes_sha(
    record: Mapping[str, Any], root: Path, location: str
) -> tuple[Path, int, str]:
    byte_count = _integer(record.get("bytes"), f"{location}.bytes", minimum=1)
    file = _resolve_file(root, _string(record.get("file"), f"{location}.file"), location)
    if file.stat().st_size != byte_count:
        raise LFM2StaticPositionPackageError(f"{location} file size differs from metadata")
    # Older static LFM export plans recorded the tokenizer byte count but not
    # its digest.  Derive the digest here so the package manifest is still a
    # complete deployment contract, while continuing to reject an explicitly
    # supplied digest that disagrees with the file.
    expected_value = record.get("sha256")
    expected_sha = (
        _string(expected_value, f"{location}.sha256")
        if expected_value is not None
        else None
    )
    actual_sha = _sha256(file)
    if expected_sha is not None and actual_sha != expected_sha:
        raise LFM2StaticPositionPackageError(f"{location} SHA-256 differs from metadata")
    return file, byte_count, actual_sha


def _parse_layout_artifact(
    layout: Mapping[str, Any],
    layout_root: Path,
    *,
    name: str,
    record: Mapping[str, Any],
    expected_bytes: int,
    expected_sha: str,
    require_aref: bool,
) -> SharedArtifact:
    address = _integer(record.get("address"), f"layout.{name}.address")
    bytes_ = _integer(record.get("bytes"), f"layout.{name}.bytes", minimum=1)
    base = _integer(_mapping(layout.get("m_axi"), "layout.m_axi").get("base"), "layout.m_axi.base")
    limit = _integer(_mapping(layout.get("m_axi"), "layout.m_axi").get("limit"), "layout.m_axi.limit")
    _check_span(address, bytes_, base, limit, f"layout.{name}")
    if bytes_ != expected_bytes:
        raise LFM2StaticPositionPackageError(f"layout.{name}.bytes differs from export plan")
    if require_aref:
        if address % AREF_WINDOW_BYTES:
            raise LFM2StaticPositionPackageError(f"layout.{name}.address is not 16 MiB aligned")
        window = _integer(record.get("aref_window_bytes"), f"layout.{name}.aref_window_bytes")
        if window != AREF_WINDOW_BYTES:
            raise LFM2StaticPositionPackageError(f"layout.{name} uses a nonstandard AREF window")
        if _integer(record.get("static_aref_base_ref"), f"layout.{name}.static_aref_base_ref") != 0:
            raise LFM2StaticPositionPackageError(f"layout.{name} has a nonzero static AREF base")
    else:
        window = None
    file = _resolve_file(layout_root, _string(record.get("file"), f"layout.{name}.file"), f"layout.{name}")
    if file.stat().st_size != bytes_:
        raise LFM2StaticPositionPackageError(f"layout.{name} file size differs from layout")
    actual_sha = _sha256(file)
    if actual_sha != expected_sha:
        raise LFM2StaticPositionPackageError(f"layout.{name} SHA-256 differs from export plan")
    return SharedArtifact(
        name=name,
        file=file,
        bytes=bytes_,
        sha256=actual_sha,
        physical_address=address,
        aref_window_bytes=window,
    )


def _parse_shared_layout(shared_plan_path: Path, layout_path: Path) -> SharedDdrLayout:
    plan = _read_json(shared_plan_path)
    layout = _read_json(layout_path)
    if layout.get("format") != LAYOUT_FORMAT:
        raise LFM2StaticPositionPackageError(f"layout.format must be {LAYOUT_FORMAT}")
    m_axi = _mapping(layout.get("m_axi"), "layout.m_axi")
    base = _integer(m_axi.get("base"), "layout.m_axi.base")
    limit = _integer(m_axi.get("limit"), "layout.m_axi.limit")
    if base >= limit or base & 7 or limit & 7:
        raise LFM2StaticPositionPackageError("layout M_AXI aperture must be ordered and 8-byte aligned")
    regions = _mapping(layout.get("regions"), "layout.regions")
    layout_root = layout_path.resolve().parent
    plan_root = shared_plan_path.resolve().parent

    plan_records = {
        "input": _deployment_artifact(plan, "embedding"),
        "weight": _deployment_artifact(plan, "weight"),
        "kv": _deployment_artifact(plan, "kv_rope"),
        "tokenizer": _deployment_artifact(plan, "tokenizer"),
    }
    metadata: dict[str, tuple[Path, int, str]] = {
        name: _metadata_file_bytes_sha(record, plan_root, f"export {name}")
        for name, record in plan_records.items()
    }
    input_artifact = _parse_layout_artifact(
        layout, layout_root, name="regions.input", record=_mapping(regions.get("input"), "layout.regions.input"),
        expected_bytes=metadata["input"][1], expected_sha=metadata["input"][2], require_aref=True
    )
    weight_artifact = _parse_layout_artifact(
        layout, layout_root, name="regions.weight", record=_mapping(regions.get("weight"), "layout.regions.weight"),
        expected_bytes=metadata["weight"][1], expected_sha=metadata["weight"][2], require_aref=True
    )
    kv_artifact = _parse_layout_artifact(
        layout, layout_root, name="regions.kv", record=_mapping(regions.get("kv"), "layout.regions.kv"),
        expected_bytes=metadata["kv"][1], expected_sha=metadata["kv"][2], require_aref=True
    )
    tokenizer_artifact = _parse_layout_artifact(
        layout, layout_root, name="tokenizer", record=_mapping(layout.get("tokenizer"), "layout.tokenizer"),
        expected_bytes=metadata["tokenizer"][1], expected_sha=metadata["tokenizer"][2], require_aref=False
    )

    state_metadata = _mapping(plan.get("static_decode_state_init_artifact"), "plan.static_decode_state_init_artifact")
    if state_metadata.get("artifact_kind") != STATE_INIT_ARTIFACT_KIND:
        raise LFM2StaticPositionPackageError("shared plan has no static state-init cmd128 image")
    state_file, state_bytes, state_sha = _metadata_file_bytes_sha(
        state_metadata, plan_root, "export state init"
    )
    state_count = _integer(
        state_metadata.get("command_count", state_metadata.get("commands")),
        "export state init command_count",
        minimum=1,
    )
    if state_bytes != state_count * CMD128_BYTES:
        raise LFM2StaticPositionPackageError("export state init bytes do not match command count")
    state_layout = _mapping(layout.get("l1_state_init_program"), "layout.l1_state_init_program")
    state_address = _integer(state_layout.get("address"), "layout.l1_state_init_program.address")
    state_layout_bytes = _integer(state_layout.get("bytes"), "layout.l1_state_init_program.bytes", minimum=1)
    state_layout_count = _integer(state_layout.get("command_count"), "layout.l1_state_init_program.command_count", minimum=1)
    if state_layout_bytes != state_bytes or state_layout_count != state_count:
        raise LFM2StaticPositionPackageError("layout state-init record differs from export plan")
    _check_span(state_address, state_bytes, base, limit, "layout state-init")
    layout_state_file = _resolve_file(
        layout_root, _string(state_layout.get("file"), "layout.l1_state_init_program.file"), "layout state-init"
    )
    if _sha256(layout_state_file) != state_sha:
        raise LFM2StaticPositionPackageError("layout state-init SHA-256 differs from export plan")
    state_init = StateInitArtifact(
        file=layout_state_file,
        bytes=state_bytes,
        sha256=state_sha,
        command_count=state_count,
        physical_address=state_address,
    )
    return SharedDdrLayout(
        path=layout_path.resolve(),
        base=base,
        limit=limit,
        input=input_artifact,
        weight=weight_artifact,
        kv=kv_artifact,
        tokenizer=tokenizer_artifact,
        state_init=state_init,
    )


def _validate_variant_shared_contract(
    variant: PositionVariant, shared: SharedDdrLayout
) -> None:
    if (
        variant.state_init_sha256 != shared.state_init.sha256
        or variant.state_init_bytes != shared.state_init.bytes
        or variant.state_init_command_count != shared.state_init.command_count
    ):
        raise LFM2StaticPositionPackageError(
            f"position {variant.position} does not share the common state-init image"
        )


def _validate_variant_data_plane(path: Path, shared: SharedDdrLayout) -> None:
    """Reject a full export plan that silently names different model data.

    A direct token-artifact JSON deliberately contains only the command
    contract, and is valid when a separately supplied shared plan owns data
    artifacts.  A full plan, on the other hand, has enough information to
    prove that embedding/weight/KV/tokenizer really are shared.
    """

    document = _read_json(path)
    deployment = document.get("deployment_artifacts")
    if not isinstance(deployment, Mapping):
        return
    expected = {
        "embedding": shared.input,
        "weight": shared.weight,
        "kv_rope": shared.kv,
        "tokenizer": shared.tokenizer,
    }
    for name, common in expected.items():
        record = _mapping(deployment.get(name), f"position deployment.{name}")
        variant_bytes = _integer(
            record.get("bytes"), f"position deployment.{name}.bytes", minimum=1
        )
        expected_value = record.get("sha256")
        variant_sha = (
            _string(expected_value, f"position deployment.{name}.sha256")
            if expected_value is not None
            else _sha256(
                _resolve_file(
                    path.parent,
                    _string(record.get("file"), f"position deployment.{name}.file"),
                    f"position deployment.{name}",
                )
            )
        )
        if variant_bytes != common.bytes or variant_sha != common.sha256:
            raise LFM2StaticPositionPackageError(
                f"{path.name} does not share the common {name} artifact"
            )


def _copy_command_bank(
    variants: Sequence[PositionVariant], bank_path: Path
) -> tuple[list[int], str, int]:
    """Write every command image once, using bounded I/O and atomic replace."""

    bank_path = bank_path.resolve()
    for variant in variants:
        if bank_path == variant.file:
            raise LFM2StaticPositionPackageError("command bank would overwrite a variant image")
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{bank_path.name}.", suffix=".tmp", dir=bank_path.parent
    )
    temporary = Path(temporary_name)
    offsets: list[int] = []
    digest = hashlib.sha256()
    cursor = 0
    try:
        with os.fdopen(descriptor, "wb") as destination:
            for variant in variants:
                aligned = _align_up(cursor, CMD128_BYTES)
                if aligned > cursor:
                    pad = b"\0" * (aligned - cursor)
                    destination.write(pad)
                    digest.update(pad)
                cursor = aligned
                offsets.append(cursor)
                copied = 0
                variant_digest = hashlib.sha256()
                with variant.file.open("rb") as source:
                    while copied < variant.command_bytes:
                        block = source.read(min(COPY_CHUNK_BYTES, variant.command_bytes - copied))
                        if not block:
                            raise LFM2StaticPositionPackageError(
                                f"short command image while copying position {variant.position}"
                            )
                        destination.write(block)
                        digest.update(block)
                        variant_digest.update(block)
                        copied += len(block)
                    if source.read(1):
                        raise LFM2StaticPositionPackageError(
                            f"command image changed while copying position {variant.position}"
                        )
                if variant_digest.hexdigest() != variant.sha256:
                    raise LFM2StaticPositionPackageError(
                        f"command image changed while copying position {variant.position}"
                    )
                cursor += copied
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, bank_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return offsets, digest.hexdigest(), cursor


def _atomic_json_write(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as destination:
            json.dump(document, destination, indent=2, sort_keys=True)
            destination.write("\n")
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _validate_position_range(variants: Sequence[PositionVariant]) -> tuple[int, int]:
    if not variants:
        raise LFM2StaticPositionPackageError("position package needs at least one token program")
    positions = [item.position for item in variants]
    if len(set(positions)) != len(positions):
        raise LFM2StaticPositionPackageError("position package contains duplicate positions")
    first = min(positions)
    last = max(positions)
    if positions != list(range(first, last + 1)):
        raise LFM2StaticPositionPackageError("position package must cover one contiguous position range")
    return first, last


def _shared_manifest_record(artifact: SharedArtifact, parent: Path) -> dict[str, Any]:
    record: dict[str, Any] = {
        "bytes": artifact.bytes,
        "file": _relative_path(artifact.file, parent),
        "physical_address": artifact.physical_address,
        "sha256": artifact.sha256,
    }
    if artifact.aref_window_bytes is not None:
        record["aref_window_bytes"] = artifact.aref_window_bytes
        record["static_aref_base_ref"] = 0
    return record


def create_bounded_position_package(
    *,
    shared_plan_path: Path,
    shared_ddr_layout_path: Path,
    variant_paths: Sequence[Path],
    command_bank_path: Path,
    manifest_path: Path,
    controller_output_dir: Path | None = None,
) -> Mapping[str, Any]:
    """Build a finite static-position package and generated selector sources.

    The caller supplies exported plans or direct token-artifact JSON files for
    every position.  This function never re-lowers the model; it verifies the
    public artifact ABI, streams the command images into one bank, and leaves
    the large data-plane artifacts at their existing physical addresses.
    """

    shared = _parse_shared_layout(shared_plan_path, shared_ddr_layout_path)
    parsed_variants = [
        (Path(path).resolve(), _parse_position_variant(Path(path).resolve()))
        for path in variant_paths
    ]
    parsed_variants.sort(key=lambda item: item[1].position)
    variant_paths = tuple(item[0] for item in parsed_variants)
    variants = tuple(item[1] for item in parsed_variants)
    first_position, last_position = _validate_position_range(variants)
    for path, variant in zip(variant_paths, variants, strict=True):
        _validate_variant_shared_contract(variant, shared)
        _validate_variant_data_plane(path, shared)
    input_l1 = variants[0].input_token_l1_address
    output_l1 = variants[0].output_token_l1_address
    if input_l1 & 7 or output_l1 & 7:
        raise LFM2StaticPositionPackageError("scalar L1 handoff addresses must be 8-byte aligned")
    for variant in variants[1:]:
        if (
            variant.input_token_l1_address != input_l1
            or variant.output_token_l1_address != output_l1
        ):
            raise LFM2StaticPositionPackageError("position variants disagree on scalar L1 handoff")

    bank_path = Path(command_bank_path).resolve()
    manifest_path = Path(manifest_path).resolve()
    protected_sources = {
        shared.path,
        Path(shared_plan_path).resolve(),
        shared.input.file,
        shared.weight.file,
        shared.kv.file,
        shared.tokenizer.file,
        shared.state_init.file,
        *(variant_paths),
        *(variant.file for variant in variants),
    }
    if bank_path == manifest_path or bank_path in protected_sources or manifest_path in protected_sources:
        raise LFM2StaticPositionPackageError(
            "command bank or manifest would overwrite a source artifact"
        )
    offsets, bank_sha, bank_bytes = _copy_command_bank(variants, bank_path)
    command_bank_address = _align_up(shared.limit + 1, CMD128_BYTES)
    command_bank_end = _span_end(command_bank_address, bank_bytes, "command bank")
    extended_limit = _align_up(command_bank_end, 8)
    if extended_limit >= NPU_PHYS_ADDR_LIMIT:
        raise LFM2StaticPositionPackageError("bounded command bank exceeds the 40-bit NPU address space")

    parent = manifest_path.parent
    variant_records: list[dict[str, Any]] = []
    for variant, offset in zip(variants, offsets, strict=True):
        physical = command_bank_address + offset
        if physical & (CMD128_BYTES - 1):
            raise AssertionError("command bank alignment changed")
        variant_records.append(
            {
                "command_bytes": variant.command_bytes,
                "command_count": variant.command_count,
                "command_sha256": variant.sha256,
                "effective_final_weight_window": variant.effective_final_weight_window,
                "program_physical_address": physical,
                "position": variant.position,
                "source_file": _relative_path(variant.file, parent),
                "storage_offset": offset,
                "valid_tokens": variant.valid_tokens,
            }
        )
    command_total = sum(item.command_bytes for item in variants)
    shared_payload = sum(
        artifact.bytes for artifact in (shared.input, shared.weight, shared.kv, shared.tokenizer)
    ) + shared.state_init.bytes
    document: dict[str, Any] = {
        "format": PACKAGE_FORMAT,
        "bounded_position_range": {
            "count": len(variants),
            "first": first_position,
            "last": last_position,
            "selection": "position_exact_static_cmd128",
        },
        "command_bank": {
            "bytes": bank_bytes,
            "file": _relative_path(bank_path, parent),
            "physical_address": command_bank_address,
            "sha256": bank_sha,
        },
        "ddr": {
            "extended_m_axi_limit": extended_limit,
            "physical_base": shared.base,
            "shared_layout": {
                "file": _relative_path(shared.path, parent),
                "format": LAYOUT_FORMAT,
                "sha256": _sha256(shared.path),
                "shared_m_axi_limit": shared.limit,
            },
        },
        "runtime": {
            "command_launch": "npu_drv_program_launch(selected.program_physical_address, selected.command_count)",
            "cpu_float_math": False,
            "cpu_large_tensor_copy_bytes_per_token": 0,
            "cpu_scalar_bytes_per_token": 8,
            "input_token_l1_address": input_l1,
            "output_token_l1_address": output_l1,
            "required_init_order": [
                "extend_m_axi_limit_before_soc_runner_init",
                "soc_runner_init_runs_npu_state_init_once",
                "select_exact_position_and_launch",
            ],
            "weight_window_session_contract": {
                "initial_weight_window": 0,
                "required_effective_final_weight_window": 0,
                "postcondition": (
                    "every position program restores weight window 0 before "
                    "the next persistent-session launch"
                ),
                "selector_resets_weight_window_between_tokens": False,
            },
            "shortconv_state_init": {
                "command_count": shared.state_init.command_count,
                "physical_address": shared.state_init.physical_address,
                "runs_once_per_decode_session": True,
            },
        },
        "shared_artifacts": {
            "embedding": _shared_manifest_record(shared.input, parent),
            "kv_rope": _shared_manifest_record(shared.kv, parent),
            "state_init": {
                "bytes": shared.state_init.bytes,
                "command_count": shared.state_init.command_count,
                "file": _relative_path(shared.state_init.file, parent),
                "physical_address": shared.state_init.physical_address,
                "sha256": shared.state_init.sha256,
            },
            "tokenizer": _shared_manifest_record(shared.tokenizer, parent),
            "weight": _shared_manifest_record(shared.weight, parent),
        },
        "storage": {
            "command_bank_bytes": bank_bytes,
            "command_payload_bytes": command_total,
            "command_padding_bytes": bank_bytes - command_total,
            "full_extended_ddr_logical_bytes": extended_limit - shared.base + 1,
            "shared_immutable_payload_bytes": shared_payload,
            "total_immutable_payload_bytes": shared_payload + bank_bytes,
            "variants": [
                {
                    "command_bytes": item.command_bytes,
                    "command_count": item.command_count,
                    "effective_final_weight_window": item.effective_final_weight_window,
                    "position": item.position,
                    "valid_tokens": item.valid_tokens,
                }
                for item in variants
            ],
        },
        "variants": variant_records,
        "limitations": {
            "dynamic_causal_mask": False,
            "dynamic_valid_length": False,
            "positions_outside_range_supported": False,
            "unbounded_chat_supported": False,
        },
    }
    _atomic_json_write(manifest_path, document)
    destination = Path(controller_output_dir) if controller_output_dir is not None else manifest_path.parent
    destination.mkdir(parents=True, exist_ok=True)
    (destination / CONTROLLER_HEADER).write_bytes(build_position_controller_header(document))
    (destination / CONTROLLER_SOURCE).write_bytes(build_position_controller_source(document))
    return document


def _package_variants(document: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    if document.get("format") != PACKAGE_FORMAT:
        raise LFM2StaticPositionPackageError(f"package.format must be {PACKAGE_FORMAT}")
    variants = document.get("variants")
    if not isinstance(variants, list) or not variants:
        raise LFM2StaticPositionPackageError("package.variants must be a non-empty array")
    parsed = [_mapping(value, f"package.variants[{index}]") for index, value in enumerate(variants)]
    return parsed


def select_position_variant(document: Mapping[str, Any], position: int) -> Mapping[str, Any]:
    """Return the exact static program for one position or reject it."""

    position = _integer(position, "position")
    for variant in _package_variants(document):
        if _integer(variant.get("position"), "package variant.position") == position:
            return variant
    raise LFM2StaticPositionPackageError(f"position {position} is outside this static package")


def _c_u32(value: int) -> str:
    return f"UINT32_C({value})"


def _c_u64(value: int) -> str:
    return f"UINT64_C({value})"


def build_position_controller_header(document: Mapping[str, Any]) -> bytes:
    """Generate a driver-only selector API for an already initialized session."""

    variants = _package_variants(document)
    bounded = _mapping(document.get("bounded_position_range"), "package.bounded_position_range")
    runtime = _mapping(document.get("runtime"), "package.runtime")
    ddr = _mapping(document.get("ddr"), "package.ddr")
    first = _integer(bounded.get("first"), "package.first")
    last = _integer(bounded.get("last"), "package.last")
    count = _integer(bounded.get("count"), "package.count", minimum=1)
    if count != len(variants):
        raise LFM2StaticPositionPackageError("package position count differs from variant count")
    return f'''/* Generated by lfm2_static_position_package.py.  Do not edit. */
#ifndef LFM2_350M_STATIC_POSITION_DISPATCH_H
#define LFM2_350M_STATIC_POSITION_DISPATCH_H

#include "lfm2_350m_decode_soc_runner.h"

#include <stdint.h>

#define LFM2_350M_STATIC_POSITION_FIRST {_c_u32(first)}
#define LFM2_350M_STATIC_POSITION_LAST {_c_u32(last)}
#define LFM2_350M_STATIC_POSITION_VARIANT_COUNT {_c_u32(count)}
#define LFM2_350M_STATIC_POSITION_M_AXI_LIMIT {_c_u64(_integer(ddr.get("extended_m_axi_limit"), "package.extended_m_axi_limit"))}
#define LFM2_350M_STATIC_POSITION_INPUT_L1_ADDRESS {_c_u32(_integer(runtime.get("input_token_l1_address"), "package.input_token_l1_address"))}
#define LFM2_350M_STATIC_POSITION_OUTPUT_L1_ADDRESS {_c_u32(_integer(runtime.get("output_token_l1_address"), "package.output_token_l1_address"))}

typedef struct {{
    uint32_t position;
    uint32_t command_count;
    uint64_t program_physical_address;
}} lfm2_350m_static_position_program_t;

/* Find one exact position-specialized cmd128 image. */
const lfm2_350m_static_position_program_t *
lfm2_350m_static_position_program(uint32_t position);

/* Call before lfm2_350m_decode_soc_init so PROGRAM_ADDR may reach the bank. */
int lfm2_350m_static_position_extend_config(
    lfm2_350m_decode_soc_config_t *config);

/*
 * Run the program selected by ``position``.  The normal SoC runner must
 * already have configured GADDR roots and completed its one-time NPU state
 * initializer; this function only does the existing 4-byte input/write and
 * 4-byte result/read scalar handoff plus PROGRAM_ADDR selection.
 */
int lfm2_350m_static_position_run_token(
    lfm2_350m_decode_soc_session_t *session,
    uint32_t position,
    uint32_t input_token_id,
    uint32_t *output_token_id);

#endif /* LFM2_350M_STATIC_POSITION_DISPATCH_H */
'''.encode("ascii")


def build_position_controller_source(document: Mapping[str, Any]) -> bytes:
    """Generate the scalar-only launch path for a bounded position package."""

    variants = _package_variants(document)
    runtime = _mapping(document.get("runtime"), "package.runtime")
    ddr = _mapping(document.get("ddr"), "package.ddr")
    base = _integer(ddr.get("physical_base"), "package.physical_base")
    extended_limit = _integer(ddr.get("extended_m_axi_limit"), "package.extended_m_axi_limit")
    input_l1 = _integer(runtime.get("input_token_l1_address"), "package.input_token_l1_address")
    output_l1 = _integer(runtime.get("output_token_l1_address"), "package.output_token_l1_address")
    table_lines = []
    for variant in variants:
        table_lines.append(
            "    {"
            f"{_c_u32(_integer(variant.get('position'), 'variant.position'))}, "
            f"{_c_u32(_integer(variant.get('command_count'), 'variant.command_count', minimum=1))}, "
            f"{_c_u64(_integer(variant.get('program_physical_address'), 'variant.program_physical_address', minimum=1))}"
            "},"
        )
    table = "\n".join(table_lines)
    return f'''/* Generated by lfm2_static_position_package.py.  Do not edit. */
#include "lfm2_350m_static_position_dispatch.h"

#include <stddef.h>

static const lfm2_350m_static_position_program_t k_lfm2_static_position_programs[] = {{
{table}
}};

const lfm2_350m_static_position_program_t *
lfm2_350m_static_position_program(uint32_t position)
{{
    uint32_t index;
    for (index = 0u;
         index < LFM2_350M_STATIC_POSITION_VARIANT_COUNT;
         index++) {{
        if (k_lfm2_static_position_programs[index].position == position) {{
            return &k_lfm2_static_position_programs[index];
        }}
    }}
    return NULL;
}}

int lfm2_350m_static_position_extend_config(
    lfm2_350m_decode_soc_config_t *config)
{{
    if (config == NULL ||
        config->m_axi_address_base != {_c_u64(base)}) {{
        return NPU_DRV_EINVAL;
    }}
    config->m_axi_address_limit = LFM2_350M_STATIC_POSITION_M_AXI_LIMIT;
    return NPU_DRV_OK;
}}

static int lfm2_350m_static_position_l1_write(
    lfm2_350m_decode_soc_session_t *session, uint32_t token)
{{
    int result;
    int disable_result;

    result = npu_drv_l1_host_access_enable(session->config.driver, 1u);
    if (result != NPU_DRV_OK) {{
        return result;
    }}
    result = npu_drv_l1_write64(
        session->config.driver, {_c_u32(input_l1)}, (uint64_t)token);
    disable_result = npu_drv_l1_host_access_enable(session->config.driver, 0u);
    return result != NPU_DRV_OK ? result : disable_result;
}}

static int lfm2_350m_static_position_l1_read(
    lfm2_350m_decode_soc_session_t *session, uint32_t *token)
{{
    uint64_t word = 0u;
    int result;
    int disable_result;

    if (token == NULL) {{
        return NPU_DRV_EINVAL;
    }}
    result = npu_drv_l1_host_access_enable(session->config.driver, 1u);
    if (result != NPU_DRV_OK) {{
        return result;
    }}
    result = npu_drv_l1_read64(
        session->config.driver, {_c_u32(output_l1)}, &word);
    disable_result = npu_drv_l1_host_access_enable(session->config.driver, 0u);
    if (result != NPU_DRV_OK) {{
        return result;
    }}
    if (disable_result != NPU_DRV_OK) {{
        return disable_result;
    }}
    *token = (uint32_t)word;
    return NPU_DRV_OK;
}}

int lfm2_350m_static_position_run_token(
    lfm2_350m_decode_soc_session_t *session,
    uint32_t position,
    uint32_t input_token_id,
    uint32_t *output_token_id)
{{
    const lfm2_350m_static_position_program_t *program;
    npu_drv_program_status_t status;
    int result;

    if (session == NULL || output_token_id == NULL ||
        session->config.driver == NULL || session->core_started == 0u ||
        session->l1_state_initialized == 0u) {{
        return NPU_DRV_EINVAL;
    }}
    if (session->config.m_axi_address_base != {_c_u64(base)} ||
        session->config.m_axi_address_limit < {_c_u64(extended_limit)} ||
        session->poll_limit == 0u) {{
        return NPU_DRV_ERANGE;
    }}
    program = lfm2_350m_static_position_program(position);
    if (program == NULL) {{
        return NPU_DRV_ERANGE;
    }}
    result = lfm2_350m_static_position_l1_write(session, input_token_id);
    if (result != NPU_DRV_OK) {{
        return result;
    }}
    result = npu_drv_program_clear(session->config.driver);
    if (result != NPU_DRV_OK) {{
        return result;
    }}
    result = npu_drv_program_launch(
        session->config.driver, program->program_physical_address,
        program->command_count);
    if (result != NPU_DRV_OK) {{
        return result;
    }}
    result = npu_drv_program_wait(
        session->config.driver, session->poll_limit, &status);
    if (result != NPU_DRV_OK) {{
        return result;
    }}
    return lfm2_350m_static_position_l1_read(session, output_token_id);
}}
'''.encode("ascii")


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-plan", required=True, type=Path)
    parser.add_argument("--shared-ddr-layout", required=True, type=Path)
    parser.add_argument(
        "--variant",
        required=True,
        type=Path,
        action="append",
        help="export plan or direct token-artifact JSON; repeat once per position",
    )
    parser.add_argument("--command-bank", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--controller-output-dir", type=Path)
    return parser.parse_args()


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments() if argv is None else _parse_arguments_from(argv)
    try:
        package = create_bounded_position_package(
            shared_plan_path=arguments.shared_plan,
            shared_ddr_layout_path=arguments.shared_ddr_layout,
            variant_paths=arguments.variant,
            command_bank_path=arguments.command_bank,
            manifest_path=arguments.manifest,
            controller_output_dir=arguments.controller_output_dir,
        )
    except LFM2StaticPositionPackageError as error:
        print(f"lfm2_static_position_package: {error}")
        return 2
    bounds = _mapping(package["bounded_position_range"], "package.bounds")
    storage = _mapping(package["storage"], "package.storage")
    print(
        "LFM2_STATIC_POSITION_PACKAGE_PASS "
        f"positions={bounds['first']}..{bounds['last']} "
        f"command_bytes={storage['command_bank_bytes']} "
        f"shared_bytes={storage['shared_immutable_payload_bytes']}"
    )
    return 0


def _parse_arguments_from(argv: Sequence[str]) -> argparse.Namespace:
    # Keep the callable main(argv) useful for focused unit tests without
    # mutating process-global sys.argv.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-plan", required=True, type=Path)
    parser.add_argument("--shared-ddr-layout", required=True, type=Path)
    parser.add_argument("--variant", required=True, type=Path, action="append")
    parser.add_argument("--command-bank", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--controller-output-dir", type=Path)
    return parser.parse_args(list(argv))


__all__ = [
    "AREF_WINDOW_BYTES",
    "CMD128_BYTES",
    "CONTROLLER_HEADER",
    "CONTROLLER_SOURCE",
    "LFM2StaticPositionPackageError",
    "PACKAGE_FORMAT",
    "build_position_controller_header",
    "build_position_controller_source",
    "create_bounded_position_package",
    "select_position_variant",
]


if __name__ == "__main__":
    raise SystemExit(main())
