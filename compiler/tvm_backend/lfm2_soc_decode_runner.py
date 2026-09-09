#!/usr/bin/env python3
"""Generate the thin RV64/SoC wrapper for one static LFM2 decode program.

The LFM2 frontend emits a command image whose complete data plane lives in
external DDR.  This module intentionally does *not* import the frontend: it
consumes its JSON artifact boundary and produces a very small C ABI that can
be built with the bare-metal SoC application.

The generated runner never maps or copies a model tensor.  Per decoded token
it performs exactly four scalar driver operations at the host/NPU boundary:

* write the uint32 input token in the low half of one aligned L1 word;
* launch the command sequencer;
* wait for completion; and
* read the uint32 Argmax result from the low half of one aligned L1 word.

All weights, the native-Q6 embedding table, command image, KV image,
tokenizer table and scratch regions are package-resident DDR artifacts.  A
separate NPU command image must zero persistent ShortConv L1 state once before
the first token; this module exposes that image as a mandatory deployment
contract rather than falling back to a CPU ``memset``.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


CMD128_BYTES = 16
L1_BYTES = 1 << 20
STATIC_AREF_WINDOW_BYTES = 1 << 24
RUNNER_STEM = "lfm2_350m_decode_soc"
RUNNER_HEADER = f"{RUNNER_STEM}_runner.h"
RUNNER_SOURCE = f"{RUNNER_STEM}_runner.c"
PACKAGE_HEADER = f"{RUNNER_STEM}_package.h"
PACKAGE_SOURCE = f"{RUNNER_STEM}_package.c"


class LFM2SocDecodeRunnerError(ValueError):
    """Raised when a compiler artifact cannot safely drive the SoC ABI."""


@dataclass(frozen=True)
class DecodeContract:
    """The model-specific part of a static token command image."""

    command_count: int
    command_bytes: int
    input_token_l1_address: int
    output_token_l1_address: int
    runtime_cpu_bytes_per_token: int
    runtime_cpu_scalar_result_bytes_per_token: int
    fixed_position: bool
    persistent_long_context_deployment_ready: bool
    shortconv_l1_state_init_required: bool


@dataclass(frozen=True)
class DdrRegion:
    """One static AREF region and the full artifact it makes addressable.

    ``static_aref_base_ref`` describes the reference encoded by static AREF
    commands, rather than an additional physical address.  The current
    composed images use reference zero for every region.  In particular,
    input/embedding GATHER may dynamically walk beyond the 16 MiB static
    window, but its static source reference remains zero.
    """

    physical_address: int
    artifact_bytes: int
    aref_window_bytes: int
    static_aref_base_ref: int


@dataclass(frozen=True)
class PackageLayout:
    """DDR mapping consumed by the generated bare-metal package source."""

    m_axi_address_base: int
    m_axi_address_limit: int
    command_physical_address: int
    input: DdrRegion
    weight: DdrRegion
    work: DdrRegion
    output: DdrRegion
    kv: DdrRegion
    l1_state_init_program_physical_address: int
    l1_state_init_program_command_count: int
    tokenizer_physical_address: int
    tokenizer_bytes: int
    initial_token_id: int
    maximum_new_tokens: int


def _mapping(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise LFM2SocDecodeRunnerError(f"{location} must be an object")
    return value


def _integer(value: Any, location: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise LFM2SocDecodeRunnerError(
            f"{location} must be an integer >= {minimum}"
        )
    return value


def _boolean(value: Any, location: str) -> bool:
    if not isinstance(value, bool):
        raise LFM2SocDecodeRunnerError(f"{location} must be a boolean")
    return value


def _first_value(
    sources: Sequence[Mapping[str, Any]],
    names: Sequence[str],
    location: str,
    *,
    required: bool = True,
) -> Any:
    for source in sources:
        for name in names:
            if name in source:
                return source[name]
    if required:
        joined = ", ".join(names)
        raise LFM2SocDecodeRunnerError(f"{location} is missing one of: {joined}")
    return None


def _metadata_sources(document: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    metadata = document.get("metadata")
    sources: list[Mapping[str, Any]] = []
    if isinstance(metadata, Mapping):
        sources.append(metadata)
    sources.append(document)
    scalar = (metadata if isinstance(metadata, Mapping) else document).get(
        "host_l1_scalar_interface"
    )
    if isinstance(scalar, Mapping):
        sources.append(scalar)
    return sources


def parse_static_decode_contract(document: Mapping[str, Any]) -> DecodeContract:
    """Validate and extract a composed static-decode artifact.

    The aliases support early composer artifacts while keeping one strict ABI
    at the package boundary.  No default command count or L1 hand-off address
    is invented: stale or partial artifacts must fail before they reach a
    bare-metal image.
    """

    document = _mapping(document, "artifact")
    # ``write_export_plan`` records the compact command artifact under both
    # of these paths.  Accepting the complete plan makes deployment scripts
    # consume one auditable JSON file instead of extracting a hand-maintained
    # sidecar.  A direct command artifact remains the canonical input.
    direct_kind = document.get("artifact_kind")
    if direct_kind != "lfm2_static_decode_token_cmd128":
        nested = document.get("static_decode_token_artifact")
        if not isinstance(nested, Mapping):
            deployment = document.get("deployment_artifacts")
            if isinstance(deployment, Mapping):
                nested = deployment.get("command")
        if isinstance(nested, Mapping):
            document = nested
    sources = _metadata_sources(document)
    artifact_kind = _first_value(sources, ("artifact_kind",), "artifact_kind")
    if artifact_kind != "lfm2_static_decode_token_cmd128":
        raise LFM2SocDecodeRunnerError(
            "artifact_kind must be lfm2_static_decode_token_cmd128"
        )

    command_count = _integer(
        _first_value(sources, ("command_count", "commands"), "command_count"),
        "command_count",
        minimum=1,
    )
    command_bytes = _integer(
        _first_value(
            sources,
            ("command_bytes", "command_image_bytes", "image_bytes", "bytes"),
            "command_bytes",
        ),
        "command_bytes",
        minimum=CMD128_BYTES,
    )
    if command_bytes != command_count * CMD128_BYTES:
        raise LFM2SocDecodeRunnerError(
            "command_bytes must equal command_count * 16"
        )

    input_l1 = _integer(
        _first_value(
            sources,
            (
                "input_token_l1_address",
                "host_l1_input_address",
                "token_input_l1_address",
            ),
            "input_token_l1_address",
        ),
        "input_token_l1_address",
    )
    output_l1 = _integer(
        _first_value(
            sources,
            (
                "output_token_l1_address",
                "host_l1_output_address",
                "next_token_l1_address",
                "next_token_l1_addr",
                "token_output_l1_address",
            ),
            "output_token_l1_address",
        ),
        "output_token_l1_address",
    )
    for name, address in (("input", input_l1), ("output", output_l1)):
        if address & 7 or address > L1_BYTES - 8:
            raise LFM2SocDecodeRunnerError(
                f"{name} token L1 address must be 8-byte aligned in 1 MiB L1"
            )

    cpu_bytes = _integer(
        _first_value(
            sources,
            ("runtime_cpu_bytes_per_token", "runtime_cpu_scalar_payload_bytes_per_token"),
            "runtime_cpu_bytes_per_token",
        ),
        "runtime_cpu_bytes_per_token",
    )
    if cpu_bytes != 8:
        raise LFM2SocDecodeRunnerError(
            "complete static decode must expose exactly 8 scalar CPU bytes/token"
        )
    result_bytes = _integer(
        _first_value(
            sources,
            ("runtime_cpu_scalar_result_bytes_per_token",),
            "runtime_cpu_scalar_result_bytes_per_token",
        ),
        "runtime_cpu_scalar_result_bytes_per_token",
    )
    if result_bytes != 4:
        raise LFM2SocDecodeRunnerError("Argmax result must be one uint32")

    for name in (
        "runtime_cpu_large_tensor_bytes_per_token",
        "intermediate_cpu_copy_bytes",
    ):
        value = _first_value(sources, (name,), name, required=False)
        if value is not None and _integer(value, name) != 0:
            raise LFM2SocDecodeRunnerError(f"{name} must be zero")
    for name in (
        "runtime_cpu_vector_math",
        "runtime_cpu_float_math",
        "runtime_cpu_floating_point_math",
    ):
        value = _first_value(sources, (name,), name, required=False)
        if value is not None and _boolean(value, name):
            raise LFM2SocDecodeRunnerError(f"{name} must be false")

    fixed_position = _boolean(
        _first_value(sources, ("fixed_position",), "fixed_position"),
        "fixed_position",
    )
    long_context_ready = _boolean(
        _first_value(
            sources,
            ("persistent_long_context_deployment_ready",),
            "persistent_long_context_deployment_ready",
        ),
        "persistent_long_context_deployment_ready",
    )
    state_init = _first_value(
        sources,
        (
            "shortconv_l1_state_init_required",
            "shortconv_l1_state_zero_once_required",
        ),
        "shortconv_l1_state_init_required",
        required=False,
    )
    return DecodeContract(
        command_count=command_count,
        command_bytes=command_bytes,
        input_token_l1_address=input_l1,
        output_token_l1_address=output_l1,
        runtime_cpu_bytes_per_token=cpu_bytes,
        runtime_cpu_scalar_result_bytes_per_token=result_bytes,
        fixed_position=fixed_position,
        persistent_long_context_deployment_ready=long_context_ready,
        shortconv_l1_state_init_required=(
            True if state_init is None else _boolean(state_init, "shortconv_l1_state_init_required")
        ),
    )


def _parse_region(layout: Mapping[str, Any], name: str) -> DdrRegion:
    aliases = {
        "input": ("input", "embedding"),
        "weight": ("weight", "weights"),
        "work": ("work", "workspace"),
        "output": ("output", "outputs"),
        "kv": ("kv", "kv_cache"),
    }[name]
    regions = layout.get("regions")
    region_sources = [regions, layout] if isinstance(regions, Mapping) else [layout]
    raw: Any = None
    for source in region_sources:
        for alias in aliases:
            if alias in source:
                raw = source[alias]
                break
        if raw is not None:
            break
    region = _mapping(raw, f"layout.{name}")
    address = _integer(
        _first_value(
            [region], ("physical_address", "address", "ddr_address"), f"{name}.address"),
        f"{name}.address",
        minimum=1,
    )
    artifact_bytes = _integer(
        _first_value(
            [region], ("artifact_bytes", "bytes", "mapped_bytes"), f"{name}.artifact_bytes"),
        f"{name}.artifact_bytes",
        minimum=1,
    )
    window = _first_value(
        [region],
        ("aref_window_bytes", "static_aref_window_bytes"),
        f"{name}.aref_window_bytes",
        required=False,
    )
    window_bytes = (
        STATIC_AREF_WINDOW_BYTES
        if window is None
        else _integer(window, f"{name}.aref_window_bytes", minimum=1)
    )
    if window_bytes != STATIC_AREF_WINDOW_BYTES:
        raise LFM2SocDecodeRunnerError(
            f"{name}.aref_window_bytes must be the static 16 MiB AREF window"
        )
    aref_base_ref = _first_value(
        [region],
        ("static_aref_base_ref", "aref_base_ref"),
        f"{name}.static_aref_base_ref",
        required=False,
    )
    static_aref_base_ref = (
        0
        if aref_base_ref is None
        else _integer(aref_base_ref, f"{name}.static_aref_base_ref")
    )
    if static_aref_base_ref != 0:
        raise LFM2SocDecodeRunnerError(
            f"{name}.static_aref_base_ref must be zero for this static image"
        )
    return DdrRegion(
        address, artifact_bytes, window_bytes, static_aref_base_ref
    )


def parse_package_layout(
    raw_layout: Mapping[str, Any], contract: DecodeContract
) -> PackageLayout:
    """Validate a package mapping without loading any package bytes."""

    layout = _mapping(raw_layout, "package layout")
    m_axi = layout.get("m_axi")
    sources = [layout]
    if isinstance(m_axi, Mapping):
        sources.insert(0, m_axi)
    m_axi_base = _integer(
        _first_value(sources, ("m_axi_address_base", "address_base", "base"), "m_axi_address_base"),
        "m_axi_address_base",
    )
    m_axi_limit = _integer(
        _first_value(sources, ("m_axi_address_limit", "address_limit", "limit"), "m_axi_address_limit"),
        "m_axi_address_limit",
    )
    if m_axi_base & 7 or m_axi_limit & 7 or m_axi_base > m_axi_limit:
        raise LFM2SocDecodeRunnerError("m_axi aperture must be ordered and 8-byte aligned")

    command = _mapping(layout.get("command"), "layout.command")
    command_address = _integer(
        _first_value([command], ("physical_address", "address", "ddr_address"), "command.address"),
        "command.address",
        minimum=1,
    )
    command_bytes = _integer(
        _first_value([command], ("artifact_bytes", "bytes"), "command.bytes"),
        "command.bytes",
        minimum=CMD128_BYTES,
    )
    if command_bytes != contract.command_bytes:
        raise LFM2SocDecodeRunnerError("layout.command.bytes does not match command artifact")
    if command_address & 15:
        raise LFM2SocDecodeRunnerError("command address must be 16-byte aligned")

    init_raw = layout.get("l1_state_init_program", layout.get("l1_init_program"))
    if init_raw is None:
        if contract.shortconv_l1_state_init_required:
            raise LFM2SocDecodeRunnerError(
                "layout requires l1_state_init_program: CPU may not memset ShortConv L1 state"
            )
        init_address = 0
        init_count = 0
    else:
        init = _mapping(init_raw, "layout.l1_state_init_program")
        init_address = _integer(
            _first_value([init], ("physical_address", "address", "ddr_address"), "l1 init address"),
            "l1 init address",
            minimum=1,
        )
        init_count = _integer(
            _first_value([init], ("command_count", "commands"), "l1 init command_count"),
            "l1 init command_count",
            minimum=1,
        )
        if init_address & 15:
            raise LFM2SocDecodeRunnerError("L1 initialization program address must be 16-byte aligned")

    tokenizer = _mapping(layout.get("tokenizer"), "layout.tokenizer")
    tokenizer_address = _integer(
        _first_value([tokenizer], ("physical_address", "address", "ddr_address"), "tokenizer.address"),
        "tokenizer.address",
        minimum=1,
    )
    tokenizer_bytes = _integer(
        _first_value([tokenizer], ("artifact_bytes", "bytes"), "tokenizer.bytes"),
        "tokenizer.bytes",
        minimum=1,
    )
    initial_token = _integer(
        _first_value([layout], ("initial_token_id",), "initial_token_id"),
        "initial_token_id",
    )
    maximum_new_tokens = _integer(
        _first_value([layout], ("maximum_new_tokens",), "maximum_new_tokens"),
        "maximum_new_tokens",
        minimum=1,
    )
    if contract.fixed_position and maximum_new_tokens != 1:
        raise LFM2SocDecodeRunnerError(
            "fixed-position artifact can package exactly one generated token"
        )

    result = PackageLayout(
        m_axi_address_base=m_axi_base,
        m_axi_address_limit=m_axi_limit,
        command_physical_address=command_address,
        input=_parse_region(layout, "input"),
        weight=_parse_region(layout, "weight"),
        work=_parse_region(layout, "work"),
        output=_parse_region(layout, "output"),
        kv=_parse_region(layout, "kv"),
        l1_state_init_program_physical_address=init_address,
        l1_state_init_program_command_count=init_count,
        tokenizer_physical_address=tokenizer_address,
        tokenizer_bytes=tokenizer_bytes,
        initial_token_id=initial_token,
        maximum_new_tokens=maximum_new_tokens,
    )
    _validate_layout_spans(result, contract)
    return result


def _span_in_aperture(address: int, byte_count: int, base: int, limit: int) -> bool:
    return (
        address >= base
        and address <= limit
        and byte_count > 0
        and byte_count - 1 <= limit - address
    )


def _validate_layout_spans(layout: PackageLayout, contract: DecodeContract) -> None:
    spans: list[tuple[str, int, int]] = [
        ("command", layout.command_physical_address, contract.command_bytes),
        ("tokenizer", layout.tokenizer_physical_address, layout.tokenizer_bytes),
    ]
    for name in ("input", "weight", "work", "output", "kv"):
        region = getattr(layout, name)
        spans.append((f"{name} artifact", region.physical_address, region.artifact_bytes))
        spans.append((f"{name} AREF window", region.physical_address, region.aref_window_bytes))
    if layout.l1_state_init_program_command_count:
        spans.append(
            (
                "L1 initialization program",
                layout.l1_state_init_program_physical_address,
                layout.l1_state_init_program_command_count * CMD128_BYTES,
            )
        )
    for name, address, byte_count in spans:
        if address & 7:
            raise LFM2SocDecodeRunnerError(f"{name} address must be 8-byte aligned")
        if not _span_in_aperture(
            address,
            byte_count,
            layout.m_axi_address_base,
            layout.m_axi_address_limit,
        ):
            raise LFM2SocDecodeRunnerError(f"{name} is outside the configured M_AXI aperture")


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 0 or alignment & (alignment - 1):
        raise AssertionError("alignment must be a power of two")
    return (value + alignment - 1) & -alignment


def _deployment_artifacts(document: Mapping[str, Any]) -> Mapping[str, Any]:
    deployment = document.get("deployment_artifacts")
    if not isinstance(deployment, Mapping):
        raise LFM2SocDecodeRunnerError(
            "reference DDR layout requires an export plan with deployment_artifacts"
        )
    return deployment


def _artifact_bytes_and_file(
    artifact: Any, name: str
) -> tuple[int, str]:
    entry = _mapping(artifact, f"deployment_artifacts.{name}")
    byte_count = _integer(
        _first_value([entry], ("bytes", "artifact_bytes"), f"{name}.bytes"),
        f"{name}.bytes",
        minimum=1,
    )
    filename = _first_value([entry], ("file",), f"{name}.file")
    if not isinstance(filename, str) or not filename:
        raise LFM2SocDecodeRunnerError(f"{name}.file must be a nonempty string")
    return byte_count, filename


def build_reference_package_layout(
    export_plan: Mapping[str, Any],
    state_init_artifact: Mapping[str, Any],
    *,
    m_axi_address_base: int = 0x0000001000000000,
    initial_token_id: int = 0,
) -> dict[str, Any]:
    """Allocate one direct-mapped DDR package layout from real export metadata.

    The generated JSON is intentionally just a mapping descriptor.  A boot
    loader or SoC DPI package mapper places the referenced files at these
    addresses; this function never reads their payloads or asks the RV64 to
    copy them.  Work/output get a reserved static AREF window even though
    they have no immutable file.
    """

    plan = _mapping(export_plan, "export plan")
    contract = parse_static_decode_contract(plan)
    init = _mapping(state_init_artifact, "state init artifact")
    if init.get("artifact_kind") != "lfm2_static_decode_state_init_cmd128":
        raise LFM2SocDecodeRunnerError(
            "state init artifact_kind must be lfm2_static_decode_state_init_cmd128"
        )
    init_count = _integer(
        _first_value([init], ("command_count", "commands"), "state init command_count"),
        "state init command_count",
        minimum=1,
    )
    init_bytes = _integer(
        _first_value([init], ("command_bytes", "bytes"), "state init bytes"),
        "state init bytes",
        minimum=CMD128_BYTES,
    )
    if init_bytes != init_count * CMD128_BYTES:
        raise LFM2SocDecodeRunnerError(
            "state init bytes must equal command_count * 16"
        )
    init_file = _first_value([init], ("file",), "state init file")
    if not isinstance(init_file, str) or not init_file:
        raise LFM2SocDecodeRunnerError("state init file must be a nonempty string")
    if _boolean(
        _first_value(
            [init], ("runtime_cpu_memset",), "state init runtime_cpu_memset"
        ),
        "state init runtime_cpu_memset",
    ):
        raise LFM2SocDecodeRunnerError("state init cannot use CPU memset")

    base = _integer(m_axi_address_base, "m_axi_address_base", minimum=1)
    if base & 7:
        raise LFM2SocDecodeRunnerError("m_axi_address_base must be 8-byte aligned")
    initial_token_id = _integer(initial_token_id, "initial_token_id")
    deployment = _deployment_artifacts(plan)
    command_bytes, command_file = _artifact_bytes_and_file(
        deployment.get("command"), "command"
    )
    if command_bytes != contract.command_bytes:
        raise LFM2SocDecodeRunnerError("deployment command does not match static artifact")
    input_bytes, input_file = _artifact_bytes_and_file(
        deployment.get("embedding"), "embedding"
    )
    weight_bytes, weight_file = _artifact_bytes_and_file(
        deployment.get("weight"), "weight"
    )
    kv_bytes, kv_file = _artifact_bytes_and_file(deployment.get("kv_rope"), "kv_rope")
    tokenizer_bytes, tokenizer_file = _artifact_bytes_and_file(
        deployment.get("tokenizer"), "tokenizer"
    )
    if contract.shortconv_l1_state_init_required:
        written = _mapping(deployment.get("weight"), "deployment_artifacts.weight").get(
            "final_token_static_weight_patches_written"
        )
        if written is not True:
            raise LFM2SocDecodeRunnerError(
                "weight artifact must include compile-time final-token static patches"
            )

    cursor = base
    command_address = cursor
    cursor = _align_up(cursor + command_bytes, STATIC_AREF_WINDOW_BYTES)
    input_address = cursor
    cursor = _align_up(cursor + input_bytes, STATIC_AREF_WINDOW_BYTES)
    weight_address = cursor
    cursor = _align_up(cursor + weight_bytes, STATIC_AREF_WINDOW_BYTES)
    work_address = cursor
    cursor += STATIC_AREF_WINDOW_BYTES
    output_address = cursor
    cursor += STATIC_AREF_WINDOW_BYTES
    kv_address = cursor
    # The KV/rope artifact is small at T=17, but its selector still owns one
    # static 16 MiB window.  Reserve that window before CPU-only tokenizer data.
    cursor += STATIC_AREF_WINDOW_BYTES
    tokenizer_address = _align_up(cursor, 8)
    cursor = _align_up(tokenizer_address + tokenizer_bytes, 16)
    init_address = cursor
    cursor = _align_up(init_address + init_bytes, 8)
    # Hardware stores an 8-byte-aligned inclusive limit.  Keep one aligned
    # word after the final byte rather than rounding down and clipping the
    # final init-program command.
    limit = cursor

    raw_layout: dict[str, Any] = {
        "format": "lfm2_soc_ddr_layout_v1",
        "description": (
            "compiler-derived direct DDR map; payloads are package mapped, "
            "not copied by the bare-metal CPU"
        ),
        "m_axi": {"base": base, "limit": limit},
        "command": {
            "address": command_address,
            "bytes": command_bytes,
            "file": command_file,
        },
        "regions": {
            "input": {
                "address": input_address,
                "bytes": input_bytes,
                "file": input_file,
                "aref_window_bytes": STATIC_AREF_WINDOW_BYTES,
                "static_aref_base_ref": 0,
            },
            "weight": {
                "address": weight_address,
                "bytes": weight_bytes,
                "file": weight_file,
                "aref_window_bytes": STATIC_AREF_WINDOW_BYTES,
                "static_aref_base_ref": 0,
            },
            "work": {
                "address": work_address,
                "bytes": STATIC_AREF_WINDOW_BYTES,
                "file": None,
                "aref_window_bytes": STATIC_AREF_WINDOW_BYTES,
                "static_aref_base_ref": 0,
            },
            "output": {
                "address": output_address,
                "bytes": STATIC_AREF_WINDOW_BYTES,
                "file": None,
                "aref_window_bytes": STATIC_AREF_WINDOW_BYTES,
                "static_aref_base_ref": 0,
            },
            "kv": {
                "address": kv_address,
                "bytes": kv_bytes,
                "file": kv_file,
                "aref_window_bytes": STATIC_AREF_WINDOW_BYTES,
                "static_aref_base_ref": 0,
            },
        },
        "l1_state_init_program": {
            "address": init_address,
            "bytes": init_bytes,
            "command_count": init_count,
            "file": init_file,
        },
        "tokenizer": {
            "address": tokenizer_address,
            "bytes": tokenizer_bytes,
            "file": tokenizer_file,
        },
        "initial_token_id": initial_token_id,
        # The reference allocator deliberately makes one token explicit.  A
        # non-fixed artifact may later choose a larger policy in a handoff
        # layout, but it must still start from a valid scalar run contract.
        "maximum_new_tokens": 1,
        "fixed_position": contract.fixed_position,
        "notes": {
            "input_dynamic_gather_can_cross_static_aref_window": True,
            "shortconv_state_init_runs_once_before_first_token": True,
            "weight_static_qnorm_patch_must_be_applied_by_common_weight_exporter": True,
        },
    }
    # This also checks the inclusive hardware aperture and all 16 MiB spans.
    parse_package_layout(raw_layout, contract)
    return raw_layout


def _c_u32(value: int) -> str:
    return f"UINT32_C({value})"


def _c_u64(value: int) -> str:
    return f"UINT64_C({value})"


def build_soc_decode_runner_header(contract: DecodeContract) -> bytes:
    """Build the public, driver-only C ABI for one artifact."""

    return f"""/* Generated by lfm2_soc_decode_runner.py.  Do not edit. */
#ifndef LFM2_350M_DECODE_SOC_RUNNER_H
#define LFM2_350M_DECODE_SOC_RUNNER_H

#include "npu_driver.h"

#include <stdint.h>

#define LFM2_350M_DECODE_SOC_COMMAND_COUNT {_c_u32(contract.command_count)}
#define LFM2_350M_DECODE_SOC_COMMAND_BYTES {_c_u64(contract.command_bytes)}
#define LFM2_350M_DECODE_SOC_STATIC_AREF_WINDOW_BYTES {_c_u32(STATIC_AREF_WINDOW_BYTES)}
#define LFM2_350M_DECODE_SOC_INPUT_TOKEN_L1_ADDRESS {_c_u32(contract.input_token_l1_address)}
#define LFM2_350M_DECODE_SOC_OUTPUT_TOKEN_L1_ADDRESS {_c_u32(contract.output_token_l1_address)}
#define LFM2_350M_DECODE_SOC_FIXED_POSITION {1 if contract.fixed_position else 0}
#define LFM2_350M_DECODE_SOC_LONG_CONTEXT_READY {1 if contract.persistent_long_context_deployment_ready else 0}
#define LFM2_350M_DECODE_SOC_SHORTCONV_L1_INIT_REQUIRED {1 if contract.shortconv_l1_state_init_required else 0}
#define LFM2_350M_DECODE_SOC_CPU_SCALAR_BYTES_PER_TOKEN {_c_u32(contract.runtime_cpu_bytes_per_token)}
#define LFM2_350M_DECODE_SOC_CPU_SCALAR_RESULT_BYTES_PER_TOKEN {_c_u32(contract.runtime_cpu_scalar_result_bytes_per_token)}
#define LFM2_350M_DECODE_SOC_DEFAULT_POLL_LIMIT UINT32_C(1000000000)

/*
 * ``artifact_bytes`` is the complete mapped DDR artifact.  It can exceed
 * 16 MiB; the native-Q6 embedding GATHER uses its dynamic index to reach
 * rows beyond the static AREF range.  ``aref_window_bytes`` remains exactly
 * 16 MiB because every static AREF offset is encoded within one window.
 * ``static_aref_base_ref`` is the static source reference, not a physical
 * address; it is deliberately zero even for the dynamically indexed input.
 */
typedef struct {{
    uint64_t physical_address;
    uint64_t artifact_bytes;
    uint32_t aref_window_bytes;
    uint32_t static_aref_base_ref;
}} lfm2_350m_decode_soc_ddr_region_t;

typedef enum {{
    /* Default: preserve the original bounded MMIO polling behavior. */
    LFM2_350M_DECODE_SOC_WAIT_POLL = 0,
    /* Wait through a platform-owned NPU program-completion interrupt. */
    LFM2_350M_DECODE_SOC_WAIT_INTERRUPT = 1
}} lfm2_350m_decode_soc_wait_mode_t;

/*
 * The caller supplies this only for LFM2_350M_DECODE_SOC_WAIT_INTERRUPT.
 * It blocks until the platform observes an NPU interrupt, or reports a
 * platform failure.  The generated runner owns NPU IRQ acknowledge and
 * always rereads PROGRAM_STATUS after wakeup, so a stale or unrelated IRQ
 * cannot be mistaken for command-program completion.  ``completion_id`` is
 * NPU_DRV_PROGRAM_COMPLETION_ID for every static program launch.
 */
typedef int (*lfm2_350m_decode_soc_wait_for_interrupt_fn)(
    void *context, uint16_t completion_id);

typedef struct {{
    npu_driver_t *driver;
    uint32_t poll_limit;
    void *interrupt_context;
    lfm2_350m_decode_soc_wait_for_interrupt_fn wait_for_interrupt;
    uint8_t wait_mode;
    uint64_t m_axi_address_base;
    uint64_t m_axi_address_limit;
    uint64_t command_physical_address;
    lfm2_350m_decode_soc_ddr_region_t input;
    lfm2_350m_decode_soc_ddr_region_t weight;
    lfm2_350m_decode_soc_ddr_region_t work;
    lfm2_350m_decode_soc_ddr_region_t output;
    lfm2_350m_decode_soc_ddr_region_t kv;
    /* NPU-only zero-once command image for persistent ShortConv L1 state. */
    uint64_t l1_state_init_program_physical_address;
    uint32_t l1_state_init_program_command_count;
}} lfm2_350m_decode_soc_config_t;

typedef struct {{
    lfm2_350m_decode_soc_config_t config;
    uint32_t poll_limit;
    void *interrupt_context;
    lfm2_350m_decode_soc_wait_for_interrupt_fn wait_for_interrupt;
    uint8_t wait_mode;
    uint8_t irq_enabled;
    uint8_t core_started;
    uint8_t l1_state_initialized;
}} lfm2_350m_decode_soc_session_t;

/* Configure DDR AREF bases, start the NPU, then execute L1 state init once. */
int lfm2_350m_decode_soc_init(
    lfm2_350m_decode_soc_session_t *session,
    const lfm2_350m_decode_soc_config_t *config);

/* Callback-compatible with lfm2_350m_decode_generate_stream(). */
int32_t lfm2_350m_decode_soc_run_token(
    void *context, uint32_t input_token_id, uint32_t *output_token_id);

/* Stop the core.  It performs no model-data copy or CPU arithmetic. */
int lfm2_350m_decode_soc_deinit(lfm2_350m_decode_soc_session_t *session);

#endif /* LFM2_350M_DECODE_SOC_RUNNER_H */
""".encode("ascii")


def build_soc_decode_runner_source(contract: DecodeContract) -> bytes:
    """Build the implementation that only uses scalar host/L1 hand-off."""

    del contract  # All artifact-specific values are emitted in the header.
    return r'''/* Generated by lfm2_soc_decode_runner.py.  Do not edit. */
#include "lfm2_350m_decode_soc_runner.h"

#include <stddef.h>

static int lfm2_350m_decode_soc_span_valid(
    uint64_t address, uint64_t bytes, uint64_t aperture_base,
    uint64_t aperture_limit)
{
    return bytes != 0u && address >= aperture_base &&
           address <= aperture_limit && bytes - UINT64_C(1) <=
               aperture_limit - address;
}

static int lfm2_350m_decode_soc_validate_region(
    const lfm2_350m_decode_soc_ddr_region_t *region,
    uint64_t aperture_base, uint64_t aperture_limit)
{
    if (region == NULL || (region->physical_address & UINT64_C(7)) != 0u ||
        region->aref_window_bytes !=
            LFM2_350M_DECODE_SOC_STATIC_AREF_WINDOW_BYTES ||
        region->static_aref_base_ref != 0u ||
        !lfm2_350m_decode_soc_span_valid(
            region->physical_address, region->artifact_bytes,
            aperture_base, aperture_limit) ||
        !lfm2_350m_decode_soc_span_valid(
            region->physical_address, region->aref_window_bytes,
            aperture_base, aperture_limit)) {
        return NPU_DRV_ERANGE;
    }
    return NPU_DRV_OK;
}

static int lfm2_350m_decode_soc_validate_config(
    const lfm2_350m_decode_soc_config_t *config)
{
    const lfm2_350m_decode_soc_ddr_region_t *regions[5];
    uint32_t index;

    if (config == NULL || config->driver == NULL ||
        config->wait_mode > LFM2_350M_DECODE_SOC_WAIT_INTERRUPT ||
        (config->wait_mode == LFM2_350M_DECODE_SOC_WAIT_INTERRUPT &&
         config->wait_for_interrupt == NULL) ||
        (config->m_axi_address_base & UINT64_C(7)) != 0u ||
        (config->m_axi_address_limit & UINT64_C(7)) != 0u ||
        config->m_axi_address_base > config->m_axi_address_limit ||
        (config->command_physical_address & UINT64_C(15)) != 0u ||
        !lfm2_350m_decode_soc_span_valid(
            config->command_physical_address,
            LFM2_350M_DECODE_SOC_COMMAND_BYTES,
            config->m_axi_address_base, config->m_axi_address_limit)) {
        return NPU_DRV_EINVAL;
    }
    regions[0] = &config->input;
    regions[1] = &config->weight;
    regions[2] = &config->work;
    regions[3] = &config->output;
    regions[4] = &config->kv;
    for (index = 0u; index < sizeof(regions) / sizeof(regions[0]); index++) {
        int result = lfm2_350m_decode_soc_validate_region(
            regions[index], config->m_axi_address_base,
            config->m_axi_address_limit);
        if (result != NPU_DRV_OK) {
            return result;
        }
    }
    if (LFM2_350M_DECODE_SOC_SHORTCONV_L1_INIT_REQUIRED != 0 &&
        (config->l1_state_init_program_command_count == 0u ||
         (config->l1_state_init_program_physical_address & UINT64_C(15)) != 0u ||
         !lfm2_350m_decode_soc_span_valid(
             config->l1_state_init_program_physical_address,
             (uint64_t)config->l1_state_init_program_command_count *
                 NPU_DRV_CMD128_BYTES,
             config->m_axi_address_base, config->m_axi_address_limit))) {
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

static int lfm2_350m_decode_soc_run_program(
    lfm2_350m_decode_soc_session_t *session, uint64_t address,
    uint32_t command_count)
{
    npu_drv_program_status_t status;
    uint32_t wait_count;
    int result;

    result = npu_drv_program_clear(session->config.driver);
    if (result != NPU_DRV_OK) {
        return result;
    }
    result = npu_drv_program_launch(session->config.driver, address, command_count);
    if (result != NPU_DRV_OK) {
        return result;
    }
    if (session->wait_mode == LFM2_350M_DECODE_SOC_WAIT_POLL) {
        /* Keep the original default path byte-for-byte semantically intact. */
        return npu_drv_program_wait(
            session->config.driver, session->poll_limit, &status);
    }
    for (wait_count = 0u; wait_count < session->poll_limit; wait_count++) {
        /* Check first so an IRQ between launch and sleep is never missed. */
        result = npu_drv_program_wait(session->config.driver, 1u, &status);
        if (result != NPU_DRV_ETIMEOUT) {
            int ack_result = npu_drv_irq_ack(
                session->config.driver, NPU_DRV_IRQ_ALL);
            return ack_result == NPU_DRV_OK ? result : ack_result;
        }
        if (session->wait_for_interrupt(
                session->interrupt_context,
                NPU_DRV_PROGRAM_COMPLETION_ID) != 0) {
            return NPU_DRV_EIO;
        }
        result = npu_drv_irq_ack(session->config.driver, NPU_DRV_IRQ_ALL);
        if (result != NPU_DRV_OK) {
            return result;
        }
    }
    result = npu_drv_program_wait(session->config.driver, 1u, &status);
    if (result != NPU_DRV_ETIMEOUT) {
        int ack_result = npu_drv_irq_ack(
            session->config.driver, NPU_DRV_IRQ_ALL);
        return ack_result == NPU_DRV_OK ? result : ack_result;
    }
    return result;
}

static int lfm2_350m_decode_soc_l1_write_token(
    lfm2_350m_decode_soc_session_t *session, uint32_t token)
{
    int result;
    int disable_result;

    result = npu_drv_l1_host_access_enable(session->config.driver, 1u);
    if (result != NPU_DRV_OK) {
        return result;
    }
    result = npu_drv_l1_write64(
        session->config.driver,
        LFM2_350M_DECODE_SOC_INPUT_TOKEN_L1_ADDRESS,
        (uint64_t)token);
    disable_result = npu_drv_l1_host_access_enable(session->config.driver, 0u);
    return result != NPU_DRV_OK ? result : disable_result;
}

static int lfm2_350m_decode_soc_l1_read_token(
    lfm2_350m_decode_soc_session_t *session, uint32_t *token)
{
    uint64_t word = 0u;
    int result;
    int disable_result;

    if (token == NULL) {
        return NPU_DRV_EINVAL;
    }
    result = npu_drv_l1_host_access_enable(session->config.driver, 1u);
    if (result != NPU_DRV_OK) {
        return result;
    }
    result = npu_drv_l1_read64(
        session->config.driver,
        LFM2_350M_DECODE_SOC_OUTPUT_TOKEN_L1_ADDRESS, &word);
    disable_result = npu_drv_l1_host_access_enable(session->config.driver, 0u);
    if (result != NPU_DRV_OK) {
        return result;
    }
    if (disable_result != NPU_DRV_OK) {
        return disable_result;
    }
    *token = (uint32_t)word;
    return NPU_DRV_OK;
}

int lfm2_350m_decode_soc_init(
    lfm2_350m_decode_soc_session_t *session,
    const lfm2_350m_decode_soc_config_t *config)
{
    npu_drv_global_address_config_t addresses = {0};
    int result;

    if (session == NULL) {
        return NPU_DRV_EINVAL;
    }
    result = lfm2_350m_decode_soc_validate_config(config);
    if (result != NPU_DRV_OK) {
        return result;
    }
    session->config = *config;
    session->poll_limit = config->poll_limit == 0u
        ? LFM2_350M_DECODE_SOC_DEFAULT_POLL_LIMIT : config->poll_limit;
    session->interrupt_context = config->interrupt_context;
    session->wait_for_interrupt = config->wait_for_interrupt;
    session->wait_mode = config->wait_mode;
    session->irq_enabled = 0u;
    session->core_started = 0u;
    session->l1_state_initialized = 0u;

    result = npu_drv_soft_reset_wait(session->config.driver, session->poll_limit);
    if (result != NPU_DRV_OK) {
        return result;
    }
    addresses.gaddr_bases[1] = config->input.physical_address;
    addresses.gaddr_bases[2] = config->weight.physical_address;
    addresses.gaddr_bases[3] = config->work.physical_address;
    addresses.gaddr_bases[4] = config->output.physical_address;
    addresses.gaddr_bases[5] = config->kv.physical_address;
    addresses.region_bytes[1] = config->input.aref_window_bytes;
    addresses.region_bytes[2] = config->weight.aref_window_bytes;
    addresses.region_bytes[3] = config->work.aref_window_bytes;
    addresses.region_bytes[4] = config->output.aref_window_bytes;
    addresses.region_bytes[5] = config->kv.aref_window_bytes;
    addresses.m_axi_addr_base = config->m_axi_address_base;
    addresses.m_axi_addr_limit = config->m_axi_address_limit;
    result = npu_drv_configure_global_addresses(session->config.driver, &addresses);
    if (result != NPU_DRV_OK) {
        return result;
    }
    if (session->wait_mode == LFM2_350M_DECODE_SOC_WAIT_INTERRUPT) {
        result = npu_drv_irq_ack(session->config.driver, NPU_DRV_IRQ_ALL);
        if (result != NPU_DRV_OK) {
            return result;
        }
        result = npu_drv_irq_enable(session->config.driver, NPU_DRV_IRQ_ALL);
        if (result != NPU_DRV_OK) {
            return result;
        }
        session->irq_enabled = 1u;
    }
    result = npu_drv_start(session->config.driver);
    if (result != NPU_DRV_OK) {
        if (session->irq_enabled != 0u) {
            (void)npu_drv_irq_enable(session->config.driver, 0u);
            session->irq_enabled = 0u;
        }
        return result;
    }
    session->core_started = 1u;
    result = npu_drv_l1_host_access_enable(session->config.driver, 0u);
    if (result != NPU_DRV_OK) {
        (void)npu_drv_stop(session->config.driver);
        if (session->irq_enabled != 0u) {
            (void)npu_drv_irq_enable(session->config.driver, 0u);
            session->irq_enabled = 0u;
        }
        session->core_started = 0u;
        return result;
    }
    if (config->l1_state_init_program_command_count != 0u) {
        result = lfm2_350m_decode_soc_run_program(
            session, config->l1_state_init_program_physical_address,
            config->l1_state_init_program_command_count);
        if (result != NPU_DRV_OK) {
            (void)npu_drv_stop(session->config.driver);
            if (session->irq_enabled != 0u) {
                (void)npu_drv_irq_enable(session->config.driver, 0u);
                session->irq_enabled = 0u;
            }
            session->core_started = 0u;
            return result;
        }
    }
    session->l1_state_initialized = 1u;
    return NPU_DRV_OK;
}

int32_t lfm2_350m_decode_soc_run_token(
    void *context, uint32_t input_token_id, uint32_t *output_token_id)
{
    lfm2_350m_decode_soc_session_t *session =
        (lfm2_350m_decode_soc_session_t *)context;
    int result;

    if (session == NULL || output_token_id == NULL ||
        session->core_started == 0u || session->l1_state_initialized == 0u) {
        return NPU_DRV_EINVAL;
    }
    result = lfm2_350m_decode_soc_l1_write_token(session, input_token_id);
    if (result != NPU_DRV_OK) {
        return result;
    }
    result = lfm2_350m_decode_soc_run_program(
        session, session->config.command_physical_address,
        LFM2_350M_DECODE_SOC_COMMAND_COUNT);
    if (result != NPU_DRV_OK) {
        return result;
    }
    return lfm2_350m_decode_soc_l1_read_token(session, output_token_id);
}

int lfm2_350m_decode_soc_deinit(lfm2_350m_decode_soc_session_t *session)
{
    int result = NPU_DRV_OK;
    int irq_result = NPU_DRV_OK;

    if (session == NULL) {
        return NPU_DRV_EINVAL;
    }
    if (session->core_started != 0u) {
        (void)npu_drv_l1_host_access_enable(session->config.driver, 0u);
        result = npu_drv_stop(session->config.driver);
    }
    if (session->irq_enabled != 0u) {
        irq_result = npu_drv_irq_enable(session->config.driver, 0u);
    }
    session->core_started = 0u;
    session->l1_state_initialized = 0u;
    session->irq_enabled = 0u;
    session->wait_mode = LFM2_350M_DECODE_SOC_WAIT_POLL;
    session->wait_for_interrupt = NULL;
    session->interrupt_context = NULL;
    session->config.driver = NULL;
    return result != NPU_DRV_OK ? result : irq_result;
}
'''.encode("ascii")


def build_soc_decode_package_header() -> bytes:
    return b'''/* Generated by lfm2_soc_decode_runner.py.  Do not edit. */
#ifndef LFM2_350M_DECODE_SOC_PACKAGE_H
#define LFM2_350M_DECODE_SOC_PACKAGE_H

#include "lfm2_350m_decode_soc_runner.h"

#include <stdint.h>

typedef struct {
    lfm2_350m_decode_soc_config_t npu;
    uint64_t tokenizer_physical_address;
    uint64_t tokenizer_bytes;
    uint32_t initial_token_id;
    uint32_t maximum_new_tokens;
} lfm2_350m_decode_soc_package_layout_t;

/* Package bytes are mapped by boot/SoC DDR setup; this function copies no data. */
int lfm2_350m_decode_soc_package_layout(
    lfm2_350m_decode_soc_package_layout_t *layout);

#endif /* LFM2_350M_DECODE_SOC_PACKAGE_H */
'''


def _region_c(region: DdrRegion) -> str:
    return (
        "{ "
        f".physical_address = {_c_u64(region.physical_address)}, "
        f".artifact_bytes = {_c_u64(region.artifact_bytes)}, "
        f".aref_window_bytes = {_c_u32(region.aref_window_bytes)}, "
        f".static_aref_base_ref = {_c_u32(region.static_aref_base_ref)} "
        "}"
    )


def build_soc_decode_package_source(layout: PackageLayout) -> bytes:
    """Build a scalar descriptor for an already mapped external package."""

    return f'''/* Generated by lfm2_soc_decode_runner.py.  Do not edit. */
#include "lfm2_350m_decode_soc_package.h"

#include <stddef.h>

int lfm2_350m_decode_soc_package_layout(
    lfm2_350m_decode_soc_package_layout_t *layout)
{{
    if (layout == NULL) {{
        return NPU_DRV_EINVAL;
    }}
    *layout = (lfm2_350m_decode_soc_package_layout_t){{
        .npu = {{
            .driver = NULL,
            .poll_limit = 0u,
            .m_axi_address_base = {_c_u64(layout.m_axi_address_base)},
            .m_axi_address_limit = {_c_u64(layout.m_axi_address_limit)},
            .command_physical_address = {_c_u64(layout.command_physical_address)},
            .input = {_region_c(layout.input)},
            .weight = {_region_c(layout.weight)},
            .work = {_region_c(layout.work)},
            .output = {_region_c(layout.output)},
            .kv = {_region_c(layout.kv)},
            .l1_state_init_program_physical_address = {_c_u64(layout.l1_state_init_program_physical_address)},
            .l1_state_init_program_command_count = {_c_u32(layout.l1_state_init_program_command_count)}
        }},
        .tokenizer_physical_address = {_c_u64(layout.tokenizer_physical_address)},
        .tokenizer_bytes = {_c_u64(layout.tokenizer_bytes)},
        .initial_token_id = {_c_u32(layout.initial_token_id)},
        .maximum_new_tokens = {_c_u32(layout.maximum_new_tokens)}
    }};
    return NPU_DRV_OK;
}}
'''.encode("ascii")


def write_soc_decode_runner(
    artifact: Mapping[str, Any],
    output_dir: str | Path,
    *,
    package_layout: Mapping[str, Any] | None = None,
    streaming_header: str | Path | None = None,
    streaming_source: str | Path | None = None,
) -> dict[str, Any]:
    """Write runner sources and, optionally, a fully mapped package descriptor."""

    contract = parse_static_decode_contract(artifact)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / RUNNER_HEADER).write_bytes(build_soc_decode_runner_header(contract))
    (destination / RUNNER_SOURCE).write_bytes(build_soc_decode_runner_source(contract))
    result: dict[str, Any] = {
        "format": "lfm2_soc_static_decode_runner_v1",
        "runner_header": RUNNER_HEADER,
        "runner_source": RUNNER_SOURCE,
        "contract": asdict(contract),
        "cpu_data_plane": {
            "per_token_input_bytes": 4,
            "per_token_result_bytes": 4,
            "large_tensor_copy_bytes": 0,
            "vector_math": False,
            "floating_point_math": False,
        },
        "shortconv_l1_state": {
            "zero_once_owner": "npu_init_program",
            "cpu_memset_allowed": False,
            "init_program_required": contract.shortconv_l1_state_init_required,
        },
        "fixed_position_limit": {
            "fixed_position": contract.fixed_position,
            "persistent_long_context_deployment_ready": contract.persistent_long_context_deployment_ready,
        },
    }
    if package_layout is not None:
        parsed_layout = parse_package_layout(package_layout, contract)
        (destination / PACKAGE_HEADER).write_bytes(build_soc_decode_package_header())
        (destination / PACKAGE_SOURCE).write_bytes(
            build_soc_decode_package_source(parsed_layout)
        )
        result["package_header"] = PACKAGE_HEADER
        result["package_source"] = PACKAGE_SOURCE
        result["package_layout"] = asdict(parsed_layout)
    if (streaming_header is None) != (streaming_source is None):
        raise LFM2SocDecodeRunnerError(
            "streaming_header and streaming_source must be supplied together"
        )
    if streaming_header is not None and streaming_source is not None:
        header = Path(streaming_header)
        source = Path(streaming_source)
        if not header.is_file() or not source.is_file():
            raise LFM2SocDecodeRunnerError("streaming output sources do not exist")
        shutil.copyfile(header, destination / header.name)
        shutil.copyfile(source, destination / source.name)
        result["streaming_header"] = header.name
        result["streaming_source"] = source.name
    return result


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise LFM2SocDecodeRunnerError(f"cannot read {path}: {error}") from error
    return _mapping(parsed, str(path))


def _auto_integer(text: str) -> int:
    try:
        return int(text, 0)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a decimal or 0x-prefixed integer"
        ) from error


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--package-layout", type=Path)
    parser.add_argument(
        "--emit-reference-layout",
        type=Path,
        help=(
            "derive a direct DDR layout from an export plan and state-init artifact; "
            "also use it for the generated package descriptor"
        ),
    )
    parser.add_argument("--state-init-artifact", type=Path)
    parser.add_argument("--m-axi-address-base", type=_auto_integer,
                        default=0x0000001000000000)
    parser.add_argument("--initial-token-id", type=_auto_integer, default=0)
    parser.add_argument("--streaming-header", type=Path)
    parser.add_argument("--streaming-source", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args(argv)
    artifact = _read_json(args.artifact)
    if args.package_layout is not None and args.emit_reference_layout is not None:
        parser.error("--package-layout and --emit-reference-layout are exclusive")
    if args.emit_reference_layout is not None:
        if args.state_init_artifact is None:
            parser.error("--emit-reference-layout requires --state-init-artifact")
        layout = build_reference_package_layout(
            artifact,
            _read_json(args.state_init_artifact),
            m_axi_address_base=args.m_axi_address_base,
            initial_token_id=args.initial_token_id,
        )
        args.emit_reference_layout.parent.mkdir(parents=True, exist_ok=True)
        args.emit_reference_layout.write_text(
            json.dumps(layout, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    else:
        layout = _read_json(args.package_layout) if args.package_layout else None
    result = write_soc_decode_runner(
        artifact,
        args.output_dir,
        package_layout=layout,
        streaming_header=args.streaming_header,
        streaming_source=args.streaming_source,
    )
    manifest = args.manifest or args.output_dir / f"{RUNNER_STEM}.manifest.json"
    manifest.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        "LFM2 SoC static decode runner: "
        f"commands={result['contract']['command_count']} output={args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CMD128_BYTES",
    "L1_BYTES",
    "STATIC_AREF_WINDOW_BYTES",
    "DecodeContract",
    "DdrRegion",
    "LFM2SocDecodeRunnerError",
    "PackageLayout",
    "build_soc_decode_package_header",
    "build_soc_decode_package_source",
    "build_soc_decode_runner_header",
    "build_soc_decode_runner_source",
    "build_reference_package_layout",
    "parse_package_layout",
    "parse_static_decode_contract",
    "write_soc_decode_runner",
]
