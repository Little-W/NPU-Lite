#!/usr/bin/env python3
"""Assemble the NPU low-level JSON IR into 128-bit instruction records."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.dont_write_bytecode = True

SCHEMA_VERSION = 1
COMMAND_FORMAT = "cmd128"
EVENT_NONE = 0xFF
MAX_EVENT_ID = 0xFE
MAX_COMMAND_ID = 0x3FF
PAYLOAD_BITS = 80
AXI_ADDR_BITS = 40
AXI_ADDR_LIMIT = 1 << AXI_ADDR_BITS

ENGINE_CODES = {"control": 0, "dma": 1, "matrix": 2, "vector": 3, "complex": 4}
OPCODES = {
    "control": {
        "NOP": 0x00,
        "EVENT_SIGNAL": 0x01,
        "EVENT_REARM": 0x02,
        "EVENT_JOIN": 0x03,
        "GLOBAL_FENCE": 0x04,
        "SET_WEIGHT_WINDOW": 0x05,
        "SET_KV_WINDOW": 0x06,
        "EVENT_REARM_RANGE": 0x08,
        # Consumed by the program sequencer before the command frontend.  It
        # conditionally discards the following cmd128 records using the
        # launch-time position/valid-token context.
        "CONTEXT_GUARD": 0x09,
        # Sequencer-only metadata. It patches the next command's AREF
        # offset with runtime_position * stride_bytes before dispatch.
        "CONTEXT_PATCH": 0x09,
        # Fixed-program loop metadata. BEGIN precedes one reusable attention
        # chunk body and END follows it. The sequencer re-fetches that body
        # for the launch-time number of valid chunks.
        "CONTEXT_LOOP_BEGIN": 0x09,
        "CONTEXT_LOOP_END": 0x09,
    },
    "dma": {
        "COPY_1D": 0x20,
        "COPY_ND": 0x21,
        "FILL": 0x22,
        "TRANSPOSE_2D": 0x23,
        "PACK": 0x24,
        "SPLIT": 0x25,
        "GATHER_ND": 0x28,
        "SCATTER_ND": 0x29,
    },
    "matrix": {
        "GEMM": 0x40,
        "BMM": 0x41,
        "GEMM_ACCUM": 0x42,
        "GEMM_ZERO": 0x43,
        "GEMM_ZERO_LOCAL": 0x44,
        "GEMM_ACCUM_HOLD": 0x45,
        "DIRECT_GEMM": 0x46,
        "MQR4_GEMM": 0x47,
        # cmd128 field 54 expands to the same Matrix opcode after the
        # frontend rebuilds the next tiled descriptor from its cache.
        "MQR4_CONTINUE": 0x47,
        # cmd128 field 55 reuses the cached tile-0 template and selects the
        # phase from timeout_class; it carries the same four L1 addresses.
        "MQR4_INLINE": 0x47,
    },
    "vector": {
        "ADD": 0x60,
        "SUB": 0x61,
        "MUL": 0x62,
        "FMA": 0x63,
        "MAX": 0x64,
        "MIN": 0x65,
        "CMP": 0x66,
        "SELECT": 0x67,
        "CLAMP": 0x68,
        "RELU": 0x69,
    },
    "complex": {
        "ACT": 0x80,
        "SOFTMAX": 0x81,
        "NORM": 0x82,
        "ROPE": 0x83,
        "STAT": 0x84,
        "I2F": 0x85,
        "F2I": 0x85,
        "ADD_RESCALE": 0x86,
        "MUL_RESCALE": 0x87,
        "REQUANTIZE": 0x88,
        "FP32_ADD": 0x89,
        "FP32_SUM": 0x8A,
        "FP32_MAC": 0x8B,
        "FP32_REQUANTIZE": 0x8C,
        "ARGMAX": 0x8D,
        "FP32_REDUCE_MAC": 0x8E,
        "MIXED_FMA": 0x8F,
        "ONLINE_SOFTMAX_PV": 0x90,
        "DYNAMIC_A8": 0x91,
        # Descriptor function 25 reuses public command field 50 and the
        # Dynamic-A8/M4TS control path.  This opcode alias lets the IR name
        # the producer fusion without consuming another cmd128 opcode field.
        "RMS_A8": 0x91,
        # Compact field-56 form.  The command carries fixed L1 locations;
        # the per-token scale remains in the M4TS state.
        "DYNAMIC_A8_INLINE": 0x93,
        "FP32_MUL_SCALE": 0x92,
    },
}

_OPCODE_NAMES = (
    ("control", "NOP"),
    ("control", "EVENT_SIGNAL"),
    ("control", "EVENT_REARM"),
    ("control", "EVENT_JOIN"),
    ("control", "GLOBAL_FENCE"),
    ("dma", "COPY_1D"),
    ("dma", "COPY_ND"),
    ("dma", "FILL"),
    ("dma", "TRANSPOSE_2D"),
    ("dma", "PACK"),
    ("dma", "SPLIT"),
    ("dma", "GATHER_ND"),
    ("matrix", "GEMM"),
    ("matrix", "BMM"),
    ("matrix", "GEMM_ACCUM"),
    ("matrix", "GEMM_ZERO"),
    ("vector", "ADD"),
    ("vector", "SUB"),
    ("vector", "MUL"),
    ("vector", "FMA"),
    ("vector", "MAX"),
    ("vector", "MIN"),
    ("vector", "CMP"),
    ("vector", "SELECT"),
    ("vector", "CLAMP"),
    ("vector", "RELU"),
    ("complex", "ACT"),
    ("complex", "SOFTMAX"),
    ("complex", "NORM"),
    ("complex", "ROPE"),
    ("complex", "STAT"),
    ("complex", "I2F"),
    ("complex", "ADD_RESCALE"),
    ("matrix", "GEMM_ZERO_LOCAL"),
    ("matrix", "GEMM_ACCUM_HOLD"),
    ("matrix", "DIRECT_GEMM"),
    ("complex", "MUL_RESCALE"),
    ("complex", "REQUANTIZE"),
    ("complex", "FP32_ADD"),
    ("complex", "FP32_SUM"),
    ("complex", "FP32_MAC"),
    ("complex", "FP32_REQUANTIZE"),
    ("complex", "ARGMAX"),
    ("complex", "FP32_REDUCE_MAC"),
    ("control", "SET_WEIGHT_WINDOW"),
    ("dma", "SCATTER_ND"),
    ("control", "SET_KV_WINDOW"),
    ("complex", "MIXED_FMA"),
    ("matrix", "MQR4_GEMM"),
    ("complex", "ONLINE_SOFTMAX_PV"),
    ("complex", "DYNAMIC_A8"),
    ("complex", "FP32_MUL_SCALE"),
    ("control", "EVENT_REARM_RANGE"),
    ("control", "CONTEXT_GUARD"),
    ("matrix", "MQR4_CONTINUE"),
    ("matrix", "MQR4_INLINE"),
    ("complex", "DYNAMIC_A8_INLINE"),
)
OPCODE_FIELDS = {
    pair: opcode for opcode, pair in enumerate(_OPCODE_NAMES)
}
OPCODE_FIELDS[("complex", "F2I")] = OPCODE_FIELDS[("complex", "I2F")]
OPCODE_FIELDS[("complex", "RMS_A8")] = OPCODE_FIELDS[("complex", "DYNAMIC_A8")]
OPCODE_FIELDS[("control", "CONTEXT_PATCH")] = OPCODE_FIELDS[("control", "CONTEXT_GUARD")]
OPCODE_FIELDS[("control", "CONTEXT_LOOP_BEGIN")] = OPCODE_FIELDS[("control", "CONTEXT_GUARD")]
OPCODE_FIELDS[("control", "CONTEXT_LOOP_END")] = OPCODE_FIELDS[("control", "CONTEXT_GUARD")]

DTYPE_CODES = {"int4": 0, "int8": 1, "int32": 2, "int16": 3}
DTYPE_BITS = {"int4": 4, "int8": 8, "int32": 32, "int16": 16}
BROADCAST_CODES = {"none": 0, "scalar": 1, "row": 2, "feature": 3}
ADD_OVERFLOW_CODES = {"saturate": 0, "wrap": 2}
COMPARE_CODES = {"eq": 0, "ne": 1, "lt": 2, "le": 3, "gt": 4, "ge": 5}
MASK_CODES = {"none": 0, "boolean": 1, "causal": 2, "valid_length": 3}
GADDR_BASE_CODES = {
    "zero": 0,
    "input": 1,
    "weight": 2,
    "work": 3,
    "output": 4,
    "kv": 5,
}
EPSILON_PROFILES = {1.0e-5: 0, 1.0e-6: 1, 1.0e-3: 2, 1.0e-4: 3}
CLIP_PROFILES = {
    (-16.0, 16.0): 0,
    (-8.0, 8.0): 1,
    (-4.0, 4.0): 2,
    (-2.0, 2.0): 3,
}
ACT_FUNCTION_CODES = {
    "sigmoid": 0,
    "tanh": 1,
    "gelu": 2,
    "silu": 3,
    # The first QLT1 tile uses ordinary SiLU to establish the table; later
    # tiles use the same numeric contract with an eight-element beat stream.
    "silu_stream": 26,
}
STAT_FUNCTION_CODES = {"stat_sum": 0, "stat_max": 1, "stat_sumsq": 2}
COMPLEX_SLICE_ROLE_CODES = {
    "single": 0,
    "reduce0_partial": 1,
    "reduce0_final": 2,
    "reduce1_partial": 3,
    "reduce1_final": 4,
    "output_partial": 5,
    "output_final": 6,
}


class CompileError(ValueError):
    """Low-level IR or inline encoding error with a stable location."""


@dataclass(frozen=True)
class Artifact:
    path: Path
    content: bytes


@dataclass(frozen=True)
class CompiledOperation:
    name: str
    command_id: int
    engine: str
    engine_opcode: int
    opcode: int
    payload: int
    command: bytes
    wait_events: tuple[int, int]
    signal_event: int
    user_tag: int
    descriptor: bytes
    descriptor_addr: int


def fail(location: str, message: str) -> CompileError:
    return CompileError(f"{location}: {message}")


def object_value(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise fail(location, "must be a JSON object")
    return value


def list_value(value: Any, location: str) -> list[Any]:
    if not isinstance(value, list):
        raise fail(location, "must be a JSON array")
    return value


def parse_int(
    value: Any,
    location: str,
    minimum: int = 0,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool):
        raise fail(location, "boolean is not an integer here")
    if isinstance(value, int):
        result = value
    elif isinstance(value, str):
        try:
            result = int(value, 0)
        except ValueError as error:
            raise fail(location, f"invalid integer {value!r}") from error
    else:
        raise fail(location, "must be an integer or 0x-prefixed string")
    if result < minimum or (maximum is not None and result > maximum):
        upper = "" if maximum is None else f"..{maximum}"
        raise fail(location, f"value {result} is outside {minimum}{upper}")
    return result


def parse_signed(value: Any, location: str, bits: int = 32) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise fail(location, "must be a signed JSON integer")
    minimum = -(1 << (bits - 1))
    maximum = (1 << (bits - 1)) - 1
    if value < minimum or value > maximum:
        raise fail(location, f"value is outside signed {bits}-bit range")
    return value


def parse_float(value: Any, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise fail(location, "must be a finite JSON number")
    result = float(value)
    if not math.isfinite(result):
        raise fail(location, "must be finite")
    return result


def enum_value(table: Mapping[str, int], value: Any, location: str) -> int:
    if not isinstance(value, str):
        raise fail(location, "must be a string")
    key = value.lower()
    if key not in table:
        raise fail(
            location,
            f"unsupported value {value!r}; use {', '.join(sorted(table))}",
        )
    return table[key]


def dtype_name(value: Any, location: str) -> str:
    if not isinstance(value, str) or value.lower() not in DTYPE_CODES:
        raise fail(location, "use int4, int8, int16, or int32")
    return value.lower()


def pack_field(payload: int, value: int, lsb: int, width: int, location: str) -> int:
    value = parse_int(value, location, 0, (1 << width) - 1)
    mask = ((1 << width) - 1) << lsb
    if payload & mask:
        raise fail(location, "overlaps an already encoded payload field")
    return payload | (value << lsb)


def parse_event(value: Any, location: str) -> int:
    if value is None or value == "none":
        return EVENT_NONE
    if isinstance(value, int) and not isinstance(value, bool):
        if value == EVENT_NONE:
            return EVENT_NONE
        return parse_int(value, location, 0, MAX_EVENT_ID)
    event = object_value(value, location)
    event_id = parse_int(event.get("id"), f"{location}.id", 0, MAX_EVENT_ID)
    generation = parse_int(
        event.get("generation", 0), f"{location}.generation", 0, 15
    )
    if generation != 0:
        raise fail(
            f"{location}.generation",
            "The instruction carries an 8-bit event ID and requires generation 0",
        )
    return event_id


def event_to_json(raw: int) -> dict[str, int] | None:
    return None if raw == EVENT_NONE else {"id": raw, "generation": 0}


def header_flags(fields: Mapping[str, Any], location: str) -> tuple[int, int]:
    unsupported = set(fields) - {
        "irq_on_success",
        "irq_on_error",
        "strict_numeric",
        "ordered",
        "timeout_class",
    }
    if unsupported:
        raise fail(
            location,
            "The instruction flag object does not support "
            + ", ".join(sorted(unsupported)),
        )
    packed = 0
    for name, bit in (
        ("irq_on_success", 3),
        ("irq_on_error", 2),
        ("strict_numeric", 1),
        ("ordered", 0),
    ):
        value = fields.get(name, False)
        if not isinstance(value, bool):
            raise fail(f"{location}.{name}", "must be true or false")
        if value:
            packed |= 1 << bit
    timeout = parse_int(
        fields.get("timeout_class", 0), f"{location}.timeout_class", 0, 3
    )
    return packed, timeout


def encode_command128(
    payload: int,
    command_id: int,
    opcode: int,
    dtype: int,
    flags: int,
    timeout_class: int,
    wait0: int,
    wait1: int,
    signal: int,
    *,
    metadata_header: bool = False,
) -> bytes:
    payload = parse_int(payload, "payload", 0, (1 << PAYLOAD_BITS) - 1)
    command_id = parse_int(command_id, "command_id", 0, MAX_COMMAND_ID)
    opcode = parse_int(opcode, "opcode", 0, len(_OPCODE_NAMES) - 1)
    dtype = parse_int(dtype, "dtype", 0, 3)
    flags = parse_int(flags, "flags", 0, 0xF)
    timeout_class = parse_int(timeout_class, "timeout_class", 0, 3)
    wait0 = parse_event(wait0, "wait0")
    wait1 = parse_event(wait1, "wait1")
    signal = parse_event(signal, "signal")
    if signal != EVENT_NONE and signal in (wait0, wait1) and not (
        metadata_header and signal == 0 and wait0 == 0 and wait1 == 0
    ):
        raise fail("signal", "cannot equal a wait event")
    low = payload & ((1 << 64) - 1)
    high = (
        ((payload >> 64) & 0xFFFF)
        | (dtype << 16)
        | (timeout_class << 18)
        | (flags << 20)
        | (signal << 24)
        | (wait1 << 32)
        | (wait0 << 40)
        | (command_id << 48)
        | (opcode << 58)
    )
    return struct.pack("<QQ", low, high)


def target_axi_addr_bits(target: Mapping[str, Any]) -> int:
    return parse_int(
        target.get("axi_addr_bits", AXI_ADDR_BITS),
        "target.axi_addr_bits",
        AXI_ADDR_BITS,
        AXI_ADDR_BITS,
    )


def validate_tensor_address(
    tensor: Mapping[str, Any],
    target: Mapping[str, Any],
    location: str,
) -> None:
    address = tensor_addr(tensor, location)
    space = str(tensor.get("space", "l1")).lower()
    if space != "ddr":
        return
    relocatable = target.get("relocatable_gaddr", False)
    if not isinstance(relocatable, bool):
        raise fail(
            "target.relocatable_gaddr",
            "must be true or false",
        )
    if relocatable:
        if address > 0xFFFFFF:
            raise fail(
                f"{location}.addr",
                "relocatable DDR AREF uses a 24-bit region offset",
            )
        region_bytes = parse_int(
            tensor.get("region_bytes", 0),
            f"{location}.region_bytes",
            0,
            1 << 24,
        )
        if region_bytes > (1 << 24) - address:
            raise fail(
                f"{location}.region_bytes",
                "reference exceeds the selector's 24-bit offset range",
            )
        return
    address_limit = 1 << target_axi_addr_bits(target)
    if address >= address_limit:
        raise fail(
            f"{location}.addr",
            f"must be below 2^{AXI_ADDR_BITS}",
        )
    if "region_bytes" not in tensor:
        return
    region_bytes = parse_int(
        tensor["region_bytes"],
        f"{location}.region_bytes",
        0,
        address_limit,
    )
    if region_bytes > address_limit - address:
        raise fail(
            f"{location}.region_bytes",
            f"region ending at 0x{address + region_bytes:x} "
            f"exceeds the {AXI_ADDR_BITS}-bit AXI address range",
        )


def normalize_tensors(
    document: Mapping[str, Any],
    target: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]]:
    source = object_value(document.get("tensors", {}), "tensors")
    result: dict[str, Mapping[str, Any]] = {}
    for name, value in source.items():
        if not isinstance(name, str) or not name:
            raise fail("tensors", "tensor names must be non-empty strings")
        tensor = object_value(value, f"tensors.{name}")
        parse_int(tensor.get("addr"), f"tensors.{name}.addr", 0, (1 << 48) - 1)
        space = tensor.get("space", "l1")
        if not isinstance(space, str) or space.lower() not in ("l1", "ddr"):
            raise fail(f"tensors.{name}.space", "use l1 or ddr")
        dtype_name(tensor.get("dtype"), f"tensors.{name}.dtype")
        if "region_bytes" in tensor:
            parse_int(
                tensor["region_bytes"],
                f"tensors.{name}.region_bytes",
                0,
                (1 << 48) - 1,
            )
        validate_tensor_address(tensor, target, f"tensors.{name}")
        result[name] = tensor
    return result


def resolve_tensor(
    value: Any,
    tensors: Mapping[str, Mapping[str, Any]],
    location: str,
) -> Mapping[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        if value not in tensors:
            raise fail(location, f"unknown tensor {value!r}")
        return tensors[value]
    return object_value(value, location)


def tensor_addr(tensor: Mapping[str, Any], location: str) -> int:
    if not tensor:
        return 0
    return parse_int(tensor.get("addr"), f"{location}.addr", 0, (1 << 48) - 1)


def tensor_dtype(
    tensor: Mapping[str, Any], fallback: Any, location: str
) -> str:
    return dtype_name(tensor.get("dtype", fallback), f"{location}.dtype")


def operation_fields(
    operation: Mapping[str, Any], engine: str, location: str
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    if "descriptor" in operation:
        raise fail(
            f"{location}.descriptor",
            "The instruction uses the fields object; external Descriptor input is not accepted",
        )
    fields = object_value(operation.get("fields", {}), f"{location}.fields")
    common = object_value(fields.get("common", {}), f"{location}.fields.common")
    engine_fields = object_value(
        fields.get(engine, {}), f"{location}.fields.{engine}"
    )
    extra = set(fields) - {"common", engine}
    if extra:
        raise fail(
            f"{location}.fields",
            "unexpected field groups: " + ", ".join(sorted(extra)),
        )
    return common, engine_fields


def gaddr_bases(target: Mapping[str, Any]) -> dict[int, int]:
    address_limit = 1 << target_axi_addr_bits(target)
    raw = object_value(target.get("gaddr_bases", {}), "target.gaddr_bases")
    result = {index: 0 for index in range(6)}
    for name, value in raw.items():
        if isinstance(name, str) and name.lower() in GADDR_BASE_CODES:
            selector = GADDR_BASE_CODES[name.lower()]
        else:
            selector = parse_int(name, f"target.gaddr_bases.{name}", 0, 5)
        base = parse_int(
            value,
            f"target.gaddr_bases.{name}",
            0,
            address_limit - 1,
        )
        if base & 0x7:
            raise fail(
                f"target.gaddr_bases.{name}",
                "must be aligned to 8 bytes",
            )
        result[selector] = base
    return result


def encode_aref(
    tensor: Mapping[str, Any],
    target: Mapping[str, Any],
    location: str,
) -> int:
    if not tensor:
        raise fail(location, "tensor reference is required")
    address = tensor_addr(tensor, location)
    space = str(tensor.get("space", "l1")).lower()
    if space == "l1":
        if address > 0x1FFFFF:
            raise fail(
                f"{location}.addr",
                "L1 AREF uses a byte address within 2048 KiB",
            )
        return address
    if space != "ddr":
        raise fail(f"{location}.space", "use l1 or ddr")
    validate_tensor_address(tensor, target, location)
    selector_value = tensor.get("base_select")
    relocatable = target.get("relocatable_gaddr", False)
    if relocatable:
        if selector_value is None:
            raise fail(
                f"{location}.base_select",
                "relocatable DDR AREF requires a region selector",
            )
        if isinstance(selector_value, str):
            selector = enum_value(
                GADDR_BASE_CODES,
                selector_value,
                f"{location}.base_select",
            )
        else:
            selector = parse_int(
                selector_value, f"{location}.base_select", 0, 5
            )
        if selector == 0:
            raise fail(
                f"{location}.base_select",
                "selector zero is forbidden for relocatable DDR AREF",
            )
        return (1 << 27) | (selector << 24) | address

    bases = gaddr_bases(target)
    if selector_value is None:
        candidates = [
            selector
            for selector, base in bases.items()
            if address >= base and address - base <= 0xFFFFFF
        ]
        if not candidates:
            raise fail(
                f"{location}.addr",
                "address needs a configured GADDR base with a 24-bit offset",
            )
        selector = min(candidates, key=lambda item: address - bases[item])
    elif isinstance(selector_value, str):
        selector = enum_value(
            GADDR_BASE_CODES, selector_value, f"{location}.base_select"
        )
    else:
        selector = parse_int(
            selector_value, f"{location}.base_select", 0, 5
        )
    base = bases[selector]
    if address < base or address - base > 0xFFFFFF:
        raise fail(
            f"{location}.addr",
            f"does not fit the 24-bit offset for GADDR base {selector}",
        )
    return (1 << 27) | (selector << 24) | (address - base)


def encode_lref(
    tensor: Mapping[str, Any], shift: int, width: int, location: str
) -> int:
    if not tensor:
        return 0
    if str(tensor.get("space", "l1")).lower() != "l1":
        raise fail(f"{location}.space", "this operand must reside in L1")
    address = tensor_addr(tensor, location)
    alignment = 1 << shift
    if address & (alignment - 1):
        raise fail(
            f"{location}.addr",
            f"must be aligned to {alignment} bytes for this inline field",
        )
    reference = address >> shift
    if reference >= (1 << width):
        raise fail(
            f"{location}.addr",
            f"does not fit the {width}-bit L1 reference",
        )
    return reference


def positive_product(values: Sequence[Any], location: str) -> int:
    result = 1
    if not values:
        raise fail(location, "must contain at least one dimension")
    for index, value in enumerate(values):
        result *= parse_int(value, f"{location}[{index}]", 1, 0xFFFFFFFF)
        if result > 0xFFFFFFFF:
            raise fail(location, "element count exceeds 32 bits")
    return result


def power2_exponent(value: Any, location: str, *, bits: int = 4) -> int:
    number = parse_float(value, location)
    if number <= 0.0:
        raise fail(location, "must be a positive power of two")
    exponent = int(round(math.log2(number)))
    minimum = -(1 << (bits - 1))
    maximum = (1 << (bits - 1)) - 1
    if (
        bits < 2
        or exponent < minimum
        or exponent > maximum
        or number != math.ldexp(1.0, exponent)
    ):
        raise fail(
            location,
            f"must equal 2^e with e in {minimum}..{maximum}",
        )
    return exponent & ((1 << bits) - 1)


def epsilon_profile(value: Any, location: str) -> int:
    number = parse_float(value, location)
    for candidate, profile in EPSILON_PROFILES.items():
        if math.isclose(number, candidate, rel_tol=0.0, abs_tol=candidate * 1e-7):
            return profile
    raise fail(location, "use 1e-5, 1e-6, 1e-3, or 1e-4")


def encode_control_payload(
    opcode_name: str, fields: Mapping[str, Any], location: str
) -> int:
    payload = 0
    if opcode_name == "CONTEXT_GUARD":
        predicate_names = {
            "valid_tokens_le": 0,
            "position_ne": 1,
            "position_lt": 2,
            "position_ge": 3,
        }
        predicate_value = fields.get("predicate")
        if not isinstance(predicate_value, str) or predicate_value not in predicate_names:
            raise fail(
                f"{location}.predicate",
                "use valid_tokens_le, position_ne, position_lt, or position_ge",
            )
        compare_value = parse_int(
            fields.get("compare_value"),
            f"{location}.compare_value", 0, 0xFFFFFFFF,
        )
        skip_commands = parse_int(
            fields.get("skip_commands"),
            f"{location}.skip_commands", 1, 0xFFFF,
        )
        unknown = set(fields) - {"predicate", "compare_value", "skip_commands"}
        if unknown:
            field = sorted(unknown)[0]
            raise fail(f"{location}.{field}", "is not used by CONTEXT_GUARD")
        payload = pack_field(
            payload, predicate_names[predicate_value], 78, 2,
            f"{location}.predicate",
        )
        payload = pack_field(
            payload, skip_commands, 48, 16, f"{location}.skip_commands"
        )
        return pack_field(
            payload, compare_value, 0, 32, f"{location}.compare_value"
        )
    if opcode_name == "CONTEXT_PATCH":
        target_names = {
            "src0_aref": 0,
            "dst_aref": 1,
            # Patch the packed valid_length-1 field of the following INT16
            # ONLINE_SOFTMAX_PV command, so the sequencer can keep one graph
            # for both full and tail chunks.
            "online_valid_length": 2,
        }
        target_value = fields.get("target")
        if not isinstance(target_value, str) or target_value not in target_names:
            raise fail(
                f"{location}.target",
                "use src0_aref, dst_aref, or online_valid_length",
            )
        stride_bytes = parse_int(
            fields.get("stride_bytes"), f"{location}.stride_bytes", 0, 0xFFFF
        )
        if target_value != "online_valid_length" and stride_bytes == 0:
            raise fail(
                f"{location}.stride_bytes",
                "must be a non-zero multiple of four bytes",
            )
        if stride_bytes & 0x3:
            raise fail(
                f"{location}.stride_bytes",
                "must be a multiple of four bytes",
            )
        wrap_log2 = parse_int(
            fields.get("wrap_log2", 0), f"{location}.wrap_log2", 0, 18
        )
        position_source = fields.get("position_source", "runtime")
        if position_source not in ("runtime", "loop_chunk"):
            raise fail(
                f"{location}.position_source", "use runtime or loop_chunk"
            )
        position_bias = parse_int(
            fields.get("position_bias", 0),
            f"{location}.position_bias",
            -(1 << 21),
            (1 << 21) - 1,
        )
        unknown = set(fields) - {
            "target", "stride_bytes", "wrap_log2", "position_bias",
            "position_source",
        }
        if unknown:
            field = sorted(unknown)[0]
            raise fail(f"{location}.{field}", "is not used by CONTEXT_PATCH")
        # The sequencer recognizes field 53 metadata by this marker.  The
        # low 24 bits are a versioned magic.  The signed 22-bit position bias
        # occupies the otherwise-unused
        # payload bits [47:40] and [79:66].  It lets one reusable graph
        # address a chunk relative to the current token without baking a
        # position table into the package.
        encoded_bias = position_bias & ((1 << 22) - 1)
        payload = pack_field(payload, 0xC025A7, 0, 24, f"{location}.magic")
        encoded_wrap = wrap_log2 | (0x80 if position_source == "loop_chunk" else 0)
        payload = pack_field(payload, encoded_wrap, 32, 8, f"{location}.wrap_log2")
        payload = pack_field(payload, encoded_bias & 0xFF, 40, 8,
                             f"{location}.position_bias")
        payload = pack_field(payload, stride_bytes, 48, 16, f"{location}.stride_bytes")
        payload = pack_field(payload, target_names[target_value], 64, 2,
                             f"{location}.target")
        payload = pack_field(payload, encoded_bias >> 8, 66, 14,
                             f"{location}.position_bias")
        return payload
    if opcode_name == "CONTEXT_LOOP_BEGIN":
        body_commands = parse_int(
            fields.get("body_commands"), f"{location}.body_commands", 1, 0xFFFF
        )
        chunk_log2 = parse_int(
            fields.get("chunk_log2"), f"{location}.chunk_log2", 1, 18
        )
        unknown = set(fields) - {"body_commands", "chunk_log2"}
        if unknown:
            field = sorted(unknown)[0]
            raise fail(f"{location}.{field}", "is not used by CONTEXT_LOOP_BEGIN")
        payload = pack_field(payload, 0xC025B0, 0, 24, f"{location}.magic")
        payload = pack_field(payload, chunk_log2, 32, 8, f"{location}.chunk_log2")
        return pack_field(
            payload, body_commands, 48, 16, f"{location}.body_commands"
        )
    if opcode_name == "CONTEXT_LOOP_END":
        if fields:
            field = sorted(fields)[0]
            raise fail(f"{location}.{field}", "is not used by CONTEXT_LOOP_END")
        return pack_field(payload, 0xC025B0, 0, 24, f"{location}.magic")
    if opcode_name in ("SET_WEIGHT_WINDOW", "SET_KV_WINDOW"):
        field_name = (
            "weight_window"
            if opcode_name == "SET_WEIGHT_WINDOW"
            else "kv_window"
        )
        max_window = 0xF if opcode_name == "SET_WEIGHT_WINDOW" else 0xFF
        window = parse_int(
            fields.get(field_name, 0),
            f"{location}.{field_name}", 0, max_window,
        )
        unknown = set(fields) - {field_name}
        if unknown:
            field = sorted(unknown)[0]
            raise fail(f"{location}.{field}", f"is not used by {opcode_name}")
        return pack_field(
            payload, window, 76 if opcode_name == "SET_WEIGHT_WINDOW" else 72,
            4 if opcode_name == "SET_WEIGHT_WINDOW" else 8,
            f"{location}.{field_name}",
        )
    engine_mask = parse_int(
        fields.get("engine_mask", 0), f"{location}.engine_mask", 0, 0xF
    )
    join_mode = parse_int(
        fields.get("join_mode", 0), f"{location}.join_mode", 0, 1
    )
    if opcode_name != "GLOBAL_FENCE" and engine_mask != 0:
        raise fail(f"{location}.engine_mask", "is only used by GLOBAL_FENCE")
    if opcode_name == "GLOBAL_FENCE" and engine_mask == 0:
        raise fail(f"{location}.engine_mask", "must select at least one engine")
    if opcode_name != "EVENT_JOIN" and join_mode != 0:
        raise fail(f"{location}.join_mode", "is only used by EVENT_JOIN")
    payload = pack_field(payload, engine_mask, 76, 4, f"{location}.engine_mask")
    payload = pack_field(payload, join_mode, 75, 1, f"{location}.join_mode")
    return payload


def encode_dma_payload(
    opcode_name: str,
    common: Mapping[str, Any],
    fields: Mapping[str, Any],
    tensors: Mapping[str, Mapping[str, Any]],
    target: Mapping[str, Any],
    location: str,
) -> tuple[int, int]:
    source = resolve_tensor(common.get("src0"), tensors, f"{location}.src0")
    destination = resolve_tensor(common.get("dst"), tensors, f"{location}.dst")
    source_dtype = tensor_dtype(
        source, common.get("src0_dtype", common.get("dtype", "int8")),
        f"{location}.src0",
    )
    destination_dtype = tensor_dtype(
        destination,
        common.get("dst_dtype", source_dtype),
        f"{location}.dst",
    )
    if (source_dtype == "int4" or destination_dtype == "int4") and \
            opcode_name not in ("GATHER_ND", "SCATTER_ND"):
        raise fail(
            location,
            "DMA has no packed-element mode; copy packed INT4 storage through INT8 byte views",
        )
    payload = 0
    if opcode_name == "FILL":
        destination_ref = encode_aref(destination, target, f"{location}.dst")
        shape = list_value(fields.get("shape", []), f"{location}.shape")
        count = parse_int(
            fields.get("count", positive_product(shape, f"{location}.shape")),
            f"{location}.count",
            1,
            (1 << 20) - 1,
        )
        raw_fill = fields.get("fill_value", 0)
        if isinstance(raw_fill, int) and not isinstance(raw_fill, bool) and raw_fill < 0:
            fill = parse_signed(raw_fill, f"{location}.fill_value", 32) & 0xFFFFFFFF
        else:
            fill = parse_int(raw_fill, f"{location}.fill_value", 0, 0xFFFFFFFF)
        payload = pack_field(payload, destination_ref, 52, 28, f"{location}.dst")
        payload = pack_field(payload, count, 32, 20, f"{location}.count")
        payload = pack_field(payload, fill, 0, 32, f"{location}.fill_value")
        return payload, DTYPE_CODES[destination_dtype]

    if opcode_name in ("GATHER_ND", "SCATTER_ND"):
        index_value = common.get("aux0")
        if index_value is None:
            index_value = common.get("src1")
        index = resolve_tensor(index_value, tensors, f"{location}.index")
        if not source:
            raise fail(f"{location}.src0", "tensor reference is required")
        if not index:
            raise fail(f"{location}.index", "tensor reference is required")
        if not destination:
            raise fail(f"{location}.dst", "tensor reference is required")
        gather = opcode_name == "GATHER_ND"
        expected_source_space = "ddr" if gather else "l1"
        expected_destination_space = "l1" if gather else "ddr"
        if str(source.get("space", "l1")).lower() != expected_source_space:
            raise fail(
                f"{location}.src0.space",
                f"{opcode_name} source must use {expected_source_space}",
            )
        if str(destination.get("space", "l1")).lower() != expected_destination_space:
            raise fail(
                f"{location}.dst.space",
                f"{opcode_name} destination must use {expected_destination_space}",
            )
        if tensor_dtype(index, "int32", f"{location}.index") != "int32":
            raise fail(f"{location}.index.dtype", "GATHER_ND index must be int32")
        if destination_dtype != source_dtype:
            raise fail(
                f"{location}.dst.dtype",
                f"{opcode_name} source and destination dtypes must match",
            )
        address_ref = encode_aref(
            source if gather else destination,
            target,
            f"{location}.{'src0' if gather else 'dst'}",
        )
        index_ref = encode_lref(index, 4, 16, f"{location}.index")
        local_ref = encode_lref(
            destination if gather else source,
            4,
            16,
            f"{location}.{'dst' if gather else 'src0'}",
        )
        block_count = parse_int(
            fields.get("block_count"),
            f"{location}.block_count",
            1,
            256,
        )
        block_bytes = parse_int(
            fields.get("block_bytes"),
            f"{location}.block_bytes",
            1,
            4096,
        )
        payload = pack_field(
            payload,
            address_ref,
            52,
            28,
            f"{location}.{'src0' if gather else 'dst'}",
        )
        payload = pack_field(
            payload, index_ref, 36, 16, f"{location}.index"
        )
        payload = pack_field(
            payload,
            local_ref,
            20,
            16,
            f"{location}.{'dst' if gather else 'src0'}",
        )
        payload = pack_field(
            payload,
            block_count - 1,
            12,
            8,
            f"{location}.block_count",
        )
        payload = pack_field(
            payload,
            block_bytes - 1,
            0,
            12,
            f"{location}.block_bytes",
        )
        return payload, DTYPE_CODES[source_dtype]

    source_ref = encode_aref(source, target, f"{location}.src0")
    destination_ref = encode_aref(destination, target, f"{location}.dst")
    payload = pack_field(payload, source_ref, 52, 28, f"{location}.src0")
    payload = pack_field(payload, destination_ref, 24, 28, f"{location}.dst")

    if opcode_name in ("COPY_1D", "COPY_ND"):
        shape = list_value(fields.get("shape", []), f"{location}.shape")
        count = parse_int(
            fields.get("count", positive_product(shape, f"{location}.shape")),
            f"{location}.count",
            1,
            (1 << 20) - 1,
        )
        if opcode_name == "COPY_ND":
            rank = parse_int(
                fields.get("rank", len(shape)), f"{location}.rank", 1, 5
            )
            if rank != len(shape):
                raise fail(f"{location}.rank", "must equal the shape rank")
            for key, value_dtype in (
                ("src_stride_bytes", source_dtype),
                ("dst_stride_bytes", destination_dtype),
            ):
                strides = list_value(fields.get(key, []), f"{location}.{key}")
                if strides and len(strides) != rank:
                    raise fail(
                        f"{location}.{key}", "must have one entry per dimension"
                    )
                if strides:
                    expected = [0] * rank
                    row_bytes = (
                        parse_int(shape[-1], f"{location}.shape[-1]", 1)
                        * DTYPE_BITS[value_dtype]
                        + 7
                    ) // 8
                    multiplier = 1
                    for axis in range(rank - 2, -1, -1):
                        expected[axis] = multiplier * row_bytes
                        multiplier *= parse_int(
                            shape[axis], f"{location}.shape[{axis}]", 1
                        )
                    parsed = [
                        parse_int(
                            item, f"{location}.{key}[{axis}]", 0, 0xFFFFFFFF
                        )
                        for axis, item in enumerate(strides)
                    ]
                    if parsed != expected:
                        raise fail(
                            f"{location}.{key}",
                            "The COPY_ND instruction accepts contiguous tensors only; "
                            "split strided rows into COPY_1D operations",
                        )
        payload = pack_field(payload, count, 4, 20, f"{location}.count")
        payload = pack_field(
            payload, DTYPE_CODES[destination_dtype], 2, 2, f"{location}.dst_dtype"
        )
        for removed_field in ("src_nibble", "dst_nibble"):
            if removed_field in fields:
                raise fail(
                    f"{location}.{removed_field}",
                    "is not supported",
                )
        payload = pack_field(payload, 0, 1, 1, f"{location}.reserved_bit_1")
        payload = pack_field(payload, 0, 0, 1, f"{location}.reserved_bit_0")
    elif opcode_name == "TRANSPOSE_2D":
        shape = list_value(fields.get("shape"), f"{location}.shape")
        if len(shape) != 2:
            raise fail(f"{location}.shape", "must contain rows and columns")
        rows = parse_int(shape[0], f"{location}.shape[0]", 1, 0xFF)
        columns = parse_int(shape[1], f"{location}.shape[1]", 1, 0xFF)
        if destination_dtype != source_dtype:
            raise fail(f"{location}.dst_dtype", "transpose requires equal dtypes")
        payload = pack_field(payload, rows, 16, 8, f"{location}.rows")
        payload = pack_field(payload, columns, 8, 8, f"{location}.columns")
        payload = pack_field(
            payload, DTYPE_CODES[destination_dtype], 6, 2, f"{location}.dst_dtype"
        )
        # TRANSPOSE_2D normally assumes packed source rows.  Optional source
        # row stride is encoded in 16-byte units; zero preserves the legacy
        # contiguous-row ABI.  This lets a transpose consume strided L1 data
        # directly, without an intermediate PACK command.
        source_row_bytes = columns * (DTYPE_BITS[source_dtype] // 8)
        source_stride = fields.get("src_stride_bytes", 0)
        if source_stride is None:
            source_stride = 0
        if isinstance(source_stride, list):
            if len(source_stride) != 2 or source_stride[1] != 0:
                raise fail(
                    f"{location}.src_stride_bytes",
                    "rank-2 stride must be [row_bytes, 0]",
                )
            source_stride = parse_int(
                source_stride[0],
                f"{location}.src_stride_bytes[0]",
                0,
                0xFFFFFFFF,
            )
            # A row stride equal to the packed row width is the legacy
            # contiguous layout and is encoded as zero in TRANSPOSE_2D.
            if source_stride == source_row_bytes:
                source_stride = 0
        src_stride_bytes = parse_int(
            source_stride,
            f"{location}.src_stride_bytes",
            0,
            63 * 16,
        )
        destination_stride = fields.get("dst_stride_bytes")
        if destination_stride is not None:
            destination_row_bytes = rows * (DTYPE_BITS[destination_dtype] // 8)
            if isinstance(destination_stride, list):
                if len(destination_stride) != 2 or destination_stride[1] != 0:
                    raise fail(
                        f"{location}.dst_stride_bytes",
                        "rank-2 stride must be [row_bytes, 0]",
                    )
                destination_stride = destination_stride[0]
            if parse_int(
                destination_stride,
                f"{location}.dst_stride_bytes",
                0,
                0xFFFFFFFF,
            ) != destination_row_bytes:
                raise fail(
                    f"{location}.dst_stride_bytes",
                    "TRANSPOSE_2D writes contiguous transposed rows only",
                )
        if src_stride_bytes != 0:
            if src_stride_bytes % 16:
                raise fail(
                    f"{location}.src_stride_bytes",
                    "must be zero or a multiple of 16 bytes",
                )
            if src_stride_bytes < source_row_bytes:
                raise fail(
                    f"{location}.src_stride_bytes",
                    "must be at least the source row byte width",
                )
            payload = pack_field(
                payload, src_stride_bytes // 16, 0, 6,
                f"{location}.src_stride_bytes",
            )
        for removed_field in ("src_nibble", "dst_nibble"):
            if removed_field in fields:
                raise fail(
                    f"{location}.{removed_field}",
                    "is not supported",
                )
    elif opcode_name in ("PACK", "SPLIT"):
        segment_count = parse_int(
            fields.get("segment_count"),
            f"{location}.segment_count",
            1,
            64,
        )
        dtype_bytes = DTYPE_BITS[source_dtype] // 8
        segment_bytes = parse_int(
            fields.get("segment_bytes"),
            f"{location}.segment_bytes",
            dtype_bytes,
            64 * dtype_bytes,
        )
        if segment_bytes % dtype_bytes:
            raise fail(
                f"{location}.segment_bytes",
                f"must be a multiple of the {dtype_bytes}-byte dtype",
            )
        segment_stride = parse_int(
            fields.get("segment_stride"),
            f"{location}.segment_stride",
            1,
            4096,
        )
        segment_values = {
            "segment_count": segment_count,
            "segment_bytes": segment_bytes,
            "segment_stride": segment_stride,
        }
        for value, lsb, width, name in (
            (segment_count - 1, 18, 6, "segment_count"),
            (
                segment_bytes // dtype_bytes - 1,
                12,
                6,
                "segment_bytes",
            ),
            (segment_stride - 1, 0, 12, "segment_stride"),
        ):
            payload = pack_field(
                payload, value, lsb, width, f"{location}.{name}"
            )
        if segment_values["segment_stride"] < segment_values["segment_bytes"]:
            raise fail(
                f"{location}.segment_stride",
                "must be at least segment_bytes",
            )
        if destination_dtype != source_dtype:
            raise fail(f"{location}.dst_dtype", "PACK/SPLIT requires equal dtypes")
    return payload, DTYPE_CODES[source_dtype]


def requant_shift(
    fields: Mapping[str, Any],
    common: Mapping[str, Any],
    location: str,
) -> int:
    value = fields.get("requant_shift", fields.get("output_shift"))
    if value is None:
        aux = common.get("aux1")
        if isinstance(aux, str) and aux.startswith("__requant_shift_"):
            try:
                value = int(aux.rsplit("_", 1)[1])
            except ValueError:
                value = None
    if value is None:
        value = 0
    return parse_int(value, f"{location}.requant_shift", 0, 31)


def reject_true(fields: Mapping[str, Any], names: Sequence[str], location: str) -> None:
    for name in names:
        value = fields.get(name, False)
        if not isinstance(value, bool):
            raise fail(f"{location}.{name}", "must be true or false")
        if value:
            raise fail(f"{location}.{name}", "is not encoded by this opcode")


def encode_mqr4_descriptor(
    common: Mapping[str, Any],
    fields: Mapping[str, Any],
    tensors: Mapping[str, Mapping[str, Any]],
    location: str,
) -> tuple[int, int, bytes, int]:
    version = parse_int(
        fields.get("descriptor_version", 1),
        f"{location}.descriptor_version", 1, 4,
    )
    roles = {
        "source": resolve_tensor(common.get("src0"), tensors, f"{location}.src0"),
        "weights": resolve_tensor(common.get("src1"), tensors, f"{location}.src1"),
        "profile": resolve_tensor(common.get("src2"), tensors, f"{location}.src2"),
        "output": resolve_tensor(common.get("dst"), tensors, f"{location}.dst"),
        "activation_codes": resolve_tensor(common.get("aux0"), tensors, f"{location}.aux0"),
        "wide_accumulators": resolve_tensor(common.get("aux1"), tensors, f"{location}.aux1"),
        "common_shifts": resolve_tensor(fields.get("common_shifts"), tensors, f"{location}.common_shifts"),
        "bias": resolve_tensor(fields.get("bias"), tensors, f"{location}.bias"),
        "output_scale": resolve_tensor(fields.get("output_scale"), tensors, f"{location}.output_scale"),
    }
    if version >= 2:
        roles["state"] = resolve_tensor(
            fields.get("state"), tensors, f"{location}.state"
        )
        roles["summaries"] = resolve_tensor(
            fields.get("summaries"), tensors, f"{location}.summaries"
        )
    for role, tensor in roles.items():
        if not tensor and role != "bias":
            raise fail(f"{location}.{role}", "tensor reference is required")
        if tensor and "region_bytes" not in tensor:
            raise fail(f"{location}.{role}.region_bytes", "is required")
    expected_dtype = {
        "source": "int32", "weights": "int4", "profile": "int4",
        "output": "int16", "activation_codes": "int8",
        "wide_accumulators": "int32", "common_shifts": "int8",
        "bias": "int32", "output_scale": "int32",
        "state": "int8", "summaries": "int32",
    }
    for role, tensor in roles.items():
        dtype = expected_dtype[role]
        if tensor and tensor_dtype(tensor, dtype, f"{location}.{role}") != dtype:
            raise fail(f"{location}.{role}.dtype", f"must use {dtype}")
    if str(roles["source"].get("space", "l1")).lower() != "l1" or \
            str(roles["activation_codes"].get("space", "l1")).lower() != "l1":
        raise fail(location, "source and activation_codes must reside in the 2 MiB L1")
    n = parse_int(fields.get("n"), f"{location}.n", 1, 1 << 20)
    k = parse_int(fields.get("k"), f"{location}.k", 256, 4864)
    rows = parse_int(fields.get("rows", 1), f"{location}.rows", 1, 4)
    if (version == 4 and rows < 2) or (version != 4 and rows != 1):
        raise fail(f"{location}.rows", "batch v4 requires 2..4 rows; v1-v3 require one")
    if k % 128:
        raise fail(f"{location}.k", "must be divisible by group size 128")
    base = parse_int(fields.get("tile_column_base", 0), f"{location}.tile_column_base", 0, n - 1)
    columns = parse_int(fields.get("tile_columns", n), f"{location}.tile_columns", 1, n)
    raw_phase = fields.get("phase", 0)
    phase_names = {"prep": 0, "accum": 1, "reduce": 2, "final": 3, "full": 0}
    if isinstance(raw_phase, str):
        try:
            phase = phase_names[raw_phase.lower()]
        except KeyError as exc:
            raise fail(f"{location}.phase", "use PREP, ACCUM, REDUCE or FINAL") from exc
    else:
        phase = parse_int(raw_phase, f"{location}.phase", 0, 3 if version >= 2 else 0)
    if version == 1:
        if base != 0 or columns != n or phase != 0:
            raise fail(location, "descriptor v1 supports only FULL phase with the complete output row")
        first = False
        last = False
        total_tiles = 0
    else:
        if phase == 0:
            raise fail(
                f"{location}.phase",
                "descriptor v2 rejects PREP; use Complex DYNAMIC_A8 before Matrix ACCUM",
            )
        if roles["bias"]:
            raise fail(
                f"{location}.bias",
                "descriptor v2 forbids bias; schedule a Complex add after FINAL",
            )
        if columns > 16 or columns > n - base:
            raise fail(location, "descriptor v2 tile must contain 1..16 columns within N")
        if base % 16:
            raise fail(
                f"{location}.tile_column_base",
                "descriptor v2 tile base must be a multiple of 16",
            )
        if any(str(tensor.get("space", "l1")).lower() != "l1"
               for tensor in roles.values() if tensor):
            raise fail(location, "descriptor v2 requires every Matrix operand in the 2 MiB L1")
        for role, tensor in roles.items():
            if not tensor:
                continue
            address = tensor_addr(tensor, f"{location}.{role}")
            size = parse_int(
                tensor["region_bytes"], f"{location}.{role}.region_bytes",
                1, 1 << 21,
            )
            if address == 0 or address + size > (1 << 21):
                raise fail(
                    f"{location}.{role}.addr",
                    "operand region must fit in the 2 MiB L1",
                )
        first = fields.get("first_tile", False)
        last = fields.get("last_tile", False)
        if not isinstance(first, bool) or not isinstance(last, bool):
            raise fail(location, "first_tile and last_tile must be true or false")
        total_tiles = parse_int(
            fields.get("total_tiles"), f"{location}.total_tiles", 1, (1 << 21)
        )
        if total_tiles != (n + 15) // 16:
            raise fail(f"{location}.total_tiles", "must equal ceil(N/16)")
        state_bytes = parse_int(
            roles["state"]["region_bytes"], f"{location}.state.region_bytes", 64, 0xFFFFFFFF
        )
        summary_bytes = parse_int(
            roles["summaries"]["region_bytes"],
            f"{location}.summaries.region_bytes", total_tiles * 32, 0xFFFFFFFF,
        )
        if state_bytes < 64 or summary_bytes < total_tiles * 32:
            raise fail(location, "v2 requires a 64-byte state and one 32-byte summary per tile")
        if version == 4:
            def align8(value: int) -> int:
                return (value + 7) & ~7
            batch_minimums = {
                "source": align8(k * 4) * rows,
                "activation_codes": align8(k) * rows,
                "common_shifts": align8(n) * (rows - 1) + columns,
                "wide_accumulators": n * 8 * (rows - 1) + columns * 8,
                "state": 64 * rows,
                "summaries": total_tiles * 32 * rows,
                "output_scale": 4 * rows,
            }
            if phase == 3:
                batch_minimums["output"] = align8(n * 2) * (rows - 1) + columns * 2
            for role, minimum in batch_minimums.items():
                actual = parse_int(
                    roles[role]["region_bytes"],
                    f"{location}.{role}.region_bytes", 1, 1 << 21,
                )
                if actual < minimum:
                    raise fail(
                        f"{location}.{role}.region_bytes",
                        f"batch v4 needs at least {minimum} bytes for {rows} rows",
                    )
        if version >= 2:
            groups = k // 128
            profile_entry_bytes = parse_int(
                fields.get("profile_entry_bytes", 8),
                f"{location}.profile_entry_bytes", 4, 8,
            )
            if profile_entry_bytes not in (4, 8):
                raise fail(
                    f"{location}.profile_entry_bytes",
                    "must be 4 (compact v3) or 8 (legacy v2)",
                )
            if phase == 1:
                profile_group_bytes = columns * profile_entry_bytes
                if profile_entry_bytes == 4:
                    profile_group_bytes = ((columns + 1) // 2) * 8
                minimums = {
                    "weights": groups * 1024,
                    "profile": 64 + groups * profile_group_bytes,
                    "activation_codes": k,
                    "wide_accumulators": columns * (8 if version in (3, 4) else 16),
                    "common_shifts": columns,
                }
            elif phase == 2:
                minimums = {"output_scale": 4}
            else:
                minimums = {
                    "output": columns * 2,
                    "wide_accumulators": columns * (8 if version in (3, 4) else 16),
                    "common_shifts": columns,
                }
        for role, minimum in minimums.items():
            actual = parse_int(
                roles[role]["region_bytes"],
                f"{location}.{role}.region_bytes", 1, 1 << 21,
            )
            if actual < minimum:
                raise fail(
                    f"{location}.{role}.region_bytes",
                    f"must be at least {minimum} bytes for this v2 phase",
                )
    descriptor_addr = parse_int(
        fields.get("descriptor_addr"), f"{location}.descriptor_addr", 0, AXI_ADDR_LIMIT - 256
    )
    if descriptor_addr % 64:
        raise fail(f"{location}.descriptor_addr", "must be 64-byte aligned")
    descriptor = bytearray(256)
    descriptor[0:4] = bytes((version, ENGINE_CODES["matrix"], 0, 1))
    ordered = ("source", "weights", "profile", "output", "activation_codes", "wide_accumulators")
    flags = sum(
        (1 << index)
        for index, role in enumerate(ordered)
        if str(roles[role].get("space", "l1")).lower() == "ddr"
    )
    struct.pack_into("<I", descriptor, 0x04, flags)
    for offset, role in zip((0x08, 0x10, 0x18, 0x20, 0x28, 0x30), ordered):
        struct.pack_into("<Q", descriptor, offset, tensor_addr(roles[role], f"{location}.{role}"))
    struct.pack_into("<I", descriptor, 0x38, 0x10C2)
    struct.pack_into("<I", descriptor, 0x3C, parse_int(fields.get("user_tag", 0), f"{location}.user_tag", 0, 0xFFFFFFFF))
    struct.pack_into("<III", descriptor, 0x40, rows, n, k)
    struct.pack_into("<III", descriptor, 0x50, base, columns, phase)
    if version >= 2:
        struct.pack_into("<I", descriptor, 0x5C, int(first) | (int(last) << 1))
    for offset, role in zip((0x60, 0x68, 0x70, 0x78, 0x80, 0x88), ordered):
        struct.pack_into("<Q", descriptor, offset, parse_int(roles[role]["region_bytes"], f"{location}.{role}.region_bytes", 1, (1 << 48) - 1))
    extras = ("common_shifts", "bias", "output_scale")
    for offset, role in zip((0x90, 0x98, 0xA0), extras):
        struct.pack_into("<Q", descriptor, offset, tensor_addr(roles[role], f"{location}.{role}"))
    for offset, role in zip((0xA8, 0xAC, 0xB0), extras):
        size = 0 if not roles[role] else parse_int(roles[role]["region_bytes"], f"{location}.{role}.region_bytes", 1, 0xFFFFFFFF)
        struct.pack_into("<I", descriptor, offset, size)
    extra_spaces = sum(
        (1 << index)
        for index, role in enumerate(extras)
        if roles[role] and str(roles[role].get("space", "l1")).lower() == "ddr"
    )
    struct.pack_into("<I", descriptor, 0xB4, extra_spaces)
    if version >= 2:
        struct.pack_into("<Q", descriptor, 0xB8, tensor_addr(roles["state"], f"{location}.state"))
        struct.pack_into("<II", descriptor, 0xC0,
                         parse_int(roles["state"]["region_bytes"], f"{location}.state.region_bytes", 64, 0xFFFFFFFF),
                         total_tiles)
        struct.pack_into("<Q", descriptor, 0xC8, tensor_addr(roles["summaries"], f"{location}.summaries"))
        struct.pack_into("<II", descriptor, 0xD0,
                         parse_int(roles["summaries"]["region_bytes"], f"{location}.summaries.region_bytes", total_tiles * 32, 0xFFFFFFFF),
                         32)
    return descriptor_addr, DTYPE_CODES["int32"], bytes(descriptor), descriptor_addr


def encode_mqr4_continue_payload(
    common: Mapping[str, Any],
    fields: Mapping[str, Any],
    tensors: Mapping[str, Mapping[str, Any]],
    location: str,
    *,
    inline_first: bool = False,
) -> tuple[int, int]:
    """Encode four tile-local L1 addresses for a cached MQR4 template.

    ``inline_first`` is the phase-selecting tile-0 form.  It reuses the
    descriptor loaded by the preceding ACCUM tile and therefore needs no
    second descriptor fetch; the phase is carried by cmd128 timeout_class.
    """

    roles = {
        "weights": resolve_tensor(common.get("src1"), tensors, f"{location}.src1"),
        "profile": resolve_tensor(common.get("src2"), tensors, f"{location}.src2"),
        "wide_accumulators": resolve_tensor(
            common.get("aux1"), tensors, f"{location}.aux1"
        ),
        "output": resolve_tensor(common.get("dst"), tensors, f"{location}.dst"),
    }
    for role, tensor in roles.items():
        if not tensor:
            raise fail(f"{location}.{role}", "tensor reference is required")
        if str(tensor.get("space", "l1")).lower() != "l1":
            raise fail(f"{location}.{role}", "must reside in the 1 MiB L1")
        address = tensor_addr(tensor, f"{location}.{role}")
        region_bytes = parse_int(
            tensor.get("region_bytes"),
            f"{location}.{role}.region_bytes", 1, 1 << 20,
        )
        if address == 0 or address >= (1 << 20) or address + region_bytes > (1 << 20):
            raise fail(
                f"{location}.{role}.addr",
                "operand region must fit in the 1 MiB L1",
            )

    version = parse_int(
        fields.get("descriptor_version", 3),
        f"{location}.descriptor_version", 2, 3,
    )
    phase = fields.get("phase")
    allowed_phases = ("accum", "reduce", "final") if inline_first else ("accum", "final")
    if not isinstance(phase, str) or phase.lower() not in allowed_phases:
        expected = "ACCUM, REDUCE or FINAL" if inline_first else "ACCUM or FINAL"
        raise fail(f"{location}.phase", f"continuation requires {expected}")
    base = parse_int(
        fields.get("tile_column_base"),
        f"{location}.tile_column_base", 0 if inline_first else 16,
        (1 << 20) - 1,
    )
    columns = parse_int(
        fields.get("tile_columns"), f"{location}.tile_columns", 1, 16,
    )
    n = parse_int(fields.get("n"), f"{location}.n", base + columns, 1 << 20)
    if base % 16 or columns != min(16, n - base):
        raise fail(location, "continuation tile must be canonical for N")
    if inline_first and base != 0:
        raise fail(f"{location}.tile_column_base", "MQR4_INLINE must address tile zero")
    if version not in (2, 3):
        raise fail(f"{location}.descriptor_version", "must be 2 or 3")

    payload = 0
    for role, lsb in (
        ("weights", 0),
        ("profile", 20),
        ("wide_accumulators", 40),
        ("output", 60),
    ):
        payload = pack_field(
            payload,
            tensor_addr(roles[role], f"{location}.{role}"),
            lsb,
            20,
            f"{location}.{role}",
        )
    return payload, DTYPE_CODES["int32"]

def encode_matrix_payload(
    opcode_name: str,
    common: Mapping[str, Any],
    fields: Mapping[str, Any],
    tensors: Mapping[str, Mapping[str, Any]],
    location: str,
) -> tuple[int, int]:
    a = resolve_tensor(common.get("src0"), tensors, f"{location}.src0")
    b = resolve_tensor(common.get("src1"), tensors, f"{location}.src1")
    c = resolve_tensor(common.get("dst"), tensors, f"{location}.dst")
    bias = resolve_tensor(common.get("aux0"), tensors, f"{location}.aux0")
    zero_accumulator = opcode_name in ("GEMM_ZERO", "GEMM_ZERO_LOCAL")
    if not c:
        raise fail(f"{location}.dst", "tensor reference is required")
    if zero_accumulator:
        if a:
            raise fail(
                f"{location}.src0",
                f"{opcode_name} requires A reference 0",
            )
        if b:
            raise fail(
                f"{location}.src1",
                f"{opcode_name} requires B reference 0",
            )
        if bias:
            raise fail(
                f"{location}.aux0",
                f"{opcode_name} requires bias reference 0",
            )
    elif not a or not b:
        raise fail(f"{location}", "matrix A and B tensor references are required")
    a_dtype = tensor_dtype(
        a, common.get("src0_dtype", common.get("dtype", "int8")), f"{location}.src0"
    )
    b_dtype = tensor_dtype(b, common.get("src1_dtype", a_dtype), f"{location}.src1")
    c_dtype = tensor_dtype(c, common.get("dst_dtype", a_dtype), f"{location}.dst")
    if a_dtype not in ("int8", "int16"):
        raise fail(
            f"{location}.src0.dtype",
            "matrix input A must use int8 or int16; INT4 weights remain supported",
        )
    direct_w4a8 = (
        opcode_name == "DIRECT_GEMM"
        and a_dtype == "int8"
        and b_dtype == "int4"
    )
    if "b_q6" in fields and opcode_name != "DIRECT_GEMM":
        raise fail(f"{location}.b_q6", "is not supported")
    b_q6 = fields.get("b_q6", False)
    if not isinstance(b_q6, bool):
        raise fail(f"{location}.b_q6", "must be true or false")
    direct_w6a8 = (
        opcode_name == "DIRECT_GEMM"
        and a_dtype == "int8"
        and b_dtype == "int8"
        and b_q6
    )
    if b_q6 and not direct_w6a8:
        raise fail(
            f"{location}.b_q6",
            "requires DIRECT_GEMM with INT8 activation and byte-contained Q6 weight",
        )
    if b_dtype != a_dtype and not direct_w4a8:
        raise fail(
            f"{location}.src1.dtype",
            "matrix inputs must use the same dtype, except DIRECT_GEMM W4A8",
        )
    if "b_int4" in fields and opcode_name != "DIRECT_GEMM":
        raise fail(f"{location}.b_int4", "is not supported")
    if "b_int4" in fields:
        b_int4 = fields["b_int4"]
        if not isinstance(b_int4, bool):
            raise fail(f"{location}.b_int4", "must be true or false")
        if b_int4 != direct_w4a8:
            raise fail(
                f"{location}.b_int4",
                "must agree with INT8 A and INT4 B tensor dtypes",
            )
    reserved_dtype_bit = 0
    if bias and tensor_dtype(bias, "int32", f"{location}.aux0") != "int32":
        raise fail(f"{location}.aux0.dtype", "matrix bias must be INT32")
    if "bias_enable" in fields:
        bias_enable = fields["bias_enable"]
        if not isinstance(bias_enable, bool):
            raise fail(f"{location}.bias_enable", "must be true or false")
        if bias_enable != bool(bias):
            raise fail(
                f"{location}.bias_enable",
                "must agree with the presence of common.aux0",
            )
    reject_true(
        fields,
        ("transpose_a", "transpose_b", "residual_enable", "relu_enable"),
        location,
    )
    a_ref = encode_lref(a, 6, 14, f"{location}.src0")
    b_ref = encode_lref(b, 6, 14, f"{location}.src1")
    c_ref = encode_lref(c, 6, 14, f"{location}.dst")
    payload = 0
    payload = pack_field(payload, a_ref, 66, 14, f"{location}.src0")
    payload = pack_field(payload, b_ref, 52, 14, f"{location}.src1")
    payload = pack_field(payload, c_ref, 38, 14, f"{location}.dst")
    if opcode_name == "DIRECT_GEMM":
        if bias:
            raise fail(f"{location}.aux0", "DIRECT_GEMM has no bias input")
        requant_profile = parse_int(
            fields.get("requant_profile", 0),
            f"{location}.requant_profile",
            0,
            1023,
        )
        if requant_profile == 0 and c_dtype != "int32":
            raise fail(
                f"{location}.dst.dtype",
                "DIRECT_GEMM without a requant profile requires int32 output",
            )
        if requant_profile != 0 and c_dtype not in ("int4", "int8", "int16", "int32"):
            raise fail(
                f"{location}.dst.dtype",
                "DIRECT_GEMM requant output must be int4/int8/int16/int32",
            )
        m = parse_int(fields.get("m"), f"{location}.m", 1, 16)
        n = parse_int(fields.get("n"), f"{location}.n", 1, 16)
        if direct_w4a8:
            maximum_k = 4864
        elif direct_w6a8:
            maximum_k = 2048
        else:
            maximum_k = 16384
        k = parse_int(fields.get("k"), f"{location}.k", 1, maximum_k)
        shift = requant_shift(fields, common, location)
        if shift != 0:
            raise fail(f"{location}.requant_shift", "DIRECT_GEMM requires shift 0")
        accumulate_c = fields.get("accumulate_c", False)
        if not isinstance(accumulate_c, bool):
            raise fail(
                f"{location}.accumulate_c",
                "must be true or false",
            )
        compact_a = fields.get("compact_a", False)
        if not isinstance(compact_a, bool):
            raise fail(
                f"{location}.compact_a",
                "must be true or false",
            )
        compact_c = fields.get("compact_c", False)
        if not isinstance(compact_c, bool):
            raise fail(
                f"{location}.compact_c",
                "must be true or false",
            )
        if compact_c and m != 1:
            raise fail(
                f"{location}.compact_c",
                "requires the M=1 Direct topology",
            )
        q4_block_partials = fields.get("q4_block_partials", False)
        if not isinstance(q4_block_partials, bool):
            raise fail(
                f"{location}.q4_block_partials",
                "must be true or false",
            )
        if q4_block_partials and (
            not direct_w4a8 or m != 1 or not compact_c or accumulate_c
        ):
            raise fail(
                f"{location}.q4_block_partials",
                "requires W4A8, M=1, compact_c=true, and accumulate_c=false",
            )
        compact_requant_profile = fields.get("compact_requant_profile", False)
        if not isinstance(compact_requant_profile, bool):
            raise fail(
                f"{location}.compact_requant_profile",
                "must be true or false",
            )
        if compact_requant_profile and (
            not direct_w4a8
            or requant_profile == 0
            or m != 1
            or not compact_c
        ):
            raise fail(
                f"{location}.compact_requant_profile",
                "requires W4A8 M=1 compact-C with a requant profile",
            )
        ultra_compact_requant_profile = fields.get(
            "ultra_compact_requant_profile", False
        )
        if not isinstance(ultra_compact_requant_profile, bool):
            raise fail(
                f"{location}.ultra_compact_requant_profile",
                "must be true or false",
            )
        encoded_ultra_compact = (
            compact_requant_profile and (requant_profile & 0x100) != 0
        )
        if ultra_compact_requant_profile != encoded_ultra_compact:
            raise fail(
                f"{location}.ultra_compact_requant_profile",
                "must agree with compact profile slot bit 8",
            )
        awq_grouped_requant = fields.get("awq_grouped_requant", False)
        if not isinstance(awq_grouped_requant, bool):
            raise fail(
                f"{location}.awq_grouped_requant",
                "must be true or false",
            )
        if awq_grouped_requant and (
            not direct_w4a8
            or m != 1
            or not compact_c
            or requant_profile == 0
            or q4_block_partials
            or k < 256
            or k > 4864
            or k % 128 != 0
            or requant_profile + ((k // 128) - 1) * (
                1 if ultra_compact_requant_profile
                else 2 if compact_requant_profile else 3
            ) > 1023
        ):
            raise fail(
                f"{location}.awq_grouped_requant",
                "requires W4A8 M=1 compact-C, 2..38 complete K=128 AWQ "
                "groups, and consecutive MQR1/MQR2/MQR3 profiles",
            )
        if direct_w6a8 and (
            m != 1 or not compact_c or accumulate_c or q4_block_partials
        ):
            raise fail(
                f"{location}.b_q6",
                "requires M=1, compact_c=true, accumulate_c=false, and "
                "q4_block_partials=false",
            )
        for value, lsb, width, name in (
            (m - 1, 32, 4, "m"),
            (n - 1, 26, 4, "n"),
            (k - 1, 12, 14, "k"),
        ):
            payload = pack_field(payload, value, lsb, width, f"{location}.{name}")
        payload = pack_field(
            payload,
            int(accumulate_c),
            0,
            1,
            f"{location}.accumulate_c",
        )
        payload = pack_field(
            payload,
            int(compact_a),
            1,
            1,
            f"{location}.compact_a",
        )
        payload = pack_field(
            payload,
            int(compact_c),
            2,
            1,
            f"{location}.compact_c",
        )
        payload = pack_field(
            payload,
            int(direct_w4a8),
            3,
            1,
            f"{location}.b_int4",
        )
        payload = pack_field(
            payload,
            int(q4_block_partials or awq_grouped_requant),
            4,
            1,
            f"{location}.q4_block_partials",
        )
        payload = pack_field(
            payload,
            int(direct_w6a8 or compact_requant_profile),
            5,
            1,
            f"{location}.b_q6_or_compact_requant",
        )
        payload = pack_field(
            payload,
            requant_profile & 63,
            6,
            6,
            f"{location}.requant_profile",
        )
        payload = pack_field(
            payload,
            (requant_profile >> 8) & 3,
            36,
            2,
            f"{location}.requant_profile[9:8]",
        )
        payload = pack_field(
            payload,
            (requant_profile >> 6) & 3,
            30,
            2,
            f"{location}.requant_profile[7:6]",
        )
    elif opcode_name == "BMM":
        if bias:
            raise fail(f"{location}.aux0", "BMM payload has no bias field")
        batch = parse_int(fields.get("batch_count", 1), f"{location}.batch_count", 1, 64)
        m = parse_int(fields.get("m"), f"{location}.m", 1, 64)
        n = parse_int(fields.get("n"), f"{location}.n", 1, 64)
        k = parse_int(fields.get("k"), f"{location}.k", 1, 64)
        shift = requant_shift(fields, common, location)
        if c_dtype == "int32" and shift != 0:
            raise fail(f"{location}.requant_shift", "INT32 output requires shift 0")
        for value, lsb, name in (
            (batch - 1, 32, "batch_count"),
            (m - 1, 26, "m"),
            (n - 1, 20, "n"),
            (k - 1, 14, "k"),
        ):
            payload = pack_field(payload, value, lsb, 6, f"{location}.{name}")
        payload = pack_field(
            payload,
            reserved_dtype_bit,
            13,
            1,
            f"{location}.reserved_dtype_bit",
        )
        payload = pack_field(
            payload, DTYPE_CODES[c_dtype], 11, 2, f"{location}.c_dtype"
        )
        payload = pack_field(payload, shift, 6, 5, f"{location}.requant_shift")
    else:
        m = parse_int(fields.get("m"), f"{location}.m", 1, 64)
        n = parse_int(fields.get("n"), f"{location}.n", 1, 64)
        k_default = 1 if zero_accumulator else None
        k = parse_int(fields.get("k", k_default), f"{location}.k", 1, 64)
        bias_ref = encode_lref(bias, 6, 12, f"{location}.aux0")
        if bias and bias_ref == 0:
            raise fail(
                f"{location}.aux0.addr",
                "bias reference 0 means no bias; place bias at a nonzero L1 address",
            )
        shift = requant_shift(fields, common, location)
        if c_dtype == "int32" and shift != 0:
            raise fail(f"{location}.requant_shift", "INT32 output requires shift 0")
        if zero_accumulator:
            if k != 1:
                raise fail(
                    f"{location}.k",
                    f"{opcode_name} requires encoded K field 0",
                )
            if shift != 0:
                raise fail(
                    f"{location}.requant_shift",
                    f"{opcode_name} requires requant_shift 0",
                )
        payload = pack_field(payload, bias_ref, 26, 12, f"{location}.aux0")
        for value, lsb, name in (
            (m - 1, 20, "m"),
            (n - 1, 14, "n"),
            (k - 1, 8, "k"),
        ):
            payload = pack_field(payload, value, lsb, 6, f"{location}.{name}")
        payload = pack_field(
            payload,
            reserved_dtype_bit,
            7,
            1,
            f"{location}.reserved_dtype_bit",
        )
        payload = pack_field(
            payload, DTYPE_CODES[c_dtype], 5, 2, f"{location}.c_dtype"
        )
        payload = pack_field(payload, shift, 0, 5, f"{location}.requant_shift")
    return payload, DTYPE_CODES[a_dtype]


def broadcast_value(fields: Mapping[str, Any], name: str, location: str) -> int:
    return enum_value(
        BROADCAST_CODES, fields.get(name, "none"), f"{location}.{name}"
    )


def encode_vector_payload(
    opcode_name: str,
    common: Mapping[str, Any],
    fields: Mapping[str, Any],
    tensors: Mapping[str, Mapping[str, Any]],
    location: str,
) -> tuple[int, int]:
    src0 = resolve_tensor(common.get("src0"), tensors, f"{location}.src0")
    src1 = resolve_tensor(common.get("src1"), tensors, f"{location}.src1")
    src2 = resolve_tensor(common.get("src2"), tensors, f"{location}.src2")
    dst = resolve_tensor(common.get("dst"), tensors, f"{location}.dst")
    dtype = tensor_dtype(
        src0, common.get("src0_dtype", common.get("dtype", "int8")), f"{location}.src0"
    )
    for tensor, name in ((src1, "src1"), (src2, "src2")):
        if tensor and tensor_dtype(tensor, dtype, f"{location}.{name}") != dtype:
            if not (opcode_name == "FMA" and name == "src2" and
                    tensor_dtype(tensor, dtype, f"{location}.{name}") == "int32"):
                raise fail(f"{location}.{name}.dtype", "does not match the opcode")
    if opcode_name in ("MUL", "FMA") and dtype not in ("int8", "int16"):
        raise fail(location, "shared Matrix PE multiplication supports INT8/INT16 operands")
    expected_dst = "int32" if opcode_name in ("MUL", "FMA") else (
        "int8" if opcode_name == "CMP" else dtype
    )
    if tensor_dtype(dst, expected_dst, f"{location}.dst") != expected_dst:
        raise fail(f"{location}.dst.dtype", f"must be {expected_dst}")
    rows = parse_int(fields.get("rows"), f"{location}.rows", 1, 32)
    length = parse_int(fields.get("length"), f"{location}.length", 1, 32)
    broadcasts = [
        broadcast_value(fields, name, location)
        for name in ("broadcast0", "broadcast1", "broadcast2")
    ]
    overflow_mode = 0
    if opcode_name == "ADD":
        if broadcasts[2] != BROADCAST_CODES["none"]:
            raise fail(
                f"{location}.broadcast2",
                "must be none because ADD uses bits [1:0] for overflow_mode",
            )
        saturate_enable = common.get("saturate_enable")
        if saturate_enable is not None and not isinstance(saturate_enable, bool):
            raise fail(f"{location}.saturate_enable", "must be a boolean")
        requested_mode = fields.get(
            "overflow_mode",
            "wrap" if saturate_enable is False else "saturate",
        )
        overflow_mode = enum_value(
            ADD_OVERFLOW_CODES,
            requested_mode,
            f"{location}.overflow_mode",
        )
        if saturate_enable is not None and (
            saturate_enable != (overflow_mode == ADD_OVERFLOW_CODES["saturate"])
        ):
            raise fail(
                location,
                "saturate_enable and overflow_mode select different ADD behavior",
            )
    if fields.get("src1_from_scalar0", False) or fields.get("src2_from_scalar1", False):
        raise fail(location, "scalar arithmetic must be lowered before inline assembly")
    src0_raw = encode_lref(src0, 4, 16, f"{location}.src0")
    src1_raw = encode_lref(src1, 4, 16, f"{location}.src1")
    src2_raw = encode_lref(src2, 4, 16, f"{location}.src2")
    if opcode_name == "RELU":
        if src1_raw or src2_raw:
            raise fail(location, "RELU only accepts src0 and dst")
    elif opcode_name == "CMP":
        mode = enum_value(
            COMPARE_CODES, fields.get("compare_mode", "eq"), f"{location}.compare_mode"
        )
        src2_raw = mode << 13
        broadcasts[2] = 0
    elif opcode_name == "SELECT":
        mask = resolve_tensor(
            common.get("aux0", common.get("src2")), tensors, f"{location}.mask"
        )
        src2_raw = encode_lref(mask, 4, 16, f"{location}.mask")
        broadcasts[2] = 0
    elif opcode_name == "CLAMP":
        src1_raw = parse_signed(
            fields.get("clamp_min", fields.get("scalar0")),
            f"{location}.clamp_min",
            16,
        ) & 0xFFFF
        src2_raw = parse_signed(
            fields.get("clamp_max", fields.get("scalar1")),
            f"{location}.clamp_max",
            16,
        ) & 0xFFFF
        broadcasts[2] = 0
    elif opcode_name == "FMA":
        if not src1 or not src2:
            raise fail(location, "FMA requires src1 and src2")
    else:
        if opcode_name != "RELU" and not src1:
            raise fail(f"{location}.src1", f"{opcode_name} requires src1")
        if opcode_name not in ("FMA",) and src2_raw:
            raise fail(f"{location}.src2", f"{opcode_name} has no src2 operand")
    payload = 0
    for value, lsb, width, name in (
        (src0_raw, 64, 16, "src0"),
        (src1_raw, 48, 16, "src1"),
        (src2_raw, 32, 16, "src2"),
        (encode_lref(dst, 4, 16, f"{location}.dst"), 16, 16, "dst"),
        (rows - 1, 11, 5, "rows"),
        (length - 1, 6, 5, "length"),
        (broadcasts[0], 4, 2, "broadcast0"),
        (broadcasts[1], 2, 2, "broadcast1"),
        (
            overflow_mode if opcode_name == "ADD" else broadcasts[2],
            0,
            2,
            "overflow_mode" if opcode_name == "ADD" else "broadcast2",
        ),
    ):
        payload = pack_field(payload, value, lsb, width, f"{location}.{name}")
    return payload, DTYPE_CODES[dtype]


def encode_dynamic_a8_descriptor(
    common: Mapping[str, Any],
    fields: Mapping[str, Any],
    tensors: Mapping[str, Mapping[str, Any]],
    location: str,
) -> tuple[int, int, bytes, int]:
    source = resolve_tensor(common.get("src0"), tensors, f"{location}.src0")
    state = resolve_tensor(common.get("src1"), tensors, f"{location}.src1")
    destination = resolve_tensor(common.get("dst"), tensors, f"{location}.dst")
    if not source or not state or not destination:
        raise fail(location, "DYNAMIC_A8 requires src0, src1 state, and dst")
    source_dtype = tensor_dtype(source, "int32", f"{location}.src0")
    if source_dtype not in ("int32", "int8"):
        raise fail(f"{location}.src0.dtype", "must use FP32-in-INT32 or INT8")
    for name, tensor, dtype in (
        ("src1", state, "int8"), ("dst", destination, "int8"),
    ):
        if tensor_dtype(tensor, dtype, f"{location}.{name}") != dtype:
            raise fail(f"{location}.{name}.dtype", f"must use {dtype}")
        if str(tensor.get("space", "l1")).lower() != "l1":
            raise fail(f"{location}.{name}.space", "must reside in the 2 MiB L1")
    length = parse_int(fields.get("length"), f"{location}.length", 1, 4864)
    rows = parse_int(fields.get("rows", 1), f"{location}.rows", 1, 1)
    del rows
    source_addr = tensor_addr(source, f"{location}.src0")
    state_addr = tensor_addr(state, f"{location}.src1")
    destination_addr = tensor_addr(destination, f"{location}.dst")
    source_bytes = parse_int(
        source.get("region_bytes"), f"{location}.src0.region_bytes",
        length * (1 if source_dtype == "int8" else 4), (1 << 21),
    )
    state_bytes = parse_int(
        state.get("region_bytes"), f"{location}.src1.region_bytes", 64, (1 << 21),
    )
    destination_bytes = parse_int(
        destination.get("region_bytes"), f"{location}.dst.region_bytes",
        length, (1 << 21),
    )
    source_span = length * (1 if source_dtype == "int8" else 4)
    if source_bytes < source_span or state_bytes < 64 or destination_bytes < length:
        raise fail(location, "DYNAMIC_A8 tensor regions are smaller than the row/state")
    if state_addr % 64:
        raise fail(f"{location}.src1.addr", "M4TS state must be 64-byte aligned")
    for name, address, size in (
        ("src0", source_addr, source_span),
        ("src1", state_addr, 64),
        ("dst", destination_addr, length),
    ):
        if address == 0 or address + size > (1 << 21):
            raise fail(f"{location}.{name}.addr", "operand must fit in the 2 MiB L1")
    descriptor_addr = parse_int(
        fields.get("descriptor_addr"), f"{location}.descriptor_addr",
        0, AXI_ADDR_LIMIT - 256,
    )
    if descriptor_addr % 64:
        raise fail(f"{location}.descriptor_addr", "must be 64-byte aligned")

    descriptor = bytearray(256)
    descriptor[0:4] = bytes((1, ENGINE_CODES["complex"], 0, 1))
    struct.pack_into("<QQQQQQ", descriptor, 0x08,
                     source_addr, state_addr, 0, destination_addr, 0, 0)
    numeric_cfg = 0x00011044 | DTYPE_CODES[source_dtype]
    struct.pack_into("<II", descriptor, 0x38, numeric_cfg,
                     parse_int(fields.get("user_tag", 0),
                               f"{location}.user_tag", 0, 0xFFFFFFFF))
    struct.pack_into("<IIII", descriptor, 0x40, 1, length, length, 24)
    struct.pack_into("<IIII", descriptor, 0x50,
                     (((length + 7) // 8) * 8 if source_dtype == "int8"
                      else ((length + 1) // 2) * 8), 64, 0,
                     ((length + 7) // 8) * 8)
    # Opcode 50 reuses the cmd128 payload as an external descriptor pointer.
    # The header dtype therefore identifies the pointer contract (INT32),
    # while the actual source dtype remains encoded in descriptor numeric_cfg.
    return descriptor_addr, DTYPE_CODES["int32"], bytes(descriptor), descriptor_addr


def encode_dynamic_a8_inline_payload(
    common: Mapping[str, Any],
    fields: Mapping[str, Any],
    tensors: Mapping[str, Mapping[str, Any]],
    location: str,
) -> tuple[int, int]:
    """Encode field-56 DYNAMIC_A8 without a 256-byte DDR descriptor.

    The command is static across tokens.  Only the M4TS state contents are
    updated by the runtime producer, so no command rewrite is required for a
    new token.  The header dtype is INT32 for the Complex descriptor contract;
    the source dtype is carried in payload[74:73].
    """
    source = resolve_tensor(common.get("src0"), tensors, f"{location}.src0")
    state = resolve_tensor(common.get("src1"), tensors, f"{location}.src1")
    destination = resolve_tensor(common.get("dst"), tensors, f"{location}.dst")
    if not source or not state or not destination:
        raise fail(location, "DYNAMIC_A8_INLINE requires src0, src1 state, and dst")
    source_dtype = tensor_dtype(source, "int32", f"{location}.src0")
    if source_dtype not in ("int32", "int8"):
        raise fail(f"{location}.src0.dtype", "must use FP32-in-INT32 or INT8")
    for name, tensor, dtype in (
        ("src1", state, "int8"), ("dst", destination, "int8"),
    ):
        if tensor_dtype(tensor, dtype, f"{location}.{name}") != dtype:
            raise fail(f"{location}.{name}.dtype", f"must use {dtype}")
        if str(tensor.get("space", "l1")).lower() != "l1":
            raise fail(f"{location}.{name}.space", "must reside in the 1 MiB L1")
    length = parse_int(fields.get("length"), f"{location}.length", 1, 4864)
    source_addr = tensor_addr(source, f"{location}.src0")
    state_addr = tensor_addr(state, f"{location}.src1")
    destination_addr = tensor_addr(destination, f"{location}.dst")
    source_span = length * (1 if source_dtype == "int8" else 4)
    regions = (
        ("src0", source, source_addr, source_span),
        ("src1", state, state_addr, 64),
        ("dst", destination, destination_addr, length),
    )
    for name, tensor, address, span in regions:
        region_bytes = parse_int(
            tensor.get("region_bytes"), f"{location}.{name}.region_bytes",
            span, 1 << 20,
        )
        if region_bytes < span:
            raise fail(f"{location}.{name}.region_bytes", "is smaller than the operand")
        if address == 0 or address + span > (1 << 20):
            raise fail(f"{location}.{name}.addr", "operand must fit in the 1 MiB L1")
    if state_addr % 64:
        raise fail(f"{location}.src1.addr", "M4TS state must be 64-byte aligned")
    payload = 0
    for value, lsb, width, name in (
        (source_addr, 0, 20, "src0.addr"),
        (state_addr, 20, 20, "src1.addr"),
        (destination_addr, 40, 20, "dst.addr"),
        (length, 60, 13, "length"),
        (DTYPE_CODES[source_dtype], 73, 2, "src0.dtype"),
    ):
        payload = pack_field(payload, value, lsb, width, f"{location}.{name}")
    return payload, DTYPE_CODES["int32"]


def encode_rms_a8_descriptor(
    common: Mapping[str, Any],
    fields: Mapping[str, Any],
    tensors: Mapping[str, Mapping[str, Any]],
    location: str,
) -> tuple[int, int, bytes, int]:
    """Encode fused symmetric INT16 RMSNorm and per-token Dynamic A8.

    The public cmd128 field is shared with DYNAMIC_A8.  Function 25 and the
    operand dtypes distinguish this producer: src0 is the residual row, src1
    is gamma, src2 is the M4TS state, aux0 is the QNorm parameter record, and
    dst is the packed A8 row consumed by Matrix ACCUM.
    """
    source = resolve_tensor(common.get("src0"), tensors, f"{location}.src0")
    gamma = resolve_tensor(common.get("src1"), tensors, f"{location}.src1")
    state = resolve_tensor(common.get("src2"), tensors, f"{location}.src2")
    destination = resolve_tensor(common.get("dst"), tensors, f"{location}.dst")
    qparams = resolve_tensor(
        common.get("quant_params"), tensors, f"{location}.quant_params"
    )
    if not source or not gamma or not state or not destination or not qparams:
        raise fail(
            location,
            "RMS_A8 requires src0 residual, src1 gamma, src2 state, "
            "quant_params, and dst",
        )
    for name, tensor, dtype in (
        ("src0", source, "int16"),
        ("src1", gamma, "int16"),
        ("src2", state, "int8"),
        ("quant_params", qparams, "int8"),
        ("dst", destination, "int8"),
    ):
        if tensor_dtype(tensor, dtype, f"{location}.{name}") != dtype:
            raise fail(f"{location}.{name}.dtype", f"must use {dtype}")
        if str(tensor.get("space", "l1")).lower() != "l1":
            raise fail(f"{location}.{name}.space", "must reside in the 2 MiB L1")

    length = parse_int(fields.get("length"), f"{location}.length", 1, 4864)
    rows = parse_int(fields.get("rows", 1), f"{location}.rows", 1, 1)
    del rows
    source_addr = tensor_addr(source, f"{location}.src0")
    gamma_addr = tensor_addr(gamma, f"{location}.src1")
    state_addr = tensor_addr(state, f"{location}.src2")
    destination_addr = tensor_addr(destination, f"{location}.dst")
    qparams_addr = tensor_addr(qparams, f"{location}.quant_params")
    source_span = length * 2
    destination_span = length
    regions = (
        ("src0", source, source_addr, source_span),
        ("src1", gamma, gamma_addr, source_span),
        ("src2", state, state_addr, 64),
        ("quant_params", qparams, qparams_addr, 64),
        ("dst", destination, destination_addr, destination_span),
    )
    for name, tensor, address, span in regions:
        region_bytes = parse_int(
            tensor.get("region_bytes"), f"{location}.{name}.region_bytes",
            span, (1 << 21),
        )
        if region_bytes < span:
            raise fail(f"{location}.{name}.region_bytes", "is smaller than the operand")
        if address == 0 or address + span > (1 << 21):
            raise fail(f"{location}.{name}.addr", "operand must fit in the 2 MiB L1")
    if state_addr % 64:
        raise fail(f"{location}.src2.addr", "M4TS state must be 64-byte aligned")
    if qparams_addr % 64:
        raise fail(
            f"{location}.quant_params.addr", "QNorm parameters must be 64-byte aligned"
        )
    for left_index, (left_name, _lt, left_addr, left_span) in enumerate(regions):
        for right_name, _rt, right_addr, right_span in regions[left_index + 1:]:
            if left_addr < right_addr + right_span and right_addr < left_addr + left_span:
                raise fail(location, f"RMS_A8 operands {left_name}/{right_name} overlap")

    descriptor_addr = parse_int(
        fields.get("descriptor_addr"), f"{location}.descriptor_addr",
        0, AXI_ADDR_LIMIT - 256,
    )
    if descriptor_addr % 64:
        raise fail(f"{location}.descriptor_addr", "must be 64-byte aligned")

    source_stride = ((length + 3) // 4) * 8
    destination_stride = ((length + 7) // 8) * 8
    descriptor = bytearray(256)
    descriptor[0:4] = bytes((1, ENGINE_CODES["complex"], 0, 1))
    struct.pack_into(
        "<QQQQQQ", descriptor, 0x08,
        source_addr, gamma_addr, state_addr, destination_addr,
        qparams_addr, 0,
    )
    # src0/src1 INT16, src2/dst INT8; RNE+saturate+internal scalar FP32.
    struct.pack_into("<II", descriptor, 0x38, 0x0001105F,
                     parse_int(fields.get("user_tag", 0),
                               f"{location}.user_tag", 0, 0xFFFFFFFF))
    struct.pack_into("<IIII", descriptor, 0x40, 1, length, length, 25)
    struct.pack_into("<IIII", descriptor, 0x50,
                     source_stride, source_stride, 64, destination_stride)
    return descriptor_addr, DTYPE_CODES["int32"], bytes(descriptor), descriptor_addr


def encode_complex_payload(
    opcode_name: str,
    common: Mapping[str, Any],
    fields: Mapping[str, Any],
    tensors: Mapping[str, Mapping[str, Any]],
    location: str,
) -> tuple[int, int]:
    src0 = resolve_tensor(common.get("src0"), tensors, f"{location}.src0")
    dst = resolve_tensor(common.get("dst"), tensors, f"{location}.dst")
    source_dtype = tensor_dtype(
        src0, common.get("src0_dtype", common.get("dtype", "int8")), f"{location}.src0"
    )
    destination_dtype = tensor_dtype(
        dst, common.get("dst_dtype", source_dtype), f"{location}.dst"
    )
    if source_dtype == "int4":
        raise fail(location, "Complex Engine does not support packed INT4 sources")
    if destination_dtype == "int4" and opcode_name not in (
        "REQUANTIZE",
        "FP32_REQUANTIZE",
    ):
        raise fail(
            location,
            "only Complex requantization instructions support packed INT4 destinations",
        )
    rows = parse_int(fields.get("rows"), f"{location}.rows", 1, 32)
    length = parse_int(fields.get("length"), f"{location}.length", 1, 256)
    slice_role = enum_value(
        COMPLEX_SLICE_ROLE_CODES,
        fields.get("slice_role", "single"),
        f"{location}.slice_role",
    )
    if slice_role != COMPLEX_SLICE_ROLE_CODES["single"] and rows != 1:
        raise fail(location, "sliced Complex instructions require rows=1")
    src_ref = encode_lref(src0, 4, 16, f"{location}.src0")
    dst_ref = encode_lref(dst, 4, 16, f"{location}.dst")
    aux_ref = 0
    meta = 0
    if opcode_name == "ACT":
        function = enum_value(
            ACT_FUNCTION_CODES, fields.get("function"), f"{location}.function"
        )
        raw_fp32 = fields.get("raw_fp32", False)
        if not isinstance(raw_fp32, bool):
            raise fail(f"{location}.raw_fp32", "must be true or false")
        if raw_fp32 and (function != ACT_FUNCTION_CODES["silu"] or
                         source_dtype != "int32" or destination_dtype != "int32" or
                         common.get("quant_params") is not None or
                         float(fields.get("src0_scale", 1.0)) != 1.0 or
                         float(fields.get("dst_scale", 1.0)) != 1.0):
            raise fail(location, "raw_fp32 ACT requires SiLU, INT32 containers and unit scales")
        stream_cached_silu = function == ACT_FUNCTION_CODES["silu_stream"]
        encoded_function = (
            ACT_FUNCTION_CODES["silu"] if stream_cached_silu else function
        )
        qparams_value = common.get("quant_params")
        if qparams_value is not None:
            qparams = resolve_tensor(
                qparams_value, tensors, f"{location}.quant_params"
            )
            qparams_addr = tensor_addr(qparams, f"{location}.quant_params")
            if qparams_addr % 64:
                raise fail(
                    f"{location}.quant_params.addr",
                    "quantized activation parameters must be 64-byte aligned",
                )
            if destination_dtype != source_dtype or source_dtype not in (
                "int8",
                "int16",
            ):
                raise fail(
                    location,
                    "quantized activation requires matching INT8 or INT16 tensors",
                )
            qparams_ref = encode_lref(
                qparams, 4, 16, f"{location}.quant_params"
            )
            meta = (
                (qparams_ref << 3)
                | (encoded_function << 1)
                | (8 if stream_cached_silu else 0)
                | 1
            )
        else:
            if stream_cached_silu:
                raise fail(
                    location,
                    "silu_stream requires a QLT1 quantization parameter record",
                )
            source_exp = power2_exponent(
                fields.get("src0_scale", 1.0), f"{location}.src0_scale"
            )
            destination_exp = power2_exponent(
                fields.get("dst_scale", 1.0), f"{location}.dst_scale"
            )
            clip_pair = (
                parse_float(fields.get("input_clip_min", -16.0), f"{location}.input_clip_min"),
                parse_float(fields.get("input_clip_max", 16.0), f"{location}.input_clip_max"),
            )
            if clip_pair not in CLIP_PROFILES:
                raise fail(location, "activation clip must be ±16, ±8, ±4, or ±2")
            meta = (
                (function << 17)
                | (source_exp << 13)
                | (destination_exp << 9)
                | (DTYPE_CODES[destination_dtype] << 7)
                | (CLIP_PROFILES[clip_pair] << 5)
                | (2 if raw_fp32 else 0)
            )
    elif opcode_name == "SOFTMAX":
        qparams_value = common.get("quant_params")
        if qparams_value is not None:
            mask_mode = enum_value(
                MASK_CODES, fields.get("mask_mode", "none"), f"{location}.mask_mode"
            )
            qparams = resolve_tensor(
                qparams_value, tensors, f"{location}.quant_params"
            )
            qparams_addr = tensor_addr(qparams, f"{location}.quant_params")
            if qparams_addr % 64:
                raise fail(
                    f"{location}.quant_params.addr",
                    "quantized Softmax parameters must be 64-byte aligned",
                )
            if destination_dtype != source_dtype or source_dtype not in (
                "int8",
                "int16",
            ):
                raise fail(
                    location,
                    "quantized Softmax requires matching INT8 or INT16 tensors",
                )
            if mask_mode != MASK_CODES["none"] or common.get("aux0") is not None:
                raise fail(
                    location,
                    "quantized Softmax does not accept a mask input",
                )
            qparams_ref = encode_lref(
                qparams, 4, 16, f"{location}.quant_params"
            )
            meta = (qparams_ref << 3) | (slice_role << 1) | 1
        else:
            if slice_role != COMPLEX_SLICE_ROLE_CODES["single"]:
                raise fail(
                    location,
                    "sliced Softmax requires a quantized parameter record",
                )
            mask_mode = enum_value(
                MASK_CODES, fields.get("mask_mode", "none"), f"{location}.mask_mode"
            )
            if mask_mode == MASK_CODES["causal"]:
                raise fail(f"{location}.mask_mode", "causal mode must be lowered before assembly")
            if mask_mode != MASK_CODES["none"]:
                aux_value = common.get("aux0")
                if aux_value is None and fields.get("mask_addr", 0):
                    aux_value = {
                        "addr": fields["mask_addr"],
                        "space": "l1",
                        "dtype": "int8" if mask_mode == 1 else "int32",
                    }
                aux = resolve_tensor(aux_value, tensors, f"{location}.aux0")
                aux_ref = encode_lref(aux, 4, 16, f"{location}.aux0")
            all_mask = parse_int(
                fields.get("all_mask_mode", 0), f"{location}.all_mask_mode", 0, 1
            )
            meta = (
                (mask_mode << 17)
                | (all_mask << 16)
                | (power2_exponent(fields.get("src0_scale", 1.0), f"{location}.src0_scale") << 12)
                | (power2_exponent(fields.get("dst_scale", 1.0), f"{location}.dst_scale") << 8)
                | (DTYPE_CODES[destination_dtype] << 6)
            )
    elif opcode_name == "NORM":
        function = str(fields.get("function", "layernorm")).lower()
        if function not in ("layernorm", "rmsnorm"):
            raise fail(f"{location}.function", "use layernorm or rmsnorm")
        raw_fp32 = fields.get("raw_fp32", False)
        if not isinstance(raw_fp32, bool):
            raise fail(f"{location}.raw_fp32", "must be true or false")
        gamma = resolve_tensor(common.get("src1"), tensors, f"{location}.src1")
        aux_ref = encode_lref(gamma, 4, 16, f"{location}.src1")
        parameter_dtype = tensor_dtype(gamma, source_dtype, f"{location}.src1")
        if parameter_dtype != source_dtype:
            raise fail(f"{location}.src1.dtype", "must match src0 dtype")
        if raw_fp32:
            if (source_dtype != "int32" or destination_dtype != "int32" or
                    parameter_dtype != "int32"):
                raise fail(
                    location,
                    "raw_fp32 NORM requires matching INT32/binary32 containers",
                )
            if common.get("quant_params") is not None:
                raise fail(location, "raw_fp32 NORM does not use quant_params")
            for scale_name in ("src0_scale", "src1_scale", "dst_scale"):
                if float(fields.get(scale_name, 1.0)) != 1.0:
                    raise fail(
                        f"{location}.{scale_name}",
                        "raw_fp32 NORM scales are implicit and must equal 1.0",
                    )
        elif source_dtype == "int32":
            raise fail(
                location,
                "INT32 NORM containers are raw_fp32; set raw_fp32: true",
            )
        if function == "layernorm":
            beta = resolve_tensor(common.get("src2"), tensors, f"{location}.src2")
            encode_lref(beta, 4, 16, f"{location}.src2")
            beta_dtype = tensor_dtype(beta, source_dtype, f"{location}.src2")
            if beta_dtype != source_dtype:
                raise fail(f"{location}.src2.dtype", "must match src0 dtype")
            parameter_bytes = (length * DTYPE_BITS[source_dtype] + 7) // 8
            expected_beta = tensor_addr(gamma, f"{location}.src1")
            expected_beta = (expected_beta + parameter_bytes + 63) & ~63
            if tensor_addr(beta, f"{location}.src2") != expected_beta:
                raise fail(
                    f"{location}.src2.addr",
                    "LayerNorm beta must follow gamma at the next 64-byte address",
                )
        qparams_value = common.get("quant_params")
        if qparams_value is not None:
            qparams = resolve_tensor(
                qparams_value, tensors, f"{location}.quant_params"
            )
            qparams_addr = tensor_addr(qparams, f"{location}.quant_params")
            if qparams_addr % 64:
                raise fail(
                    f"{location}.quant_params.addr",
                    "quantized normalization parameters must be 64-byte aligned",
                )
            if destination_dtype != source_dtype or source_dtype not in (
                "int8",
                "int16",
            ):
                raise fail(
                    location,
                    "quantized normalization requires matching INT8 or INT16 tensors",
                )
            qparams_ref = encode_lref(
                qparams, 4, 16, f"{location}.quant_params"
            )
            if function == "rmsnorm" and slice_role in (
                COMPLEX_SLICE_ROLE_CODES["reduce1_partial"],
                COMPLEX_SLICE_ROLE_CODES["reduce1_final"],
            ):
                raise fail(location, "RMSNorm has no REDUCE1 slice phase")
            meta = (
                ((1 if function == "rmsnorm" else 0) << 18)
                | (qparams_ref << 2)
                | (slice_role << 1)
                | 1
            )
        else:
            if raw_fp32 and function != "rmsnorm":
                raise fail(location, "raw_fp32 sliced NORM currently supports RMSNorm")
            if not raw_fp32 and slice_role != COMPLEX_SLICE_ROLE_CODES["single"]:
                raise fail(
                    location,
                    "sliced normalization requires a quantized parameter record",
                )
            if raw_fp32 and slice_role in (
                COMPLEX_SLICE_ROLE_CODES["reduce1_partial"],
                COMPLEX_SLICE_ROLE_CODES["reduce1_final"],
            ):
                raise fail(location, "raw_fp32 RMSNorm has no REDUCE1 slice phase")
            meta = (
                ((1 if function == "rmsnorm" else 0) << 18)
                | (epsilon_profile(fields.get("epsilon", 1.0e-5), f"{location}.epsilon") << 16)
                | (power2_exponent(fields.get("src0_scale", 1.0), f"{location}.src0_scale") << 12)
                | (power2_exponent(fields.get("src1_scale", 1.0), f"{location}.src1_scale") << 8)
                | ((slice_role if raw_fp32 else
                    power2_exponent(fields.get("dst_scale", 1.0), f"{location}.dst_scale")) << 4)
                | (DTYPE_CODES[destination_dtype] << 2)
                # bit 0 selects the existing qparam/slice ABI. In non-qparam
                # raw NORM bit 1 marks binary32 containers; its otherwise
                # unused destination-scale nibble [6:4] carries the role.
                | (2 if raw_fp32 else 0)
            )
    elif opcode_name == "ROPE":
        if source_dtype != "int16" or destination_dtype != "int16":
            raise fail(location, "ROPE requires INT16 input and output")
        if length % 2:
            raise fail(f"{location}.length", "ROPE head width must be even")
        aux = resolve_tensor(
            common.get("src1", common.get("aux0")),
            tensors,
            f"{location}.src1",
        )
        if tensor_dtype(aux, source_dtype, f"{location}.src1") != "int16":
            raise fail(
                f"{location}.src1.dtype",
                "ROPE coefficients must be INT16 Q1.15",
            )
        aux_ref = encode_lref(aux, 4, 16, f"{location}.src1")
        if "p1_meta" in fields and parse_int(
            fields["p1_meta"], f"{location}.p1_meta", 0, (1 << 19) - 1
        ) != 0:
            raise fail(
                f"{location}.p1_meta",
                "ROPE metadata is reserved and must be zero",
            )
        meta = 0
    elif opcode_name == "ONLINE_SOFTMAX_PV":
        if source_dtype not in ("int16", "int32") or destination_dtype != "int32":
            raise fail(
                location,
                "ONLINE_SOFTMAX_PV requires INT32 raw FP32 or INT16 fixed-point inputs and INT32 state",
            )
        if rows != 1:
            raise fail(f"{location}.rows", "ONLINE_SOFTMAX_PV supports one query/head per command")
        state = resolve_tensor(common.get("dst"), tensors, f"{location}.dst")
        if tensor_dtype(state, destination_dtype, f"{location}.dst") != "int32":
            raise fail(f"{location}.dst.dtype", "online state must be raw binary32 INT32")
        if tensor_addr(state, f"{location}.dst") % 64:
            raise fail(f"{location}.dst.addr", "online state must be 64-byte aligned")
        mode_name = str(fields.get("online_mode", "update")).lower()
        mode_codes = {"init": 0, "update": 1, "final": 2}
        if mode_name not in mode_codes:
            raise fail(f"{location}.online_mode", "use init, update, or final")
        if common.get("src2") is not None or common.get("quant_params") is not None:
            raise fail(location, "ONLINE_SOFTMAX_PV uses src0, src1, and dst state only")
        src1 = resolve_tensor(common.get("src1", common.get("aux0")), tensors, f"{location}.src1")
        if tensor_dtype(src1, source_dtype, f"{location}.src1") != source_dtype:
            raise fail(f"{location}.src1.dtype", "values must match the score input dtype")
        int16_mode = source_dtype == "int16"
        expected_score_stride = ((length + 7) // 8) * 16 if int16_mode else ((length + 1) // 2) * 8
        expected_value_stride = 128 if int16_mode else 64 * 4
        if int(src0.get("row_stride_bytes", expected_score_stride)) != expected_score_stride:
            raise fail(
                f"{location}.src0.row_stride_bytes",
                f"scores require a {expected_score_stride}-byte packed row stride",
            )
        if mode_name != "final":
            if length > 128:
                raise fail(f"{location}.length", "ONLINE_SOFTMAX_PV chunk length is at most 128")
            if int(src1.get("row_stride_bytes", expected_value_stride)) != expected_value_stride:
                raise fail(
                    f"{location}.src1.row_stride_bytes",
                    f"values require a {expected_value_stride}-byte 64-lane row stride",
                )
        score_exp = power2_exponent(
            fields.get("src0_scale", 1.0), f"{location}.src0_scale"
        ) if int16_mode else 0
        value_exp = power2_exponent(
            fields.get("src1_scale", 1.0), f"{location}.src1_scale", bits=6
        ) if int16_mode else 0
        valid_length = parse_int(
            fields.get("valid_length", length),
            f"{location}.valid_length", 1, length,
        )
        # The legacy raw-FP32 encoding leaves bits [16:0] clear for a full
        # chunk.  Retain that binary form: raw metadata [6:0] is zero when
        # every encoded element is valid, otherwise it carries the actual
        # valid count (1..127).  INT16 uses the denser valid_length-1 form,
        # because its score/value exponents already occupy [7:16].
        valid_length_code = valid_length - 1 if int16_mode else (
            0 if valid_length == length else valid_length
        )
        meta = (mode_codes[mode_name] << 17)
        if int16_mode:
            # INT16 is selected by the command dtype.  Bits [6:0] carry
            # valid_length-1, [10:7] carry the signed four-bit score
            # exponent, and [16:11] carry a signed six-bit V exponent.  V
            # projection scales in real W4A8 models are commonly around
            # 2^-17, outside the old four-bit exponent range.
            meta |= valid_length_code | (score_exp << 7) | (value_exp << 11)
        else:
            meta |= valid_length_code
        expected_meta = meta
        if "p1_meta" in fields and parse_int(fields["p1_meta"], f"{location}.p1_meta", 0, (1 << 19) - 1) != expected_meta:
            raise fail(f"{location}.p1_meta", "ONLINE_SOFTMAX_PV metadata is derived from online_mode")
        aux_ref = encode_lref(src1, 4, 16, f"{location}.src1")
    elif opcode_name == "MIXED_FMA":
        if slice_role != COMPLEX_SLICE_ROLE_CODES["single"]:
            raise fail(location, "MIXED_FMA does not retain slice state")
        if source_dtype not in ("int16", "int32") or (
            destination_dtype != source_dtype
        ):
            raise fail(
                location,
                "MIXED_FMA requires matching INT16 (binary16) or INT32 (binary32) containers",
            )
        src1 = resolve_tensor(common.get("src1"), tensors, f"{location}.src1")
        if tensor_dtype(src1, source_dtype, f"{location}.src1") != source_dtype:
            raise fail(f"{location}.src1.dtype", "must match src0 and dst")
        if common.get("src2") is not None or common.get("aux0") is not None:
            raise fail(location, "MIXED_FMA accepts exactly src0, src1, and dst")
        if common.get("quant_params") is not None:
            raise fail(location, "MIXED_FMA does not use quantization parameters")
        input_fixed = fields.get("input_fixed", False)
        output_fixed = fields.get("output_fixed", False)
        if not isinstance(input_fixed, bool) or not isinstance(output_fixed, bool):
            raise fail(location, "MIXED_FMA conversion enables must be boolean")
        input_fraction_bits = parse_int(
            fields.get("input_fraction_bits", 0),
            f"{location}.input_fraction_bits", 0, 31,
        )
        output_fraction_bits = parse_int(
            fields.get("output_fraction_bits", 0),
            f"{location}.output_fraction_bits", 0, 31,
        )
        expected_meta = (
            int(input_fixed)
            | (int(output_fixed) << 1)
            | (input_fraction_bits << 2)
            | (output_fraction_bits << 7)
        )
        if "p1_meta" in fields and parse_int(
            fields["p1_meta"], f"{location}.p1_meta", 0, (1 << 19) - 1
        ) != expected_meta:
            raise fail(
                f"{location}.p1_meta",
                "MIXED_FMA metadata is derived from fixed-point conversion fields",
            )
        aux_ref = encode_lref(src1, 4, 16, f"{location}.src1")
        meta = expected_meta
    elif opcode_name == "FP32_ADD":
        if slice_role != COMPLEX_SLICE_ROLE_CODES["single"]:
            raise fail(location, "FP32_ADD does not retain slice state")
        if source_dtype not in ("int16", "int32") or (
            destination_dtype != source_dtype
        ):
            raise fail(
                location,
                "FP32_ADD requires matching INT16/binary16 or INT32/binary32 containers",
            )
        src1 = resolve_tensor(common.get("src1"), tensors, f"{location}.src1")
        if tensor_dtype(src1, source_dtype, f"{location}.src1") != source_dtype:
            raise fail(
                f"{location}.src1.dtype",
                "must match src0 and dst",
            )
        if common.get("src2") is not None or common.get("aux0") is not None:
            raise fail(location, "FP32_ADD accepts exactly src0, src1, and dst")
        if common.get("quant_params") is not None:
            raise fail(location, "FP32_ADD does not use quantization parameters")
        if "p1_meta" in fields and parse_int(
            fields["p1_meta"], f"{location}.p1_meta", 0, (1 << 19) - 1
        ) != 0:
            raise fail(
                f"{location}.p1_meta",
                "FP32_ADD metadata is reserved and must be zero",
            )
        aux_ref = encode_lref(src1, 4, 16, f"{location}.src1")
        meta = 0
    elif opcode_name == "FP32_SUM":
        wide_sum = source_dtype == "int16" and destination_dtype == "int32"
        if source_dtype not in ("int16", "int32") or (
            destination_dtype != source_dtype and not wide_sum
        ):
            raise fail(
                location,
                "FP32_SUM requires matching containers or INT16/binary16 to INT32/binary32 wide reduction",
            )
        if (
            common.get("src1") is not None
            or common.get("src2") is not None
            or common.get("aux0") is not None
            or common.get("quant_params") is not None
        ):
            raise fail(location, "FP32_SUM accepts exactly src0 and dst")
        if slice_role not in (
            COMPLEX_SLICE_ROLE_CODES["single"],
            COMPLEX_SLICE_ROLE_CODES["reduce0_partial"],
            COMPLEX_SLICE_ROLE_CODES["reduce0_final"],
        ):
            raise fail(location, "FP32_SUM supports only REDUCE0 slice roles")
        if "p1_meta" in fields and parse_int(
            fields["p1_meta"], f"{location}.p1_meta", 0, (1 << 19) - 1
        ) != 0:
            raise fail(
                f"{location}.p1_meta",
                "FP32_SUM metadata is derived from slice_role",
            )
        meta = (slice_role << 14) | (int(wide_sum) << 13)
    elif opcode_name == "FP32_REDUCE_MAC":
        if slice_role != COMPLEX_SLICE_ROLE_CODES["single"]:
            raise fail(location, "FP32_REDUCE_MAC does not retain slice state")
        if source_dtype != "int32" or destination_dtype != "int32":
            raise fail(
                location,
                "FP32_REDUCE_MAC uses INT32 partial sums and raw binary32 scales",
            )
        src1 = resolve_tensor(common.get("src1"), tensors, f"{location}.src1")
        if tensor_dtype(src1, source_dtype, f"{location}.src1") != "int32":
            raise fail(f"{location}.src1.dtype", "must contain raw binary32 scales")
        if (
            common.get("src2") is not None
            or common.get("aux0") is not None
            or common.get("quant_params") is not None
        ):
            raise fail(
                location,
                "FP32_REDUCE_MAC accepts exactly src0, src1, and dst",
            )
        if fields.get("src0_i32", True) is not True:
            raise fail(
                f"{location}.src0_i32",
                "FP32_REDUCE_MAC requires numeric INT32 partial sums",
            )
        if str(fields.get("src1_broadcast", "none")).lower() != "none":
            raise fail(
                f"{location}.src1_broadcast",
                "FP32_REDUCE_MAC requires one scale row per partial row",
            )
        if "p1_meta" in fields and parse_int(
            fields["p1_meta"], f"{location}.p1_meta", 0, (1 << 19) - 1
        ) != 1:
            raise fail(
                f"{location}.p1_meta",
                "FP32_REDUCE_MAC metadata is fixed to numeric INT32 source",
            )
        aux_ref = encode_lref(src1, 4, 16, f"{location}.src1")
        meta = 1
    elif opcode_name in ("FP32_MAC", "FP32_MUL_SCALE"):
        if slice_role != COMPLEX_SLICE_ROLE_CODES["single"]:
            raise fail(location, "FP32_MAC does not retain slice state")
        if source_dtype not in ("int16", "int32") or (
            destination_dtype != source_dtype
        ):
            raise fail(
                location,
                "FP32_MAC requires matching INT16/binary16 or INT32/binary32 containers",
            )
        src1 = resolve_tensor(common.get("src1"), tensors, f"{location}.src1")
        if tensor_dtype(src1, source_dtype, f"{location}.src1") != source_dtype:
            raise fail(f"{location}.src1.dtype", "must match src0 and dst")
        if common.get("aux0") is not None:
            raise fail(location, "FP32_MAC does not use aux0")
        if common.get("quant_params") is not None:
            raise fail(location, "FP32_MAC does not use quantization parameters")
        source0_is_int32 = fields.get("src0_i32", False)
        if not isinstance(source0_is_int32, bool):
            raise fail(f"{location}.src0_i32", "must be true or false")
        source1_broadcast = str(
            fields.get("src1_broadcast", "none")
        ).lower()
        if source1_broadcast not in ("none", "feature"):
            raise fail(
                f"{location}.src1_broadcast",
                "FP32_MAC supports only none or feature broadcast",
            )
        row_scale_value = common.get("src2")
        row_scale_ref = 0
        row_scale_enable = row_scale_value is not None
        if opcode_name == "FP32_MUL_SCALE" and (
            source_dtype != "int32" or not source0_is_int32 or
            not row_scale_enable or source1_broadcast != "feature"
        ):
            raise fail(
                location,
                "FP32_MUL_SCALE requires INT32 source/destination, src0_i32, "
                "a row scale, and feature-broadcast src1",
            )
        if source_dtype == "int16" and (
            source0_is_int32 or row_scale_enable or source1_broadcast != "none"
        ):
            raise fail(
                location,
                "FP16 SIMD MAC does not accept INT32 conversion, row scale, or broadcast",
            )
        if row_scale_enable:
            row_scale = resolve_tensor(
                row_scale_value, tensors, f"{location}.src2"
            )
            if tensor_dtype(
                row_scale, source_dtype, f"{location}.src2"
            ) != "int32":
                raise fail(
                    f"{location}.src2.dtype",
                    "must contain raw binary32 row scales",
                )
            row_scale_ref = encode_lref(
                row_scale, 4, 16, f"{location}.src2"
            )
        expected_meta = (
            (row_scale_ref << 3)
            | ((1 if source1_broadcast == "feature" else 0) << 2)
            | ((1 if row_scale_enable else 0) << 1)
            | (1 if source0_is_int32 else 0)
        )
        if "p1_meta" in fields and parse_int(
            fields["p1_meta"], f"{location}.p1_meta", 0, (1 << 19) - 1
        ) != expected_meta:
            raise fail(
                f"{location}.p1_meta",
                "FP32_MAC metadata is derived from src0_i32",
            )
        aux_ref = encode_lref(src1, 4, 16, f"{location}.src1")
        meta = expected_meta
    elif opcode_name == "FP32_REQUANTIZE":
        if slice_role != COMPLEX_SLICE_ROLE_CODES["single"]:
            raise fail(location, "FP32_REQUANTIZE does not retain slice state")
        if source_dtype != "int32" or destination_dtype not in (
            "int4",
            "int8",
            "int16",
        ):
            raise fail(
                location,
                "FP32_REQUANTIZE requires raw binary32 in an INT32 source "
                "and an INT4, INT8, or INT16 destination",
            )
        if (
            common.get("src1") is not None
            or common.get("src2") is not None
            or common.get("aux0") is not None
        ):
            raise fail(location, "FP32_REQUANTIZE accepts only src0")
        qparams = resolve_tensor(
            common.get("quant_params"), tensors, f"{location}.quant_params"
        )
        qparams_addr = tensor_addr(qparams, f"{location}.quant_params")
        if qparams_addr % 64:
            raise fail(
                f"{location}.quant_params.addr",
                "FP32 requantization parameters must be 64-byte aligned",
            )
        if tensor_dtype(qparams, "int32", f"{location}.quant_params") != "int32":
            raise fail(
                f"{location}.quant_params.dtype",
                "must be a 16-word INT32 parameter record",
            )
        qparams_ref = encode_lref(
            qparams, 4, 16, f"{location}.quant_params"
        )
        matrix_compact_a = fields.get("matrix_compact_a", False)
        if not isinstance(matrix_compact_a, bool):
            raise fail(
                f"{location}.matrix_compact_a", "must be true or false"
            )
        if matrix_compact_a and (rows != 1 or destination_dtype != "int8"):
            raise fail(
                f"{location}.matrix_compact_a",
                "requires rows=1 and an INT8 destination",
            )
        expected_meta = (
            (qparams_ref << 3)
            | (int(matrix_compact_a) << 3)
            | (DTYPE_CODES[destination_dtype] << 1)
            | 1
        )
        if "p1_meta" in fields and parse_int(
            fields["p1_meta"], f"{location}.p1_meta", 0, (1 << 19) - 1
        ) != expected_meta:
            raise fail(
                f"{location}.p1_meta",
                "FP32_REQUANTIZE metadata is derived from quant_params and dst",
            )
        meta = expected_meta
    elif opcode_name in ("I2F", "F2I"):
        if source_dtype not in ("int16", "int32") or destination_dtype != source_dtype:
            raise fail(location, f"{opcode_name} requires matching INT16 or INT32 containers")
        if any(common.get(name) is not None for name in
               ("src1", "src2", "aux0", "quant_params")):
            raise fail(location, f"{opcode_name} accepts exactly src0 and dst")
        fraction_bits = parse_int(
            fields.get("fraction_bits", 0), f"{location}.fraction_bits", 0, 31
        )
        if "p1_meta" in fields and parse_int(
            fields["p1_meta"], f"{location}.p1_meta", 0, (1 << 19) - 1
        ) != (fraction_bits | (0x20 if opcode_name == "F2I" else 0)):
            raise fail(location, f"{opcode_name} metadata is derived from fraction_bits")
        meta = fraction_bits | (0x20 if opcode_name == "F2I" else 0)
    elif opcode_name == "STAT":
        function = enum_value(
            STAT_FUNCTION_CODES, fields.get("function"), f"{location}.function"
        )
        if destination_dtype != "int32":
            raise fail(f"{location}.dst.dtype", "STAT output must be int32")
        if slice_role not in (
            COMPLEX_SLICE_ROLE_CODES["single"],
            COMPLEX_SLICE_ROLE_CODES["reduce0_partial"],
            COMPLEX_SLICE_ROLE_CODES["reduce0_final"],
        ):
            raise fail(location, "STAT supports only REDUCE0 slice roles")
        meta = (function << 17) | (slice_role << 14)
    elif opcode_name == "ARGMAX":
        if destination_dtype != "int32":
            raise fail(f"{location}.dst.dtype", "ARGMAX output must be int32")
        fp32_input = fields.get("fp32_input", False)
        if not isinstance(fp32_input, bool):
            raise fail(f"{location}.fp32_input", "must be true or false")
        if fp32_input and source_dtype != "int32":
            raise fail(
                f"{location}.src0.dtype",
                "raw binary32 ARGMAX requires an int32 container",
            )
        matrix_tiled_c = fields.get("matrix_tiled_c", False)
        if not isinstance(matrix_tiled_c, bool):
            raise fail(f"{location}.matrix_tiled_c", "must be true or false")
        if matrix_tiled_c and (source_dtype not in ("int8", "int16") or rows != 1):
            raise fail(
                f"{location}.matrix_tiled_c",
                "requires one row of INT8/INT16 Matrix compact-C input",
            )
        if (
            common.get("src1") is not None
            or common.get("src2") is not None
            or common.get("aux0") is not None
            or common.get("quant_params") is not None
        ):
            raise fail(location, "ARGMAX accepts exactly src0 and dst")
        if slice_role not in (
            COMPLEX_SLICE_ROLE_CODES["single"],
            COMPLEX_SLICE_ROLE_CODES["reduce0_partial"],
            COMPLEX_SLICE_ROLE_CODES["reduce0_final"],
        ):
            raise fail(location, "ARGMAX supports only REDUCE0 slice roles")
        expected_meta = (
            (slice_role << 14)
            | (int(fp32_input) << 13)
            | (int(matrix_tiled_c) << 12)
        )
        if "p1_meta" in fields and parse_int(
            fields["p1_meta"], f"{location}.p1_meta", 0, (1 << 19) - 1
        ) != expected_meta:
            raise fail(
                f"{location}.p1_meta",
                "ARGMAX metadata is derived from slice_role and input layout",
            )
        meta = expected_meta
    elif opcode_name in ("ADD_RESCALE", "MUL_RESCALE"):
        if slice_role != COMPLEX_SLICE_ROLE_CODES["single"]:
            raise fail(location, f"{opcode_name} does not retain slice state")
        src1 = resolve_tensor(common.get("src1"), tensors, f"{location}.src1")
        aux_ref = encode_lref(src1, 4, 16, f"{location}.src1")
        if tensor_dtype(src1, source_dtype, f"{location}.src1") != source_dtype:
            raise fail(f"{location}.src1.dtype", "must match src0 dtype")
        qparams_value = common.get("quant_params")
        if qparams_value is not None:
            qparams = resolve_tensor(
                qparams_value, tensors, f"{location}.quant_params"
            )
            qparams_addr = tensor_addr(qparams, f"{location}.quant_params")
            if qparams_addr % 64:
                raise fail(
                    f"{location}.quant_params.addr",
                    f"integer {opcode_name.removesuffix('_RESCALE')} parameters "
                    "must be 64-byte aligned",
                )
            if destination_dtype != source_dtype or source_dtype not in (
                "int8",
                "int16",
            ):
                raise fail(
                    location,
                    f"integer {opcode_name.removesuffix('_RESCALE')} rescaling "
                    "requires matching INT8 or INT16 tensors",
                )
            qparams_ref = encode_lref(qparams, 4, 16, f"{location}.quant_params")
            broadcast = enum_value(
                BROADCAST_CODES,
                fields.get("src1_broadcast", "none"),
                f"{location}.src1_broadcast",
            )
            meta = (qparams_ref << 3) | (broadcast << 1) | 1
        else:
            if opcode_name == "MUL_RESCALE":
                raise fail(
                    f"{location}.quant_params",
                    "integer MUL rescaling requires a parameter record",
                )
            meta = (
                (power2_exponent(fields.get("src0_scale", 1.0), f"{location}.src0_scale") << 15)
                | (power2_exponent(fields.get("src1_scale", 1.0), f"{location}.src1_scale") << 11)
                | (power2_exponent(fields.get("dst_scale", 1.0), f"{location}.dst_scale") << 7)
                | (DTYPE_CODES[destination_dtype] << 5)
            )
    elif opcode_name == "REQUANTIZE":
        if slice_role != COMPLEX_SLICE_ROLE_CODES["single"]:
            raise fail(location, "REQUANTIZE does not retain slice state")
        if source_dtype not in ("int8", "int16", "int32") or destination_dtype not in (
            "int4",
            "int8",
            "int16",
        ):
            raise fail(
                location,
                "REQUANTIZE requires an INT8, INT16, or INT32 source and an "
                "INT4, INT8, or INT16 destination",
            )
        if common.get("src1") is not None or common.get("src2") is not None:
            raise fail(location, "REQUANTIZE accepts only src0")
        qparams = resolve_tensor(
            common.get("quant_params"), tensors, f"{location}.quant_params"
        )
        qparams_addr = tensor_addr(qparams, f"{location}.quant_params")
        if qparams_addr % 64:
            raise fail(
                f"{location}.quant_params.addr",
                "integer requantization parameters must be 64-byte aligned",
            )
        qparams_ref = encode_lref(qparams, 4, 16, f"{location}.quant_params")
        matrix_compact_a = fields.get("matrix_compact_a", False)
        if not isinstance(matrix_compact_a, bool):
            raise fail(
                f"{location}.matrix_compact_a", "must be true or false"
            )
        if matrix_compact_a and (rows != 1 or destination_dtype != "int8"):
            raise fail(
                f"{location}.matrix_compact_a",
                "requires rows=1 and an INT8 destination",
            )
        expected_meta = (
            (qparams_ref << 3)
            | (int(matrix_compact_a) << 3)
            | (DTYPE_CODES[destination_dtype] << 1)
            | 1
        )
        if "p1_meta" in fields and parse_int(
            fields["p1_meta"], f"{location}.p1_meta", 0, (1 << 19) - 1
        ) != expected_meta:
            raise fail(
                f"{location}.p1_meta",
                "REQUANTIZE metadata is derived from quant_params and dst",
            )
        meta = expected_meta
    if opcode_name in (
        "ACT", "ROPE", "I2F", "F2I", "MIXED_FMA", "ONLINE_SOFTMAX_PV", "FP32_ADD", "FP32_MAC",
        "FP32_MUL_SCALE",
        "FP32_REDUCE_MAC"
    ) and slice_role != 0:
        raise fail(location, f"{opcode_name} does not retain reduction state")
    payload = 0
    for value, lsb, width, name in (
        (src_ref, 64, 16, "src0"),
        (aux_ref, 48, 16, "aux"),
        (dst_ref, 32, 16, "dst"),
        (rows - 1, 27, 5, "rows"),
        (length - 1, 19, 8, "length"),
        (meta, 0, 19, "meta"),
    ):
        payload = pack_field(payload, value, lsb, width, f"{location}.{name}")
    return payload, DTYPE_CODES[source_dtype]


def allocate_dependency_events(
    operations: list[Mapping[str, Any]],
) -> tuple[dict[str, int], dict[str, tuple[int, int]]]:
    names: dict[str, int] = {}
    for index, operation in enumerate(operations):
        name = operation.get("name")
        if not isinstance(name, str) or not name:
            raise fail(f"operations[{index}].name", "must be a non-empty string")
        if name in names:
            raise fail(f"operations[{index}].name", f"duplicate name {name!r}")
        names[name] = index
    needed: list[str] = []
    needed_seen: set[str] = set()
    dependencies: dict[str, list[str]] = {}
    for index, operation in enumerate(operations):
        name = str(operation["name"])
        raw = list_value(operation.get("depends_on", []), f"operations[{index}].depends_on")
        values: list[str] = []
        for dep_index, dependency in enumerate(raw):
            if not isinstance(dependency, str) or dependency not in names:
                raise fail(
                    f"operations[{index}].depends_on[{dep_index}]",
                    "must name an existing operation",
                )
            if names[dependency] >= index:
                raise fail(
                    f"operations[{index}].depends_on[{dep_index}]",
                    "must name an earlier operation",
                )
            dependency_operation = operations[names[dependency]]
            if (
                str(dependency_operation.get("engine", "")).lower()
                == "control"
                and str(dependency_operation.get("opcode", "")).upper()
                in ("EVENT_REARM", "EVENT_REARM_RANGE")
            ):
                raise fail(
                    f"operations[{index}].depends_on[{dep_index}]",
                    "event rearm commands do not produce dependency events",
                )
            values.append(dependency)
            if dependency not in needed_seen:
                needed_seen.add(dependency)
                needed.append(dependency)
        if len(values) > 2:
            raise fail(
                f"operations[{index}].depends_on",
                "Each instruction supports at most two direct dependencies",
            )
        dependencies[name] = values
    signal_by_name: dict[str, int] = {}
    used_events: set[int] = set()
    produced_events: set[int] = set()
    rearmed_events: set[int] = set()
    for index, operation in enumerate(operations):
        name = str(operation["name"])
        if "signal_event" in operation:
            event = parse_event(operation["signal_event"], f"operations[{index}].signal_event")
            signal_by_name[name] = event
            if event != EVENT_NONE:
                engine = str(operation.get("engine", "")).lower()
                opcode = str(operation.get("opcode", "")).upper()
                if engine == "control" and opcode in (
                    "EVENT_REARM", "EVENT_REARM_RANGE"
                ):
                    rearm_ids = (
                        range(event + 1)
                        if opcode == "EVENT_REARM_RANGE" else (event,)
                    )
                    for rearm_id in rearm_ids:
                        if rearm_id not in produced_events:
                            raise fail(
                                f"operations[{index}].signal_event",
                                f"{opcode} requires an earlier producer of event ID {rearm_id}",
                            )
                        if rearm_id in rearmed_events:
                            raise fail(
                                f"operations[{index}].signal_event",
                                f"event ID {rearm_id} was already rearmed and has no new producer",
                            )
                        rearmed_events.add(rearm_id)
                        used_events.add(rearm_id)
                    continue
                if event in produced_events and event not in rearmed_events:
                    raise fail(
                        f"operations[{index}].signal_event",
                        "event ID needs EVENT_REARM before another producer",
                    )
                produced_events.add(event)
                rearmed_events.discard(event)
                used_events.add(event)
    next_event = 0
    for name in needed:
        if signal_by_name.get(name, EVENT_NONE) != EVENT_NONE:
            continue
        while next_event in used_events:
            next_event += 1
        if next_event > MAX_EVENT_ID:
            raise fail("operations", "not enough event IDs")
        signal_by_name[name] = next_event
        used_events.add(next_event)
        next_event += 1
    waits: dict[str, tuple[int, int]] = {}
    for index, operation in enumerate(operations):
        name = str(operation["name"])
        if "wait_events" in operation and dependencies[name]:
            raise fail(f"operations[{index}]", "use either depends_on or wait_events")
        if "wait_events" in operation:
            raw = list_value(operation["wait_events"], f"operations[{index}].wait_events")
            if len(raw) > 2:
                raise fail(f"operations[{index}].wait_events", "supports at most two events")
            parsed = [
                parse_event(value, f"operations[{index}].wait_events[{event_index}]")
                for event_index, value in enumerate(raw)
            ]
        else:
            parsed = [signal_by_name[dependency] for dependency in dependencies[name]]
        parsed += [EVENT_NONE] * (2 - len(parsed))
        waits[name] = (parsed[0], parsed[1])
        signal_by_name.setdefault(name, EVENT_NONE)
    return signal_by_name, waits


def compile_document(
    document: Mapping[str, Any],
) -> tuple[list[CompiledOperation], bytes]:
    schema = parse_int(document.get("schema_version"), "schema_version", 1, 1)
    if schema != SCHEMA_VERSION:
        raise fail("schema_version", f"unsupported version {schema}")
    target = object_value(document.get("target", {}), "target")
    if target.get("command_format", COMMAND_FORMAT) != COMMAND_FORMAT:
        raise fail("target.command_format", f"must be {COMMAND_FORMAT!r}")
    compiler_managed_command_id_reuse = target.get(
        "compiler_managed_command_id_reuse", False
    )
    if not isinstance(compiler_managed_command_id_reuse, bool):
        raise fail(
            "target.compiler_managed_command_id_reuse",
            "must be a boolean",
        )
    target_axi_addr_bits(target)
    gaddr_bases(target)
    relocatable = target.get("relocatable_gaddr", False)
    if not isinstance(relocatable, bool):
        raise fail(
            "target.relocatable_gaddr",
            "must be true or false",
        )
    tensors = normalize_tensors(document, target)
    raw_operations = list_value(document.get("operations"), "operations")
    operations = [
        object_value(value, f"operations[{index}]")
        for index, value in enumerate(raw_operations)
    ]
    signals, waits = allocate_dependency_events(operations)
    command_ids: set[int] = set()
    compiled: list[CompiledOperation] = []
    command_image = bytearray()
    for index, operation in enumerate(operations):
        location = f"operations[{index}]"
        name = str(operation["name"])
        engine_value = operation.get("engine")
        if not isinstance(engine_value, str) or engine_value.lower() not in ENGINE_CODES:
            raise fail(f"{location}.engine", "use control, dma, matrix, vector, or complex")
        engine = engine_value.lower()
        opcode_value = operation.get("opcode")
        if not isinstance(opcode_value, str):
            raise fail(f"{location}.opcode", "the instruction requires an opcode name")
        opcode_name = opcode_value.upper()
        if opcode_name not in OPCODES[engine]:
            raise fail(
                f"{location}.opcode", f"use one of {', '.join(OPCODES[engine])}"
            )
        opcode = OPCODE_FIELDS[(engine, opcode_name)]
        command_id = parse_int(
            operation.get("command_id", index),
            f"{location}.command_id",
            0,
            MAX_COMMAND_ID,
        )
        if (
            command_id in command_ids
            and not compiler_managed_command_id_reuse
        ):
            raise fail(f"{location}.command_id", "duplicate command ID")
        command_ids.add(command_id)
        common, engine_fields = operation_fields(operation, engine, location)
        descriptor = b""
        descriptor_addr = 0
        if engine == "control":
            payload = encode_control_payload(
                opcode_name, engine_fields, f"{location}.fields.control"
            )
            # CONTEXT_PATCH is sequencer metadata.  Its marker is carried in
            # the command header's dtype/timeout/flags byte (0x02), so keep
            # the normal control dtype for all other control records.
            metadata_markers = {
                "CONTEXT_PATCH": DTYPE_CODES["int32"],
                "CONTEXT_LOOP_BEGIN": 3,
                "CONTEXT_LOOP_END": 0,
            }
            dtype = metadata_markers.get(opcode_name, DTYPE_CODES["int8"])
        elif engine == "dma":
            payload, dtype = encode_dma_payload(
                opcode_name,
                common,
                engine_fields,
                tensors,
                target,
                f"{location}.fields.dma",
            )
        elif engine == "matrix":
            if opcode_name == "MQR4_GEMM":
                payload, dtype, descriptor, descriptor_addr = \
                    encode_mqr4_descriptor(
                        common, engine_fields, tensors,
                        f"{location}.fields.matrix",
                    )
            elif opcode_name == "MQR4_CONTINUE":
                payload, dtype = encode_mqr4_continue_payload(
                    common, engine_fields, tensors,
                    f"{location}.fields.matrix",
                )
            elif opcode_name == "MQR4_INLINE":
                payload, dtype = encode_mqr4_continue_payload(
                    common, engine_fields, tensors,
                    f"{location}.fields.matrix",
                    inline_first=True,
                )
            else:
                payload, dtype = encode_matrix_payload(
                    opcode_name,
                    common,
                    engine_fields,
                    tensors,
                    f"{location}.fields.matrix",
                )
        elif engine == "vector":
            payload, dtype = encode_vector_payload(
                opcode_name,
                common,
                engine_fields,
                tensors,
                f"{location}.fields.vector",
            )
        else:
            if opcode_name == "DYNAMIC_A8_INLINE":
                payload, dtype = encode_dynamic_a8_inline_payload(
                    common, engine_fields, tensors,
                    f"{location}.fields.complex",
                )
            elif opcode_name == "DYNAMIC_A8":
                payload, dtype, descriptor, descriptor_addr = \
                    encode_dynamic_a8_descriptor(
                        common, engine_fields, tensors,
                        f"{location}.fields.complex",
                    )
            elif opcode_name == "RMS_A8":
                payload, dtype, descriptor, descriptor_addr = \
                    encode_rms_a8_descriptor(
                        common, engine_fields, tensors,
                        f"{location}.fields.complex",
                    )
            else:
                payload, dtype = encode_complex_payload(
                    opcode_name,
                    common,
                    engine_fields,
                    tensors,
                    f"{location}.fields.complex",
                )
        flags, timeout = header_flags(
            object_value(operation.get("flags", {}), f"{location}.flags"),
            f"{location}.flags",
        )
        if opcode_name == "CONTEXT_LOOP_END":
            # Metadata marker byte 0x04 = dtype 0 + timeout_class 1.
            timeout = 1
        if opcode_name == "MQR4_INLINE":
            phase_name = engine_fields.get("phase")
            phase_codes = {"accum": 1, "reduce": 2, "final": 3}
            if not isinstance(phase_name, str) or phase_name.lower() not in phase_codes:
                raise fail(
                    f"{location}.fields.matrix.phase",
                    "MQR4_INLINE requires ACCUM, REDUCE or FINAL",
                )
            if timeout != 0:
                raise fail(
                    f"{location}.flags.timeout_class",
                    "is reserved for the MQR4_INLINE phase selector",
                )
            timeout = phase_codes[phase_name.lower()]
        signal = signals[name]
        wait0, wait1 = waits[name]
        if engine == "control":
            if opcode_name == "NOP" and (
                wait0 != EVENT_NONE or wait1 != EVENT_NONE or signal != EVENT_NONE
            ):
                raise fail(location, "NOP cannot carry wait or signal events")
            if opcode_name in (
                "SET_WEIGHT_WINDOW", "SET_KV_WINDOW", "CONTEXT_GUARD",
                "CONTEXT_PATCH", "CONTEXT_LOOP_BEGIN", "CONTEXT_LOOP_END"
            ) and (
                wait0 != EVENT_NONE or wait1 != EVENT_NONE or signal != EVENT_NONE
            ):
                raise fail(
                    location,
                    f"{opcode_name} cannot carry wait or signal events",
                )
            if opcode_name == "EVENT_JOIN" and (
                wait0 == EVENT_NONE or wait1 == EVENT_NONE or signal == EVENT_NONE
            ):
                raise fail(
                    location,
                    "EVENT_JOIN requires wait0, wait1, and signal event IDs",
                )
            if opcode_name in (
                "EVENT_SIGNAL", "EVENT_REARM", "EVENT_REARM_RANGE"
            ) and (
                signal == EVENT_NONE
            ):
                raise fail(location, f"{opcode_name} requires signal_event")
            if opcode_name in ("EVENT_REARM", "EVENT_REARM_RANGE") and (
                wait0 != EVENT_NONE or wait1 != EVENT_NONE
            ):
                raise fail(
                    location,
                    f"{opcode_name} carries its event ID in signal_event and has no waits",
                )
        # CONTEXT_GUARD/PATCH are consumed directly by the program
        # sequencer.  The sequencer requires all command-header fields above
        # the metadata payload (signal, waits and command ID) to be zero;
        # otherwise it treats those bits as malformed metadata instead of
        # applying the guard or one-shot AREF patch.  Keep the logical
        # command_id in CompiledOperation for diagnostics, but emit a zero
        # wire ID for this private metadata format.
        wire_command_id = (
            0
            if engine == "control"
            and opcode_name in ("CONTEXT_GUARD", "CONTEXT_PATCH", "CONTEXT_LOOP_BEGIN", "CONTEXT_LOOP_END")
            else command_id
        )
        wire_flags = (
            0
            if engine == "control"
            and opcode_name in ("CONTEXT_GUARD", "CONTEXT_PATCH", "CONTEXT_LOOP_BEGIN", "CONTEXT_LOOP_END")
            else flags
        )
        wire_wait0 = (
            0
            if engine == "control"
            and opcode_name in ("CONTEXT_GUARD", "CONTEXT_PATCH", "CONTEXT_LOOP_BEGIN", "CONTEXT_LOOP_END")
            else wait0
        )
        wire_wait1 = (
            0
            if engine == "control"
            and opcode_name in ("CONTEXT_GUARD", "CONTEXT_PATCH", "CONTEXT_LOOP_BEGIN", "CONTEXT_LOOP_END")
            else wait1
        )
        wire_signal = (
            0
            if engine == "control"
            and opcode_name in ("CONTEXT_GUARD", "CONTEXT_PATCH", "CONTEXT_LOOP_BEGIN", "CONTEXT_LOOP_END")
            else signal
        )
        command = encode_command128(
            payload,
            wire_command_id,
            opcode,
            dtype,
            wire_flags,
            timeout,
            wire_wait0,
            wire_wait1,
            wire_signal,
            metadata_header=(
                engine == "control"
                and opcode_name in ("CONTEXT_GUARD", "CONTEXT_PATCH", "CONTEXT_LOOP_BEGIN", "CONTEXT_LOOP_END")
            ),
        )
        command_image.extend(command)
        compiled.append(
            CompiledOperation(
                name=name,
                command_id=command_id,
                engine=engine,
                engine_opcode=OPCODES[engine][opcode_name],
                opcode=opcode,
                payload=payload,
                command=command,
                wait_events=(wait0, wait1),
                signal_event=signal,
                user_tag=parse_int(
                    operation.get("user_tag", command_id),
                    f"{location}.user_tag",
                    0,
                    0xFFFFFFFF,
                ),
                descriptor=descriptor,
                descriptor_addr=descriptor_addr,
            )
        )
    return compiled, bytes(command_image)


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def build_output_manifest(
    source_path: Path,
    source_document: Mapping[str, Any],
    operations: list[CompiledOperation],
    command_name: str,
    command_image: bytes,
    descriptor_name: str | None,
    descriptor_image: bytes,
) -> bytes:
    target = dict(source_document["target"])
    target.setdefault("axi_addr_bits", AXI_ADDR_BITS)
    output = {
        "artifact_version": 2,
        "source": source_path.name,
        "source_sha256": sha256_bytes(source_path.read_bytes()),
        "target": target,
        "command_format": COMMAND_FORMAT,
        "command_record_bytes": 16,
        "command_count": len(operations),
        "command_file": command_name,
        "command_sha256": sha256_bytes(command_image),
        "external_descriptor_bytes": len(descriptor_image),
        "operations": [
            {
                "name": operation.name,
                "command_id": operation.command_id,
                "engine": operation.engine,
                "engine_opcode": operation.engine_opcode,
                "opcode": operation.opcode,
                "payload": f"0x{operation.payload:020x}",
                "wait_events": [
                    event_to_json(operation.wait_events[0]),
                    event_to_json(operation.wait_events[1]),
                ],
                "signal_event": event_to_json(operation.signal_event),
                "user_tag": operation.user_tag,
                "descriptor_addr": (
                    f"0x{operation.descriptor_addr:010x}"
                    if operation.descriptor else None
                ),
                "descriptor_bytes": len(operation.descriptor),
                "command_low": f"0x{struct.unpack_from('<Q', operation.command, 0)[0]:016x}",
                "command_high": f"0x{struct.unpack_from('<Q', operation.command, 8)[0]:016x}",
            }
            for operation in operations
        ],
    }
    if descriptor_name is not None:
        output["descriptor_file"] = descriptor_name
        output["descriptor_sha256"] = sha256_bytes(descriptor_image)
    return (
        json.dumps(output, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def c_array(content: bytes, name: str) -> str:
    lines = []
    for start in range(0, len(content), 12):
        values = ", ".join(f"0x{value:02x}" for value in content[start : start + 12])
        lines.append(f"    {values},")
    if not lines:
        lines.append("    0x00,")
    return (
        f"static const unsigned char {name}[] = {{\n"
        + "\n".join(lines)
        + "\n};\n"
        + f"static const unsigned long {name}_bytes = {len(content)}ul;\n"
    )


def build_c_header(
    stem: str, command_image: bytes, descriptor_image: bytes = b""
) -> bytes:
    symbol = "".join(character if character.isalnum() else "_" for character in stem)
    if not symbol or symbol[0].isdigit():
        symbol = f"model_{symbol}"
    guard = f"NPU_MODEL_{symbol.upper()}_H"
    content = (
        f"#ifndef {guard}\n#define {guard}\n\n"
        + c_array(command_image, f"{symbol}_commands")
        + ("\n" + c_array(descriptor_image, f"{symbol}_descriptors")
           if descriptor_image else "")
        + f"\n#endif /* {guard} */\n"
    )
    return content.encode("ascii")


def atomic_write(path: Path, content: bytes) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_bytes(content)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def output_artifacts(
    input_path: Path,
    output_dir: Path,
    emit_c_header: bool,
) -> tuple[list[Artifact], list[CompiledOperation]]:
    try:
        value = json.loads(input_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise CompileError(f"{input_path}:{error.lineno}:{error.colno}: {error.msg}") from error
    document = object_value(value, "document")
    operations, command_image = compile_document(document)
    descriptor_image = b"".join(
        operation.descriptor for operation in operations
    )
    stem = input_path.stem
    command_name = f"{stem}.cmd.bin"
    descriptor_name = f"{stem}.desc.bin" if descriptor_image else None
    artifacts = [
        Artifact(output_dir / command_name, command_image),
        Artifact(
            output_dir / f"{stem}.manifest.json",
            build_output_manifest(
                input_path, document, operations, command_name, command_image,
                descriptor_name, descriptor_image,
            ),
        ),
    ]
    if descriptor_name is not None:
        artifacts.append(Artifact(output_dir / descriptor_name, descriptor_image))
    if emit_c_header:
        artifacts.append(
            Artifact(
                output_dir / f"{stem}.npu.h",
                build_c_header(stem, command_image, descriptor_image),
            )
        )
    return artifacts, operations


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Assemble the NPU low-level JSON IR into an inline 128-bit instruction stream "
            "and artifact metadata."
        )
    )
    parser.add_argument("input", type=Path, help="low-level JSON IR file")
    parser.add_argument("-o", "--output-dir", type=Path, required=True)
    parser.add_argument(
        "--emit-c-header", action="store_true", help="also emit the command byte array"
    )
    parser.add_argument(
        "--check", action="store_true", help="compare requested artifacts without writing"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.input.is_file():
        raise CompileError(f"input is not a file: {args.input}")
    if args.output_dir.exists() and not args.output_dir.is_dir():
        raise CompileError(f"output path is not a directory: {args.output_dir}")
    artifacts, operations = output_artifacts(args.input, args.output_dir, args.emit_c_header)
    if args.check:
        for artifact in artifacts:
            if not artifact.path.is_file():
                raise CompileError(f"missing artifact: {artifact.path}")
            if artifact.path.read_bytes() != artifact.content:
                raise CompileError(f"artifact differs: {artifact.path}")
        action = "verified"
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for artifact in artifacts:
            atomic_write(artifact.path, artifact.content)
        action = "wrote"
    print(f"format={COMMAND_FORMAT} operations={len(operations)}")
    for artifact in artifacts:
        print(
            f"{action}={artifact.path} bytes={len(artifact.content)} "
            f"sha256={sha256_bytes(artifact.content)}"
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (CompileError, OSError) as error:
        raise SystemExit(f"NPU assembler failed: {error}") from error
