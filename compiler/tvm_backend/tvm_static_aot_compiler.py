#!/usr/bin/env python3
"""Export fixed-shape Relax graphs as straight-line C model packages.

``tvm_aot_compiler.py`` uses this module as its implementation.  This compiler
accepts a fully static Relax subset and emits a normal C function that calls
raw TVM generated CPU kernels and NPU model entry functions in program order.

The plan validator and C scheduler emitter do not import TVM.  TVM is needed
only while converting a serialized Relax IRModule and generating the CPU
kernel source on the development host.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import re
import shutil
import struct
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_TRADITIONAL = _HERE.parent / "traditional"
if str(_TRADITIONAL) not in sys.path:
    sys.path.insert(0, str(_TRADITIONAL))

import model_artifacts
import npu_assembler
import npu_model_compiler
import tvm_relax_backend


class StaticAotError(ValueError):
    """A fixed-shape graph cannot be represented by the static C package."""


_C_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_WORKSPACE_ALIGNMENT = 64
_NPU_WORKSPACE_ALIGNMENT = 256
_C_TYPES = {
    "int4": "uint8_t",
    "int8": "int8_t",
    "int16": "int16_t",
    "int32": "int32_t",
    "int64": "int64_t",
    "uint8": "uint8_t",
    "uint16": "uint16_t",
    "uint32": "uint32_t",
    "uint64": "uint64_t",
    "float32": "float",
    "float64": "double",
}
_NPU_DTYPES = {
    "int4": (0, 4),
    "int8": (0, 8),
    "int16": (0, 16),
    "int32": (0, 32),
}
_STATIC_ROOT_OUTPUT_NAMES = (
    "partitioned_relax.json",
    "tvm_npu_static_build.json",
    "tvm_static_model.cpu_kernels.c",
    "tvm_static_model.static_manifest.json",
    "tvm_static_model.static_plan.json",
    "tvm_static_model_static_aot.c",
    "tvm_static_model_generated.c",
    "tvm_static_model_static_aot.h",
)


def _require_identifier(value: Any, location: str) -> str:
    if not isinstance(value, str) or _C_IDENTIFIER.fullmatch(value) is None:
        raise StaticAotError(f"{location} must be a C identifier")
    return value


def _require_name(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value:
        raise StaticAotError(f"{location} must be a non-empty string")
    return value


def _require_int(value: Any, location: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise StaticAotError(
            f"{location} must be an integer greater than or equal to {minimum}"
        )
    return value


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _dtype_bits(dtype: str) -> int:
    if dtype not in _C_TYPES:
        raise StaticAotError(f"unsupported static AOT dtype {dtype!r}")
    digits = re.search(r"[0-9]+$", dtype)
    assert digits is not None
    return int(digits.group(0))


def _tensor_bytes(shape: Sequence[int], dtype: str) -> int:
    bits = _dtype_bits(dtype)
    if dtype == "float32":
        return (math.prod(shape) * bits + 7) // 8
    return npu_model_compiler.logical_tensor_bytes(tuple(shape), dtype)


def _constant_scalar_values(dtype: str, data: bytes) -> tuple[int | float, ...]:
    """Decode the plan's little-endian scalar byte representation."""

    if dtype == "int4":
        return tuple(data)
    bits = _dtype_bits(dtype)
    scalar_bytes = bits // 8
    if len(data) % scalar_bytes != 0:
        raise StaticAotError(
            f"constant byte count is not divisible by the {dtype} scalar size"
        )
    if dtype.startswith(("int", "uint")):
        signed = dtype.startswith("int")
        return tuple(
            int.from_bytes(
                data[offset : offset + scalar_bytes],
                byteorder="little",
                signed=signed,
            )
            for offset in range(0, len(data), scalar_bytes)
        )
    unpack_code = {"float32": "f", "float64": "d"}.get(dtype)
    if unpack_code is None:
        raise StaticAotError(f"unsupported constant dtype {dtype!r}")
    values = tuple(
        value[0]
        for value in struct.iter_unpack(f"<{unpack_code}", data)
    )
    if any(not math.isfinite(value) for value in values):
        raise StaticAotError(
            f"{dtype} constants must contain finite values"
        )
    return values


def _integer_c_literal(dtype: str, value: int) -> str:
    bits = _dtype_bits(dtype)
    if dtype.startswith("uint"):
        return f"UINT{bits}_C({value})"
    macro = f"INT{bits}_C"
    minimum = -(1 << (bits - 1))
    if value == minimum:
        maximum = (1 << (bits - 1)) - 1
        return f"(-{macro}({maximum}) - {macro}(1))"
    if value < 0:
        return f"(-{macro}({-value}))"
    return f"{macro}({value})"


def _float_c_literal(dtype: str, value: float) -> str:
    literal = value.hex()
    if dtype == "float32":
        return f"{literal}f"
    return literal


def _constant_c_rows(tensor: "StaticTensor") -> str:
    values = _constant_scalar_values(tensor.dtype, tensor.data)
    literals = [
        (
            (f"UINT8_C({int(value)})" if tensor.dtype == "int4" else
             _integer_c_literal(tensor.dtype, int(value)))
            if tensor.dtype.startswith(("int", "uint"))
            else _float_c_literal(tensor.dtype, float(value))
        )
        for value in values
    ]
    rows = [
        "    " + ", ".join(literals[offset : offset + 6]) + ","
        for offset in range(0, len(literals), 6)
    ]
    return "\n".join(rows)


@dataclasses.dataclass(frozen=True)
class StaticTensor:
    """One tensor in a validated straight-line plan."""

    tensor_id: str
    name: str
    shape: tuple[int, ...]
    dtype: str
    storage: str
    byte_count: int
    index: int | None = None
    workspace_offset: int | None = None
    data: bytes = b""


@dataclasses.dataclass(frozen=True)
class StaticStep:
    """One direct CPU call, NPU call, or tensor copy."""

    kind: str
    symbol: str | None
    generated_symbol: str | None
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    npu_workspace_offset: int | None = None
    npu_workspace_bytes: int = 0


@dataclasses.dataclass(frozen=True)
class CpuScratch:
    """One statically sized temporary buffer required by a CPU PrimFunc."""

    name: str
    shape: tuple[int, ...]
    dtype: str


@dataclasses.dataclass(frozen=True)
class StaticPlan:
    """Validated model plan consumed by the C source emitter."""

    model_name: str
    entry_symbol: str
    tensors: tuple[StaticTensor, ...]
    steps: tuple[StaticStep, ...]
    workspace_bytes: int

    @property
    def inputs(self) -> tuple[StaticTensor, ...]:
        return tuple(
            sorted(
                (tensor for tensor in self.tensors if tensor.storage == "input"),
                key=lambda tensor: int(tensor.index),
            )
        )

    @property
    def outputs(self) -> tuple[StaticTensor, ...]:
        return tuple(
            sorted(
                (tensor for tensor in self.tensors if tensor.storage == "output"),
                key=lambda tensor: int(tensor.index),
            )
        )

    @property
    def has_generated_npu(self) -> bool:
        return any(
            step.kind == "npu" and step.generated_symbol is not None
            for step in self.steps
        )

    @property
    def persistent_generated_npu_step(self) -> StaticStep | None:
        """Return the sole generated NPU step that can own a session."""

        generated = tuple(
            step
            for step in self.steps
            if step.kind == "npu" and step.generated_symbol is not None
        )
        return generated[0] if len(generated) == 1 else None

    @property
    def workspace_alignment(self) -> int:
        return (
            _NPU_WORKSPACE_ALIGNMENT
            if self.has_generated_npu
            else _WORKSPACE_ALIGNMENT
        )


def validate_static_plan(document: Mapping[str, Any]) -> StaticPlan:
    """Validate and allocate workspace for a static scheduler document."""

    if not isinstance(document, Mapping):
        raise StaticAotError("static plan must be a JSON object")
    if document.get("format_version") != 1:
        raise StaticAotError("static plan format_version must be 1")
    model_name = _require_name(document.get("model_name"), "model_name")
    entry_symbol = _require_identifier(
        document.get("entry_symbol"), "entry_symbol"
    )
    tensor_rows = document.get("tensors")
    if not isinstance(tensor_rows, list) or not tensor_rows:
        raise StaticAotError("tensors must be a non-empty array")

    tensor_ids: set[str] = set()
    tensors: list[StaticTensor] = []
    next_workspace_offset = 0
    for row_index, row in enumerate(tensor_rows):
        location = f"tensors[{row_index}]"
        if not isinstance(row, Mapping):
            raise StaticAotError(f"{location} must be an object")
        tensor_id = _require_identifier(row.get("id"), f"{location}.id")
        if tensor_id in tensor_ids:
            raise StaticAotError(f"duplicate tensor id {tensor_id!r}")
        tensor_ids.add(tensor_id)
        name = _require_name(row.get("name", tensor_id), f"{location}.name")
        shape_value = row.get("shape")
        if not isinstance(shape_value, list) or not shape_value:
            raise StaticAotError(f"{location}.shape must be a non-empty array")
        shape = tuple(
            _require_int(value, f"{location}.shape[{index}]", minimum=1)
            for index, value in enumerate(shape_value)
        )
        dtype = _require_name(row.get("dtype"), f"{location}.dtype")
        byte_count = _tensor_bytes(shape, dtype)
        storage = row.get("storage")
        if storage not in {"input", "output", "workspace", "constant"}:
            raise StaticAotError(
                f"{location}.storage must be input, output, workspace, or constant"
            )

        index: int | None = None
        workspace_offset: int | None = None
        data = b""
        if storage in {"input", "output"}:
            index = _require_int(row.get("index"), f"{location}.index")
            if "data_hex" in row or "workspace_offset" in row:
                raise StaticAotError(
                    f"{location} has fields that do not apply to {storage} storage"
                )
        elif storage == "constant":
            data_hex = row.get("data_hex")
            if not isinstance(data_hex, str):
                raise StaticAotError(f"{location}.data_hex must be a string")
            try:
                data = bytes.fromhex(data_hex)
            except ValueError as error:
                raise StaticAotError(
                    f"{location}.data_hex is not valid hexadecimal data"
                ) from error
            if len(data) != byte_count:
                raise StaticAotError(
                    f"{location}.data_hex contains {len(data)} bytes, "
                    f"expected {byte_count}"
                )
            try:
                _constant_scalar_values(dtype, data)
            except StaticAotError as error:
                raise StaticAotError(f"{location}: {error}") from error
        else:
            next_workspace_offset = _align_up(
                next_workspace_offset, _WORKSPACE_ALIGNMENT
            )
            workspace_offset = next_workspace_offset
            next_workspace_offset += byte_count

        tensors.append(
            StaticTensor(
                tensor_id=tensor_id,
                name=name,
                shape=shape,
                dtype=dtype,
                storage=storage,
                byte_count=byte_count,
                index=index,
                workspace_offset=workspace_offset,
                data=data,
            )
        )

    for storage in ("input", "output"):
        indices = sorted(
            int(tensor.index)
            for tensor in tensors
            if tensor.storage == storage
        )
        if indices != list(range(len(indices))):
            raise StaticAotError(
                f"{storage} tensor indices must be consecutive and start at zero"
            )
    if not any(tensor.storage == "input" for tensor in tensors):
        raise StaticAotError("static plan must have at least one input")
    if not any(tensor.storage == "output" for tensor in tensors):
        raise StaticAotError("static plan must have at least one output")

    step_rows = document.get("steps")
    if not isinstance(step_rows, list):
        raise StaticAotError("steps must be an array")
    lookup = {tensor.tensor_id: tensor for tensor in tensors}
    available = {
        tensor.tensor_id
        for tensor in tensors
        if tensor.storage in {"input", "constant"}
    }
    steps: list[StaticStep] = []
    symbol_kinds: dict[str, str] = {}
    for row_index, row in enumerate(step_rows):
        location = f"steps[{row_index}]"
        if not isinstance(row, Mapping):
            raise StaticAotError(f"{location} must be an object")
        kind = row.get("kind")
        if kind not in {"cpu", "npu", "copy"}:
            raise StaticAotError(f"{location}.kind must be cpu, npu, or copy")
        symbol = None
        generated_symbol = None
        npu_workspace_bytes = 0
        if kind != "copy":
            symbol = _require_identifier(
                row.get("symbol"), f"{location}.symbol"
            )
            if symbol == entry_symbol:
                raise StaticAotError(
                    f"{location}.symbol conflicts with the model entry symbol"
                )
            previous_kind = symbol_kinds.setdefault(symbol, kind)
            if previous_kind != kind:
                raise StaticAotError(
                    f"symbol {symbol!r} is used by both CPU and NPU steps"
                )
            if kind == "npu" and row.get("generated_symbol") is not None:
                generated_symbol = _require_identifier(
                    row.get("generated_symbol"),
                    f"{location}.generated_symbol",
                )
                npu_workspace_bytes = _require_int(
                    row.get("npu_workspace_bytes"),
                    f"{location}.npu_workspace_bytes",
                    minimum=1,
                )
            elif row.get("npu_workspace_bytes") is not None:
                raise StaticAotError(
                    f"{location}.npu_workspace_bytes requires generated_symbol"
                )
        elif row.get("symbol") is not None:
            raise StaticAotError(f"{location}.symbol does not apply to a copy")
        if kind != "npu" and row.get("generated_symbol") is not None:
            raise StaticAotError(
                f"{location}.generated_symbol applies only to an NPU step"
            )

        def tensor_refs(field: str) -> tuple[str, ...]:
            value = row.get(field)
            if not isinstance(value, list) or not value:
                raise StaticAotError(
                    f"{location}.{field} must be a non-empty array"
                )
            result = tuple(
                _require_identifier(item, f"{location}.{field}")
                for item in value
            )
            missing = [item for item in result if item not in lookup]
            if missing:
                raise StaticAotError(
                    f"{location}.{field} refers to unknown tensor {missing[0]!r}"
                )
            return result

        inputs = tensor_refs("inputs")
        outputs = tensor_refs("outputs")
        unavailable = [tensor_id for tensor_id in inputs if tensor_id not in available]
        if unavailable:
            raise StaticAotError(
                f"{location} reads tensor {unavailable[0]!r} before it is available"
            )
        for tensor_id in outputs:
            tensor = lookup[tensor_id]
            if tensor.storage in {"input", "constant"}:
                raise StaticAotError(
                    f"{location} cannot write {tensor.storage} tensor {tensor_id!r}"
                )
            if tensor_id in available:
                raise StaticAotError(
                    f"{location} writes tensor {tensor_id!r} more than once"
                )
        if kind == "copy":
            if len(inputs) != 1 or len(outputs) != 1:
                raise StaticAotError(
                    f"{location} copy requires one input and one output"
                )
            source = lookup[inputs[0]]
            destination = lookup[outputs[0]]
            if (
                source.shape != destination.shape
                or source.dtype != destination.dtype
            ):
                raise StaticAotError(
                    f"{location} copy source and destination differ"
                )
        if kind == "npu":
            for tensor_id in (*inputs, *outputs):
                tensor = lookup[tensor_id]
                if tensor.dtype not in _NPU_DTYPES:
                    raise StaticAotError(
                        f"{location} NPU tensor {tensor_id!r} uses "
                        f"unsupported dtype {tensor.dtype!r}"
                    )
        available.update(outputs)
        steps.append(
            StaticStep(
                kind=kind,
                symbol=symbol,
                generated_symbol=generated_symbol,
                inputs=inputs,
                outputs=outputs,
                npu_workspace_bytes=npu_workspace_bytes,
            )
        )

    for tensor in tensors:
        if tensor.storage == "output" and tensor.tensor_id not in available:
            raise StaticAotError(
                f"output tensor {tensor.tensor_id!r} is never produced"
            )
    generated_workspace_bytes = max(
        (step.npu_workspace_bytes for step in steps),
        default=0,
    )
    if generated_workspace_bytes != 0:
        generated_workspace_offset = _align_up(
            next_workspace_offset, _NPU_WORKSPACE_ALIGNMENT
        )
        steps = [
            dataclasses.replace(
                step,
                npu_workspace_offset=generated_workspace_offset,
            )
            if step.generated_symbol is not None
            else step
            for step in steps
        ]
        next_workspace_offset = (
            generated_workspace_offset + generated_workspace_bytes
        )
    workspace_bytes = _align_up(
        next_workspace_offset,
        _NPU_WORKSPACE_ALIGNMENT
        if generated_workspace_bytes != 0
        else _WORKSPACE_ALIGNMENT,
    )
    return StaticPlan(
        model_name=model_name,
        entry_symbol=entry_symbol,
        tensors=tuple(tensors),
        steps=tuple(steps),
        workspace_bytes=workspace_bytes,
    )


def _header_guard(stem: str) -> str:
    return model_artifacts.c_identifier(f"{stem}_static_aot_h").upper()


def build_static_aot_header(stem: str, plan: StaticPlan) -> bytes:
    """Build the public header for one static model scheduler."""

    guard = _header_guard(stem)
    prefix = model_artifacts.c_identifier(stem).upper()
    generated_include = (
        "#include <npu_generated_model.h>\n" if plan.has_generated_npu else ""
    )
    generated_declaration = ""
    if plan.has_generated_npu:
        generated_declaration = f"""\

int32_t {plan.entry_symbol}_generated(
    const npu_generated_model_platform_t *platform,
    const npu_static_aot_tensor_t *inputs,
    uint32_t input_count,
    npu_static_aot_tensor_t *outputs,
    uint32_t output_count,
    void *workspace,
    size_t workspace_bytes);"""
    persistent_declaration = ""
    if plan.persistent_generated_npu_step is not None:
        session_type = model_artifacts.c_identifier(f"{stem}_session_t")
        persistent_declaration = f"""\

typedef struct {{
    npu_generated_model_session_t npu;
    void *workspace;
    size_t workspace_bytes;
    uint8_t initialized;
    uint8_t reserved[7];
}} {session_type};

int32_t {plan.entry_symbol}_generated_init(
    {session_type} *session,
    const npu_generated_model_platform_t *platform,
    void *workspace,
    size_t workspace_bytes);

int32_t {plan.entry_symbol}_generated_run_token(
    {session_type} *session,
    const npu_static_aot_tensor_t *inputs,
    uint32_t input_count,
    npu_static_aot_tensor_t *outputs,
    uint32_t output_count);

int32_t {plan.entry_symbol}_generated_deinit(
    {session_type} *session);"""
    content = f"""\
#ifndef {guard}
#define {guard}

#include <stddef.h>
#include <stdint.h>
{generated_include}

#ifdef __cplusplus
extern "C" {{
#endif

#ifndef NPU_STATIC_AOT_TENSOR_DEFINED
#define NPU_STATIC_AOT_TENSOR_DEFINED
typedef struct {{
    void *data;
    size_t bytes;
}} npu_static_aot_tensor_t;
#endif

#define {prefix}_INPUT_COUNT {len(plan.inputs)}u
#define {prefix}_OUTPUT_COUNT {len(plan.outputs)}u
#define {prefix}_WORKSPACE_BYTES {plan.workspace_bytes}u
#define {prefix}_WORKSPACE_ALIGNMENT {plan.workspace_alignment}u

int32_t {plan.entry_symbol}(
    const npu_static_aot_tensor_t *inputs,
    uint32_t input_count,
    npu_static_aot_tensor_t *outputs,
    uint32_t output_count,
    void *workspace,
    size_t workspace_bytes);
{generated_declaration}
{persistent_declaration}

#ifdef __cplusplus
}}
#endif

#endif
"""
    return content.encode("ascii")


def _tensor_pointer_expression(stem: str, tensor: StaticTensor) -> str:
    if tensor.storage == "input":
        return f"inputs[{tensor.index}u].data"
    if tensor.storage == "output":
        return f"outputs[{tensor.index}u].data"
    if tensor.storage == "workspace":
        assert tensor.workspace_offset is not None
        return f"(void *)(workspace_bytes_base + {tensor.workspace_offset}u)"
    symbol = model_artifacts.c_identifier(
        f"{stem}_constant_{tensor.tensor_id}"
    )
    return f"(void *)(uintptr_t)(const void *){symbol}"


def build_static_aot_source(stem: str, plan: StaticPlan) -> bytes:
    """Build a runtime-independent straight-line C scheduler."""

    package_stem = model_artifacts.c_package_stem(stem)
    tensor_lookup = {tensor.tensor_id: tensor for tensor in plan.tensors}
    constants: list[str] = []
    for tensor in plan.tensors:
        if tensor.storage != "constant":
            continue
        symbol = model_artifacts.c_identifier(
            f"{stem}_constant_{tensor.tensor_id}"
        )
        c_type = _C_TYPES[tensor.dtype]
        scalar_count = (
            tensor.byte_count
            if tensor.dtype == "int4"
            else math.prod(tensor.shape)
        )
        constants.append(
            f"_Alignas({_WORKSPACE_ALIGNMENT}) static const {c_type} "
            f"{symbol}[{scalar_count}u] = {{\n"
            f"{_constant_c_rows(tensor)}\n"
            "};"
        )

    cpu_symbols: dict[str, tuple[str, ...]] = {}
    npu_symbols: set[str] = set()
    for step in plan.steps:
        if step.kind == "cpu":
            assert step.symbol is not None
            argument_types = tuple(
                _C_TYPES[tensor_lookup[tensor_id].dtype]
                for tensor_id in (*step.inputs, *step.outputs)
            )
            previous = cpu_symbols.setdefault(step.symbol, argument_types)
            if previous != argument_types:
                raise StaticAotError(
                    f"CPU symbol {step.symbol!r} is used with incompatible types"
                )
        elif step.kind == "npu":
            assert step.symbol is not None
            npu_symbols.add(step.symbol)
    cpu_declarations = []
    for symbol, argument_types in sorted(cpu_symbols.items()):
        parameters = ", ".join(
            f"{c_type} *argument_{index}"
            for index, c_type in enumerate(argument_types)
        )
        cpu_declarations.append(f"extern void {symbol}({parameters});")
    npu_declarations = [
        f"""\
extern int32_t {symbol}(
    DLTensor *const *inputs,
    int32_t num_inputs,
    DLTensor *const *outputs,
    int32_t num_outputs);"""
        for symbol in sorted(npu_symbols)
    ]

    shape_rows: list[str] = []
    npu_tensor_ids: set[str] = set()
    for step in plan.steps:
        if step.kind == "npu":
            npu_tensor_ids.update(step.inputs)
            npu_tensor_ids.update(step.outputs)
    for tensor_id in sorted(npu_tensor_ids):
        tensor = tensor_lookup[tensor_id]
        symbol = model_artifacts.c_identifier(
            f"{stem}_shape_{tensor.tensor_id}"
        )
        shape_rows.append(
            f"static int64_t {symbol}[{len(tensor.shape)}u] = "
            "{"
            + ", ".join(f"{dimension}ll" for dimension in tensor.shape)
            + "};"
        )

    validation_rows: list[str] = []
    for tensor in plan.inputs:
        validation_rows.append(
            f"    if (inputs[{tensor.index}u].data == NULL || "
            f"inputs[{tensor.index}u].bytes < {tensor.byte_count}u) {{\n"
            "        return NPU_STATIC_AOT_INVALID_TENSOR;\n"
            "    }"
        )
    for tensor in plan.outputs:
        validation_rows.append(
            f"    if (outputs[{tensor.index}u].data == NULL || "
            f"outputs[{tensor.index}u].bytes < {tensor.byte_count}u) {{\n"
            "        return NPU_STATIC_AOT_INVALID_TENSOR;\n"
            "    }"
        )

    execution_rows: list[str] = []
    for step_index, step in enumerate(plan.steps):
        if step.kind == "copy":
            source = tensor_lookup[step.inputs[0]]
            destination = tensor_lookup[step.outputs[0]]
            execution_rows.append(
                "    (void)memcpy("
                + _tensor_pointer_expression(stem, destination)
                + ", "
                + _tensor_pointer_expression(stem, source)
                + f", {source.byte_count}u);"
            )
            continue
        if step.kind == "cpu":
            assert step.symbol is not None
            arguments = [
                _tensor_pointer_expression(stem, tensor_lookup[tensor_id])
                for tensor_id in (*step.inputs, *step.outputs)
            ]
            execution_rows.append(
                f"    {step.symbol}(\n        "
                + ",\n        ".join(arguments)
                + ");"
            )
            continue

        assert step.symbol is not None
        input_names: list[str] = []
        output_names: list[str] = []
        tensor_rows: list[str] = []
        for role, tensor_ids, names in (
            ("input", step.inputs, input_names),
            ("output", step.outputs, output_names),
        ):
            for tensor_index, tensor_id in enumerate(tensor_ids):
                tensor = tensor_lookup[tensor_id]
                local = f"step_{step_index}_{role}_{tensor_index}"
                shape_symbol = model_artifacts.c_identifier(
                    f"{stem}_shape_{tensor.tensor_id}"
                )
                dtype_code, dtype_bits = _NPU_DTYPES[tensor.dtype]
                tensor_rows.append(
                    f"    DLTensor {local} = {{\n"
                    f"        {_tensor_pointer_expression(stem, tensor)},\n"
                    "        {kDLCPU, 0},\n"
                    f"        {len(tensor.shape)},\n"
                    f"        {{{dtype_code}u, {dtype_bits}u, 1u}},\n"
                    f"        {shape_symbol},\n"
                    "        NULL,\n"
                    "        0u,\n"
                    "    };"
                )
                names.append(f"&{local}")
        tensor_rows.append(
            f"    DLTensor *step_{step_index}_inputs[{max(1, len(input_names))}u] = "
            "{"
            + (", ".join(input_names) if input_names else "NULL")
            + "};"
        )
        tensor_rows.append(
            f"    DLTensor *step_{step_index}_outputs[{max(1, len(output_names))}u] = "
            "{"
            + (", ".join(output_names) if output_names else "NULL")
            + "};"
        )
        tensor_rows.append(
            f"    if ({step.symbol}(\n"
            f"            step_{step_index}_inputs, {len(input_names)},\n"
            f"            step_{step_index}_outputs, {len(output_names)}) != 0) {{\n"
            "        return NPU_STATIC_AOT_NPU_FAILURE;\n"
            "    }"
        )
        execution_rows.extend(tensor_rows)

    constant_source = "\n\n".join(constants)
    declarations = "\n\n".join(cpu_declarations + npu_declarations)
    shape_source = "\n".join(shape_rows)
    validation_source = "\n".join(validation_rows)
    execution_source = "\n".join(execution_rows)
    npu_runtime_include = (
        "#include <npu_tvm_runtime.h>\n" if npu_symbols else ""
    )
    if plan.workspace_bytes == 0:
        workspace_setup = """\
    (void)workspace;
    (void)workspace_bytes;"""
        workspace_validation = ""
    else:
        workspace_setup = """\
    uint8_t *workspace_bytes_base = (uint8_t *)workspace;
    (void)workspace_bytes_base;"""
        workspace_validation = f"""\
    if (workspace == NULL || workspace_bytes < {plan.workspace_bytes}u) {{
        return NPU_STATIC_AOT_WORKSPACE_TOO_SMALL;
    }}
    if (((uintptr_t)workspace % {_WORKSPACE_ALIGNMENT}u) != 0u) {{
        return NPU_STATIC_AOT_WORKSPACE_ALIGNMENT_ERROR;
    }}"""
    content = f"""\
#include "{package_stem}_static_aot.h"
{npu_runtime_include}

#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum {{
    NPU_STATIC_AOT_OK = 0,
    NPU_STATIC_AOT_INVALID_ARGUMENT = -1,
    NPU_STATIC_AOT_INVALID_TENSOR = -2,
    NPU_STATIC_AOT_WORKSPACE_TOO_SMALL = -3,
    NPU_STATIC_AOT_WORKSPACE_ALIGNMENT_ERROR = -4,
    NPU_STATIC_AOT_NPU_FAILURE = -5
}};

{declarations}

{constant_source}

{shape_source}

int32_t {plan.entry_symbol}(
    const npu_static_aot_tensor_t *inputs,
    uint32_t input_count,
    npu_static_aot_tensor_t *outputs,
    uint32_t output_count,
    void *workspace,
    size_t workspace_bytes)
{{
{workspace_setup}
    if (inputs == NULL || outputs == NULL ||
        input_count != {len(plan.inputs)}u ||
        output_count != {len(plan.outputs)}u) {{
        return NPU_STATIC_AOT_INVALID_ARGUMENT;
    }}
{validation_source}
{workspace_validation}
{execution_source}
    return NPU_STATIC_AOT_OK;
}}
"""
    return content.encode("ascii")


def build_generated_static_aot_source(stem: str, plan: StaticPlan) -> bytes:
    """Build a whole-model scheduler that calls generated driver sequences."""

    if not plan.has_generated_npu:
        raise StaticAotError("generated NPU source requires an NPU step")
    package_stem = model_artifacts.c_package_stem(stem)
    persistent_step = plan.persistent_generated_npu_step
    tensor_lookup = {tensor.tensor_id: tensor for tensor in plan.tensors}
    constants: list[str] = []
    for tensor in plan.tensors:
        if tensor.storage != "constant":
            continue
        symbol = model_artifacts.c_identifier(
            f"{stem}_constant_{tensor.tensor_id}"
        )
        c_type = _C_TYPES[tensor.dtype]
        scalar_count = (
            tensor.byte_count
            if tensor.dtype == "int4"
            else math.prod(tensor.shape)
        )
        constants.append(
            f"_Alignas({_WORKSPACE_ALIGNMENT}) static const {c_type} "
            f"{symbol}[{scalar_count}u] = {{\n"
            f"{_constant_c_rows(tensor)}\n"
            "};"
        )

    cpu_symbols: dict[str, tuple[str, ...]] = {}
    npu_symbols: set[str] = set()
    for step in plan.steps:
        if step.kind == "cpu":
            assert step.symbol is not None
            argument_types = tuple(
                _C_TYPES[tensor_lookup[tensor_id].dtype]
                for tensor_id in (*step.inputs, *step.outputs)
            )
            previous = cpu_symbols.setdefault(step.symbol, argument_types)
            if previous != argument_types:
                raise StaticAotError(
                    f"CPU symbol {step.symbol!r} is used with incompatible types"
                )
        elif step.kind == "npu":
            if step.generated_symbol is None:
                raise StaticAotError(
                    f"NPU step {step.symbol!r} has no generated driver entry"
                )
            npu_symbols.add(step.generated_symbol)
    declarations = []
    for symbol, argument_types in sorted(cpu_symbols.items()):
        parameters = ", ".join(
            f"{c_type} *argument_{index}"
            for index, c_type in enumerate(argument_types)
        )
        declarations.append(f"extern void {symbol}({parameters});")
    for symbol in sorted(npu_symbols):
        if persistent_step is not None:
            declarations.append(
                f"""\
extern int32_t {symbol}_init(
    npu_generated_model_session_t *session,
    const npu_generated_model_platform_t *platform,
    uint8_t *arena_cpu,
    uint64_t arena_physical,
    size_t arena_bytes);
extern int32_t {symbol}_run_token(
    npu_generated_model_session_t *session,
    const void *const *inputs,
    uint32_t input_count,
    void *const *outputs,
    uint32_t output_count);
extern int32_t {symbol}_deinit(
    npu_generated_model_session_t *session);"""
            )
        else:
            declarations.append(
                f"""\
extern int32_t {symbol}(
    const npu_generated_model_platform_t *platform,
    uint8_t *arena_cpu,
    uint64_t arena_physical,
    size_t arena_bytes,
    const void *const *inputs,
    uint32_t input_count,
    void *const *outputs,
    uint32_t output_count);"""
            )

    validation_rows: list[str] = []
    for tensor in plan.inputs:
        validation_rows.append(
            f"    if (inputs[{tensor.index}u].data == NULL || "
            f"inputs[{tensor.index}u].bytes < {tensor.byte_count}u) {{\n"
            "        return NPU_STATIC_AOT_INVALID_TENSOR;\n"
            "    }"
        )
    for tensor in plan.outputs:
        validation_rows.append(
            f"    if (outputs[{tensor.index}u].data == NULL || "
            f"outputs[{tensor.index}u].bytes < {tensor.byte_count}u) {{\n"
            "        return NPU_STATIC_AOT_INVALID_TENSOR;\n"
            "    }"
        )

    execution_rows: list[str] = []
    for step_index, step in enumerate(plan.steps):
        if step.kind == "copy":
            source = tensor_lookup[step.inputs[0]]
            destination = tensor_lookup[step.outputs[0]]
            execution_rows.append(
                "    if (platform->copy_memory(\n"
                "            platform->memory_context, "
                + _tensor_pointer_expression(stem, destination)
                + ", "
                + _tensor_pointer_expression(stem, source)
                + f", {source.byte_count}u) != 0) {{\n"
                "        return NPU_STATIC_AOT_MEMORY_FAILURE;\n"
                "    }"
            )
            continue
        if step.kind == "cpu":
            assert step.symbol is not None
            arguments = [
                _tensor_pointer_expression(stem, tensor_lookup[tensor_id])
                for tensor_id in (*step.inputs, *step.outputs)
            ]
            execution_rows.append(
                f"    {step.symbol}(\n        "
                + ",\n        ".join(arguments)
                + ");"
            )
            continue

        assert step.generated_symbol is not None
        assert step.npu_workspace_offset is not None
        input_values = ", ".join(
            _tensor_pointer_expression(stem, tensor_lookup[tensor_id])
            for tensor_id in step.inputs
        )
        output_values = ", ".join(
            _tensor_pointer_expression(stem, tensor_lookup[tensor_id])
            for tensor_id in step.outputs
        )
        npu_call = (
            f"{step.generated_symbol}_run_token(\n"
            "            &session->npu,\n"
            f"            step_{step_index}_inputs, {len(step.inputs)}u,\n"
            f"            step_{step_index}_outputs, {len(step.outputs)}u)"
            if persistent_step is not None
            else (
                f"{step.generated_symbol}(\n"
                "            platform,\n"
                f"            workspace_bytes_base + {step.npu_workspace_offset}u,\n"
                "            platform->workspace_physical_address + "
                f"{step.npu_workspace_offset}u,\n"
                f"            {step.npu_workspace_bytes}u,\n"
                f"            step_{step_index}_inputs, {len(step.inputs)}u,\n"
                f"            step_{step_index}_outputs, {len(step.outputs)}u)"
            )
        )
        execution_rows.append(
            f"    const void *step_{step_index}_inputs["
            f"{max(1, len(step.inputs))}u] = "
            "{"
            + (input_values if input_values else "NULL")
            + "};\n"
            f"    void *step_{step_index}_outputs["
            f"{max(1, len(step.outputs))}u] = "
            "{"
            + (output_values if output_values else "NULL")
            + "};\n"
            f"    if ({npu_call} "
            "!= NPU_DRV_OK) {\n"
            "        return NPU_STATIC_AOT_NPU_FAILURE;\n"
            "    }"
        )

    declarations_source = chr(10).join(declarations)
    constants_source = chr(10).join(constants)
    validation_source = chr(10).join(validation_rows)
    execution_source = chr(10).join(execution_rows)
    if persistent_step is not None:
        assert persistent_step.generated_symbol is not None
        assert persistent_step.npu_workspace_offset is not None
        session_type = model_artifacts.c_identifier(f"{stem}_session_t")
        content = f"""\
#include "{package_stem}_static_aot.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum {{
    NPU_STATIC_AOT_OK = 0,
    NPU_STATIC_AOT_INVALID_ARGUMENT = -1,
    NPU_STATIC_AOT_INVALID_TENSOR = -2,
    NPU_STATIC_AOT_WORKSPACE_TOO_SMALL = -3,
    NPU_STATIC_AOT_WORKSPACE_ALIGNMENT_ERROR = -4,
    NPU_STATIC_AOT_NPU_FAILURE = -5,
    NPU_STATIC_AOT_MEMORY_FAILURE = -6
}};

{declarations_source}

{constants_source}

int32_t {plan.entry_symbol}_generated_init(
    {session_type} *session,
    const npu_generated_model_platform_t *platform,
    void *workspace,
    size_t workspace_bytes)
{{
    int result;

    if (session == NULL || session->workspace != NULL ||
        session->workspace_bytes != 0u || session->initialized != 0u ||
        session->reserved[0] != 0u || session->reserved[1] != 0u ||
        session->reserved[2] != 0u || session->reserved[3] != 0u ||
        session->reserved[4] != 0u || session->reserved[5] != 0u ||
        session->reserved[6] != 0u || platform == NULL ||
        platform->driver == NULL || platform->copy_memory == NULL) {{
        return NPU_STATIC_AOT_INVALID_ARGUMENT;
    }}
    if (workspace == NULL || workspace_bytes < {plan.workspace_bytes}u) {{
        return NPU_STATIC_AOT_WORKSPACE_TOO_SMALL;
    }}
    if (((uintptr_t)workspace % {plan.workspace_alignment}u) != 0u ||
        (platform->workspace_physical_address %
         {plan.workspace_alignment}u) != 0u) {{
        return NPU_STATIC_AOT_WORKSPACE_ALIGNMENT_ERROR;
    }}
    if (platform->workspace_physical_address > NPU_DRV_PHYS_ADDR_MASK ||
        {plan.workspace_bytes - 1}u >
            NPU_DRV_PHYS_ADDR_MASK -
                platform->workspace_physical_address) {{
        return NPU_STATIC_AOT_WORKSPACE_ALIGNMENT_ERROR;
    }}
    result = {persistent_step.generated_symbol}_init(
        &session->npu, platform,
        (uint8_t *)workspace + {persistent_step.npu_workspace_offset}u,
        platform->workspace_physical_address +
            {persistent_step.npu_workspace_offset}u,
        {persistent_step.npu_workspace_bytes}u);
    if (result != NPU_DRV_OK) {{
        return NPU_STATIC_AOT_NPU_FAILURE;
    }}
    session->workspace = workspace;
    session->workspace_bytes = workspace_bytes;
    session->initialized = 1u;
    return NPU_STATIC_AOT_OK;
}}

int32_t {plan.entry_symbol}_generated_run_token(
    {session_type} *session,
    const npu_static_aot_tensor_t *inputs,
    uint32_t input_count,
    npu_static_aot_tensor_t *outputs,
    uint32_t output_count)
{{
    const npu_generated_model_platform_t *platform;
    uint8_t *workspace_bytes_base;

    if (session == NULL || session->initialized == 0u ||
        session->workspace == NULL || session->npu.initialized == 0u ||
        session->npu.platform == NULL || inputs == NULL || outputs == NULL ||
        input_count != {len(plan.inputs)}u ||
        output_count != {len(plan.outputs)}u) {{
        return NPU_STATIC_AOT_INVALID_ARGUMENT;
    }}
    platform = session->npu.platform;
    workspace_bytes_base = (uint8_t *)session->workspace;
    (void)platform;
    (void)workspace_bytes_base;
{validation_source}
{execution_source}
    return NPU_STATIC_AOT_OK;
}}

int32_t {plan.entry_symbol}_generated_deinit(
    {session_type} *session)
{{
    int result;

    if (session == NULL || session->initialized == 0u ||
        session->npu.initialized == 0u) {{
        return NPU_STATIC_AOT_INVALID_ARGUMENT;
    }}
    result = {persistent_step.generated_symbol}_deinit(&session->npu);
    (void)memset(session, 0, sizeof(*session));
    return result == NPU_DRV_OK
        ? NPU_STATIC_AOT_OK : NPU_STATIC_AOT_NPU_FAILURE;
}}

int32_t {plan.entry_symbol}_generated(
    const npu_generated_model_platform_t *platform,
    const npu_static_aot_tensor_t *inputs,
    uint32_t input_count,
    npu_static_aot_tensor_t *outputs,
    uint32_t output_count,
    void *workspace,
    size_t workspace_bytes)
{{
    {session_type} session = {{0}};
    int result = {plan.entry_symbol}_generated_init(
        &session, platform, workspace, workspace_bytes);

    if (result == NPU_STATIC_AOT_OK) {{
        result = {plan.entry_symbol}_generated_run_token(
            &session, inputs, input_count, outputs, output_count);
    }}
    if (session.initialized != 0u) {{
        int cleanup_result =
            {plan.entry_symbol}_generated_deinit(&session);
        if (result == NPU_STATIC_AOT_OK &&
            cleanup_result != NPU_STATIC_AOT_OK) {{
            result = cleanup_result;
        }}
    }}
    return result;
}}
"""
        return content.encode("ascii")

    content = f"""\
#include "{package_stem}_static_aot.h"

#include <stddef.h>
#include <stdint.h>

enum {{
    NPU_STATIC_AOT_OK = 0,
    NPU_STATIC_AOT_INVALID_ARGUMENT = -1,
    NPU_STATIC_AOT_INVALID_TENSOR = -2,
    NPU_STATIC_AOT_WORKSPACE_TOO_SMALL = -3,
    NPU_STATIC_AOT_WORKSPACE_ALIGNMENT_ERROR = -4,
    NPU_STATIC_AOT_NPU_FAILURE = -5,
    NPU_STATIC_AOT_MEMORY_FAILURE = -6
}};

{declarations_source}

{constants_source}

int32_t {plan.entry_symbol}_generated(
    const npu_generated_model_platform_t *platform,
    const npu_static_aot_tensor_t *inputs,
    uint32_t input_count,
    npu_static_aot_tensor_t *outputs,
    uint32_t output_count,
    void *workspace,
    size_t workspace_bytes)
{{
    uint8_t *workspace_bytes_base = (uint8_t *)workspace;

    if (platform == NULL || platform->driver == NULL ||
        platform->copy_memory == NULL ||
        inputs == NULL || outputs == NULL ||
        input_count != {len(plan.inputs)}u ||
        output_count != {len(plan.outputs)}u) {{
        return NPU_STATIC_AOT_INVALID_ARGUMENT;
    }}
{validation_source}
    if (workspace == NULL || workspace_bytes < {plan.workspace_bytes}u) {{
        return NPU_STATIC_AOT_WORKSPACE_TOO_SMALL;
    }}
    if (((uintptr_t)workspace % {plan.workspace_alignment}u) != 0u ||
        (platform->workspace_physical_address %
         {plan.workspace_alignment}u) != 0u) {{
        return NPU_STATIC_AOT_WORKSPACE_ALIGNMENT_ERROR;
    }}
    if (platform->workspace_physical_address > NPU_DRV_PHYS_ADDR_MASK ||
        {plan.workspace_bytes - 1}u >
            NPU_DRV_PHYS_ADDR_MASK -
                platform->workspace_physical_address) {{
        return NPU_STATIC_AOT_WORKSPACE_ALIGNMENT_ERROR;
    }}
{execution_source}
    return NPU_STATIC_AOT_OK;
}}
"""
    return content.encode("ascii")


def _plan_as_document(plan: StaticPlan) -> dict[str, Any]:
    tensors: list[dict[str, Any]] = []
    for tensor in plan.tensors:
        row: dict[str, Any] = {
            "id": tensor.tensor_id,
            "name": tensor.name,
            "shape": list(tensor.shape),
            "dtype": tensor.dtype,
            "storage": tensor.storage,
            "bytes": tensor.byte_count,
        }
        if tensor.index is not None:
            row["index"] = tensor.index
        if tensor.workspace_offset is not None:
            row["workspace_offset"] = tensor.workspace_offset
        if tensor.storage == "constant":
            row["data_hex"] = tensor.data.hex()
        tensors.append(row)
    return {
        "format_version": 1,
        "model_name": plan.model_name,
        "entry_symbol": plan.entry_symbol,
        "workspace_alignment": plan.workspace_alignment,
        "workspace_bytes": plan.workspace_bytes,
        "tensors": tensors,
        "steps": [
            {
                "kind": step.kind,
                **({"symbol": step.symbol} if step.symbol is not None else {}),
                **(
                    {
                        "generated_symbol": step.generated_symbol,
                        "npu_workspace_offset": step.npu_workspace_offset,
                        "npu_workspace_bytes": step.npu_workspace_bytes,
                    }
                    if step.generated_symbol is not None
                    else {}
                ),
                "inputs": list(step.inputs),
                "outputs": list(step.outputs),
            }
            for step in plan.steps
        ],
    }


def emit_static_aot_package(
    document: Mapping[str, Any],
    output_dir: Path,
    *,
    stem: str | None = None,
    cpu_kernel_source: str | bytes | None = None,
) -> dict[str, Any]:
    """Write a validated scheduler, optional CPU kernels, and a manifest."""

    plan = validate_static_plan(document)
    if stem is None:
        stem = model_artifacts.c_identifier(plan.model_name)
    else:
        stem = _require_identifier(stem, "stem")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    package_stem = model_artifacts.c_package_stem(stem)
    files: dict[str, bytes] = {
        f"{package_stem}_static_aot.h": build_static_aot_header(stem, plan),
        f"{package_stem}_static_aot.c": build_static_aot_source(stem, plan),
        f"{stem}.static_plan.json": model_artifacts.canonical_json(
            _plan_as_document(plan)
        ),
    }
    if plan.has_generated_npu:
        files[f"{stem}_generated.c"] = build_generated_static_aot_source(
            stem, plan
        )
    if cpu_kernel_source is not None:
        if isinstance(cpu_kernel_source, str):
            try:
                source_bytes = cpu_kernel_source.encode("ascii")
            except UnicodeEncodeError as error:
                raise StaticAotError(
                    "CPU kernel source must contain ASCII text"
                ) from error
        elif isinstance(cpu_kernel_source, bytes):
            source_bytes = cpu_kernel_source
            try:
                source_bytes.decode("ascii")
            except UnicodeDecodeError as error:
                raise StaticAotError(
                    "CPU kernel source must contain ASCII text"
                ) from error
        else:
            raise StaticAotError("CPU kernel source must be text or bytes")
        files[f"{stem}.cpu_kernels.c"] = source_bytes

    manifest_files = {
        file_name: {
            "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
        for file_name, content in sorted(files.items())
    }
    manifest = {
        "format_version": 1,
        "model_name": plan.model_name,
        "entry_symbol": plan.entry_symbol,
        "execution_mode": "fixed_shape_straight_line_c",
        "input_count": len(plan.inputs),
        "output_count": len(plan.outputs),
        "workspace_bytes": plan.workspace_bytes,
        "workspace_alignment": plan.workspace_alignment,
        "generated_entry_symbol": (
            f"{plan.entry_symbol}_generated"
            if plan.has_generated_npu
            else None
        ),
        "generated_persistent_session": (
            plan.persistent_generated_npu_step is not None
        ),
        "generated_init_symbol": (
            f"{plan.entry_symbol}_generated_init"
            if plan.persistent_generated_npu_step is not None
            else None
        ),
        "generated_run_token_symbol": (
            f"{plan.entry_symbol}_generated_run_token"
            if plan.persistent_generated_npu_step is not None
            else None
        ),
        "generated_deinit_symbol": (
            f"{plan.entry_symbol}_generated_deinit"
            if plan.persistent_generated_npu_step is not None
            else None
        ),
        "generated_npu_workspace_bytes": max(
            (step.npu_workspace_bytes for step in plan.steps),
            default=0,
        ),
        "constant_data_hex_byte_order": "little",
        "files": manifest_files,
        "target_runtime": [
            "C runtime",
            (
                "NPU thin driver and generated model sequence"
                if plan.has_generated_npu
                else "NPU driver and npu_tvm_runtime"
            ),
            "platform MMIO, DMA memory, and cache callbacks",
        ],
        "excluded_target_components": [
            "Relax VM",
            "libtvm_runtime",
            "tvm-ffi",
            "Python",
            "model compiler",
            *(
                ["npu_tvm_runtime for the generated entry"]
                if plan.has_generated_npu
                else []
            ),
        ],
    }
    files[f"{stem}.static_manifest.json"] = model_artifacts.canonical_json(
        manifest
    )
    optional_cpu_source = output_dir / f"{stem}.cpu_kernels.c"
    if cpu_kernel_source is None and (
        optional_cpu_source.is_file() or optional_cpu_source.is_symlink()
    ):
        optional_cpu_source.unlink()
    for file_name, content in files.items():
        npu_assembler.atomic_write(output_dir / file_name, content)
    return manifest


def _clean_static_compile_outputs(output_dir: Path) -> None:
    """Remove files owned by an earlier compile while preserving other files."""

    output_dir.mkdir(parents=True, exist_ok=True)
    for file_name in _STATIC_ROOT_OUTPUT_NAMES:
        path = output_dir / file_name
        if path.is_file() or path.is_symlink():
            path.unlink()
        elif path.exists():
            raise StaticAotError(
                f"cannot replace static AOT output directory {path}"
            )
    npu_dir = output_dir / "npu"
    if npu_dir.is_symlink():
        npu_dir.unlink()
    elif npu_dir.is_dir():
        shutil.rmtree(npu_dir)
    elif npu_dir.exists():
        raise StaticAotError(f"cannot replace NPU output directory {npu_dir}")


def _standalone_cpu_source(source: str) -> str:
    """Remove the TVM host prologue from raw, unpacked scalar C kernels."""

    dropped_prefixes = (
        '#include "tvm/runtime/base.h"',
        '#include "tvm/runtime/c_backend_api.h"',
        '#include "tvm/ffi/c_api.h"',
        '#include "tvm/ffi/extra/c_env_api.h"',
        "#define TVM_EXPORTS",
        "void* __tvm_ffi_",
    )
    body = "\n".join(
        line
        for line in source.splitlines()
        if not line.strip().startswith(dropped_prefixes)
    )
    forbidden_runtime_calls = (
        "TVMBackend",
        "TVMFFI",
        "TVMAPISetLastError",
        "__tvm_ffi_",
    )
    for marker in forbidden_runtime_calls:
        if marker in body:
            raise StaticAotError(
                f"TVM CPU kernel source still needs target runtime symbol {marker!r}"
            )
    return (
        "#include <math.h>\n"
        "#include <stdbool.h>\n"
        "#include <stddef.h>\n"
        "#include <stdint.h>\n"
        "#ifndef TVM_DLL\n"
        "#define TVM_DLL\n"
        "#endif\n\n"
        + body.strip()
        + "\n"
    )


def _raw_cpu_pipeline(tvm):
    """Return the scalar CPU pipeline without a packed-function ABI."""

    from tvm import s_tir, tirx

    return tvm.ir.transform.Sequential(
        [
            s_tir.transform.CanonicalizeLoop(),
            s_tir.transform.LowerInitBlock(),
            s_tir.transform.PlanAndUpdateBufferAllocationLocation(),
            s_tir.transform.ConvertBlocksToOpaque(),
            s_tir.transform.LowerMatchBuffer(),
            tirx.transform.StmtSimplify(),
            s_tir.transform.LowerOpaqueBlock(),
            tirx.transform.FlattenBuffer(),
            tirx.transform.BF16ComputeLegalize(),
            tirx.transform.NarrowDataType(32),
            s_tir.transform.LoopPartition(),
            s_tir.transform.InjectVirtualThread(),
            tirx.transform.StorageRewrite(),
            tirx.transform.UnrollLoop(),
            tirx.transform.StmtSimplify(),
            tirx.transform.RemoveNoOp(),
            s_tir.transform.RewriteUnsafeSelect(),
            tirx.transform.CommonSubexprElim(),
            tirx.transform.VerifyMemory(),
        ]
    )


def _externalize_cpu_primfunc(tvm, function):
    """Turn tensor arguments and internal allocations into direct pointers."""

    scratch_buffers: list[Any] = []

    def remove_allocations(node):
        if not isinstance(node, tvm.tirx.SBlock) or not node.alloc_buffers:
            return None
        scratch_buffers.extend(node.alloc_buffers)
        return tvm.tirx.SBlock(
            node.iter_vars,
            node.reads,
            node.writes,
            node.name_hint,
            node.body,
            node.init,
            [],
            node.match_buffers,
            node.annotations,
        )

    body = tvm.tirx.stmt_functor.ir_transform(
        function.body,
        None,
        remove_allocations,
        ["tirx.SBlock"],
    )
    parameters = []
    declarations = []

    def external_pointer(buffer, name):
        pointer = tvm.ir.Var(
            f"{name}_data",
            tvm.tirx.buffer_data_pointer_type(buffer),
        )
        parameters.append(pointer)
        declarations.append(tvm.tirx.DeclBuffer(buffer, data=pointer))

    for parameter in function.params:
        if not tvm.tirx.is_buffer_var(parameter):
            raise StaticAotError(
                "CPU PrimFunc scalar parameters are unsupported"
            )
        external_pointer(parameter, parameter.name)

    scratch: list[CpuScratch] = []
    seen_buffers: set[Any] = set(function.params)
    for index, buffer in enumerate(scratch_buffers):
        if buffer in seen_buffers:
            continue
        seen_buffers.add(buffer)
        scope = str(buffer.scope())
        if scope not in {"", "global"}:
            raise StaticAotError(
                f"CPU temporary buffer {buffer.name!r} uses unsupported "
                f"storage scope {scope!r}"
            )
        shape: list[int] = []
        for dimension in buffer.shape:
            if not isinstance(dimension, tvm.tirx.IntImm):
                raise StaticAotError(
                    f"CPU temporary buffer {buffer.name!r} has a symbolic shape"
                )
            value = int(dimension.value)
            if value <= 0:
                raise StaticAotError(
                    f"CPU temporary buffer {buffer.name!r} has a "
                    "non-positive dimension"
                )
            shape.append(value)
        dtype = str(buffer.dtype)
        _dtype_bits(dtype)
        external_pointer(buffer, str(buffer.name) or f"scratch_{index}")
        scratch.append(
            CpuScratch(
                name=str(buffer.name) or f"scratch_{index}",
                shape=tuple(shape) if shape else (1,),
                dtype=dtype,
            )
        )

    body = tvm.tirx.SeqStmt([*declarations, body])
    raw_function = tvm.tirx.PrimFunc(
        parameters,
        body,
        function.ret_type,
        function.attrs,
        function.span,
    )
    return raw_function, tuple(scratch)


def _tensor_descriptor(expr: Any, location: str) -> tuple[tuple[int, ...], str]:
    """Read one positive static tensor type without importing TVM globally."""

    import tvm
    from tvm.relax import TensorType

    tensor_type = getattr(expr, "ty", None)
    if not isinstance(tensor_type, TensorType) or tensor_type.shape is None:
        raise StaticAotError(f"{location} must have a tensor type")
    values = getattr(tensor_type.shape, "values", None)
    if values is None:
        raise StaticAotError(f"{location} must have a static shape")
    shape: list[int] = []
    for dimension in values:
        if not isinstance(dimension, tvm.tirx.IntImm):
            raise StaticAotError(f"{location} has a symbolic dimension")
        value = int(dimension.value)
        if value <= 0:
            raise StaticAotError(f"{location} has a non-positive dimension")
        shape.append(value)
    dtype = str(tensor_type.dtype)
    _dtype_bits(dtype)
    return tuple(shape), dtype


def _iter_var_bindings(function: Any):
    from tvm.relax import SeqExpr, VarBinding

    if not isinstance(function.body, SeqExpr):
        return
    for block in function.body.blocks:
        for binding in block.bindings:
            if isinstance(binding, VarBinding):
                yield binding


def _extract_static_plan(
    tvm,
    relax,
    module,
    external_artifacts: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], Any]:
    """Extract a static call list and the referenced TIR functions."""

    from tvm.ir import GlobalVar, Op
    from tvm.relax import Call, Constant, Function, SeqExpr, Tuple, Var
    from tvm.tirx import PrimFunc

    main_global = next(
        (
            global_var
            for global_var in module.get_global_vars()
            if global_var.name_hint == "main"
        ),
        None,
    )
    if main_global is None:
        raise StaticAotError("Relax module has no main function")
    main = module[main_global]
    if not isinstance(main, Function):
        raise StaticAotError("main must be a Relax function")

    tensor_rows: list[dict[str, Any]] = []
    tensor_by_expr: dict[Any, str] = {}
    tensor_by_id: dict[str, dict[str, Any]] = {}
    used_ids: set[str] = set()
    constant_index = 0

    def unique_id(preferred: str) -> str:
        candidate = model_artifacts.c_identifier(preferred or "tensor")
        suffix = 1
        while candidate in used_ids:
            candidate = f"{model_artifacts.c_identifier(preferred)}_{suffix}"
            suffix += 1
        used_ids.add(candidate)
        return candidate

    def add_tensor(
        expr: Any,
        preferred: str,
        storage: str,
        *,
        index: int | None = None,
        data_hex: str | None = None,
    ) -> str:
        shape, dtype = _tensor_descriptor(expr, preferred)
        tensor_id = unique_id(preferred)
        row: dict[str, Any] = {
            "id": tensor_id,
            "name": preferred,
            "shape": list(shape),
            "dtype": dtype,
            "storage": storage,
        }
        if index is not None:
            row["index"] = index
        if data_hex is not None:
            row["data_hex"] = data_hex
        tensor_rows.append(row)
        tensor_by_id[tensor_id] = row
        tensor_by_expr[expr] = tensor_id
        return tensor_id

    for index, param in enumerate(main.params):
        add_tensor(
            param,
            param.name or f"input_{index}",
            "input",
            index=index,
        )

    aliases: dict[Any, Any] = {}

    def resolve(expr: Any) -> Any:
        seen: set[Any] = set()
        while isinstance(expr, Var) and expr in aliases and expr not in seen:
            seen.add(expr)
            expr = aliases[expr]
        return expr

    def tensor_ref(expr: Any) -> str:
        nonlocal constant_index
        expr = resolve(expr)
        if expr in tensor_by_expr:
            return tensor_by_expr[expr]
        if isinstance(expr, Constant):
            array = expr.data.numpy()
            _, dtype = _tensor_descriptor(expr, f"constant_{constant_index}")
            if str(array.dtype) != dtype:
                raise StaticAotError(
                    f"constant_{constant_index} has NumPy dtype "
                    f"{array.dtype}, expected {dtype}"
                )
            little_endian_dtype = array.dtype.newbyteorder("<")
            array = array.astype(little_endian_dtype, copy=False)
            tensor_id = add_tensor(
                expr,
                f"constant_{constant_index}",
                "constant",
                data_hex=array.tobytes(order="C").hex(),
            )
            constant_index += 1
            return tensor_id
        raise StaticAotError(
            f"unsupported tensor expression {type(expr).__name__}"
        )

    steps: list[dict[str, Any]] = []
    cpu_functions: dict[Any, PrimFunc] = {}
    cpu_scratch: dict[Any, tuple[CpuScratch, ...]] = {}
    cpu_symbol_globals: dict[str, Any] = {}
    call_tir_op = Op.get("relax.call_tir")
    for binding in _iter_var_bindings(main):
        value = binding.value
        if isinstance(value, (Var, Constant)):
            aliases[binding.var] = value
            continue
        if not isinstance(value, Call):
            raise StaticAotError(
                f"main contains unsupported binding {type(value).__name__}"
            )
        output_id = add_tensor(
            binding.var,
            binding.var.name or f"value_{len(steps)}",
            "workspace",
        )
        if isinstance(value.op, GlobalVar):
            callee = module[value.op]
            if (
                not isinstance(callee, Function)
                or callee.attrs is None
                or str(callee.attrs.get("Codegen", "")) != "transformer_npu"
            ):
                raise StaticAotError(
                    f"main calls unsupported Relax function {value.op.name_hint!r}"
                )
            global_symbol = str(callee.attrs["global_symbol"])
            artifact = external_artifacts.get(global_symbol)
            if artifact is None:
                raise StaticAotError(
                    f"NPU artifact for {global_symbol!r} was not generated"
                )
            runtime_input_count = artifact.get("runtime_input_count")
            runtime_output_count = artifact.get("runtime_output_count")
            if (
                isinstance(runtime_input_count, bool)
                or not isinstance(runtime_input_count, int)
                or runtime_input_count < 0
            ):
                raise StaticAotError(
                    f"NPU artifact for {global_symbol!r} has no valid input count"
                )
            if (
                isinstance(runtime_output_count, bool)
                or not isinstance(runtime_output_count, int)
                or runtime_output_count != 1
            ):
                raise StaticAotError(
                    f"NPU artifact for {global_symbol!r} must produce one output"
                )
            if len(value.args) < runtime_input_count:
                raise StaticAotError(
                    f"NPU call {global_symbol!r} has fewer arguments than its "
                    "runtime interface"
                )
            generated_symbol = artifact.get("generated_entry_symbol")
            generated_workspace_bytes = artifact.get(
                "generated_workspace_bytes"
            )
            if (
                not isinstance(generated_symbol, str)
                or _C_IDENTIFIER.fullmatch(generated_symbol) is None
            ):
                raise StaticAotError(
                    f"NPU artifact for {global_symbol!r} has no valid "
                    "generated entry symbol"
                )
            if (
                isinstance(generated_workspace_bytes, bool)
                or not isinstance(generated_workspace_bytes, int)
                or generated_workspace_bytes <= 0
            ):
                raise StaticAotError(
                    f"NPU artifact for {global_symbol!r} has no valid "
                    "generated workspace size"
                )
            steps.append(
                {
                    "kind": "npu",
                    "symbol": str(artifact["entry_symbol"]),
                    "generated_symbol": generated_symbol,
                    "npu_workspace_bytes": generated_workspace_bytes,
                    "inputs": [
                        tensor_ref(argument)
                        for argument in value.args[:runtime_input_count]
                    ],
                    "outputs": [output_id],
                }
            )
            continue
        if value.op != call_tir_op:
            op_name = (
                value.op.name if isinstance(value.op, Op) else type(value.op).__name__
            )
            raise StaticAotError(
                f"CPU operation {op_name!r} was not converted to call_tir"
            )
        if len(value.args) not in {2, 3} or not isinstance(value.args[0], GlobalVar):
            raise StaticAotError("call_tir has an unsupported argument form")
        if len(value.args) == 3:
            tir_values = getattr(value.args[2], "values", ())
            if len(tir_values) != 0:
                raise StaticAotError("dynamic call_tir scalar arguments are unsupported")
        argument_tuple = value.args[1]
        if not isinstance(argument_tuple, Tuple):
            raise StaticAotError("call_tir tensor arguments must use an inline tuple")
        prim_func = module[value.args[0]]
        if not isinstance(prim_func, PrimFunc):
            raise StaticAotError("call_tir does not reference a PrimFunc")
        if len(prim_func.params) != len(argument_tuple.fields) + 1:
            raise StaticAotError(
                "CPU PrimFunc must receive input buffers followed by one output buffer"
            )
        if any(not tvm.tirx.is_buffer_var(param) for param in prim_func.params):
            raise StaticAotError("CPU PrimFunc scalar parameters are unsupported")
        symbol_attr = prim_func.attrs.get("global_symbol", None)
        symbol = str(symbol_attr) if symbol_attr is not None else value.args[0].name_hint
        _require_identifier(symbol, "CPU PrimFunc global_symbol")
        previous_global = cpu_symbol_globals.setdefault(symbol, value.args[0])
        if previous_global != value.args[0]:
            raise StaticAotError(
                f"multiple CPU PrimFuncs use global symbol {symbol!r}"
            )
        if value.args[0] not in cpu_functions:
            raw_function, scratch = _externalize_cpu_primfunc(tvm, prim_func)
            cpu_functions[value.args[0]] = raw_function
            cpu_scratch[value.args[0]] = scratch
        scratch_ids: list[str] = []
        for scratch_index, scratch in enumerate(cpu_scratch[value.args[0]]):
            scratch_id = unique_id(
                f"{binding.var.name or symbol}_{scratch.name}_"
                f"scratch_{scratch_index}"
            )
            scratch_row = {
                "id": scratch_id,
                "name": scratch.name,
                "shape": list(scratch.shape),
                "dtype": scratch.dtype,
                "storage": "workspace",
            }
            tensor_rows.append(scratch_row)
            tensor_by_id[scratch_id] = scratch_row
            scratch_ids.append(scratch_id)
        steps.append(
            {
                "kind": "cpu",
                "symbol": symbol,
                "inputs": [
                    tensor_ref(argument) for argument in argument_tuple.fields
                ],
                "outputs": [output_id, *scratch_ids],
            }
        )

    result = main.body.body if isinstance(main.body, SeqExpr) else main.body
    result_fields = result.fields if isinstance(result, Tuple) else [result]
    for output_index, result_expr in enumerate(result_fields):
        source_id = tensor_ref(result_expr)
        source_row = tensor_by_id[source_id]
        if source_row["storage"] == "workspace":
            source_row["storage"] = "output"
            source_row["index"] = output_index
            continue
        output_id = unique_id(f"output_{output_index}")
        output_row = {
            "id": output_id,
            "name": f"output_{output_index}",
            "shape": list(source_row["shape"]),
            "dtype": source_row["dtype"],
            "storage": "output",
            "index": output_index,
        }
        tensor_rows.append(output_row)
        tensor_by_id[output_id] = output_row
        steps.append(
            {
                "kind": "copy",
                "inputs": [source_id],
                "outputs": [output_id],
            }
        )

    tir_module = tvm.IRModule(cpu_functions)
    plan_document = {
        "format_version": 1,
        "model_name": "tvm_static_model",
        "entry_symbol": "tvm_static_model_run",
        "tensors": tensor_rows,
        "steps": steps,
    }
    validate_static_plan(plan_document)
    return plan_document, tir_module


def compile_relax_static_aot(
    input_path: Path,
    output_dir: Path,
    *,
    target_options: Mapping[str, int] | None = None,
    emit_raw: bool = False,
    calibration_profile: Path | Mapping[str, object] | None = None,
    quantize_float: bool = True,
) -> dict[str, Any]:
    """Compile one fixed-shape Relax module without a target-side Relax VM."""

    try:
        import tvm
        from tvm import relax
        from tvm.relax.backend.contrib.transformer_npu import (
            FloatQuantizationError,
            partition_for_transformer_npu,
            quantize_float_for_transformer_npu,
            set_artifact_callback,
        )
    except (ImportError, OSError) as error:
        raise StaticAotError(
            "TVM with the transformer_npu Relax backend is required"
        ) from error

    source = Path(input_path).read_text(encoding="utf-8")
    module = tvm.ir.load_json(source)
    if not isinstance(module, tvm.IRModule):
        raise StaticAotError("input must contain a serialized TVM IRModule")
    options = dict(target_options or {})
    tvm_relax_backend.target_from_codegen_options(options)
    output_dir = Path(output_dir)
    _clean_static_compile_outputs(output_dir)
    npu_dir = output_dir / "npu"
    callback = tvm_relax_backend.make_artifact_callback(
        artifact_dir=npu_dir,
        emit_raw=emit_raw,
        embed_artifacts=False,
    )

    optimized = relax.transform.FoldConstant()(module)
    optimized = relax.transform.EliminateCommonSubexpr()(optimized)
    optimized = relax.transform.DeadCodeElimination()(optimized)
    profile_name = None
    profile_source = b""
    if quantize_float:
        if calibration_profile is None:
            implicit_profile = Path(input_path).with_name(
                f"{Path(input_path).stem}.calibration.json"
            )
            if implicit_profile.is_file():
                calibration_profile = implicit_profile
        if isinstance(calibration_profile, Mapping):
            profile = dict(calibration_profile)
            profile_source = model_artifacts.canonical_json(profile)
            profile_name = "in_memory"
        elif calibration_profile is not None:
            profile_path = Path(calibration_profile)
            try:
                profile_source = profile_path.read_bytes()
                profile = json.loads(profile_source)
            except (OSError, json.JSONDecodeError) as error:
                raise StaticAotError(
                    f"cannot read calibration profile {profile_path}: {error}"
                ) from error
            profile_name = profile_path.name
        else:
            profile = {"format_version": 1, "tensors": {}}
        try:
            optimized = quantize_float_for_transformer_npu(
                optimized, profile
            )
        except FloatQuantizationError as error:
            raise StaticAotError(
                f"automatic INT8 conversion requires calibrated ranges: {error}"
            ) from error
        optimized = relax.transform.FoldConstant()(optimized)
        optimized = relax.transform.DeadCodeElimination()(optimized)
    partitioned = partition_for_transformer_npu(optimized)
    external_artifacts: dict[str, Mapping[str, Any]] = {}

    def collect_artifact(description, codegen_options):
        artifact = callback(description, codegen_options)
        symbol = str(description["attrs"]["global_symbol"])
        external_artifacts[symbol] = artifact
        return artifact

    previous_callback = set_artifact_callback(collect_artifact)
    try:
        relax.transform.RunCodegen(
            {"transformer_npu": options}
        )(partitioned)
    finally:
        set_artifact_callback(previous_callback)

    legalized = relax.transform.LegalizeOps()(partitioned)
    legalized = relax.transform.AttachGlobalSymbol()(legalized)
    plan_document, tir_module = _extract_static_plan(
        tvm, relax, legalized, external_artifacts
    )
    if len(tir_module.functions) != 0:
        with tvm.transform.PassContext(
            config={
                "tirx.disable_vectorize": True,
                "tirx.disable_cse_tir": False,
            }
        ):
            target = tvm.target.Target("c")
            lowered_module = tvm.tirx.transform.BindTarget(target)(tir_module)
            lowered_module = _raw_cpu_pipeline(tvm)(lowered_module)
            lowered_module = tvm.tirx.transform.LowerTVMBuiltin()(lowered_module)
            lowered_module = tvm.tirx.transform.LowerIntrin()(lowered_module)
            cpu_module = tvm.target.codegen.build_module(
                lowered_module,
                target,
            )
        if getattr(cpu_module, "imported_modules", ()):
            raise StaticAotError("CPU source unexpectedly contains device modules")
        cpu_source = _standalone_cpu_source(cpu_module.inspect_source())
    else:
        cpu_source = ""

    manifest = emit_static_aot_package(
        plan_document,
        output_dir,
        stem="tvm_static_model",
        cpu_kernel_source=cpu_source if cpu_source else None,
    )
    npu_assembler.atomic_write(
        output_dir / "partitioned_relax.json",
        tvm.ir.save_json(partitioned).encode("utf-8"),
    )
    summary = {
        "format_version": 1,
        "input": Path(input_path).name,
        "input_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "execution_mode": "fixed_shape_straight_line_c",
        "model_manifest": "tvm_static_model.static_manifest.json",
        "npu_directory": "npu",
        "npu_manifests": sorted(
            path.name for path in npu_dir.glob("*.manifest.json")
        ),
        "target_options": options,
        "float_quantization": {
            "enabled": quantize_float,
            "profile": profile_name,
            "profile_sha256": (
                hashlib.sha256(profile_source).hexdigest()
                if profile_source
                else None
            ),
        },
        "workspace_bytes": manifest["workspace_bytes"],
        "workspace_alignment": manifest["workspace_alignment"],
        "generated_entry_symbol": manifest["generated_entry_symbol"],
        "generated_persistent_session": manifest[
            "generated_persistent_session"
        ],
        "generated_init_symbol": manifest["generated_init_symbol"],
        "generated_run_token_symbol": manifest[
            "generated_run_token_symbol"
        ],
        "generated_deinit_symbol": manifest["generated_deinit_symbol"],
        "generated_entry_uses_npu_tvm_runtime": False,
        "target_uses_relax_vm": False,
        "target_uses_libtvm_runtime": False,
    }
    npu_assembler.atomic_write(
        output_dir / "tvm_npu_static_build.json",
        model_artifacts.canonical_json(summary),
    )
    return summary


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export a fixed-shape Relax graph as direct CPU kernel calls, "
            "NPU model C files, and a straight-line C scheduler."
        )
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output-dir", required=True, type=Path)
    parser.add_argument("--l1-base", type=model_artifacts.parse_cli_int)
    parser.add_argument("--l1-bytes", type=model_artifacts.parse_cli_int)
    parser.add_argument("--l1-banks", type=model_artifacts.parse_cli_int)
    parser.add_argument("--ddr-bytes", type=model_artifacts.parse_cli_int)
    parser.add_argument("--mt", type=model_artifacts.parse_cli_int)
    parser.add_argument("--kt", type=model_artifacts.parse_cli_int)
    parser.add_argument("--nt", type=model_artifacts.parse_cli_int)
    parser.add_argument("--array-rows", type=model_artifacts.parse_cli_int)
    parser.add_argument("--array-cols", type=model_artifacts.parse_cli_int)
    parser.add_argument("--task-entries", type=model_artifacts.parse_cli_int)
    parser.add_argument("--calibration-profile", type=Path)
    parser.add_argument(
        "--preserve-float",
        action="store_true",
        help="keep supported FP32 calls on the CPU instead of inserting INT8 QDQ",
    )
    parser.add_argument("--emit-raw", action="store_true")
    return parser.parse_args(argv)


def _target_options(args: argparse.Namespace) -> dict[str, int]:
    result: dict[str, int] = {}
    for name in (
        "l1_base",
        "l1_bytes",
        "l1_banks",
        "ddr_bytes",
        "mt",
        "kt",
        "nt",
        "array_rows",
        "array_cols",
        "task_entries",
    ):
        value = getattr(args, name)
        if value is not None:
            result[name] = value
    tvm_relax_backend.target_from_codegen_options(result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.input.is_file():
        raise StaticAotError(f"input is not a file: {args.input}")
    summary = compile_relax_static_aot(
        args.input,
        args.output_dir,
        target_options=_target_options(args),
        emit_raw=args.emit_raw,
        calibration_profile=args.calibration_profile,
        quantize_float=not args.preserve_float,
    )
    print(
        f"static_entry=tvm_static_model_run "
        f"generated_entry={summary['generated_entry_symbol']} "
        f"npu_subgraphs={len(summary['npu_manifests'])} "
        f"workspace_bytes={summary['workspace_bytes']}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        OSError,
        StaticAotError,
        tvm_relax_backend.RelaxBackendError,
        npu_assembler.CompileError,
    ) as error:
        raise SystemExit(f"TVM static AOT compilation failed: {error}") from error
