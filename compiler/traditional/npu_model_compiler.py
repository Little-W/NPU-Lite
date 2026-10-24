#!/usr/bin/env python3
"""Compile a high-level integer model graph and invoke the NPU assembler.

The model graph contains logical tensors and semantic operators.  It does not
contain device addresses, command identifiers, events, engine names, opcodes,
DMA records, or inline command fields.  This program derives those details and
emits a normalized low-level JSON IR for ``npu_assembler.py``.
"""

from __future__ import annotations

import argparse
import math
import re
import struct
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import npu_assembler
import conv_lowering
import l1_memory_scheduler
import l1_bank_allocator
import matrix_outer_product
from memory_access_hazards import subtract_access_interval
from resident_matrix_consumers import forward_resident_matrix_consumers
from direct_pipeline_partition import (
    compact_elementwise_tile_elements, matrix_complex_row_tile,
)
from direct_weight_prefetch import split_direct_panel_loads
import model_artifacts
from frontends import (
    FrontendError,
    detect_format,
    load_framework_document,
    options_from_namespace,
)


MODEL_SCHEMA_VERSION = 1
DTYPE_BITS = {"int4": 4, "int8": 8, "int16": 16, "int32": 32}
DTYPE_LIMITS = {
    "int4": (-8, 7),
    "int8": (-128, 127),
    "int16": (-32768, 32767),
    "int32": (-(1 << 31), (1 << 31) - 1),
}
MAX_RANK = 5
CMD_FIFO_MAX_BURST_COMMANDS = 8
DDR_REGION_SELECTORS = {
    "input": 1,
    "weight": 2,
    "work": 3,
    "output": 4,
    "kv": 5,
}
DDR_REGION_OFFSET_LIMIT = 1 << 24


class ModelCompileError(ValueError):
    """A stable high-level graph or lowering error."""


class L1CapacityError(ModelCompileError):
    """The requested L1 capacity cannot hold a required working set."""


@dataclass
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    dtype: str
    kind: str
    data: tuple[int, ...] | None = None
    producer: str | None = None
    consumers: list[str] = field(default_factory=list)
    layout: str = "linear"
    storage_bytes: int = 0
    l1_addr: int | None = None
    ddr_region: str | None = None
    ddr_offset: int | None = None
    alias_of: str | None = None
    storage_id: str | None = None
    allocation_bytes: int = 0
    reused_from: str | None = None
    first_task: int = 0
    last_task: int = 0


@dataclass
class OperatorInfo:
    name: str
    op_type: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attributes: dict[str, Any]
    source_index: int


@dataclass(frozen=True)
class TargetConfig:
    l1_base: int = 0x1000
    l1_bytes: int = 2 * 1024 * 1024
    l1_banks: int = 16
    ddr_bytes: int = 2 * 1024 * 1024
    axi_addr_bits: int = npu_assembler.AXI_ADDR_BITS
    mt: int = 8
    kt: int = 16
    nt: int = 8
    base_mul_rows: int = 16
    base_mul_cols: int = 16
    matrix_physical_pes: int = 16
    task_entries: int = 8
    # Eligible static Matrix operators use the Direct Array automatically.
    # The option remains available as an explicit diagnostic/fallback switch.
    direct_array_enable: bool = True
    l1_bank_coloring: bool = True

    @property
    def arithmetic_group_rows(self) -> int:
        return self.base_mul_rows // 4

    @property
    def arithmetic_group_columns(self) -> int:
        return self.base_mul_cols // 4

    @property
    def arithmetic_group_count(self) -> int:
        return (
            self.arithmetic_group_rows
            * self.arithmetic_group_columns
        )

    @property
    def outer_pe_count(self) -> int:
        # 与RTL的共享物理PE bank一致；普通Direct支持M/K两个方向分配plane。
        return self.matrix_physical_pes

    @property
    def legacy_outer_pe_count(self) -> int:
        # 特殊分组输出/不符合通用tile入口的命令仍复用plane0，不能虚报宽阵列。
        return min(16, self.matrix_physical_pes)

    @property
    def outer_base_multiplier_count(self) -> int:
        # Each PE contains eight shared 4x8 multiplier cells. They compose
        # 8/4/1 W4A8/INT8-or-W6A8/INT16 MACs per PE and cycle.
        return self.outer_pe_count * 8

    @property
    def l1_words_per_bank(self) -> int:
        return (self.l1_bytes // 8) // self.l1_banks


def l1_bank_statistics(target: TargetConfig) -> dict[str, Any]:
    """Describe the hardware-selected L1 bank organization.

    L1 addresses are allocated as contiguous byte ranges.  The RTL derives
    the bank from the 64-bit word address, so the compiler cannot select a
    bank independently of the address.
    """

    return {
        "bank_count": target.l1_banks,
        "word_bytes": 8,
        "words_per_bank": target.l1_words_per_bank,
        "bank_select_source": "hardware_word_address",
        "compiler_selects_bank": False,
        "read_ports_per_bank": 1,
        "write_ports_per_bank": 1,
        "bank_coloring": target.l1_bank_coloring,
        "bank_coloring_method": "independent_reader_base_phase",
    }


@dataclass
class VirtualTask:
    name: str
    engine: str
    opcode: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    descriptor: dict[str, Any]
    flags: dict[str, Any] = field(default_factory=dict)
    planning: dict[str, Any] = field(default_factory=dict)
    extra_after: tuple[str, ...] = ()
    high_level_node: str = ""
    # Optional byte ranges relative to a logical tensor.  A missing tensor in
    # these lists keeps the conservative whole-tensor dependency used by old
    # lowering paths.  Inline Matrix/Complex chunks populate the ranges so a
    # consumer may start as soon as its own producer chunk completes.
    read_spans: tuple[tuple[str, int, int], ...] = ()
    write_spans: tuple[tuple[str, int, int], ...] = ()


@dataclass(frozen=True)
class DirectGemmPlan:
    """One Direct Array GEMM with static matrix dimensions and layouts."""

    operator_name: str
    source_name: str
    weight_name: str
    destination_name: str
    packed_weight_name: str
    packed_a_name: str
    packed_c_name: str
    m: int
    n: int
    k: int
    dtype: str
    weight_dtype: str
    compact_a: bool
    compact_c: bool
    matrix_destination_name: str
    post_op_names: tuple[str, ...] = ()


@dataclass
class CompilationResult:
    source_name: str
    model_name: str
    tensors: dict[str, TensorInfo]
    operators: list[OperatorInfo]
    tasks: list[VirtualTask]
    low_ir: dict[str, Any]
    assembled_operations: list[npu_assembler.CompiledOperation]
    command_image: bytes
    constant_image: bytes
    runtime: dict[str, Any]


def fail(location: str, message: str) -> ModelCompileError:
    return ModelCompileError(f"{location}: {message}")


def as_object(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise fail(location, "must be a JSON object")
    return value


def as_list(value: Any, location: str) -> list[Any]:
    if not isinstance(value, list):
        raise fail(location, "must be a JSON array")
    return value


def as_name(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value:
        raise fail(location, "must be a non-empty string")
    return value


def parse_int(
    value: Any,
    location: str,
    minimum: int | None = None,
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
        raise fail(location, "must be an integer")
    if minimum is not None and result < minimum:
        raise fail(location, f"value {result} is less than {minimum}")
    if maximum is not None and result > maximum:
        raise fail(location, f"value {result} is greater than {maximum}")
    return result


def parse_float(value: Any, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise fail(location, "must be a finite JSON number")
    result = float(value)
    if not math.isfinite(result):
        raise fail(location, "must be finite")
    return result


def float_bits(value: float) -> int:
    """Return an IEEE-754 binary32 encoding used during graph lowering."""

    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def align_up(value: int, alignment: int) -> int:
    if alignment <= 0 or alignment & (alignment - 1):
        raise ValueError("alignment must be a positive power of two")
    return (value + alignment - 1) & ~(alignment - 1)


def product(shape: Iterable[int]) -> int:
    result = 1
    for dimension in shape:
        result *= dimension
    return result


def dtype_storage_bytes(dtype: str, elements: int) -> int:
    if dtype not in DTYPE_BITS:
        raise ValueError(f"unknown dtype {dtype}")
    bits = DTYPE_BITS[dtype]
    return (elements * bits + 7) // 8


def logical_tensor_bytes(shape: tuple[int, ...], dtype: str) -> int:
    if dtype == "int4":
        return product(shape[:-1]) * dtype_storage_bytes(dtype, shape[-1])
    return dtype_storage_bytes(dtype, product(shape))


def normalize_dtype(value: Any, location: str) -> str:
    if not isinstance(value, str):
        raise fail(location, "must be an integer dtype name")
    result = value.lower()
    if result not in DTYPE_BITS:
        raise fail(
            location,
            "supported dtypes are int4, int8, int16 and int32",
        )
    return result


def normalize_shape(value: Any, location: str) -> tuple[int, ...]:
    raw = as_list(value, location)
    if not raw or len(raw) > MAX_RANK:
        raise fail(location, f"rank must be in 1..{MAX_RANK}")
    return tuple(
        parse_int(item, f"{location}[{index}]", 1, 0xFFFFFFFF)
        for index, item in enumerate(raw)
    )


def flatten_values(value: Any, location: str) -> list[int]:
    result: list[int] = []

    def visit(item: Any, item_location: str) -> None:
        if isinstance(item, list):
            for index, child in enumerate(item):
                visit(child, f"{item_location}[{index}]")
            return
        if isinstance(item, bool) or not isinstance(item, int):
            raise fail(item_location, "constant data must contain integers")
        result.append(item)

    visit(value, location)
    return result


def named_records(value: Any, location: str) -> list[Mapping[str, Any]]:
    if value is None:
        return []
    if isinstance(value, list):
        return [
            as_object(item, f"{location}[{index}]")
            for index, item in enumerate(value)
        ]
    source = as_object(value, location)
    result: list[Mapping[str, Any]] = []
    for name, item in source.items():
        record = dict(as_object(item, f"{location}.{name}"))
        if "name" in record and record["name"] != name:
            raise fail(f"{location}.{name}.name", "does not match object key")
        record["name"] = name
        result.append(record)
    return result


def pair(value: Any, location: str, default: int = 1) -> tuple[int, int]:
    if value is None:
        return (default, default)
    if isinstance(value, int) and not isinstance(value, bool):
        item = parse_int(value, location, 1, 0xFFFF)
        return (item, item)
    raw = as_list(value, location)
    if len(raw) != 2:
        raise fail(location, "must contain two positive integers")
    return (
        parse_int(raw[0], f"{location}[0]", 1, 0xFFFF),
        parse_int(raw[1], f"{location}[1]", 1, 0xFFFF),
    )


def normalize_axis(value: Any, rank: int, location: str) -> int:
    axis = parse_int(value, location, -rank, rank - 1)
    return axis if axis >= 0 else rank + axis


def parse_tensor_declarations(
    document: Mapping[str, Any],
) -> tuple[dict[str, TensorInfo], dict[str, tuple[tuple[int, ...], str]]]:
    tensors: dict[str, TensorInfo] = {}
    declarations: dict[str, tuple[tuple[int, ...], str]] = {}

    for kind, field_name in (("input", "inputs"), ("constant", "constants")):
        for index, record in enumerate(
            named_records(document.get(field_name, []), field_name)
        ):
            location = f"{field_name}[{index}]"
            name = as_name(record.get("name"), f"{location}.name")
            if name in tensors:
                raise fail(f"{location}.name", f"duplicate tensor {name!r}")
            shape = normalize_shape(record.get("shape"), f"{location}.shape")
            dtype = normalize_dtype(record.get("dtype"), f"{location}.dtype")
            data: tuple[int, ...] | None = None
            if kind == "constant":
                if "data" not in record:
                    raise fail(f"{location}.data", "constant data is required")
                flattened = flatten_values(record["data"], f"{location}.data")
                if len(flattened) != product(shape):
                    raise fail(
                        f"{location}.data",
                        f"contains {len(flattened)} values; expected "
                        f"{product(shape)}",
                    )
                minimum, maximum = DTYPE_LIMITS[dtype]
                for value_index, item in enumerate(flattened):
                    if item < minimum or item > maximum:
                        raise fail(
                            f"{location}.data[{value_index}]",
                            f"value {item} is outside {dtype} range",
                        )
                data = tuple(flattened)
            tensor = TensorInfo(
                name=name,
                shape=shape,
                dtype=dtype,
                kind=kind,
                data=data,
                storage_bytes=logical_tensor_bytes(shape, dtype),
            )
            tensors[name] = tensor

    for index, record in enumerate(
        named_records(document.get("tensors", []), "tensors")
    ):
        location = f"tensors[{index}]"
        name = as_name(record.get("name"), f"{location}.name")
        if name in tensors or name in declarations:
            raise fail(f"{location}.name", f"duplicate tensor {name!r}")
        shape = normalize_shape(record.get("shape"), f"{location}.shape")
        dtype = normalize_dtype(record.get("dtype"), f"{location}.dtype")
        declarations[name] = (shape, dtype)
    return tensors, declarations


def parse_operators(document: Mapping[str, Any]) -> list[OperatorInfo]:
    source = as_list(document.get("operators"), "operators")
    if not source:
        raise fail("operators", "at least one operator is required")
    result: list[OperatorInfo] = []
    names: set[str] = set()
    for index, item in enumerate(source):
        location = f"operators[{index}]"
        record = as_object(item, location)
        name = as_name(record.get("name"), f"{location}.name")
        if name in names:
            raise fail(f"{location}.name", f"duplicate operator {name!r}")
        names.add(name)
        op_type = as_name(record.get("type"), f"{location}.type")
        inputs = tuple(
            as_name(value, f"{location}.inputs[{input_index}]")
            for input_index, value in enumerate(
                as_list(record.get("inputs"), f"{location}.inputs")
            )
        )
        outputs = tuple(
            as_name(value, f"{location}.outputs[{output_index}]")
            for output_index, value in enumerate(
                as_list(record.get("outputs"), f"{location}.outputs")
            )
        )
        if not outputs:
            raise fail(f"{location}.outputs", "must not be empty")
        attributes = dict(
            as_object(record.get("attributes", {}), f"{location}.attributes")
        )
        result.append(
            OperatorInfo(
                name=name,
                op_type=op_type,
                inputs=inputs,
                outputs=outputs,
                attributes=attributes,
                source_index=index,
            )
        )
    return result


def stable_topological_sort(
    tensors: Mapping[str, TensorInfo],
    operators: list[OperatorInfo],
) -> list[OperatorInfo]:
    producer: dict[str, int] = {}
    initial = set(tensors)
    for index, operator in enumerate(operators):
        for output in operator.outputs:
            if output in initial or output in producer:
                raise fail(
                    f"operators[{operator.source_index}].outputs",
                    f"tensor {output!r} has more than one producer",
                )
            producer[output] = index

    successors: list[list[int]] = [[] for _ in operators]
    indegree = [0 for _ in operators]
    for index, operator in enumerate(operators):
        dependencies: set[int] = set()
        for input_index, name in enumerate(operator.inputs):
            if name in initial:
                continue
            if name not in producer:
                raise fail(
                    f"operators[{operator.source_index}].inputs[{input_index}]",
                    f"unknown tensor {name!r}",
                )
            dependency = producer[name]
            if dependency == index:
                raise fail(
                    f"operators[{operator.source_index}]",
                    "operator reads its own output",
                )
            dependencies.add(dependency)
        indegree[index] = len(dependencies)
        for dependency in dependencies:
            successors[dependency].append(index)

    ready = [index for index, degree in enumerate(indegree) if degree == 0]
    ordered: list[OperatorInfo] = []
    while ready:
        ready.sort(key=lambda item: operators[item].source_index)
        current = ready.pop(0)
        ordered.append(operators[current])
        for successor in successors[current]:
            indegree[successor] -= 1
            if indegree[successor] == 0:
                ready.append(successor)
    if len(ordered) != len(operators):
        cyclic = [
            operators[index].name
            for index, degree in enumerate(indegree)
            if degree != 0
        ]
        raise fail("operators", f"graph contains a cycle involving {cyclic}")
    return ordered


def require_count(
    operator: OperatorInfo,
    inputs: int,
    outputs: int = 1,
) -> None:
    if len(operator.inputs) != inputs or len(operator.outputs) != outputs:
        raise fail(
            f"operator {operator.name}",
            f"{operator.op_type} requires {inputs} inputs and "
            f"{outputs} outputs",
        )


def declared_output(
    name: str,
    shape: tuple[int, ...],
    dtype: str,
    declarations: Mapping[str, tuple[tuple[int, ...], str]],
    operator: OperatorInfo,
) -> TensorInfo:
    if name in declarations:
        declared_shape, declared_dtype = declarations[name]
        if declared_shape != shape:
            raise fail(
                f"operator {operator.name}",
                f"output {name!r} shape is {shape}, declaration is "
                f"{declared_shape}",
            )
        if declared_dtype != dtype:
            raise fail(
                f"operator {operator.name}",
                f"output {name!r} dtype is {dtype}, declaration is "
                f"{declared_dtype}",
            )
    return TensorInfo(
        name=name,
        shape=shape,
        dtype=dtype,
        kind="intermediate",
        producer=operator.name,
        storage_bytes=logical_tensor_bytes(shape, dtype),
    )


def conv_output_shape(
    input_shape: tuple[int, ...],
    kernel_shape: tuple[int, ...],
    attributes: dict[str, Any],
    location: str,
) -> tuple[tuple[int, ...], tuple[int, int, int, int]]:
    try:
        geometry = conv_lowering.infer_conv2d(
            input_shape,
            kernel_shape,
            {
                key: value
                for key, value in attributes.items()
                if key
                in {
                    "strides",
                    "dilations",
                    "padding",
                    "groups",
                    "data_format",
                }
            },
        )
    except conv_lowering.ConvLoweringError as error:
        raise fail(location, str(error)) from error
    attributes["_strides"] = list(geometry.strides)
    attributes["_dilations"] = list(geometry.dilations)
    attributes["_pads"] = list(geometry.padding)
    return geometry.output_shape, geometry.padding


def infer_graph(
    tensors: dict[str, TensorInfo],
    declarations: Mapping[str, tuple[tuple[int, ...], str]],
    operators: list[OperatorInfo],
) -> None:
    for operator in operators:
        location = f"operator {operator.name}"
        inputs = [tensors[name] for name in operator.inputs]
        kind = operator.op_type.lower()
        output_shapes: list[tuple[int, ...]]
        output_dtype: str

        if kind in ("matmul", "linear"):
            require_count(operator, 2)
            left, right = inputs
            if len(left.shape) != 2 or len(right.shape) != 2:
                raise fail(location, "MatMul currently requires two rank-2 tensors")
            if left.dtype == "int4" and right.dtype == "int4":
                raise fail(
                    location,
                    "W4A4 Matrix multiplication is disabled; use INT8 activations with INT4 weights",
                )
            if left.shape[1] != right.shape[0]:
                raise fail(location, "MatMul K dimensions do not match")
            if left.dtype != right.dtype and not (
                left.dtype == "int8" and right.dtype == "int4"
            ):
                raise fail(
                    location,
                    "Matrix inputs must use the same dtype, except the "
                    "supported INT8-activation/INT4-weight Direct path",
                )
            output_dtype = normalize_dtype(
                operator.attributes.get("output_dtype", left.dtype),
                f"{location}.output_dtype",
            )
            output_shapes = [(left.shape[0], right.shape[1])]
        elif kind in ("gather", "take"):
            require_count(operator, 2)
            table, indices = inputs
            if table.kind != "constant" or len(table.shape) != 2:
                raise fail(
                    location,
                    "fixed-record Gather requires a rank-2 constant table",
                )
            if table.dtype not in ("int4", "int8", "int16"):
                raise fail(
                    location,
                    "Gather table must use INT4, INT8 or INT16",
                )
            if indices.dtype != "int32" or len(indices.shape) != 1:
                raise fail(
                    location,
                    "Gather indices must be a rank-1 INT32 tensor",
                )
            block_count = product(indices.shape)
            block_bytes = logical_tensor_bytes((table.shape[1],), table.dtype)
            if block_count > 256:
                raise fail(location, "one Gather supports at most 256 indices")
            if block_bytes > 4096:
                raise fail(location, "one Gather record must not exceed 4096 bytes")
            axis = normalize_axis(
                operator.attributes.get("axis", 0),
                len(table.shape),
                f"{location}.axis",
            )
            if axis != 0:
                raise fail(location, "fixed-record Gather requires axis 0")
            batch_dims = parse_int(
                operator.attributes.get("batch_dims", 0),
                f"{location}.batch_dims",
                0,
            )
            if batch_dims != 0:
                raise fail(location, "fixed-record Gather requires batch_dims 0")
            operator.attributes["_block_count"] = block_count
            operator.attributes["_block_bytes"] = block_bytes
            output_dtype = table.dtype
            output_shapes = [indices.shape + (table.shape[1],)]
        elif kind in ("add", "mul"):
            require_count(operator, 2)
            left, right = inputs
            if left.dtype != right.dtype:
                raise fail(
                    location,
                    f"{operator.op_type} inputs must use the same dtype",
                )
            if kind == "mul" and left.dtype not in (
                "int4",
                "int8",
                "int16",
            ):
                raise fail(
                    location,
                    "Mul inputs must use INT4, INT8 or INT16",
                )

            def is_feature_shape(
                candidate: tuple[int, ...],
                full: tuple[int, ...],
            ) -> bool:
                return (
                    len(full) >= 2
                    and candidate != full
                    and candidate[-1] == full[-1]
                    and product(candidate) == full[-1]
                )

            if left.shape == right.shape:
                shape = left.shape
            elif product(left.shape) == 1:
                shape = right.shape
            elif product(right.shape) == 1:
                shape = left.shape
            elif is_feature_shape(left.shape, right.shape):
                shape = right.shape
            elif is_feature_shape(right.shape, left.shape):
                shape = left.shape
            else:
                raise fail(
                    location,
                    f"{operator.op_type} supports equal shapes, one scalar, "
                    "or a feature vector matching the last dimension",
                )
            if kind == "mul":
                quantized = "quant_params" in operator.attributes
                output_dtype = normalize_dtype(
                    operator.attributes.get(
                        "output_dtype",
                        left.dtype if quantized else "int32",
                    ),
                    f"{location}.output_dtype",
                )
                expected_dtype = left.dtype if quantized else "int32"
                if output_dtype != expected_dtype:
                    raise fail(
                        location,
                        "quantized Mul output must preserve its input dtype"
                        if quantized
                        else "Mul output dtype must be INT32",
                    )
            else:
                output_dtype = left.dtype
            output_shapes = [shape]
        elif kind == "fp32mac":
            if len(inputs) not in (3, 4) or len(operator.outputs) != 1:
                raise fail(
                    location,
                    "FP32Mac requires source, scale, optional row scale, and accumulator",
                )
            source = inputs[0]
            scale = inputs[1]
            row_scale = inputs[2] if len(inputs) == 4 else None
            accumulator = inputs[-1]
            if any(tensor.dtype != "int32" for tensor in inputs):
                raise fail(
                    location,
                    "FP32Mac uses INT32 tensors as numeric INT32 or raw binary32 containers",
                )
            if source.shape != accumulator.shape:
                raise fail(
                    location,
                    "FP32Mac source and accumulator must have identical shapes",
                )
            if len(source.shape) < 2:
                raise fail(location, "FP32Mac requires rank-2 or higher tensors")
            rows, width = vector_dimensions(source.shape)
            if rows > 1 and width % 4:
                raise fail(
                    location,
                    "multi-row FP32Mac requires a feature width divisible by 4",
                )
            if scale.shape == source.shape:
                operator.attributes["src1_broadcast"] = "none"
            elif product(scale.shape) == width and scale.shape[-1] == width:
                operator.attributes["src1_broadcast"] = "feature"
            else:
                raise fail(
                    location,
                    "FP32Mac scale must match the source or contain one feature row",
                )
            if row_scale is not None and (
                len(row_scale.shape) < 2
                or product(row_scale.shape[:-1]) != rows
                or row_scale.shape[-1] != 4
            ):
                raise fail(
                    location,
                    "FP32Mac row scale must use one 16-byte record per row",
                )
            source0_is_int32 = operator.attributes.get("src0_i32", True)
            if not isinstance(source0_is_int32, bool):
                raise fail(f"{location}.src0_i32", "must be true or false")
            operator.attributes["src0_i32"] = source0_is_int32
            output_dtype = "int32"
            output_shapes = [source.shape]
        elif kind == "fp32reducemac":
            require_count(operator, 2)
            source, scale = inputs
            if source.dtype != "int32" or scale.dtype != "int32":
                raise fail(
                    location,
                    "FP32ReduceMac uses numeric INT32 partials and raw binary32 scales",
                )
            if source.shape != scale.shape or len(source.shape) not in (2, 3):
                raise fail(
                    location,
                    "FP32ReduceMac inputs must share rank-2 or rank-3 shape",
                )
            if len(source.shape) == 3:
                tiles, rows, width = source.shape
            else:
                rows = parse_int(
                    operator.attributes.get("rows"),
                    f"{location}.rows",
                    1,
                    32,
                )
                source_rows, width = source.shape
                if source_rows % rows:
                    raise fail(
                        location,
                        "FP32ReduceMac flattened rows must divide by rows",
                    )
                tiles = source_rows // rows
            if rows > 32 or width > 256:
                raise fail(
                    location,
                    "FP32ReduceMac requires rows<=32 and width<=256 per tile",
                )
            if width % 4:
                raise fail(
                    location,
                    "FP32ReduceMac tile width must be divisible by 4 for aligned slices",
                )
            output_dtype = "int32"
            output_shapes = [(tiles, width)]
        elif kind == "shortconvstateupdate":
            require_count(operator, 2)
            state, new_values = inputs
            if state.dtype != "int32" or new_values.dtype != "int32":
                raise fail(location, "ShortConv state and new values must use INT32")
            if len(state.shape) == 3 and state.shape[1] == 3:
                tiles, _history_rows, width = state.shape
            elif len(state.shape) == 2 and state.shape[0] % 3 == 0:
                tiles = state.shape[0] // 3
                width = state.shape[1]
            else:
                raise fail(
                    location,
                    "ShortConv state must use [tiles, 3, width] or [tiles*3, width] layout",
                )
            expected_new_shape = (tiles, width)
            if new_values.shape != expected_new_shape:
                raise fail(
                    location,
                    f"ShortConv new values must use shape {expected_new_shape}",
                )
            if width > 256 or width % 4:
                raise fail(
                    location,
                    "ShortConv state tile width must be <=256 and divisible by 4",
                )
            output_dtype = "int32"
            output_shapes = [state.shape]
        elif kind == "fp32sum":
            require_count(operator, 1)
            source = inputs[0]
            width = source.shape[-1]
            if source.dtype not in ("int16", "int32"):
                raise fail(
                    location,
                    "FP32Sum uses raw INT16/binary16 or INT32/binary32 input and binary32 output",
                )
            if normalize_axis(
                operator.attributes.get("axis", -1),
                len(source.shape),
                f"{location}.axis",
            ) != len(source.shape) - 1:
                raise fail(location, "FP32Sum supports only the last axis")
            if width > 4096 or product(source.shape[:-1]) != 1:
                raise fail(
                    location,
                    "FP32Sum supports one row of up to 4096 elements",
                )
            output_dtype = "int32"
            output_shapes = [source.shape[:-1] + (1,)]
        elif kind == "argmax":
            require_count(operator, 1)
            source = inputs[0]
            width = source.shape[-1]
            fp32_input = operator.attributes.get("fp32_input", False)
            if not isinstance(fp32_input, bool):
                raise fail(f"{location}.fp32_input", "must be true or false")
            operator.attributes["fp32_input"] = fp32_input
            if source.dtype not in ("int8", "int16", "int32"):
                raise fail(
                    location,
                    "ArgMax input requires INT8, INT16 or INT32",
                )
            if fp32_input and source.dtype != "int32":
                raise fail(
                    location,
                    "raw binary32 ArgMax requires an INT32 container",
                )
            if normalize_axis(
                operator.attributes.get("axis", -1),
                len(source.shape),
                f"{location}.axis",
            ) != len(source.shape) - 1:
                raise fail(location, "ArgMax supports only the last axis")
            rows = product(source.shape[:-1]) if source.shape[:-1] else 1
            if width > 256 and rows != 1:
                raise fail(
                    location,
                    "sliced ArgMax supports exactly one row",
                )
            keepdims = operator.attributes.get("keepdims", False)
            select_last = operator.attributes.get("select_last_index", False)
            if not isinstance(keepdims, bool):
                raise fail(f"{location}.keepdims", "must be true or false")
            if select_last is not False:
                raise fail(
                    f"{location}.select_last_index",
                    "must be false because hardware keeps the first maximum",
                )
            output_dtype = "int32"
            output_shapes = [
                source.shape[:-1] + (1,)
                if keepdims
                else (source.shape[:-1] or (1,))
            ]
        elif kind in ("reducesum", "reducemax", "reducesumsquare"):
            require_count(operator, 1)
            source = inputs[0]
            width = source.shape[-1]
            if source.dtype not in ("int8", "int16", "int32"):
                raise fail(
                    location,
                    "integer reduction requires INT8, INT16 or INT32",
                )
            if normalize_axis(
                operator.attributes.get("axis", -1),
                len(source.shape),
                f"{location}.axis",
            ) != len(source.shape) - 1:
                raise fail(
                    location,
                    "integer reduction supports only the last axis",
                )
            if width > 16384 or (
                width > 256 and product(source.shape[:-1]) != 1
            ):
                raise fail(
                    location,
                    "segmented reduction supports one row of up to 16384 elements",
                )
            maximum_input = 1 << (DTYPE_BITS[source.dtype] - 1)
            bound = parse_int(
                operator.attributes.get("input_abs_max", maximum_input),
                f"{location}.input_abs_max",
                0,
                maximum_input,
            )
            maximum = width * (
                bound * bound
                if kind == "reducesumsquare"
                else bound
            )
            if kind != "reducemax" and maximum > (1 << 31) - 1:
                raise fail(
                    location,
                    "integer reduction cannot prove an exact INT32 result; "
                    "provide a bounded input_abs_max quantization contract",
                )
            output_dtype = "int32"
            output_shapes = [source.shape[:-1] + (1,)]
        elif kind == "requantize":
            require_count(operator, 1)
            if inputs[0].dtype != "int32":
                raise fail(location, "Requantize input must use INT32")
            output_dtype = normalize_dtype(
                operator.attributes.get("output_dtype"),
                f"{location}.output_dtype",
            )
            if output_dtype not in ("int4", "int8", "int16"):
                raise fail(
                    location,
                    "Requantize output must use INT4, INT8 or INT16",
                )
            output_shapes = [inputs[0].shape]
        elif kind == "fp32requantize":
            require_count(operator, 1)
            if inputs[0].dtype != "int32":
                raise fail(
                    location,
                    "FP32Requantize input must use an INT32 raw binary32 container",
                )
            output_dtype = normalize_dtype(
                operator.attributes.get("output_dtype"),
                f"{location}.output_dtype",
            )
            if output_dtype not in ("int4", "int8", "int16"):
                raise fail(
                    location,
                    "FP32Requantize output must use INT4, INT8 or INT16",
                )
            output_shapes = [inputs[0].shape]
        elif kind in ("relu", "sigmoid", "tanh", "silu"):
            require_count(operator, 1)
            output_dtype = inputs[0].dtype
            output_shapes = [inputs[0].shape]
        elif kind in ("softmax", "gelu"):
            require_count(operator, 1)
            source = inputs[0]
            axis = normalize_axis(
                operator.attributes.get("axis", -1),
                len(source.shape),
                f"{location}.axis",
            )
            if axis != len(source.shape) - 1:
                raise fail(location, f"{operator.op_type} supports the last axis")
            output_dtype = source.dtype
            output_shapes = [source.shape]
        elif kind == "rope":
            require_count(operator, 2)
            source, coefficients = inputs
            if source.dtype != "int16" or coefficients.dtype != "int16":
                raise fail(location, "RoPE input and coefficients must use INT16")
            if source.shape != coefficients.shape:
                raise fail(
                    location,
                    "RoPE coefficients must have the same shape as the input",
                )
            if len(source.shape) < 2 or source.shape[-1] % 2:
                raise fail(
                    location,
                    "RoPE requires an even last dimension and rank at least 2",
                )
            if source.shape[-1] > 256:
                raise fail(location, "RoPE head width must not exceed 256")
            output_dtype = "int16"
            output_shapes = [source.shape]
        elif kind in ("layernorm", "rmsnorm"):
            require_count(operator, 3 if kind == "layernorm" else 2)
            source, gamma = inputs[:2]
            beta = inputs[2] if kind == "layernorm" else None
            operation_name = "LayerNorm" if kind == "layernorm" else "RMSNorm"
            if len(source.shape) < 2:
                raise fail(
                    location,
                    f"{operation_name} input rank must be at least 2",
                )
            axis = normalize_axis(
                operator.attributes.get("axis", -1),
                len(source.shape),
                f"{location}.axis",
            )
            if axis != len(source.shape) - 1:
                raise fail(location, f"{operation_name} supports the last axis")
            expected = (source.shape[-1],)
            if gamma.shape != expected:
                raise fail(location, "gamma must match the last dimension")
            if beta is not None and beta.shape != expected:
                raise fail(location, "beta must match the last dimension")
            if source.dtype != gamma.dtype or (
                beta is not None and source.dtype != beta.dtype
            ):
                raise fail(
                    location,
                    f"{operation_name} tensors must use the same dtype",
                )
            output_dtype = source.dtype
            output_shapes = [source.shape]
        elif kind == "reshape":
            require_count(operator, 1)
            raw_shape = as_list(
                operator.attributes.get("shape"), f"{location}.shape"
            )
            inferred_index: int | None = None
            shape_values: list[int] = []
            for index, item in enumerate(raw_shape):
                value = parse_int(item, f"{location}.shape[{index}]", -1)
                if value == -1:
                    if inferred_index is not None:
                        raise fail(location, "Reshape permits one inferred dimension")
                    inferred_index = index
                    shape_values.append(1)
                elif value == 0:
                    raise fail(location, "Reshape dimensions must not be zero")
                else:
                    shape_values.append(value)
            source_elements = product(inputs[0].shape)
            fixed = product(shape_values)
            if inferred_index is not None:
                if fixed == 0 or source_elements % fixed:
                    raise fail(location, "Reshape inferred dimension is not integral")
                shape_values[inferred_index] = source_elements // fixed
            if product(shape_values) != source_elements:
                raise fail(location, "Reshape changes the element count")
            output_dtype = inputs[0].dtype
            output_shapes = [tuple(shape_values)]
        elif kind == "transpose":
            require_count(operator, 1)
            source = inputs[0]
            raw = as_list(operator.attributes.get("perm"), f"{location}.perm")
            perm = tuple(
                parse_int(item, f"{location}.perm[{index}]", 0, len(source.shape) - 1)
                for index, item in enumerate(raw)
            )
            if len(perm) != len(source.shape) or sorted(perm) != list(
                range(len(source.shape))
            ):
                raise fail(location, "Transpose perm must contain every axis once")
            operator.attributes["_perm"] = list(perm)
            output_dtype = source.dtype
            output_shapes = [tuple(source.shape[index] for index in perm)]
        elif kind == "concat":
            if len(inputs) < 2:
                raise fail(location, "Concat requires at least two inputs")
            require_count(operator, len(inputs))
            rank = len(inputs[0].shape)
            axis = normalize_axis(
                operator.attributes.get("axis", -1),
                rank,
                f"{location}.axis",
            )
            if any(item.dtype != inputs[0].dtype for item in inputs):
                raise fail(location, "Concat inputs must use the same dtype")
            dimensions = list(inputs[0].shape)
            dimensions[axis] = 0
            for item in inputs:
                if len(item.shape) != rank:
                    raise fail(location, "Concat input ranks do not match")
                for dimension in range(rank):
                    if dimension != axis and item.shape[dimension] != inputs[0].shape[dimension]:
                        raise fail(location, "Concat non-axis dimensions do not match")
                dimensions[axis] += item.shape[axis]
            operator.attributes["_axis"] = axis
            output_dtype = inputs[0].dtype
            output_shapes = [tuple(dimensions)]
        elif kind == "multiheadattention":
            require_count(operator, 5)
            source, weight_q, weight_k, weight_v, weight_o = inputs
            if len(source.shape) != 2:
                raise fail(location, "MultiHeadAttention input must be [tokens,width]")
            tokens, width = source.shape
            expected = (width, width)
            for weight in (weight_q, weight_k, weight_v, weight_o):
                if weight.shape != expected:
                    raise fail(location, "all attention weights must be [width,width]")
                if weight.dtype != source.dtype:
                    raise fail(location, "attention tensors must use the same dtype")
            heads = parse_int(
                operator.attributes.get("num_heads"),
                f"{location}.num_heads",
                1,
                255,
            )
            if width % heads:
                raise fail(location, "width must be divisible by num_heads")
            operator.attributes["_head_width"] = width // heads
            operator.attributes["_tokens"] = tokens
            output_dtype = source.dtype
            output_shapes = [source.shape]
        elif kind == "conv2d":
            if len(inputs) not in (2, 3):
                raise fail(location, "Conv2D requires input, kernel and optional bias")
            require_count(operator, len(inputs))
            source, kernel = inputs[:2]
            if source.dtype != kernel.dtype:
                raise fail(location, "Conv2D input and kernel must use the same dtype")
            shape, _ = conv_output_shape(
                source.shape, kernel.shape, operator.attributes, location
            )
            if len(inputs) == 3:
                bias = inputs[2]
                if bias.shape != (shape[-1],) or bias.dtype != "int32":
                    raise fail(location, "Conv2D bias must be INT32 with shape [Cout]")
            output_dtype = normalize_dtype(
                operator.attributes.get("output_dtype", source.dtype),
                f"{location}.output_dtype",
            )
            output_shapes = [shape]
        else:
            raise fail(location, f"unsupported operator type {operator.op_type!r}")

        if len(output_shapes) != len(operator.outputs):
            raise fail(location, "internal output count error")
        for name, shape in zip(operator.outputs, output_shapes):
            tensors[name] = declared_output(
                name, shape, output_dtype, declarations, operator
            )
        for source in inputs:
            source.consumers.append(operator.name)


def parse_model_document(
    document: Mapping[str, Any],
) -> tuple[str, dict[str, TensorInfo], list[OperatorInfo], tuple[str, ...]]:
    version = parse_int(
        document.get("schema_version"),
        "schema_version",
        MODEL_SCHEMA_VERSION,
        MODEL_SCHEMA_VERSION,
    )
    if version != MODEL_SCHEMA_VERSION:
        raise fail("schema_version", f"unsupported version {version}")
    model = as_object(document.get("model"), "model")
    model_name = as_name(model.get("name"), "model.name")
    tensors, declarations = parse_tensor_declarations(document)
    operators = stable_topological_sort(tensors, parse_operators(document))
    infer_graph(tensors, declarations, operators)
    outputs = tuple(
        as_name(value, f"outputs[{index}]")
        for index, value in enumerate(as_list(document.get("outputs"), "outputs"))
    )
    if not outputs:
        raise fail("outputs", "at least one model output is required")
    for index, name in enumerate(outputs):
        if name not in tensors:
            raise fail(f"outputs[{index}]", f"unknown tensor {name!r}")
        tensors[name].kind = "output"
    unused = set(declarations) - set(tensors)
    if unused:
        raise fail("tensors", f"unused declarations: {sorted(unused)}")
    return model_name, tensors, operators, outputs


def pack_integer_values(values: Sequence[int], dtype: str) -> bytes:
    """Pack signed integer values in the device's little-endian order."""

    if dtype == "int4":
        packed = bytearray((len(values) + 1) // 2)
        for index, value in enumerate(values):
            if value < -8 or value > 7:
                raise ValueError("INT4 value is outside signed range -8..7")
            packed[index // 2] |= (value & 0xF) << (4 * (index & 1))
        return bytes(packed)
    if dtype == "int8":
        return bytes(value & 0xFF for value in values)
    if dtype == "int16":
        return b"".join(struct.pack("<h", value) for value in values)
    if dtype == "int32":
        return b"".join(struct.pack("<i", value) for value in values)
    raise ValueError(f"unsupported dtype {dtype}")


def pack_linear_tensor_values(
    values: Sequence[int],
    shape: tuple[int, ...],
    dtype: str,
) -> bytes:
    if len(values) != product(shape):
        raise ValueError("linear tensor value count does not match shape")
    if dtype != "int4":
        return pack_integer_values(values, dtype)
    row_elements = shape[-1]
    return b"".join(
        pack_integer_values(values[start : start + row_elements], dtype)
        for start in range(0, len(values), row_elements)
    )


def pack_matrix_b_values(
    values: Sequence[int],
    rows: int,
    columns: int,
    dtype: str,
    target: TargetConfig,
) -> bytes:
    """Pack a row-major KxN matrix into the Matrix-B tile order."""

    if len(values) != rows * columns:
        raise ValueError("Matrix-B value count does not match shape")
    k_tiles = (rows + target.kt - 1) // target.kt
    n_tiles = (columns + target.nt - 1) // target.nt
    padded = [0] * (
        k_tiles * n_tiles * target.kt * target.nt
    )
    for row in range(rows):
        for column in range(columns):
            k_outer = row // target.kt
            n_outer = column // target.nt
            k_inner = row % target.kt
            n_inner = column % target.nt
            packed_index = (
                (
                    (
                        k_outer * n_tiles + n_outer
                    )
                    * target.kt
                    + k_inner
                )
                * target.nt
                + n_inner
            )
            padded[packed_index] = values[row * columns + column]
    return pack_integer_values(padded, dtype)


class ConstantArena:
    """Compile-time constant bytes with identical DDR/L1 relative offsets."""

    def __init__(self, target: TargetConfig) -> None:
        self.target = target
        self.image = bytearray()
        self.entries: dict[str, tuple[int, int, str, str]] = {}

    def add_bytes(
        self,
        name: str,
        content: bytes,
        dtype: str,
        layout: str,
        alignment: int,
    ) -> int:
        if name in self.entries:
            old_offset, old_bytes, old_dtype, old_layout = self.entries[name]
            if (
                old_bytes != len(content)
                or old_dtype != dtype
                or old_layout != layout
                or bytes(self.image[old_offset : old_offset + old_bytes])
                != content
            ):
                raise fail("constants", f"incompatible uses of {name!r}")
            return old_offset
        offset = align_up(len(self.image), alignment)
        if offset > len(self.image):
            self.image.extend(b"\0" * (offset - len(self.image)))
        self.image.extend(content)
        self.entries[name] = (offset, len(content), dtype, layout)
        return offset

    def add_linear(self, tensor: TensorInfo) -> int:
        if tensor.data is None:
            raise ValueError("constant data is absent")
        return self.add_bytes(
            tensor.name,
            pack_linear_tensor_values(
                tensor.data, tensor.shape, tensor.dtype
            ),
            tensor.dtype,
            "linear",
            64,
        )

    def add_matrix_b(
        self,
        tensor: TensorInfo,
        rows: int,
        columns: int,
        values: Sequence[int] | None = None,
    ) -> int:
        source = tensor.data if values is None else tuple(values)
        if source is None:
            raise ValueError("constant data is absent")
        content = pack_matrix_b_values(
            source,
            rows,
            columns,
            tensor.dtype,
            self.target,
        )
        return self.add_bytes(
            tensor.name,
            content,
            tensor.dtype,
            f"matrix_b:{rows}x{columns}",
            256,
        )

    def add_requant(self, shift: int) -> str:
        checked = parse_int(shift, "requant shift", 0, 31)
        name = f"__requant_shift_{checked}"
        self.add_bytes(
            name,
            struct.pack("<IB3x", 1, checked),
            "int32",
            "requant",
            8,
        )
        return name

    def finalize(self) -> bytes:
        final_bytes = align_up(len(self.image), 64)
        if final_bytes > len(self.image):
            self.image.extend(b"\0" * (final_bytes - len(self.image)))
        return bytes(self.image)


def matrix_constant_requirements(
    tensors: Mapping[str, TensorInfo],
    operators: Sequence[OperatorInfo],
) -> dict[str, tuple[int, int, tuple[int, ...] | None]]:
    requirements: dict[str, tuple[int, int, tuple[int, ...] | None]] = {}

    def require(
        name: str,
        rows: int,
        columns: int,
        values: tuple[int, ...] | None = None,
    ) -> None:
        tensor = tensors[name]
        if tensor.kind != "constant":
            raise fail(
                "operators",
                f"Matrix B tensor {name!r} must be a compile-time constant",
            )
        request = (rows, columns, values)
        previous = requirements.get(name)
        if previous is not None and previous != request:
            raise fail(
                "operators",
                f"constant {name!r} is used with incompatible Matrix "
                "shapes or compile-time scaling",
            )
        requirements[name] = request

    for operator in operators:
        kind = operator.op_type.lower()
        if kind in ("matmul", "linear"):
            weight = tensors[operator.inputs[1]]
            require(weight.name, weight.shape[0], weight.shape[1])
        elif kind == "multiheadattention":
            query_name = operator.inputs[1]
            key_name = operator.inputs[2]
            query = tensors[query_name]
            key = tensors[key_name]
            score_scale = parse_float(
                operator.attributes.get("score_scale", 1.0),
                f"operator {operator.name}.score_scale",
            )
            heads = parse_int(
                operator.attributes.get("num_heads"),
                f"operator {operator.name}.num_heads",
                1,
            )
            (
                _softmax_scale,
                query_weight_scale,
                key_weight_scale,
            ) = attention_score_scale_plan(
                score_scale,
                tensors[operator.inputs[0]].dtype,
                f"operator {operator.name}.score_scale",
                query_values=query.data,
                key_values=key.data,
                width=query.shape[0],
                heads=heads,
                query_dtype=query.dtype,
                key_dtype=key.dtype,
            )
            for name, tensor, projection_weight_scale in (
                (query_name, query, query_weight_scale),
                (key_name, key, key_weight_scale),
            ):
                values = (
                    None
                    if projection_weight_scale is None
                    else scale_integer_values(
                        tensor.data or (),
                        projection_weight_scale,
                        tensor.dtype,
                    )
                )
                require(
                    name,
                    tensor.shape[0],
                    tensor.shape[1],
                    values,
                )
            for name in operator.inputs[3:5]:
                weight = tensors[name]
                require(name, weight.shape[0], weight.shape[1])
        elif kind == "conv2d":
            kernel = tensors[operator.inputs[1]]
            if kernel.data is None:
                raise fail(
                    f"operator {operator.name}",
                    "Conv2D kernel must be a constant",
                )
            matrix = conv_lowering.conv_kernel_to_matrix(
                kernel.data, kernel.shape
            )
            require(
                kernel.name,
                matrix.rows,
                matrix.columns,
                matrix.values,
            )
    return requirements


DIRECT_PANEL_TILE = 16
DIRECT_GEMM_MAX_K = 16384
DIRECT_GEMM_W4A8_MAX_K = 4096


def direct_panel_group_count(
    k: int,
    dtype: str,
    weight_dtype: str | None = None,
) -> int:
    if dtype == "int8" and weight_dtype == "int4":
        return (k + 7) // 8
    if dtype == "int8":
        return (k + 3) // 4
    if dtype == "int16":
        return k
    raise ValueError("DIRECT_GEMM accepts INT8 or INT16 activations")


def direct_gemm_k_chunks(
    k: int,
    dtype: str,
    compact_m: int | None = None,
    weight_dtype: str | None = None,
) -> tuple[tuple[int, int], ...]:
    """Return address-aligned K chunks accepted by one Direct instruction.

    A compact W4A8 activation group occupies ``tile_m * 8`` bytes. If the
    logical M has a partial final tile, each noninitial K chunk must begin on
    a group whose byte offset remains 64-byte aligned for that shortest tile.
    """

    if k <= 0:
        raise ValueError("DIRECT_GEMM K must be positive")
    if dtype == "int8" and weight_dtype == "int4":
        maximum = DIRECT_GEMM_W4A8_MAX_K
        alignment = 8
        if compact_m is not None:
            if compact_m < 1:
                raise ValueError("compact Direct M must be positive")
            tail_m = compact_m % DIRECT_PANEL_TILE or DIRECT_PANEL_TILE
            group_alignment = 8 // math.gcd(tail_m, 8)
            alignment *= group_alignment
    elif dtype == "int8":
        maximum = DIRECT_GEMM_MAX_K
        alignment = 4
    elif dtype == "int16":
        # One INT16 B group occupies 32 bytes, while command addresses are
        # 64-byte aligned.  Every noninitial chunk must therefore start on an
        # even group.
        maximum = DIRECT_GEMM_MAX_K
        alignment = 2
    else:
        raise ValueError("DIRECT_GEMM accepts INT8 or INT16 activations")
    result: list[tuple[int, int]] = []
    start = 0
    while k - start > maximum:
        size = maximum - (maximum % alignment)
        result.append((start, size))
        start += size
    result.append((start, k - start))
    return tuple(result)


def direct_panel_a_bytes(
    m: int,
    k: int,
    dtype: str,
    weight_dtype: str | None = None,
) -> int:
    if dtype not in ("int8", "int16"):
        raise ValueError("Direct A uses INT8 or INT16 activations")
    return (
        (m + DIRECT_PANEL_TILE - 1) // DIRECT_PANEL_TILE
    ) * direct_panel_group_count(k, dtype, weight_dtype) * 128


def direct_compact_a_group_bytes(
    m: int,
    dtype: str,
    weight_dtype: str | None = None,
) -> int:
    """Bytes consumed by one compact A K-group for a Direct tile.

    The L1 panel port is word addressed. W4A8 stores one activation
    root per row, while W8A8 and INT16 pack two or four row roots per word.
    A group remains 64-bit aligned so every tile and K slice can be addressed
    without nibble or byte addressing in the command format.
    """

    if m < 1 or m > DIRECT_PANEL_TILE:
        raise ValueError("compact Direct A tile M must be in 1..16")
    root_bytes = 8 if dtype == "int8" and weight_dtype == "int4" else {
        "int8": 4,
        "int16": 2,
    }.get(dtype)
    if root_bytes is None:
        raise ValueError("compact Direct A accepts INT8 or INT16 activations")
    return align_up(m * root_bytes, 8)


def direct_compact_a_tile_offsets(
    m: int,
    k: int,
    dtype: str,
    weight_dtype: str | None = None,
) -> tuple[int, ...]:
    """Return 64-byte-aligned compact-A offsets for all 16-row tiles."""

    if m < 1 or k < 1:
        raise ValueError("compact Direct A dimensions must be positive")
    groups = direct_panel_group_count(k, dtype, weight_dtype)
    offsets: list[int] = []
    cursor = 0
    for tile_start in range(0, m, DIRECT_PANEL_TILE):
        cursor = align_up(cursor, 64)
        offsets.append(cursor)
        tile_m = min(DIRECT_PANEL_TILE, m - tile_start)
        cursor += groups * direct_compact_a_group_bytes(
            tile_m, dtype, weight_dtype
        )
    return tuple(offsets)


def direct_compact_a_bytes(
    m: int,
    k: int,
    dtype: str,
    weight_dtype: str | None = None,
) -> int:
    offsets = direct_compact_a_tile_offsets(m, k, dtype, weight_dtype)
    final_tile_start = (len(offsets) - 1) * DIRECT_PANEL_TILE
    final_tile_m = min(DIRECT_PANEL_TILE, m - final_tile_start)
    return (
        offsets[-1]
        + direct_panel_group_count(k, dtype, weight_dtype)
        * direct_compact_a_group_bytes(final_tile_m, dtype, weight_dtype)
    )


def direct_panel_b_tile_bytes(
    k: int,
    dtype: str,
    activation_dtype: str | None = None,
) -> int:
    w4a8 = activation_dtype == "int8" and dtype == "int4"
    group_bytes = 64 if w4a8 else {
        "int4": 128, "int8": 64, "int16": 32
    }[dtype]
    return align_up(
        direct_panel_group_count(k, activation_dtype or dtype, dtype)
        * group_bytes,
        64,
    )


def direct_panel_b_bytes(
    n: int,
    k: int,
    dtype: str,
    activation_dtype: str | None = None,
) -> int:
    tile_count = (n + DIRECT_PANEL_TILE - 1) // DIRECT_PANEL_TILE
    w4a8 = activation_dtype == "int8" and dtype == "int4"
    group_bytes = 64 if w4a8 else {
        "int4": 128, "int8": 64, "int16": 32
    }[dtype]
    last_tile_bytes = direct_panel_group_count(
        k, activation_dtype or dtype, dtype
    ) * group_bytes
    return (
        (tile_count - 1) * direct_panel_b_tile_bytes(
            k, dtype, activation_dtype
        )
        + last_tile_bytes
    )


def direct_panel_c_bytes(m: int, n: int) -> int:
    return (
        ((m + DIRECT_PANEL_TILE - 1) // DIRECT_PANEL_TILE)
        * ((n + DIRECT_PANEL_TILE - 1) // DIRECT_PANEL_TILE)
        * 1024
    )


def direct_compact_c_bytes(n: int) -> int:
    """Storage for one M=1 Direct result row, padded by 16 columns."""

    if n < 1:
        raise ValueError("compact Direct C columns must be positive")
    return ((n + DIRECT_PANEL_TILE - 1) // DIRECT_PANEL_TILE) * 64


def pack_direct_panel_b_values(
    values: Sequence[int],
    rows: int,
    columns: int,
    dtype: str,
    activation_dtype: str | None = None,
) -> bytes:
    """Pack a static row-major B[K,N] into the Direct Array panel order."""

    if dtype not in ("int4", "int8", "int16"):
        raise ValueError("DIRECT_GEMM B must use int4, int8 or int16")
    if len(values) != rows * columns:
        raise ValueError("Direct B value count does not match shape")
    if rows <= 0 or columns < 1 or columns > 4096:
        raise ValueError("Direct B dimensions are outside the Direct Array range")
    w4a8 = activation_dtype == "int8" and dtype == "int4"
    groups = direct_panel_group_count(
        rows, activation_dtype or dtype, dtype
    )
    element_width = 0 if dtype == "int4" else element_bytes(dtype)
    group_bytes = 64 if w4a8 else {
        "int4": 128, "int8": 64, "int16": 32
    }[dtype]
    tile_bytes = direct_panel_b_tile_bytes(rows, dtype, activation_dtype)
    packed = bytearray(
        direct_panel_b_bytes(columns, rows, dtype, activation_dtype)
    )
    for tile_column in range(
        (columns + DIRECT_PANEL_TILE - 1) // DIRECT_PANEL_TILE
    ):
        tile_base = tile_column * tile_bytes
        for group in range(groups):
            lanes = 8 if w4a8 else {
                "int4": 16, "int8": 4, "int16": 1
            }[dtype]
            for lane in range(lanes):
                source_row = group * lanes + lane
                if source_row >= rows:
                    continue
                for column in range(DIRECT_PANEL_TILE):
                    source_column = tile_column * DIRECT_PANEL_TILE + column
                    if source_column >= columns:
                        continue
                    if w4a8:
                        offset = (
                            tile_base
                            + group * group_bytes
                            + lane * 8
                            + column // 2
                        )
                        shift = 4 * (column & 1)
                        packed[offset] |= (
                            values[source_row * columns + source_column] & 0xF
                        ) << shift
                    elif dtype == "int4":
                        offset = (
                            tile_base
                            + group * group_bytes
                            + column * 8
                            + lane // 2
                        )
                        shift = 4 * (lane & 1)
                        packed[offset] |= (
                            values[source_row * columns + source_column] & 0xF
                        ) << shift
                    elif dtype == "int8":
                        offset = (
                            tile_base
                            + group * group_bytes
                            + lane * DIRECT_PANEL_TILE
                            + column
                        )
                        packed[offset] = values[
                            source_row * columns + source_column
                        ] & 0xFF
                    else:
                        offset = (
                            tile_base
                            + group * group_bytes
                            + (column // 4) * 8
                            + (column % 4) * element_width
                        )
                        struct.pack_into(
                            "<h",
                            packed,
                            offset,
                            values[source_row * columns + source_column],
                        )
    return bytes(packed)


def direct_gemm_plans(
    tensors: Mapping[str, TensorInfo],
    operators: Sequence[OperatorInfo],
    target: TargetConfig,
) -> dict[str, DirectGemmPlan]:
    """Select static NPU partitions that can use packed Direct Array I/O.

    A Direct Array task consumes its A panel before command submission and
    restores its C panel after task completion.  Requantize and a following
    layout-invariant unary activation may consume the packed C panel in place
    before the final restore.  This keeps Matrix-to-Complex traffic in L1 and
    lets successive Matrix tiles overlap the preceding Complex tile.
    """

    if not target.direct_array_enable:
        return {}
    plans: dict[str, DirectGemmPlan] = {}
    for operator in operators:
        if operator.op_type.lower() not in ("matmul", "linear"):
            continue
        if len(operator.inputs) != 2 or len(operator.outputs) != 1:
            continue
        source = tensors[operator.inputs[0]]
        weight = tensors[operator.inputs[1]]
        matrix_destination = tensors[operator.outputs[0]]
        destination = matrix_destination
        post_ops: list[OperatorInfo] = []
        while (
            destination.kind == "intermediate"
            and len(destination.consumers) == 1
            and len(post_ops) < 2
        ):
            consumer_name = destination.consumers[0]
            candidate = next(
                (item for item in operators if item.name == consumer_name),
                None,
            )
            if (
                candidate is None
                or candidate.inputs != (destination.name,)
                or len(candidate.outputs) != 1
            ):
                break
            kind = candidate.op_type.lower()
            candidate_destination = tensors[candidate.outputs[0]]
            if not post_ops and kind == "requantize":
                if (
                    destination.dtype != "int32"
                    or candidate_destination.dtype not in
                    ("int4", "int8", "int16")
                ):
                    break
            elif (
                kind in ("gelu", "sigmoid", "tanh", "silu")
                and candidate_destination.dtype != "int4"
                and candidate_destination.dtype == destination.dtype
            ):
                pass
            else:
                break
            post_ops.append(candidate)
            destination = candidate_destination
            if kind != "requantize":
                break
        if (
            source.kind != "input"
            or weight.kind != "constant"
            or weight.data is None
            or destination.kind != "output"
            or len(source.shape) != 2
            or len(weight.shape) != 2
            or source.dtype not in ("int8", "int16")
            or (
                weight.dtype != source.dtype
                and not (source.dtype == "int8" and weight.dtype == "int4")
            )
            or matrix_destination.dtype != "int32"
            or destination.dtype not in ("int4", "int8", "int16", "int32")
            or destination.consumers
            or (
                matrix_destination is not destination
                and not post_ops
            )
            or (
                matrix_destination is destination
                and matrix_destination.consumers
            )
        ):
            continue
        m, k = source.shape
        weight_k, n = weight.shape
        if (
            weight_k != k
            or m < 1
            or m > 64
            or n < 1
            or n > 4096
            or k < 1
        ):
            continue
        shift = parse_int(
            operator.attributes.get("output_shift", 0),
            f"operator {operator.name}.output_shift",
            0,
            31,
        )
        if shift != 0:
            continue
        # Compact A is the default Direct layout for every supported model.
        # Static B weights are already padded and reordered below.  A natural
        # M=1 INT4 row may alias the input; other shapes use the compact pack
        # record until their producer writes this layout directly in L1.
        compact_a = True
        compact_c = (
            m == 1
            and direct_compact_a_bytes(m, k, source.dtype, weight.dtype)
            == source.storage_bytes
        )
        if destination.dtype == "int4" and not compact_c:
            continue
        plans[operator.name] = DirectGemmPlan(
            operator_name=operator.name,
            source_name=source.name,
            weight_name=weight.name,
            destination_name=destination.name,
            packed_weight_name=f"__direct_{operator.name}_b",
            packed_a_name=f"__direct_{operator.name}_a",
            packed_c_name=f"__direct_{operator.name}_c",
            m=m,
            n=n,
            k=k,
            dtype=source.dtype,
            weight_dtype=weight.dtype,
            compact_a=compact_a,
            compact_c=compact_c,
            matrix_destination_name=matrix_destination.name,
            post_op_names=tuple(item.name for item in post_ops),
        )
    return plans


class AddressAllocator:
    def __init__(self, cursor: int, limit: int, location: str) -> None:
        self.cursor = cursor
        self.limit = limit
        self.location = location

    def allocate(self, size: int, alignment: int = 64) -> int:
        if size <= 0:
            raise fail(self.location, "cannot allocate an empty region")
        address = align_up(self.cursor, alignment)
        end = address + size
        if end < address or end > self.limit:
            error_type = (
                L1CapacityError
                if self.location == "L1 allocation"
                else ModelCompileError
            )
            raise error_type(
                f"{self.location}: need 0x{size:x} bytes at "
                f"0x{address:x}, limit is 0x{self.limit:x}"
            )
        self.cursor = end
        return address


def validate_target(target: TargetConfig) -> None:
    if isinstance(target.matrix_physical_pes, bool) or target.matrix_physical_pes not in (4, 8, 16, 128):
        raise fail("target.matrix_physical_pes", "must be 4, 8, 16 or 128")
    if target.axi_addr_bits != npu_assembler.AXI_ADDR_BITS:
        raise fail(
            "target.axi_addr_bits",
            f"must equal {npu_assembler.AXI_ADDR_BITS}",
        )
    axi_addr_limit = 1 << target.axi_addr_bits
    for name, value in (
        ("l1_base", target.l1_base),
        ("l1_bytes", target.l1_bytes),
        ("ddr_bytes", target.ddr_bytes),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
        ):
            raise fail(f"target.{name}", "must be nonnegative")
    if (
        target.l1_bytes < 8
        or target.l1_bytes > (2 * 1024 * 1024)
        or target.l1_bytes % 8
    ):
        raise fail(
            "target.l1_bytes",
            "must be a multiple of 8 in 8..2097152",
        )
    if target.l1_base >= target.l1_bytes:
        raise fail("target.l1_base", "must be below the L1 capacity")
    if (
        isinstance(target.l1_banks, bool)
        or not isinstance(target.l1_banks, int)
        or target.l1_banks <= 0
        or target.l1_banks & (target.l1_banks - 1)
    ):
        raise fail(
            "target.l1_banks",
            "must be a positive power of two",
        )
    if (target.l1_bytes // 8) % target.l1_banks:
        raise fail(
            "target.l1_banks",
            "must divide the L1 64-bit word count",
        )
    if target.ddr_bytes > DDR_REGION_OFFSET_LIMIT:
        raise fail(
            "target.ddr_bytes",
            "must be at most 2^24 bytes for a relocatable region",
        )
    if target.ddr_bytes <= 0:
        raise fail("target.ddr_bytes", "must be positive")
    for name, value in (
        ("mt", target.mt),
        ("kt", target.kt),
        ("nt", target.nt),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
            or value > 255
        ):
            raise fail(f"target.{name}", "must be in 1..255")
    if target.kt != 16:
        raise fail(
            "target.kt",
            "must equal 16 for the current Matrix-B storage format",
        )
    if target.nt != 8:
        raise fail(
            "target.nt",
            "must equal 8 for the current Matrix-B storage format",
        )
    for name, value in (
        ("base_mul_rows", target.base_mul_rows),
        ("base_mul_cols", target.base_mul_cols),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
            or value % 4
        ):
            raise fail(
                f"target.{name}",
                "must be a positive integer divisible by 4",
            )
    if (
        target.arithmetic_group_count
        & (target.arithmetic_group_count - 1)
    ):
        raise fail(
            "target.arithmetic_group_count",
            "must be a power of two",
        )
    if not 4 <= target.arithmetic_group_count <= 16:
        raise fail(
            "target.arithmetic_group_count",
            "must be in 4..16",
        )
    if (
        isinstance(target.task_entries, bool)
        or not isinstance(target.task_entries, int)
        or target.task_entries <= 0
        or target.task_entries > 32
    ):
        raise fail("target.task_entries", "must be in 1..32")
    if not isinstance(target.l1_bank_coloring, bool):
        raise fail("target.l1_bank_coloring", "must be a boolean")
    if not isinstance(target.direct_array_enable, bool):
        raise fail("target.direct_array_enable", "must be a boolean")


def gather_source_constant_names(
    tensors: Mapping[str, TensorInfo],
    operators: Sequence[OperatorInfo],
) -> set[str]:
    """Return constants used exclusively as fixed-record Gather tables."""

    operators_by_name = {operator.name: operator for operator in operators}
    result: set[str] = set()
    for tensor in tensors.values():
        if tensor.kind != "constant" or not tensor.consumers:
            continue
        if all(
            consumer in operators_by_name
            and operators_by_name[consumer].op_type.lower()
            in ("gather", "take")
            and operators_by_name[consumer].inputs[0] == tensor.name
            for consumer in tensor.consumers
        ):
            result.add(tensor.name)
    return result


def prepare_constant_arena(
    tensors: dict[str, TensorInfo],
    operators: Sequence[OperatorInfo],
    target: TargetConfig,
    direct_plans: Mapping[str, DirectGemmPlan] | None = None,
) -> tuple[ConstantArena, dict[int, str]]:
    arena = ConstantArena(target)
    matrix_requirements = matrix_constant_requirements(tensors, operators)
    selected_direct = dict(direct_plans or {})
    direct_weight_names = {
        plan.weight_name for plan in selected_direct.values()
    }
    ddr_only_constants = gather_source_constant_names(tensors, operators)
    norm_beta_by_gamma: dict[str, str] = {}
    norm_gamma_by_beta: dict[str, str] = {}
    for operator in operators:
        if operator.op_type.lower() != "layernorm":
            continue
        gamma_name, beta_name = operator.inputs[1:3]
        if (
            tensors[gamma_name].kind != "constant"
            or tensors[beta_name].kind != "constant"
        ):
            continue
        previous = norm_beta_by_gamma.setdefault(gamma_name, beta_name)
        if previous != beta_name:
            raise fail(
                f"operator {operator.name}",
                "LayerNorm gamma cannot use different beta tensors",
            )
        previous_gamma = norm_gamma_by_beta.setdefault(beta_name, gamma_name)
        if previous_gamma != gamma_name:
            raise fail(
                f"operator {operator.name}",
                "LayerNorm beta cannot be shared by different gamma tensors",
            )

    shared_roles = sorted(set(norm_beta_by_gamma) & set(norm_gamma_by_beta))
    if shared_roles:
        raise fail(
            "constants",
            "a LayerNorm parameter cannot be both gamma and beta: "
            + ", ".join(shared_roles),
        )
    paired_names = set(norm_beta_by_gamma) | set(norm_gamma_by_beta)
    incompatible = sorted(paired_names & set(matrix_requirements))
    if incompatible:
        raise fail(
            "constants",
            "LayerNorm parameters cannot also use Matrix-B layout: "
            + ", ".join(incompatible),
        )

    def add_constant(tensor: TensorInfo) -> None:
        if tensor.name in matrix_requirements:
            rows, columns, values = matrix_requirements[tensor.name]
            arena.add_matrix_b(tensor, rows, columns, values)
            tensor.layout = "matrix_b"
        else:
            arena.add_linear(tensor)
            tensor.layout = "linear"

    for tensor in tensors.values():
        if tensor.kind != "constant":
            continue
        if tensor.name in ddr_only_constants:
            continue
        if tensor.name in paired_names:
            continue
        if (
            tensor.name in direct_weight_names
            and tensor.consumers
            and all(name in selected_direct for name in tensor.consumers)
        ):
            # The Direct panel is the execution layout.  Keeping a second
            # scalar Matrix-B image would duplicate the model weight without
            # serving an instruction.
            continue
        add_constant(tensor)
    for gamma_name, beta_name in norm_beta_by_gamma.items():
        add_constant(tensors[gamma_name])
        add_constant(tensors[beta_name])
    for plan in selected_direct.values():
        weight = tensors[plan.weight_name]
        assert weight.data is not None
        content = pack_direct_panel_b_values(
            weight.data,
            plan.k,
            plan.n,
            plan.weight_dtype,
            plan.dtype,
        )
        packed_name = plan.packed_weight_name
        if packed_name in tensors:
            raise fail("constants", f"duplicate Direct B buffer {packed_name!r}")
        tensors[packed_name] = TensorInfo(
            name=packed_name,
            shape=(len(content) // element_bytes(plan.weight_dtype),),
            dtype=plan.weight_dtype,
            kind="constant",
            storage_bytes=len(content),
            layout=(
                "direct_panel_b_w4a8"
                if plan.dtype == "int8" and plan.weight_dtype == "int4"
                else "direct_panel_b"
            ),
        )
        arena.add_bytes(
            packed_name,
            content,
            plan.weight_dtype,
            (
                "direct_panel_b_w4a8"
                if plan.dtype == "int8" and plan.weight_dtype == "int4"
                else "direct_panel_b"
            ),
            256,
        )
    requant_by_shift: dict[int, str] = {}
    shifts = {0}
    for operator in operators:
        kind = operator.op_type.lower()
        if kind == "multiheadattention":
            for field_name, default in (
                ("projection_shift", 0),
                ("score_shift", 0),
                ("value_shift", 2),
                ("output_shift", 0),
            ):
                shifts.add(
                    parse_int(
                        operator.attributes.get(field_name, default),
                        f"operator {operator.name}.{field_name}",
                        0,
                        31,
                    )
                )
        elif kind in ("matmul", "linear", "conv2d"):
            shifts.add(
                parse_int(
                    operator.attributes.get("output_shift", 0),
                    f"operator {operator.name}.output_shift",
                    0,
                    31,
                )
            )
    for shift in shifts:
        requant_by_shift[shift] = arena.add_requant(shift)
    # Keep Gather tables in DDR and append them after the L1-resident prefix.
    # The runtime can load ordinary constants without mirroring a large
    # embedding table into L1.
    for tensor in tensors.values():
        if tensor.name in ddr_only_constants:
            add_constant(tensor)
    return arena, requant_by_shift


@dataclass
class ReusableBlock:
    addr: int
    capacity: int
    storage_id: str
    previous_tensor: str


def _allocate_high_level_l1(
    tensors: dict[str, TensorInfo],
    operators: Sequence[OperatorInfo],
    allocator: AddressAllocator,
    *,
    reuse: bool = True,
    banks: int = 16,
    bank_coloring: bool = True,
    excluded_names: set[str] | None = None,
) -> None:
    excluded = excluded_names or set()
    readers: dict[str, set[str]] = {}
    for operator in operators:
        kind = operator.op_type.lower()
        engine = ("matrix" if kind in ("matmul", "linear", "gemm", "bmm", "conv", "conv2d")
                  else "complex" if kind in ("sigmoid", "tanh", "gelu", "silu", "softmax", "layernorm", "rmsnorm", "fp32mac", "fp32sum", "argmax", "reducesum", "reducemax", "reducesumsquare")
                  else "vector")
        for name in operator.inputs:
            readers.setdefault(name, set()).add(engine)
    operator_index = {
        operator.name: index for index, operator in enumerate(operators)
    }
    candidates: list[TensorInfo] = []
    for tensor in tensors.values():
        if tensor.kind == "constant" or tensor.name in excluded:
            continue
        tensor.storage_bytes = logical_tensor_bytes(
            tensor.shape, tensor.dtype
        )
        if tensor.kind == "input":
            first = -1
        elif tensor.producer is not None:
            first = operator_index[tensor.producer]
        else:
            first = 0
        consumer_indices = [
            operator_index[name]
            for name in tensor.consumers
            if name in operator_index
        ]
        last = max(consumer_indices, default=first)
        if tensor.kind == "output":
            last = len(operators)
        tensor.first_task = first
        tensor.last_task = last
        candidates.append(tensor)

    active: list[tuple[int, ReusableBlock]] = []
    free_blocks: list[ReusableBlock] = []
    next_storage_id = 0
    candidates.sort(
        key=lambda tensor: (tensor.first_task, tensor.name)
    )
    for tensor in candidates:
        addresses = {name: int(peer.l1_addr) for name, peer in tensors.items()
                     if peer.l1_addr is not None and
                     (peer.kind == "constant" or peer.last_task >= tensor.first_task)}
        peers = l1_bank_allocator.peers_for(tensor.name, addresses, readers) if bank_coloring else []
        if reuse:
            still_active: list[tuple[int, ReusableBlock]] = []
            for last, block in active:
                if last < tensor.first_task:
                    free_blocks.append(block)
                else:
                    still_active.append((last, block))
            active = still_active
            fitting = [
                block
                for block in free_blocks
                if block.capacity >= tensor.storage_bytes
            ]
        else:
            fitting = []
        if fitting:
            block = min(fitting, key=lambda item: (
                l1_bank_allocator.placement_cost(item.addr, peers, banks), item.capacity, item.addr))
            free_blocks.remove(block)
            tensor.l1_addr = block.addr
            tensor.storage_id = block.storage_id
            tensor.allocation_bytes = block.capacity
            tensor.reused_from = block.previous_tensor
        else:
            preferred = l1_bank_allocator.choose_address(
                allocator.cursor, tensor.storage_bytes, 64, allocator.limit, peers, banks)
            allocator.cursor = preferred
            address = allocator.allocate(tensor.storage_bytes, 64)
            block = ReusableBlock(
                addr=address,
                capacity=tensor.storage_bytes,
                storage_id=f"l1:{next_storage_id}",
                previous_tensor=tensor.name,
            )
            next_storage_id += 1
            tensor.l1_addr = address
            tensor.storage_id = block.storage_id
            tensor.allocation_bytes = block.capacity
        active.append(
            (
                tensor.last_task,
                ReusableBlock(
                    addr=block.addr,
                    capacity=block.capacity,
                    storage_id=block.storage_id,
                    previous_tensor=tensor.name,
                ),
            )
        )


def allocate_high_level_l1(tensors: dict[str, TensorInfo], operators: Sequence[OperatorInfo],
                           allocator: AddressAllocator, *, reuse: bool = True,
                           banks: int = 16, bank_coloring: bool = True,
                           excluded_names: set[str] | None = None) -> None:
    # Bank padding must never turn a previously fitting model into a spill.
    start = allocator.cursor
    fields = ("l1_addr", "storage_id", "allocation_bytes", "reused_from")
    saved = {name: tuple(getattr(tensor, field) for field in fields)
             for name, tensor in tensors.items()}
    try:
        _allocate_high_level_l1(tensors, operators, allocator, reuse=reuse,
                                banks=banks, bank_coloring=bank_coloring,
                                excluded_names=excluded_names)
    except L1CapacityError:
        if not bank_coloring:
            raise
        allocator.cursor = start
        for name, values in saved.items():
            for field, value in zip(fields, values):
                setattr(tensors[name], field, value)
        _allocate_high_level_l1(tensors, operators, allocator, reuse=reuse,
                                banks=banks, bank_coloring=False,
                                excluded_names=excluded_names)


def allocate_model_storage(
    tensors: dict[str, TensorInfo],
    operators: Sequence[OperatorInfo],
    outputs: Sequence[str],
    target: TargetConfig,
    arena: ConstantArena,
    *,
    streaming: bool = False,
    l1_excluded_names: set[str] | None = None,
) -> tuple[AddressAllocator, dict[str, AddressAllocator], bytes]:
    constant_image = arena.finalize()
    ddr_only_constants = gather_source_constant_names(tensors, operators)
    resident_constant_bytes = max(
        (
            offset + size
            for name, (offset, size, _dtype, _layout)
            in arena.entries.items()
            if name not in ddr_only_constants
        ),
        default=0,
    )
    l1_limit = (1 << 48) if streaming else target.l1_bytes
    l1_location = "logical L1 layout" if streaming else "L1 allocation"
    l1_allocator = AddressAllocator(
        align_up(target.l1_base, 256), l1_limit, l1_location
    )
    ddr_allocators = {
        name: AddressAllocator(
            0,
            target.ddr_bytes,
            f"{name} DDR region allocation",
        )
        for name in DDR_REGION_SELECTORS
    }
    constant_l1_base = align_up(target.l1_base, 256)
    if resident_constant_bytes:
        constant_l1_base = l1_allocator.allocate(
            resident_constant_bytes, 256
        )
    constant_ddr_offset = ddr_allocators["weight"].allocate(
        len(constant_image), 256
    )

    for name, (offset, size, _dtype, layout) in arena.entries.items():
        if name in tensors:
            tensor = tensors[name]
        else:
            tensor = TensorInfo(
                name=name,
                shape=(size,),
                dtype="int32",
                kind="constant",
                storage_bytes=size,
            )
            tensors[name] = tensor
        tensor.l1_addr = (
            None
            if name in ddr_only_constants
            else constant_l1_base + offset
        )
        tensor.ddr_region = "weight"
        tensor.ddr_offset = constant_ddr_offset + offset
        tensor.storage_bytes = size
        tensor.allocation_bytes = (
            0 if name in ddr_only_constants else size
        )
        tensor.storage_id = (
            f"constant-ddr:{name}"
            if name in ddr_only_constants
            else f"constant:{name}"
        )
        tensor.layout = layout

    allocate_high_level_l1(
        tensors,
        operators,
        l1_allocator,
        reuse=not streaming,
        banks=target.l1_banks,
        bank_coloring=target.l1_bank_coloring,
        excluded_names=l1_excluded_names,
    )
    for tensor in list(tensors.values()):
        if tensor.kind == "input":
            tensor.ddr_region = "input"
            tensor.ddr_offset = ddr_allocators["input"].allocate(
                tensor.storage_bytes, 64
            )

    for name in outputs:
        tensor = tensors[name]
        tensor.ddr_region = "output"
        tensor.ddr_offset = ddr_allocators["output"].allocate(
            tensor.storage_bytes, 64
        )
    if streaming:
        for tensor in tensors.values():
            if tensor.ddr_offset is not None:
                continue
            tensor.ddr_region = "work"
            tensor.ddr_offset = ddr_allocators["work"].allocate(
                tensor.storage_bytes, 64
            )
    for tensor in tensors.values():
        if tensor.ddr_offset is None:
            continue
        end = tensor.ddr_offset + tensor.storage_bytes
        if (
            tensor.ddr_region not in DDR_REGION_SELECTORS
            or tensor.ddr_offset < 0
            or end > DDR_REGION_OFFSET_LIMIT
        ):
            raise fail(
                "DDR region allocation",
                f"tensor {tensor.name!r} occupies "
                f"offsets 0x{tensor.ddr_offset:x}..0x{end:x}, outside "
                "its selector's 24-bit offset range",
            )
    return l1_allocator, ddr_allocators, constant_image


def allocate_streaming_backings(
    tensors: Mapping[str, TensorInfo],
    ddr_allocators: Mapping[str, AddressAllocator],
) -> None:
    """Give non-transient lowered tensors relocatable system-memory storage."""

    work_allocator = ddr_allocators["work"]
    for tensor in tensors.values():
        if tensor.ddr_offset is not None or tensor.kind == "internal":
            continue
        tensor.ddr_region = "work"
        tensor.ddr_offset = work_allocator.allocate(
            tensor.storage_bytes, 64
        )


def element_bytes(dtype: str, count: int = 1) -> int:
    return dtype_storage_bytes(dtype, count)


def element_byte_offset(index: int, dtype: str) -> int:
    if dtype == "int4" and index % 2:
        raise fail(
            "layout",
            "packed INT4 subregion must start at an even logical element",
        )
    bits = DTYPE_BITS[dtype] * index
    if bits % 8:
        raise fail("layout", "element offset is not byte aligned")
    return bits // 8


def add_internal_tensor(
    tensors: dict[str, TensorInfo],
    allocator: AddressAllocator,
    name: str,
    shape: tuple[int, ...],
    dtype: str,
    *,
    storage_bytes: int | None = None,
    alignment: int = 64,
    layout: str = "linear",
) -> TensorInfo:
    if name in tensors:
        raise fail("lowering", f"internal tensor name collision {name!r}")
    size = (
        logical_tensor_bytes(shape, dtype)
        if storage_bytes is None
        else storage_bytes
    )
    tensor = TensorInfo(
        name=name,
        shape=shape,
        dtype=dtype,
        kind="internal",
        layout=layout,
        storage_bytes=size,
        l1_addr=allocator.allocate(size, alignment),
        storage_id=f"internal:{name}",
        allocation_bytes=size,
    )
    tensors[name] = tensor
    return tensor


def allocate_direct_panel_tensors(
    tensors: dict[str, TensorInfo],
    allocator: AddressAllocator,
    ddr_allocators: Mapping[str, AddressAllocator],
    plans: Mapping[str, DirectGemmPlan],
) -> None:
    """Reserve L1 and relocatable DDR storage for host-converted panels."""

    for plan in plans.values():
        source = tensors[plan.source_name]
        a_bytes = (
            direct_compact_a_bytes(
                plan.m, plan.k, plan.dtype, plan.weight_dtype
            )
            if plan.compact_a
            else direct_panel_a_bytes(
                plan.m, plan.k, plan.dtype, plan.weight_dtype
            )
        )
        c_bytes = (
            direct_compact_c_bytes(plan.n)
            if plan.compact_c
            else direct_panel_c_bytes(plan.m, plan.n)
        )
        packed_a = add_internal_tensor(
            tensors,
            allocator,
            plan.packed_a_name,
            (a_bytes // element_bytes(plan.dtype),),
            plan.dtype,
            storage_bytes=a_bytes,
            alignment=64,
            layout=("direct_compact_a" if plan.compact_a else "direct_panel_a"),
        )
        packed_c = add_internal_tensor(
            tensors,
            allocator,
            plan.packed_c_name,
            (c_bytes // element_bytes("int32"),),
            "int32",
            storage_bytes=c_bytes,
            alignment=64,
            layout=("direct_compact_c" if plan.compact_c else "direct_panel_c"),
        )
        compact_alias = (
            plan.compact_a
            and plan.compact_c
            and a_bytes == source.storage_bytes
        )
        if compact_alias:
            packed_a.ddr_region = source.ddr_region
            packed_a.ddr_offset = source.ddr_offset
            packed_a.alias_of = source.name
            packed_a.storage_id = source.storage_id
        else:
            packed_a.ddr_region = "work"
            packed_a.ddr_offset = ddr_allocators["work"].allocate(a_bytes, 64)
        if not plan.compact_c:
            packed_c.ddr_region = "work"
            packed_c.ddr_offset = ddr_allocators["work"].allocate(c_bytes, 64)


def tensor_reference(tensor: TensorInfo, space: str = "l1") -> dict[str, Any]:
    address = tensor.l1_addr if space == "l1" else tensor.ddr_offset
    if address is None:
        raise fail("lowering", f"tensor {tensor.name!r} has no {space} address")
    reference = {
        "addr": address,
        "space": space,
        "dtype": tensor.dtype,
        "region_bytes": tensor.storage_bytes,
    }
    if space == "ddr":
        if tensor.ddr_region not in DDR_REGION_SELECTORS:
            raise fail(
                "lowering",
                f"tensor {tensor.name!r} has no relocatable DDR selector",
            )
        reference["base_select"] = tensor.ddr_region
    return reference


def vector_dimensions(shape: tuple[int, ...]) -> tuple[int, int]:
    return product(shape[:-1]) if len(shape) > 1 else 1, shape[-1]


def contiguous_tensor_strides(
    shape: tuple[int, ...], dtype: str
) -> list[int]:
    if len(shape) == 1:
        return [0]
    row_bytes = logical_tensor_bytes((shape[-1],), dtype)
    strides = [0] * len(shape)
    multiplier = 1
    for dimension in range(len(shape) - 2, -1, -1):
        strides[dimension] = multiplier * row_bytes
        multiplier *= shape[dimension]
    return strides


def _matrix_parallel_planning(
    rows: int,
    columns: int,
    source_dtype: str,
    weight_dtype: str,
    target: TargetConfig,
    *,
    batch_count: int = 1,
) -> dict[str, Any]:
    array_planning = {
        "base_mul_rows": target.base_mul_rows,
        "base_mul_cols": target.base_mul_cols,
        "arithmetic_group_rows": target.arithmetic_group_rows,
        "arithmetic_group_columns": target.arithmetic_group_columns,
        "arithmetic_group_count": target.arithmetic_group_count,
        "outer_pe_count": target.outer_pe_count,
        "outer_base_multiplier_count": target.outer_base_multiplier_count,
    }
    return {
        "element_method": "scalar_shared_mac",
        "source_dtype": source_dtype,
        "weight_dtype": weight_dtype,
        "batch_count": batch_count,
        "selection_reason": (
            "decode_m1_uses_shared_mac"
            if rows == 1 and batch_count == 1
            else "ordinary_gemm_uses_scalar_shared_mac"
        ),
        **array_planning,
        "base_multiplier_a_bits": 4,
        "base_multiplier_b_bits": 8,
        "base_multipliers_per_pe": 8,
        "base_multiplier_count": 8,
        "pe_count": 1,
        "partial_sum_bits": 64,
    }


def make_matrix_task(
    name: str,
    source: TensorInfo,
    weight: TensorInfo,
    destination: TensorInfo,
    requant: TensorInfo | None,
    *,
    target: TargetConfig,
    m: int,
    n: int,
    k: int,
    batch_count: int = 1,
    a_batch_stride: int = 0,
    b_batch_stride: int = 0,
    c_batch_stride: int = 0,
    bias: TensorInfo | None = None,
    high_level_node: str,
    planning: Mapping[str, Any] | None = None,
) -> VirtualTask:
    common: dict[str, Any] = {
        "src0": source.name,
        "src1": weight.name,
        "dst": destination.name,
        "round_mode": "nearest_even",
        "saturate_enable": destination.dtype != "int32",
    }
    matrix: dict[str, Any] = {
        "m": m,
        "n": n,
        "k": k,
        "batch_count": batch_count,
        "lda_bytes": element_bytes(source.dtype, k),
        "ldc_bytes": element_bytes(destination.dtype, n),
        "a_batch_stride_bytes": a_batch_stride,
        "b_batch_stride_bytes": b_batch_stride,
        "c_batch_stride_bytes": c_batch_stride,
        "final_output": True,
        "overflow_mode": "saturate",
    }
    if weight.dtype != source.dtype:
        raise fail(
            f"operator {high_level_node}",
            "matrix inputs A and B must use the same dtype",
        )
    reads = [source.name, weight.name]
    if bias is not None:
        if (
            bias.l1_addr is None
            or bias.l1_addr == 0
            or bias.l1_addr & 0x3F
        ):
            raise fail(
                f"operator {high_level_node}",
                "matrix bias must use a nonzero, 64-byte-aligned logical "
                "L1 address",
            )
        common["aux0"] = bias.name
        matrix.update(
            {
                "bias_enable": True,
                "bias_count": n,
                "bias_stride_bytes": 4,
            }
        )
        reads.append(bias.name)
    if destination.dtype != "int32":
        if requant is None:
            raise fail("lowering", f"{name} needs integer rescale metadata")
        match = re.search(r"(?:shift_|rq)([0-9]+)$", requant.name)
        if match is None:
            raise fail(
                "lowering",
                f"{name} has unsupported rescale metadata {requant.name!r}",
            )
        try:
            inline_shift = int(match.group(1))
        except ValueError as error:
            raise fail(
                "lowering",
                f"{name} has an invalid rescale shift name",
            ) from error
        common["aux1"] = requant.name
        matrix.update(
            {
                "requant_enable": True,
                "requant_mode": 1,
                "requant_shift": inline_shift,
                "requant_count": 1,
                "requant_entry_bytes": 8,
                "requant_region_bytes": requant.storage_bytes,
            }
        )
        reads.append(requant.name)
    opcode = "BMM" if batch_count > 1 else "GEMM"
    task_planning = (
        _matrix_parallel_planning(
            m,
            n,
            source.dtype,
            weight.dtype,
            target,
            batch_count=batch_count,
        )
        if planning is None
        else dict(planning)
    )
    return VirtualTask(
        name=name,
        engine="matrix",
        opcode=opcode,
        reads=tuple(reads),
        writes=(destination.name,),
        descriptor={"common": common, "matrix": matrix},
        planning=task_planning,
        high_level_node=high_level_node,
    )


def _direct_subregion_reference(
    tensor: TensorInfo,
    byte_offset: int,
    region_bytes: int,
) -> dict[str, Any]:
    if tensor.l1_addr is None:
        raise fail("lowering", f"tensor {tensor.name!r} has no L1 address")
    if (
        byte_offset < 0
        or region_bytes <= 0
        or byte_offset + region_bytes > tensor.storage_bytes
    ):
        raise fail(
            "lowering",
            f"Direct subregion is outside tensor {tensor.name!r}",
        )
    address = tensor.l1_addr + byte_offset
    if address % 64:
        raise fail(
            "lowering",
            f"Direct subregion address 0x{address:x} is not 64-byte aligned",
        )
    return {
        "addr": address,
        "space": "l1",
        "dtype": tensor.dtype,
        "region_bytes": region_bytes,
    }


def make_direct_matrix_tasks(
    plan: DirectGemmPlan,
    tensors: Mapping[str, TensorInfo],
    target: TargetConfig,
) -> list[VirtualTask]:
    """Emit addressable K-block updates for one packed Direct Array plan."""

    source = tensors[plan.packed_a_name]
    weight = tensors[plan.packed_weight_name]
    destination = tensors[plan.packed_c_name]
    if destination.dtype != "int32":
        raise fail("lowering", f"{plan.operator_name} Direct C must be int32")
    chunks = direct_gemm_k_chunks(
        plan.k,
        plan.dtype,
        plan.m if plan.compact_a else None,
        plan.weight_dtype,
    )
    row_tiles = (plan.m + DIRECT_PANEL_TILE - 1) // DIRECT_PANEL_TILE
    column_tiles = (plan.n + DIRECT_PANEL_TILE - 1) // DIRECT_PANEL_TILE
    work_items = tuple(
        (row_tile, column_tile, k_start, k_size)
        for k_start, k_size in chunks
        for column_tile in range(column_tiles)
        for row_tile in range(row_tiles)
    )
    w4a8 = plan.dtype == "int8" and plan.weight_dtype == "int4"
    full_groups = direct_panel_group_count(
        plan.k, plan.dtype, plan.weight_dtype
    )
    compact_tile_offsets = direct_compact_a_tile_offsets(
        plan.m, plan.k, plan.dtype, plan.weight_dtype
    ) if plan.compact_a else ()
    group_lanes = 8 if w4a8 else {
        "int4": 16, "int8": 4, "int16": 1
    }[plan.dtype]
    b_group_bytes = 64 if w4a8 else {
        "int4": 128, "int8": 64, "int16": 32
    }[plan.dtype]
    b_tile_bytes = direct_panel_b_tile_bytes(
        plan.k, plan.weight_dtype, plan.dtype
    )
    tasks: list[VirtualTask] = []
    for row_tile, column_tile, k_start, k_size in work_items:
        group_start = k_start // group_lanes
        chunk_groups = direct_panel_group_count(
            k_size, plan.dtype, plan.weight_dtype
        )
        accumulate_c = k_start != 0
        # Canonical Direct tiles share all eight planes in the 128-PE target.
        # Keep the fallback ceiling for descriptors outside the verified ingress.
        active_pe_count = (target.outer_pe_count if k_size <= 4864
                           else target.legacy_outer_pe_count)
        command_m = min(
            DIRECT_PANEL_TILE,
            plan.m - row_tile * DIRECT_PANEL_TILE,
        )
        compact_group_bytes = (
            direct_compact_a_group_bytes(
                command_m, plan.dtype, plan.weight_dtype
            )
            if plan.compact_a else 128
        )
        a_offset = (
            compact_tile_offsets[row_tile]
            + group_start * compact_group_bytes
            if plan.compact_a
            else row_tile * full_groups * 128 + group_start * 128
        )
        a_region_bytes = chunk_groups * compact_group_bytes
        b_offset = (
            column_tile * b_tile_bytes
            + group_start * b_group_bytes
        )
        c_offset = (
            column_tile * 64
            if plan.compact_c
            else (row_tile * column_tiles + column_tile) * 1024
        )
        c_region_bytes = 64 if plan.compact_c else 1024
        command_n = min(
            DIRECT_PANEL_TILE,
            plan.n - column_tile * DIRECT_PANEL_TILE,
        )
        topology = (
            "1x16" if command_m == 1
            else "2x8" if command_m == 2
            else "4x4"
        )
        task_name = (
            plan.operator_name
            if len(work_items) == 1
            else (
                f"{plan.operator_name}_k{k_start}"
                f"_m{row_tile * DIRECT_PANEL_TILE}"
                f"_n{column_tile * DIRECT_PANEL_TILE}"
            )
        )
        tasks.append(VirtualTask(
            name=task_name,
            engine="matrix",
            opcode="DIRECT_GEMM",
            reads=(
                (source.name, weight.name, destination.name)
                if accumulate_c
                else (source.name, weight.name)
            ),
            writes=(destination.name,),
            descriptor={
                "common": {
                    "src0": _direct_subregion_reference(
                        source, a_offset, a_region_bytes
                    ),
                    "src1": _direct_subregion_reference(
                        weight,
                        b_offset,
                        chunk_groups * b_group_bytes,
                    ),
                    "dst": _direct_subregion_reference(
                        destination, c_offset, c_region_bytes
                    ),
                    "round_mode": "nearest_even",
                    "saturate_enable": False,
                },
                "matrix": {
                    "m": command_m,
                    "n": command_n,
                    "k": k_size,
                    "batch_count": 1,
                    "requant_shift": 0,
                    "accumulate_c": accumulate_c,
                    "b_int4": w4a8,
                    "compact_a": plan.compact_a,
                    "compact_c": plan.compact_c,
                    "final_output": True,
                    "overflow_mode": "saturate",
                },
            },
            planning={
                "element_method": "direct_outer_product_array",
                "selection_reason": (
                    "decode_m1_uses_compact_direct_array"
                    if plan.compact_a and plan.m == 1
                    else "aligned_integer_gemm_uses_compact_direct_array"
                    if plan.compact_a and plan.m % DIRECT_PANEL_TILE == 0
                    and plan.n % DIRECT_PANEL_TILE == 0
                    else "integer_gemm_uses_compact_direct_array"
                    if plan.compact_a
                    else "decode_m1_uses_padded_direct_array" if plan.m == 1
                    else (
                        "integer_gemm_uses_padded_direct_array"
                        if plan.m % DIRECT_PANEL_TILE
                        or plan.n % DIRECT_PANEL_TILE
                        else "aligned_integer_gemm_uses_direct_array"
                    )
                ),
                "topology": topology,
                "physical_pe_count": target.outer_pe_count,
                "active_pe_count": active_pe_count,
                "pe_count": target.outer_pe_count,
                "base_multiplier_a_bits": 4,
                "base_multiplier_b_bits": 8,
                "base_multipliers_per_pe": 8,
                "base_multiplier_count": target.outer_base_multiplier_count,
                "task_order": "k_block_n_tile_m_tile",
                "weight_reuse_scope": "complete_logical_m_n_tile",
                "matrix_shape": [plan.m, plan.k, plan.n],
                "tile_origin": [
                    row_tile * DIRECT_PANEL_TILE,
                    column_tile * DIRECT_PANEL_TILE,
                ],
                "admission_pipeline_group": (
                    f"direct:{plan.operator_name}:{row_tile}:{column_tile}"
                    + (f":k{k_start}" if len(chunks) > 1 else "")
                ),
                "logical_m": command_m,
                "logical_n": command_n,
                "k_start": k_start,
                "m": command_m,
                "n": command_n,
                "k": k_size,
                "dtype": plan.dtype,
                "weight_dtype": plan.weight_dtype,
                "w4a8": w4a8,
                "logical_macs_per_pe_cycle": (
                    8 if w4a8 else {
                        "int8": 4, "int16": 1
                    }[plan.dtype]
                ),
                "logical_macs_per_cycle": (
                    active_pe_count * (8 if w4a8 else {
                        "int8": 4, "int16": 1
                    }[plan.dtype])
                ),
                "accumulate_c": accumulate_c,
                "compact_a": plan.compact_a,
                "compact_c": plan.compact_c,
            },
            read_spans=(
                (source.name, a_offset, a_region_bytes),
                (weight.name, b_offset, chunk_groups * b_group_bytes),
            ) + (((destination.name, c_offset, c_region_bytes),)
                 if accumulate_c else ()),
            write_spans=((destination.name, c_offset, c_region_bytes),),
            high_level_node=plan.operator_name,
        ))
    return tasks


def make_direct_complex_tasks(
    plan: DirectGemmPlan,
    operator: OperatorInfo,
    tensors: Mapping[str, TensorInfo],
    target: TargetConfig | None = None,
) -> list[VirtualTask]:
    """Run one in-place Complex stage on packed Direct C tiles."""

    if operator.name not in plan.post_op_names:
        raise fail(
            "lowering",
            f"Direct post operation {operator.name!r} does not match its plan",
        )
    kind = operator.op_type.lower()
    if kind not in ("requantize", "gelu", "sigmoid", "tanh", "silu"):
        raise fail(
            f"operator {operator.name}",
            f"{operator.op_type} cannot run on a Direct C panel",
        )
    panel = tensors[plan.packed_c_name]
    source = tensors[operator.inputs[0]]
    destination = tensors[operator.outputs[0]]
    if kind == "requantize":
        if source.dtype != "int32" or destination.dtype not in (
            "int4", "int8", "int16"
        ):
            raise fail(
                f"operator {operator.name}",
                "Direct Requantize requires INT32 input and "
                "INT4/INT8/INT16 output",
            )
    elif source.dtype != destination.dtype:
        raise fail(
            f"operator {operator.name}",
            "Direct activation must preserve its element type",
        )
    quant_params_name = operator.attributes.get("quant_params")
    quant_params: TensorInfo | None = None
    if kind == "requantize" and quant_params_name is None:
        raise fail(
            f"operator {operator.name}.quant_params",
            "Direct Requantize requires a fixed 16-element INT32 constant",
        )
    if quant_params_name is not None:
        if not isinstance(quant_params_name, str) or quant_params_name not in tensors:
            raise fail(
                f"operator {operator.name}.quant_params",
                "must name a fixed 16-element INT32 constant",
            )
        quant_params = tensors[quant_params_name]
        if (
            quant_params.kind != "constant"
            or quant_params.dtype != "int32"
            or quant_params.shape != (16,)
        ):
            raise fail(
                f"operator {operator.name}.quant_params",
                "must be a 16-element INT32 constant",
            )

    if plan.compact_c:
        stage = plan.post_op_names.index(operator.name)
        actual_source = panel if stage == 0 else source
        tasks: list[VirtualTask] = []
        tile_elements = compact_elementwise_tile_elements(
            DTYPE_BITS[actual_source.dtype], DTYPE_BITS[destination.dtype],
            (target or TargetConfig()).task_entries,
        )
        for start in range(0, plan.n, tile_elements):
            chunk_length = min(tile_elements, plan.n - start)
            source_offset = start * 4 if stage == 0 else element_byte_offset(
                start, source.dtype
            )
            destination_offset = element_byte_offset(start, destination.dtype)
            source_bytes = dtype_storage_bytes(
                actual_source.dtype, chunk_length
            )
            destination_bytes = dtype_storage_bytes(
                destination.dtype, chunk_length
            )
            common = {
                "src0": _direct_subregion_reference(
                    actual_source, source_offset, source_bytes
                ),
                "dst": _direct_subregion_reference(
                    destination, destination_offset, destination_bytes
                ),
                "round_mode": "nearest_even",
                "saturate_enable": True,
            }
            reads = [actual_source.name]
            if quant_params is not None:
                common["quant_params"] = quant_params.name
                common["scale_mode"] = "none"
                reads.append(quant_params.name)
            elif kind != "requantize":
                common["scale_mode"] = "per_tensor"
                common["internal_fp32_enable"] = True
            task_name = (
                operator.name
                if plan.n <= tile_elements
                else f"{operator.name}_n{start}"
            )
            tasks.append(VirtualTask(
                name=task_name,
                engine="complex",
                opcode="REQUANTIZE" if kind == "requantize" else "ACT",
                reads=tuple(reads),
                writes=(destination.name,),
                descriptor={
                    "common": common,
                    "complex": {
                        "rows": 1,
                        "length": chunk_length,
                        "valid_length": chunk_length,
                        "function": kind,
                        "src0_row_stride_bytes": source_bytes,
                        "src1_row_stride_bytes": 0,
                        "src2_row_stride_bytes": 0,
                        "dst_row_stride_bytes": destination_bytes,
                        "src0_scale": parse_float(
                            0.0 if quant_params is not None or kind == "requantize"
                            else operator.attributes.get("input_scale", 1.0),
                            f"operator {operator.name}.input_scale",
                        ),
                        "src1_scale": 0.0,
                        "src2_scale": 0.0,
                        "dst_scale": parse_float(
                            0.0 if quant_params is not None or kind == "requantize"
                            else operator.attributes.get("output_scale", 1.0),
                            f"operator {operator.name}.output_scale",
                        ),
                        "epsilon": 0.0,
                        "input_clip_min": (
                            0.0 if quant_params is not None or kind == "requantize"
                            else parse_float(
                                operator.attributes.get("clip_min", -16.0),
                                f"operator {operator.name}.clip_min",
                            )
                        ),
                        "input_clip_max": (
                            0.0 if quant_params is not None or kind == "requantize"
                            else parse_float(
                                operator.attributes.get("clip_max", 16.0),
                                f"operator {operator.name}.clip_max",
                            )
                        ),
                        "scratch_request_elems": 0,
                    },
                },
                planning={
                    "pipeline_storage": "direct_compact_c_to_linear",
                    "pipeline_producer_engine": "matrix",
                    "pipeline_consumer_engine": "complex",
                    "pipeline_tile_elements": chunk_length,
                    "pipeline_stage": stage,
                    "pipeline_source_dtype": actual_source.dtype,
                    "pipeline_destination_dtype": destination.dtype,
                    "admission_pipeline_group": (
                        f"direct:{plan.operator_name}:n{start}"
                    ),
                    "tile_origin": [0, start],
                    "logical_m": 1,
                    "logical_n": chunk_length,
                },
                read_spans=((actual_source.name, source_offset, source_bytes),),
                write_spans=((
                    destination.name, destination_offset, destination_bytes
                ),),
                high_level_node=operator.name,
            ))
        return tasks

    row_tiles = (plan.m + DIRECT_PANEL_TILE - 1) // DIRECT_PANEL_TILE
    column_tiles = (plan.n + DIRECT_PANEL_TILE - 1) // DIRECT_PANEL_TILE
    tile_count = row_tiles * column_tiles
    tasks: list[VirtualTask] = []
    for row_tile in range(row_tiles):
        for column_tile in range(column_tiles):
            tile_index = row_tile * column_tiles + column_tile
            tile_offset = tile_index * 1024
            source_bytes = 256 * element_bytes(source.dtype)
            destination_bytes = 256 * element_bytes(destination.dtype)
            source_ref = _direct_subregion_reference(
                panel, tile_offset, source_bytes
            )
            source_ref["dtype"] = source.dtype
            destination_ref = _direct_subregion_reference(
                panel, tile_offset, destination_bytes
            )
            destination_ref["dtype"] = destination.dtype
            common: dict[str, Any] = {
                "src0": source_ref,
                "dst": destination_ref,
                "round_mode": "nearest_even",
                "saturate_enable": True,
            }
            reads = [panel.name]
            if quant_params is not None:
                common["quant_params"] = quant_params.name
                common["scale_mode"] = "none"
                reads.append(quant_params.name)
            elif kind != "requantize":
                common["scale_mode"] = "per_tensor"
                common["internal_fp32_enable"] = True
            name = (
                operator.name
                if tile_count == 1
                else (
                    f"{operator.name}_m{row_tile * DIRECT_PANEL_TILE}"
                    f"_n{column_tile * DIRECT_PANEL_TILE}"
                )
            )
            tasks.append(VirtualTask(
                name=name,
                engine="complex",
                opcode="REQUANTIZE" if kind == "requantize" else "ACT",
                reads=tuple(reads),
                writes=(panel.name,),
                descriptor={
                    "common": common,
                    "complex": {
                        "rows": 1,
                        "length": 256,
                        "valid_length": 256,
                        "function": kind,
                        "src0_row_stride_bytes": source_bytes,
                        "src1_row_stride_bytes": 0,
                        "src2_row_stride_bytes": 0,
                        "dst_row_stride_bytes": destination_bytes,
                        "src0_scale": parse_float(
                            0.0 if quant_params is not None or kind == "requantize" else
                            operator.attributes.get("input_scale", 1.0),
                            f"operator {operator.name}.input_scale",
                        ),
                        "src1_scale": 0.0,
                        "src2_scale": 0.0,
                        "dst_scale": parse_float(
                            0.0 if quant_params is not None or kind == "requantize" else
                            operator.attributes.get("output_scale", 1.0),
                            f"operator {operator.name}.output_scale",
                        ),
                        "epsilon": 0.0,
                        "input_clip_min": (
                            0.0 if quant_params is not None or kind == "requantize" else parse_float(
                                operator.attributes.get("clip_min", -16.0),
                                f"operator {operator.name}.clip_min",
                            )
                        ),
                        "input_clip_max": (
                            0.0 if quant_params is not None or kind == "requantize" else parse_float(
                                operator.attributes.get("clip_max", 16.0),
                                f"operator {operator.name}.clip_max",
                            )
                        ),
                        "scratch_request_elems": 0,
                    },
                },
                planning={
                    "pipeline_storage": "direct_panel_c_in_place",
                    "pipeline_producer_engine": "matrix",
                    "pipeline_consumer_engine": "complex",
                    "pipeline_tile_elements": 256,
                    "pipeline_stage": plan.post_op_names.index(operator.name),
                    "pipeline_source_dtype": source.dtype,
                    "pipeline_destination_dtype": destination.dtype,
                    "admission_pipeline_group": (
                        f"direct:{plan.operator_name}:{row_tile}:{column_tile}"
                    ),
                    "tile_origin": [
                        row_tile * DIRECT_PANEL_TILE,
                        column_tile * DIRECT_PANEL_TILE,
                    ],
                    "logical_m": min(
                        DIRECT_PANEL_TILE,
                        plan.m - row_tile * DIRECT_PANEL_TILE,
                    ),
                    "logical_n": min(
                        DIRECT_PANEL_TILE,
                        plan.n - column_tile * DIRECT_PANEL_TILE,
                    ),
                },
                read_spans=((panel.name, tile_offset, source_bytes),),
                write_spans=((panel.name, tile_offset, destination_bytes),),
                high_level_node=operator.name,
            ))
    return tasks


def make_direct_panel_dma_task(
    name: str,
    tensor: TensorInfo,
    *,
    direction: str,
    high_level_node: str,
) -> VirtualTask:
    """Move a byte-addressed Direct panel between its DDR backing and L1."""

    if direction not in ("load", "store"):
        raise ValueError("Direct panel DMA direction must be load or store")
    if tensor.ddr_offset is None or tensor.l1_addr is None:
        raise fail("lowering", f"Direct panel {tensor.name!r} has no storage")
    ddr = tensor_reference(tensor, "ddr")
    l1 = tensor_reference(tensor, "l1")
    # The DMA transfer count is in bytes, so explicitly use INT8 endpoint
    # records even for an INT16 panel or packed INT32 result.
    ddr["dtype"] = "int8"
    l1["dtype"] = "int8"
    source = ddr if direction == "load" else l1
    destination = l1 if direction == "load" else ddr
    return VirtualTask(
        name=name,
        engine="dma",
        opcode="COPY_1D",
        reads=(tensor.name,),
        writes=(tensor.name,),
        descriptor={
            "common": {"src0": source, "dst": destination},
            "dma": {
                "rank": 1,
                "shape": [tensor.storage_bytes],
                "src_stride_bytes": [0],
                "dst_stride_bytes": [0],
                "burst_beats": 16,
                "max_outstanding": 8,
            },
        },
        high_level_node=high_level_node,
    )


def make_direct_compact_c_copy_task(
    plan: DirectGemmPlan,
    tensors: Mapping[str, TensorInfo],
) -> VirtualTask:
    """Copy the logical part of an M=1 compact C row to its tensor."""

    source = tensors[plan.packed_c_name]
    destination = tensors[plan.destination_name]
    logical_bytes = plan.n * 4
    return VirtualTask(
        name=f"__direct_linearize_{plan.operator_name}_c",
        engine="dma",
        opcode="COPY_1D",
        reads=(source.name,),
        writes=(destination.name,),
        descriptor={
            "common": {
                "src0": _direct_subregion_reference(
                    source, 0, logical_bytes
                ),
                "dst": _direct_subregion_reference(
                    destination, 0, logical_bytes
                ),
            },
            "dma": {
                "rank": 1,
                "shape": [plan.n],
                "src_stride_bytes": [0],
                "dst_stride_bytes": [0],
                "burst_beats": 16,
                "max_outstanding": 8,
            },
        },
        planning={"layout_conversion": "direct_compact_c_to_linear"},
        read_spans=((source.name, 0, logical_bytes),),
        write_spans=((destination.name, 0, logical_bytes),),
        high_level_node=plan.operator_name,
    )


def tiled_matrix_bytes(
    rows: int,
    columns: int,
    dtype: str,
    target: TargetConfig,
) -> int:
    elements = (
        ((rows + target.kt - 1) // target.kt)
        * ((columns + target.nt - 1) // target.nt)
        * target.kt
        * target.nt
    )
    return dtype_storage_bytes(dtype, elements)


def make_dma_copy_task(
    name: str,
    source: TensorInfo,
    destination: TensorInfo,
    *,
    source_space: str = "l1",
    destination_space: str = "l1",
    high_level_node: str = "",
    flags: Mapping[str, Any] | None = None,
) -> VirtualTask:
    elements = product(source.shape)
    if elements != product(destination.shape):
        raise fail("lowering", f"{name} source and destination sizes differ")
    if source.dtype != destination.dtype:
        raise fail("lowering", f"{name} source and destination dtypes differ")
    byte_copy = source.dtype == "int4"
    if byte_copy and source.storage_bytes != destination.storage_bytes:
        raise fail("lowering", f"{name} packed INT4 storage sizes differ")
    source_ref = tensor_reference(source, source_space)
    destination_ref = tensor_reference(destination, destination_space)
    if byte_copy:
        source_ref["dtype"] = "int8"
        destination_ref["dtype"] = "int8"
    return VirtualTask(
        name=name,
        engine="dma",
        opcode="COPY_1D",
        reads=(source.name,),
        writes=(destination.name,),
        descriptor={
            "common": {
                "src0": source_ref,
                "dst": destination_ref,
            },
            "dma": {
                "rank": 1,
                "shape": [source.storage_bytes if byte_copy else elements],
                "src_stride_bytes": [0],
                "dst_stride_bytes": [0],
                "burst_beats": 16,
                "max_outstanding": 8,
            },
        },
        flags={} if flags is None else dict(flags),
        high_level_node=high_level_node,
    )


_MATRIX_BLOCK_ATTRIBUTES = {
    "block_m",
    "block_n",
    "block_k",
    "block_group_rows",
    "block_group_columns",
}


def _matrix_blocking_requested(
    operator: OperatorInfo,
    *,
    m: int,
    n: int,
    k: int,
) -> bool:
    return (
        m > matrix_outer_product.INSTRUCTION_DIMENSION_LIMIT
        or n > matrix_outer_product.INSTRUCTION_DIMENSION_LIMIT
        or k > matrix_outer_product.INSTRUCTION_DIMENSION_LIMIT
        or any(
            name in operator.attributes
            for name in _MATRIX_BLOCK_ATTRIBUTES
        )
    )


def _matrix_axis_block_size(
    operator: OperatorInfo,
    name: str,
    axis_length: int,
    hardware_tile: int,
    address_grain: int,
) -> int:
    unit = math.lcm(hardware_tile, address_grain)
    limit = matrix_outer_product.INSTRUCTION_DIMENSION_LIMIT
    maximum = (limit // unit) * unit
    location = f"operator {operator.name}.{name}"
    if maximum == 0:
        raise fail(
            location,
            f"hardware tile and address units need a block larger than {limit}",
        )
    default = min(
        maximum,
        (
            (min(axis_length, limit) + unit - 1)
            // unit
        )
        * unit,
    )
    value = parse_int(
        operator.attributes.get(name, default),
        location,
        1,
        limit,
    )
    if value % unit:
        raise fail(
            location,
            f"must be divisible by {unit} for tile and address alignment",
        )
    return value


def _matrix_stage_bytes(
    plan: matrix_outer_product.MatrixSchedulePlan,
    source_dtype: str,
    weight_dtype: str,
    destination_dtype: str,
    target: TargetConfig,
    *,
    row_slots: int,
    column_slots: int,
    accumulated: bool,
    start: int = 0,
) -> int:
    effective_m = max(row.size for row in plan.row_blocks)
    effective_n = max(column.size for column in plan.column_blocks)
    operand_buffer_count = 2 if len(plan.reduction_blocks) > 1 else 1
    a_bytes = logical_tensor_bytes(
        (effective_m, plan.block_k), source_dtype
    )
    b_bytes = tiled_matrix_bytes(
        plan.block_k, effective_n, weight_dtype, target
    )
    output_slots = row_slots * column_slots
    if accumulated:
        output_bytes = logical_tensor_bytes(
            (effective_m, effective_n), "int32"
        )
        if destination_dtype != "int32":
            output_bytes += logical_tensor_bytes(
                (effective_m, effective_n), destination_dtype
            )
    else:
        output_bytes = logical_tensor_bytes(
            (effective_m, effective_n), destination_dtype
        )
    cursor = start
    for _slot in range(row_slots * operand_buffer_count):
        cursor = align_up(cursor, 64) + a_bytes
    for _slot in range(column_slots * operand_buffer_count):
        cursor = align_up(cursor, 256) + b_bytes
    for _slot in range(output_slots):
        if accumulated:
            cursor = align_up(cursor, 64) + logical_tensor_bytes(
                (effective_m, effective_n), "int32"
            )
            if destination_dtype != "int32":
                cursor = align_up(cursor, 64) + logical_tensor_bytes(
                    (effective_m, effective_n), destination_dtype
                )
        else:
            cursor = align_up(cursor, 64) + output_bytes
    if accumulated and destination_dtype != "int32":
        cursor = align_up(cursor, 64) + logical_tensor_bytes(
            (effective_m, effective_n), "int32"
        )
    return cursor - start


def _matrix_group_transfer_bytes(
    plan: matrix_outer_product.MatrixSchedulePlan,
    source_dtype: str,
    weight_dtype: str,
    target: TargetConfig,
    *,
    row_slots: int,
    column_slots: int,
) -> tuple[int, int]:
    """Estimate A and B staging traffic for an output-block grouping."""

    row_group_count = (
        len(plan.row_blocks) + row_slots - 1
    ) // row_slots
    column_group_count = (
        len(plan.column_blocks) + column_slots - 1
    ) // column_slots
    a_bytes_once = sum(
        logical_tensor_bytes(
            (row.size, reduction.size),
            source_dtype,
        )
        for row in plan.row_blocks
        for reduction in plan.reduction_blocks
    )
    b_bytes_once = sum(
        tiled_matrix_bytes(
            reduction.size,
            column.size,
            weight_dtype,
            target,
        )
        for column in plan.column_blocks
        for reduction in plan.reduction_blocks
    )
    return (
        a_bytes_once * column_group_count,
        b_bytes_once * row_group_count,
    )


def _matrix_group_policy(
    plan: matrix_outer_product.MatrixSchedulePlan,
    source_dtype: str,
    weight_dtype: str,
    target: TargetConfig,
    *,
    row_slots: int,
    column_slots: int,
) -> str:
    baseline_a, baseline_b = _matrix_group_transfer_bytes(
        plan,
        source_dtype,
        weight_dtype,
        target,
        row_slots=1,
        column_slots=1,
    )
    selected_a, selected_b = _matrix_group_transfer_bytes(
        plan,
        source_dtype,
        weight_dtype,
        target,
        row_slots=row_slots,
        column_slots=column_slots,
    )
    saved_a = baseline_a - selected_a
    saved_b = baseline_b - selected_b
    if saved_a == 0 and saved_b == 0:
        return "independent_output_blocks"
    if saved_b > saved_a:
        return "weight_stationary_blocks"
    if saved_a > saved_b:
        return "input_stationary_blocks"
    return "balanced_block_reuse"


def _choose_matrix_group_shape(
    operator: OperatorInfo,
    preliminary: matrix_outer_product.MatrixSchedulePlan,
    source_dtype: str,
    weight_dtype: str,
    destination_dtype: str,
    target: TargetConfig,
    allocator: AddressAllocator,
) -> tuple[int, int]:
    row_count = len(preliminary.row_blocks)
    column_count = len(preliminary.column_blocks)
    accumulated = len(preliminary.reduction_blocks) > 1
    explicit = (
        "block_group_rows" in operator.attributes
        or "block_group_columns" in operator.attributes
    )
    if explicit:
        row_slots = parse_int(
            operator.attributes.get("block_group_rows", 1),
            f"operator {operator.name}.block_group_rows",
            1,
            32,
        )
        column_slots = parse_int(
            operator.attributes.get("block_group_columns", 1),
            f"operator {operator.name}.block_group_columns",
            1,
            32,
        )
        row_slots = min(row_slots, row_count)
        column_slots = min(column_slots, column_count)
        candidates = [(row_slots, column_slots)]
    else:
        candidates = [
            (rows, columns)
            for rows in range(1, min(32, row_count) + 1)
            for columns in range(1, min(32, column_count) + 1)
        ]

    if allocator.limit > target.l1_bytes:
        working_start = align_up(target.l1_base, 256)
        available = target.l1_bytes - working_start
    else:
        working_start = allocator.cursor
        available = allocator.limit - allocator.cursor
    feasible: list[
        tuple[tuple[int, int, int, int, int, int], int, int]
    ] = []
    for row_slots, column_slots in candidates:
        required = _matrix_stage_bytes(
            preliminary,
            source_dtype,
            weight_dtype,
            destination_dtype,
            target,
            row_slots=row_slots,
            column_slots=column_slots,
            accumulated=accumulated,
            start=working_start,
        )
        if required <= available:
            if explicit:
                return row_slots, column_slots
            a_transfer, b_transfer = _matrix_group_transfer_bytes(
                preliminary,
                source_dtype,
                weight_dtype,
                target,
                row_slots=row_slots,
                column_slots=column_slots,
            )
            group_count = (
                (row_count + row_slots - 1) // row_slots
            ) * (
                (column_count + column_slots - 1) // column_slots
            )
            output_blocks = row_slots * column_slots
            issue_waves = (
                output_blocks + target.task_entries - 1
            ) // target.task_entries
            # A working group does not have to fit in one Task Table
            # population.  Commands enter the table in successive waves
            # while the group's L1 allocations remain live.  Operand
            # traffic is therefore the primary criterion; the number of
            # admission waves is only a tie-breaker between schedules with
            # the same compulsory traffic.
            score = (
                a_transfer + b_transfer,
                group_count,
                issue_waves,
                -output_blocks,
                required,
                row_slots + column_slots,
            )
            feasible.append((score, row_slots, column_slots))
    if feasible:
        _score, row_slots, column_slots = min(feasible)
        return row_slots, column_slots
    smallest = candidates[0] if explicit else (1, 1)
    required = _matrix_stage_bytes(
        preliminary,
        source_dtype,
        weight_dtype,
        destination_dtype,
        target,
        row_slots=smallest[0],
        column_slots=smallest[1],
        accumulated=accumulated,
        start=working_start,
    )
    raise L1CapacityError(
        f"operator {operator.name}: "
        f"block schedule needs about 0x{required:x} bytes of L1 work "
        f"storage; 0x{max(0, available):x} bytes remain"
    )


def _tensor_ref_with_byte_offset(
    tensor: TensorInfo,
    byte_offset: int,
) -> dict[str, Any]:
    if tensor.l1_addr is None:
        raise fail("lowering", f"tensor {tensor.name!r} has no L1 address")
    if byte_offset < 0 or byte_offset >= tensor.storage_bytes:
        raise fail(
            "lowering",
            f"byte offset 0x{byte_offset:x} is outside {tensor.name!r}",
        )
    return {
        "addr": tensor.l1_addr + byte_offset,
        "space": "l1",
        "dtype": tensor.dtype,
        "region_bytes": tensor.storage_bytes - byte_offset,
    }


def _matrix_row_transfer_tasks(
    name: str,
    source: TensorInfo,
    destination: TensorInfo,
    *,
    source_byte_offset: int,
    destination_byte_offset: int,
    rows: int,
    row_elements: int,
    source_row_bytes: int,
    destination_row_bytes: int,
    pack: bool,
    high_level_node: str,
) -> list[VirtualTask]:
    if source.dtype != destination.dtype:
        raise fail("lowering", f"{name} requires equal dtypes")
    dtype = source.dtype
    row_bytes = logical_tensor_bytes((row_elements,), dtype)
    spaced_stride = source_row_bytes if pack else destination_row_bytes
    source_ref = _tensor_ref_with_byte_offset(source, source_byte_offset)
    destination_ref = _tensor_ref_with_byte_offset(
        destination, destination_byte_offset
    )
    dma_element_bytes = DTYPE_BITS[dtype] // 8
    dma_row_count = row_elements
    if dtype == "int4":
        # DMA has no nibble-addressed element mode.  Matrix staging still
        # moves the exact packed bytes, so expose both endpoints as INT8 and
        # express COPY counts in bytes.  PACK/SPLIT already encode their
        # segment sizes and strides in bytes.
        source_ref["dtype"] = "int8"
        destination_ref["dtype"] = "int8"
        dma_element_bytes = 1
        dma_row_count = row_bytes
    if (
        rows <= 64
        and row_bytes <= 64 * dma_element_bytes
        and spaced_stride <= 4096
        and int(source_ref["addr"]) % 8 == 0
        and int(destination_ref["addr"]) % 8 == 0
    ):
        return [
            VirtualTask(
                name=name,
                engine="dma",
                opcode="PACK" if pack else "SPLIT",
                reads=(source.name,),
                writes=(destination.name,),
                descriptor={
                    "common": {
                        "src0": source_ref,
                        "dst": destination_ref,
                    },
                    "dma": {
                        "rank": 1,
                        "shape": [rows],
                        "segment_count": rows,
                        "segment_bytes": row_bytes,
                        "segment_stride": spaced_stride,
                    },
                },
                high_level_node=high_level_node,
            )
        ]

    result: list[VirtualTask] = []
    for row in range(rows):
        source_offset = source_byte_offset + row * source_row_bytes
        destination_offset = (
            destination_byte_offset + row * destination_row_bytes
        )
        row_source = _tensor_ref_with_byte_offset(source, source_offset)
        row_destination = _tensor_ref_with_byte_offset(
            destination, destination_offset
        )
        if (
            int(row_source["addr"]) % 8
            or int(row_destination["addr"]) % 8
        ):
            raise fail(
                f"operator {high_level_node}",
                f"{name} needs an 8-byte aligned row address; the inline "
                "DMA stride field is too small for this tensor shape",
            )
        result.append(
            VirtualTask(
                name=f"{name}_row_{row}",
                engine="dma",
                opcode="COPY_1D",
                reads=(source.name,),
                writes=(destination.name,),
                descriptor={
                    "common": {
                        "src0": row_source,
                        "dst": row_destination,
                    },
                    "dma": {
                        "rank": 1,
                        "shape": [dma_row_count],
                        "src_stride_bytes": [0],
                        "dst_stride_bytes": [0],
                    },
                },
                high_level_node=high_level_node,
            )
        )
    return result


def _stage_matrix_a_tasks(
    operator: OperatorInfo,
    source: TensorInfo,
    stage: TensorInfo,
    row: matrix_outer_product.AxisBlock,
    reduction: matrix_outer_product.AxisBlock,
    index: str,
) -> list[VirtualTask]:
    source_row_bytes = logical_tensor_bytes(
        (source.shape[1],), source.dtype
    )
    stage_row_bytes = logical_tensor_bytes(
        (reduction.size,), source.dtype
    )
    start_element = row.start * source.shape[1] + reduction.start
    source_byte_offset = element_byte_offset(start_element, source.dtype)
    return _matrix_row_transfer_tasks(
        f"{operator.name}_stage_a_{index}",
        source,
        stage,
        source_byte_offset=source_byte_offset,
        destination_byte_offset=0,
        rows=row.size,
        row_elements=reduction.size,
        source_row_bytes=source_row_bytes,
        destination_row_bytes=stage_row_bytes,
        pack=True,
        high_level_node=operator.name,
    )


def _stage_matrix_b_tasks(
    operator: OperatorInfo,
    weight: TensorInfo,
    stage: TensorInfo,
    column: matrix_outer_product.AxisBlock,
    reduction: matrix_outer_product.AxisBlock,
    target: TargetConfig,
    index: str,
) -> list[VirtualTask]:
    global_n_tiles = (weight.shape[1] + target.nt - 1) // target.nt
    local_n_tiles = (column.size + target.nt - 1) // target.nt
    local_k_tiles = (reduction.size + target.kt - 1) // target.kt
    k_tile_start = reduction.start // target.kt
    n_tile_start = column.start // target.nt
    n_tile_inner = column.start % target.nt
    tile_elements = target.kt * target.nt
    copy_elements = local_n_tiles * tile_elements
    result: list[VirtualTask] = []
    if n_tile_inner and n_tile_inner + column.size > target.nt:
        raise fail(
            f"operator {operator.name}",
            "Matrix-B sub-tile crosses a packed N tile",
        )
    if not n_tile_inner and local_n_tiles == global_n_tiles:
        source_offset = element_byte_offset(
            (k_tile_start * global_n_tiles + n_tile_start) * tile_elements,
            weight.dtype,
        )
        source_ref = _tensor_ref_with_byte_offset(weight, source_offset)
        destination_ref = _tensor_ref_with_byte_offset(stage, 0)
        copy_count = local_k_tiles * copy_elements
        if weight.dtype == "int4":
            source_ref["dtype"] = "int8"
            destination_ref["dtype"] = "int8"
            copy_count = logical_tensor_bytes((copy_count,), weight.dtype)
        if int(source_ref["addr"]) % 8 or int(destination_ref["addr"]) % 8:
            raise fail(
                f"operator {operator.name}",
                "packed Matrix-B block must begin at an 8-byte address",
            )
        return [
            VirtualTask(
                name=f"{operator.name}_stage_b_{index}",
                engine="dma",
                opcode="COPY_1D",
                reads=(weight.name,),
                writes=(stage.name,),
                descriptor={
                    "common": {"src0": source_ref, "dst": destination_ref},
                    "dma": {
                        "rank": 1,
                        "shape": [copy_count],
                        "src_stride_bytes": [0],
                        "dst_stride_bytes": [0],
                    },
                },
                high_level_node=operator.name,
            )
        ]

    for local_k_tile in range(local_k_tiles):
        global_tile = (
            (k_tile_start + local_k_tile) * global_n_tiles
            + n_tile_start
        )
        local_tile = local_k_tile * local_n_tiles
        if n_tile_inner:
            for tile_row in range(target.kt):
                source_element = (
                    global_tile * tile_elements
                    + tile_row * target.nt
                    + n_tile_inner
                )
                destination_element = (
                    local_tile * tile_elements
                    + tile_row * target.nt
                )
                source_ref = _tensor_ref_with_byte_offset(
                    weight,
                    element_byte_offset(source_element, weight.dtype),
                )
                destination_ref = _tensor_ref_with_byte_offset(
                    stage,
                    element_byte_offset(
                        destination_element, stage.dtype
                    ),
                )
                copy_count = column.size
                if weight.dtype == "int4":
                    source_ref["dtype"] = "int8"
                    destination_ref["dtype"] = "int8"
                    copy_count = logical_tensor_bytes(
                        (column.size,), weight.dtype
                    )
                if (
                    int(source_ref["addr"]) % 8
                    or int(destination_ref["addr"]) % 8
                ):
                    raise fail(
                        f"operator {operator.name}",
                        "packed Matrix-B row fragment must begin at an "
                        "8-byte address",
                    )
                result.append(
                    VirtualTask(
                        name=(
                            f"{operator.name}_stage_b_{index}"
                            f"_ktile_{local_k_tile}_row_{tile_row}"
                        ),
                        engine="dma",
                        opcode="COPY_1D",
                        reads=(weight.name,),
                        writes=(stage.name,),
                        descriptor={
                            "common": {
                                "src0": source_ref,
                                "dst": destination_ref,
                            },
                            "dma": {
                                "rank": 1,
                                "shape": [copy_count],
                                "src_stride_bytes": [0],
                                "dst_stride_bytes": [0],
                            },
                        },
                        high_level_node=operator.name,
                    )
                )
            continue
        source_offset = element_byte_offset(
            global_tile * tile_elements, weight.dtype
        )
        destination_offset = element_byte_offset(
            local_tile * tile_elements, stage.dtype
        )
        source_ref = _tensor_ref_with_byte_offset(weight, source_offset)
        destination_ref = _tensor_ref_with_byte_offset(
            stage, destination_offset
        )
        copy_count = copy_elements
        if weight.dtype == "int4":
            source_ref["dtype"] = "int8"
            destination_ref["dtype"] = "int8"
            copy_count = logical_tensor_bytes((copy_count,), weight.dtype)
        if (
            int(source_ref["addr"]) % 8
            or int(destination_ref["addr"]) % 8
        ):
            raise fail(
                f"operator {operator.name}",
                "packed Matrix-B tile rows must begin at 8-byte addresses",
            )
        result.append(
            VirtualTask(
                name=(
                    f"{operator.name}_stage_b_{index}"
                    f"_ktile_{local_k_tile}"
                ),
                engine="dma",
                opcode="COPY_1D",
                reads=(weight.name,),
                writes=(stage.name,),
                descriptor={
                    "common": {
                        "src0": source_ref,
                        "dst": destination_ref,
                    },
                    "dma": {
                        "rank": 1,
                        "shape": [copy_count],
                        "src_stride_bytes": [0],
                        "dst_stride_bytes": [0],
                    },
                },
                high_level_node=operator.name,
            )
        )
    return result


def _make_matrix_zero_task(
    name: str,
    destination: TensorInfo,
    *,
    m: int,
    n: int,
    high_level_node: str,
    local: bool = False,
) -> VirtualTask:
    return VirtualTask(
        name=name,
        engine="matrix",
        opcode="GEMM_ZERO_LOCAL" if local else "GEMM_ZERO",
        reads=(),
        writes=(destination.name,),
        descriptor={
            "common": {"dst": destination.name},
            "matrix": {
                "m": m,
                "n": n,
                "k": 1,
            },
        },
        high_level_node=high_level_node,
    )


def _make_matrix_accum_task(
    name: str,
    source: TensorInfo,
    weight: TensorInfo,
    destination: TensorInfo,
    *,
    target: TargetConfig,
    m: int,
    n: int,
    k: int,
    high_level_node: str,
    hold: bool = False,
    planning: Mapping[str, Any] | None = None,
) -> VirtualTask:
    if destination.dtype != "int32":
        raise fail("lowering", f"{name} accumulator must use int32")
    if weight.dtype != source.dtype:
        raise fail(
            f"operator {high_level_node}",
            "matrix inputs A and B must use the same dtype",
        )
    opcode = "GEMM_ACCUM_HOLD" if hold else "GEMM_ACCUM"
    task_planning = (
        _matrix_parallel_planning(
            m, n, source.dtype, weight.dtype, target
        )
        if planning is None
        else dict(planning)
    )
    return VirtualTask(
        name=name,
        engine="matrix",
        opcode=opcode,
        reads=(source.name, weight.name, destination.name),
        writes=(destination.name,),
        descriptor={
            "common": {
                "src0": source.name,
                "src1": weight.name,
                "dst": destination.name,
            },
            "matrix": {
                "m": m,
                "n": n,
                "k": k,
            },
        },
        planning=task_planning,
        high_level_node=high_level_node,
    )


def _make_matrix_rescale_task(
    name: str,
    accumulator: TensorInfo,
    zero: TensorInfo,
    destination: TensorInfo,
    *,
    rows: int,
    columns: int,
    shift: int,
    high_level_node: str,
) -> VirtualTask:
    if shift > 8:
        raise fail(
            f"operator {high_level_node}.output_shift",
            "K-block accumulation followed by integer output supports "
            "output_shift in 0..8 with the current Complex scale field",
        )
    source_scale = math.ldexp(1.0, -shift)
    return VirtualTask(
        name=name,
        engine="complex",
        opcode="ADD_RESCALE",
        reads=(accumulator.name, zero.name),
        writes=(destination.name,),
        descriptor={
            "common": {
                "src0": accumulator.name,
                "src1": zero.name,
                "dst": destination.name,
                "round_mode": "nearest_even",
                "saturate_enable": True,
                "scale_mode": "per_tensor",
                "internal_fp32_enable": True,
            },
            "complex": {
                "rows": rows,
                "length": columns,
                "valid_length": columns,
                "function": "add_rescale",
                "src0_scale": source_scale,
                "src1_scale": source_scale,
                "dst_scale": 1.0,
                "epsilon": 0.0,
                "input_clip_min": 0.0,
                "input_clip_max": 0.0,
                "scratch_request_elems": 0,
            },
        },
        high_level_node=high_level_node,
    )


def _store_matrix_output_tasks(
    operator: OperatorInfo,
    stage: TensorInfo,
    destination: TensorInfo,
    row: matrix_outer_product.AxisBlock,
    column: matrix_outer_product.AxisBlock,
    index: str,
) -> list[VirtualTask]:
    stage_row_bytes = logical_tensor_bytes(
        (column.size,), destination.dtype
    )
    destination_row_bytes = logical_tensor_bytes(
        (destination.shape[1],), destination.dtype
    )
    destination_element = (
        row.start * destination.shape[1] + column.start
    )
    destination_offset = element_byte_offset(
        destination_element, destination.dtype
    )
    return _matrix_row_transfer_tasks(
        f"{operator.name}_store_c_{index}",
        stage,
        destination,
        source_byte_offset=0,
        destination_byte_offset=destination_offset,
        rows=row.size,
        row_elements=column.size,
        source_row_bytes=stage_row_bytes,
        destination_row_bytes=destination_row_bytes,
        pack=False,
        high_level_node=operator.name,
    )


def _matrix_product_planning(
    plan: matrix_outer_product.MatrixSchedulePlan,
    product_step: matrix_outer_product.ProductStep,
    source_dtype: str,
    weight_dtype: str,
    target: TargetConfig,
) -> dict[str, Any]:
    result = _matrix_parallel_planning(
        product_step.row.size,
        product_step.column.size,
        source_dtype,
        weight_dtype,
        target,
    )
    result.update(
        {
            "block_method": "block_outer_product",
            "group_policy": _matrix_group_policy(
                plan,
                source_dtype,
                weight_dtype,
                target,
                row_slots=plan.row_group_blocks,
                column_slots=plan.column_group_blocks,
            ),
            "group_rows": plan.row_group_blocks,
            "group_columns": plan.column_group_blocks,
            "staged_output_block_count": (
                plan.row_group_blocks * plan.column_group_blocks
            ),
            "task_table_entries": target.task_entries,
            "task_table_issue_waves": (
                product_step.a_use_count * product_step.b_use_count
                + target.task_entries
                - 1
            )
            // target.task_entries,
            "a_block_use_count": product_step.a_use_count,
            "b_block_use_count": product_step.b_use_count,
        }
    )
    return result


def lower_blocked_matmul(
    operator: OperatorInfo,
    source: TensorInfo,
    weight: TensorInfo,
    destination: TensorInfo,
    allocator: AddressAllocator,
    target: TargetConfig,
    requant_by_shift: Mapping[int, str],
    tensors: dict[str, TensorInfo],
) -> list[VirtualTask]:
    m, k = source.shape
    n = weight.shape[1]
    use_psum_bypass = (
        k > matrix_outer_product.INSTRUCTION_DIMENSION_LIMIT
        and source.dtype == weight.dtype
        and source.dtype in ("int8", "int16")
    )
    source_address_grain = 64 // DTYPE_BITS[source.dtype]
    destination_address_grain = 64 // DTYPE_BITS[destination.dtype]
    block_m = _matrix_axis_block_size(
        operator, "block_m", m, target.mt, 8
    )
    block_n = _matrix_axis_block_size(
        operator,
        "block_n",
        n,
        target.nt,
        destination_address_grain,
    )
    block_k = _matrix_axis_block_size(
        operator,
        "block_k",
        k,
        target.kt,
        source_address_grain,
    )
    schedule_mt = math.lcm(target.mt, 8)
    schedule_nt = math.lcm(target.nt, destination_address_grain)
    schedule_kt = math.lcm(target.kt, source_address_grain)
    try:
        preliminary = matrix_outer_product.build_matrix_schedule(
            m,
            n,
            k,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            row_group_blocks=1,
            column_group_blocks=1,
            mt=schedule_mt,
            nt=schedule_nt,
            kt=schedule_kt,
        )
    except matrix_outer_product.MatrixScheduleError as error:
        raise fail(f"operator {operator.name}", str(error)) from error
    row_slots, column_slots = _choose_matrix_group_shape(
        operator,
        preliminary,
        source.dtype,
        weight.dtype,
        destination.dtype,
        target,
        allocator,
    )
    local_psum_bypass = (
        use_psum_bypass
        and m > 1
        and row_slots == 1
        and column_slots == 1
    )
    try:
        plan = matrix_outer_product.build_matrix_schedule(
            m,
            n,
            k,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            row_group_blocks=row_slots,
            column_group_blocks=column_slots,
            mt=schedule_mt,
            nt=schedule_nt,
            kt=schedule_kt,
        )
    except matrix_outer_product.MatrixScheduleError as error:
        raise fail(f"operator {operator.name}", str(error)) from error

    prefix = f"__{operator.name}_blocks"
    stage_m = max(row.size for row in plan.row_blocks)
    stage_n = max(column.size for column in plan.column_blocks)
    operand_buffer_count = 2 if len(plan.reduction_blocks) > 1 else 1
    a_stages = [
        [
            add_internal_tensor(
                tensors,
                allocator,
                (
                    f"{prefix}_a_{slot}"
                    if operand_buffer_count == 1
                    else f"{prefix}_a_{buffer}_{slot}"
                ),
                (stage_m, block_k),
                source.dtype,
            )
            for slot in range(row_slots)
        ]
        for buffer in range(operand_buffer_count)
    ]
    b_stages = [
        [
            add_internal_tensor(
                tensors,
                allocator,
                (
                    f"{prefix}_b_{slot}"
                    if operand_buffer_count == 1
                    else f"{prefix}_b_{buffer}_{slot}"
                ),
                (block_k, stage_n),
                weight.dtype,
                storage_bytes=tiled_matrix_bytes(
                    block_k, stage_n, weight.dtype, target
                ),
                alignment=256,
                layout="matrix_b",
            )
            for slot in range(column_slots)
        ]
        for buffer in range(operand_buffer_count)
    ]

    accumulated = len(plan.reduction_blocks) > 1
    accumulator_stages: list[list[TensorInfo]] = []
    output_stages: list[list[TensorInfo]] = []
    for row_slot in range(row_slots):
        accumulator_row: list[TensorInfo] = []
        output_row: list[TensorInfo] = []
        for column_slot in range(column_slots):
            slot_name = f"{row_slot}_{column_slot}"
            if accumulated:
                accumulator_row.append(
                    add_internal_tensor(
                        tensors,
                        allocator,
                        f"{prefix}_acc_{slot_name}",
                        (stage_m, stage_n),
                        "int32",
                    )
                )
                if destination.dtype != "int32":
                    output_row.append(
                        add_internal_tensor(
                            tensors,
                            allocator,
                            f"{prefix}_out_{slot_name}",
                            (stage_m, stage_n),
                            destination.dtype,
                        )
                    )
            else:
                output_row.append(
                    add_internal_tensor(
                        tensors,
                        allocator,
                        f"{prefix}_out_{slot_name}",
                        (block_m, block_n),
                        destination.dtype,
                    )
                )
        accumulator_stages.append(accumulator_row)
        output_stages.append(output_row)

    zero_stage: TensorInfo | None = None
    result: list[VirtualTask] = []
    if accumulated and destination.dtype != "int32":
        zero_stage = add_internal_tensor(
            tensors,
            allocator,
            f"{prefix}_zero",
            (stage_m, stage_n),
            "int32",
        )
        result.append(
            _make_matrix_zero_task(
                f"{operator.name}_zero_epilogue_input",
                zero_stage,
                m=stage_m,
                n=stage_n,
                high_level_node=operator.name,
            )
        )

    shift = parse_int(
        operator.attributes.get("output_shift", 0),
        f"operator {operator.name}.output_shift",
        0,
        31,
    )
    requant = (
        None
        if destination.dtype == "int32"
        else tensors[requant_by_shift[shift]]
    )
    for group in plan.groups:
        if accumulated:
            for row_slot, row in enumerate(group.rows):
                for column_slot, column in enumerate(group.columns):
                    accumulator = accumulator_stages[row_slot][column_slot]
                    result.append(
                        _make_matrix_zero_task(
                            (
                                f"{operator.name}_zero_g{group.index}"
                                f"_r{row.index}_w{column.index}"
                            ),
                            accumulator,
                            m=row.size,
                            n=column.size,
                            high_level_node=operator.name,
                            local=local_psum_bypass,
                        )
                    )

        for reduction_step in group.reductions:
            reduction = reduction_step.reduction
            operand_buffer = reduction.index % operand_buffer_count
            staging_tasks: list[VirtualTask] = []
            for row_slot, row in enumerate(reduction_step.rows):
                staging_tasks.extend(
                    _stage_matrix_a_tasks(
                        operator,
                        source,
                        a_stages[operand_buffer][row_slot],
                        row,
                        reduction,
                        (
                            f"g{group.index}_r{row.index}"
                            f"_k{reduction.index}"
                        ),
                    )
                )
            for column_slot, column in enumerate(
                reduction_step.columns
            ):
                staging_tasks.extend(
                    _stage_matrix_b_tasks(
                        operator,
                        weight,
                        b_stages[operand_buffer][column_slot],
                        column,
                        reduction,
                        target,
                        (
                            f"g{group.index}_w{column.index}"
                            f"_k{reduction.index}"
                        ),
                    )
                )
            # All operand transfers share the physical DMA engine.  Preserve
            # their issue order explicitly so that the last transfer proves
            # completion of the whole K-step working set.  Matrix products
            # then need at most that event plus their previous partial sum,
            # avoiding synthetic EVENT_JOIN commands without reducing DMA or
            # Matrix overlap across double-buffered K steps.
            previous_stage: str | None = None
            for task in staging_tasks:
                if previous_stage is not None:
                    task = replace(
                        task,
                        extra_after=task.extra_after + (previous_stage,),
                    )
                result.append(task)
                previous_stage = task.name
            for product_step in reduction_step.products:
                row_slot = product_step.row_slot
                column_slot = product_step.column_slot
                product_planning = _matrix_product_planning(
                    plan,
                    product_step,
                    source.dtype,
                    weight.dtype,
                    target,
                )
                product_name = (
                    f"{operator.name}_product_g{group.index}"
                    f"_r{product_step.row.index}"
                    f"_w{product_step.column.index}"
                    f"_k{reduction.index}"
                )
                if accumulated:
                    result.append(
                        _make_matrix_accum_task(
                            product_name,
                            a_stages[operand_buffer][row_slot],
                            b_stages[operand_buffer][column_slot],
                            accumulator_stages[row_slot][column_slot],
                            target=target,
                            m=product_step.row.size,
                            n=product_step.column.size,
                            k=reduction.size,
                            high_level_node=operator.name,
                            hold=(
                                local_psum_bypass
                                and not product_step.last_reduction
                            ),
                            planning=product_planning,
                        )
                    )
                else:
                    result.append(
                        make_matrix_task(
                            product_name,
                            a_stages[operand_buffer][row_slot],
                            b_stages[operand_buffer][column_slot],
                            output_stages[row_slot][column_slot],
                            requant,
                            target=target,
                            m=product_step.row.size,
                            n=product_step.column.size,
                            k=reduction.size,
                            high_level_node=operator.name,
                            planning=product_planning,
                        )
                    )

        for row_slot, row in enumerate(group.rows):
            for column_slot, column in enumerate(group.columns):
                index = (
                    f"g{group.index}_r{row.index}_w{column.index}"
                )
                if accumulated:
                    accumulator = accumulator_stages[row_slot][column_slot]
                    if destination.dtype == "int32":
                        final_stage = accumulator
                    else:
                        assert zero_stage is not None
                        final_stage = output_stages[row_slot][column_slot]
                        result.append(
                            _make_matrix_rescale_task(
                                f"{operator.name}_rescale_{index}",
                                accumulator,
                                zero_stage,
                                final_stage,
                                rows=row.size,
                                columns=column.size,
                                shift=shift,
                                high_level_node=operator.name,
                            )
                        )
                else:
                    final_stage = output_stages[row_slot][column_slot]
                result.extend(
                    _store_matrix_output_tasks(
                        operator,
                        final_stage,
                        destination,
                        row,
                        column,
                        index,
                    )
                )
    return result


def attention_score_scale_plan(
    score_scale: float,
    dtype: str,
    location: str,
    *,
    query_values: Sequence[int] | None = None,
    key_values: Sequence[int] | None = None,
    width: int | None = None,
    heads: int = 1,
    query_dtype: str | None = None,
    key_dtype: str | None = None,
) -> tuple[float, float | None, float | None]:
    """Represent an attention score scale with inline power-of-two fields.

    A directly representable value needs no weight change.  Otherwise the
    compiler folds the square root of the non-power-of-two factor into both
    query and key projection weights, then gives SOFTMAX an exact power-of-two
    input scale.  Symmetric scaling reduces constant re-encoding error and
    avoids rounding the complete score matrix a second time immediately
    before SOFTMAX.
    """

    if not math.isfinite(score_scale) or score_scale <= 0.0:
        raise fail(location, "must be finite and positive")
    for exponent in range(-8, 8):
        candidate = math.ldexp(1.0, exponent)
        if math.isclose(
            score_scale,
            candidate,
            rel_tol=0.0,
            abs_tol=candidate * 1.0e-7,
        ):
            return candidate, None, None
    if dtype not in ("int8", "int16"):
        raise fail(
            location,
            "non-power-of-two attention scale requires INT8 or INT16",
        )
    exponent = max(-8, min(7, math.ceil(math.log2(score_scale))))
    softmax_scale = math.ldexp(1.0, exponent)
    weight_scale = score_scale / softmax_scale
    if not (0.0 < weight_scale <= 1.0):
        raise fail(
            location,
            "cannot be represented by query-weight scaling and the inline "
            "SOFTMAX scale",
        )
    symmetric_scale = math.sqrt(weight_scale)
    if (
        query_values is None
        or key_values is None
        or width is None
    ):
        return softmax_scale, symmetric_scale, symmetric_scale
    if width <= 0 or heads <= 0 or width % heads:
        raise fail(location, "attention width must be divisible by head count")
    expected_values = width * width
    if (
        len(query_values) != expected_values
        or len(key_values) != expected_values
    ):
        raise fail(location, "query and key weights must both be width × width")
    query_kind = dtype if query_dtype is None else query_dtype
    key_kind = dtype if key_dtype is None else key_dtype
    best: tuple[tuple[float, int, float, float], float, float] | None = None
    seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for step in range(-64, 65):
        ratio = math.pow(2.0, step / 256.0)
        query_scale = symmetric_scale * ratio
        key_scale = symmetric_scale / ratio
        if query_scale > 1.0 or key_scale > 1.0:
            continue
        scaled_query = scale_integer_values(
            query_values, query_scale, query_kind
        )
        scaled_key = scale_integer_values(
            key_values, key_scale, key_kind
        )
        encoded_pair = (scaled_query, scaled_key)
        if encoded_pair in seen:
            continue
        seen.add(encoded_pair)
        squared_error = 0.0
        squared_reference = 0.0
        maximum_error = 0.0
        head_width = width // heads
        for head in range(heads):
            head_start = head * head_width
            head_end = head_start + head_width
            for query_row in range(width):
                query_base = query_row * width
                for key_row in range(width):
                    key_base = key_row * width
                    original_dot = 0
                    encoded_dot = 0
                    for column in range(head_start, head_end):
                        original_dot += (
                            query_values[query_base + column]
                            * key_values[key_base + column]
                        )
                        encoded_dot += (
                            scaled_query[query_base + column]
                            * scaled_key[key_base + column]
                        )
                    reference_dot = weight_scale * original_dot
                    error = encoded_dot - reference_dot
                    squared_error += error * error
                    squared_reference += reference_dot * reference_dot
                    maximum_error = max(maximum_error, abs(error))
        normalized_error = squared_error / max(squared_reference, 1.0)
        lost_nonzero = sum(
            1
            for original, encoded in zip(query_values, scaled_query)
            if original != 0 and encoded == 0
        ) + sum(
            1
            for original, encoded in zip(key_values, scaled_key)
            if original != 0 and encoded == 0
        )
        score = (
            normalized_error,
            lost_nonzero,
            maximum_error,
            abs(step),
        )
        candidate = (score, query_scale, key_scale)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        raise fail(location, "cannot choose query and key constant scales")
    return softmax_scale, best[1], best[2]


def scale_integer_values(
    values: Sequence[int],
    scale: float,
    dtype: str,
) -> tuple[int, ...]:
    """Scale integer constants with nearest-even rounding and saturation."""

    minimum, maximum = DTYPE_LIMITS[dtype]
    return tuple(
        max(minimum, min(maximum, int(round(value * scale))))
        for value in values
    )


def lower_multi_head_attention(
    operator: OperatorInfo,
    tensors: dict[str, TensorInfo],
    allocator: AddressAllocator,
    target: TargetConfig,
    requant_by_shift: Mapping[int, str],
) -> list[VirtualTask]:
    source = tensors[operator.inputs[0]]
    weight_q, weight_k, weight_v, weight_o = (
        tensors[name] for name in operator.inputs[1:5]
    )
    output = tensors[operator.outputs[0]]
    tokens, width = source.shape
    heads = parse_int(
        operator.attributes.get("num_heads"),
        f"operator {operator.name}.num_heads",
        1,
        255,
    )
    head_width = width // heads
    dtype = source.dtype
    prefix = f"__{operator.name}"
    q = add_internal_tensor(
        tensors, allocator, f"{prefix}_q", source.shape, dtype
    )
    k = add_internal_tensor(
        tensors, allocator, f"{prefix}_k", source.shape, dtype
    )
    v = add_internal_tensor(
        tensors, allocator, f"{prefix}_v", source.shape, dtype
    )
    q_heads = add_internal_tensor(
        tensors,
        allocator,
        f"{prefix}_q_heads",
        (heads, tokens, head_width),
        dtype,
    )
    k_heads = add_internal_tensor(
        tensors,
        allocator,
        f"{prefix}_k_heads",
        (heads, tokens, head_width),
        dtype,
    )
    k_transposed = add_internal_tensor(
        tensors,
        allocator,
        f"{prefix}_k_transposed",
        (heads, head_width, tokens),
        dtype,
    )
    v_heads = add_internal_tensor(
        tensors,
        allocator,
        f"{prefix}_v_heads",
        (heads, tokens, head_width),
        dtype,
    )
    k_head_bytes = tiled_matrix_bytes(
        head_width, tokens, dtype, target
    )
    k_tiles = add_internal_tensor(
        tensors,
        allocator,
        f"{prefix}_k_tiles",
        (heads, head_width, tokens),
        dtype,
        storage_bytes=heads * k_head_bytes,
        alignment=256,
        layout="matrix_b",
    )
    v_head_bytes = tiled_matrix_bytes(
        tokens, head_width, dtype, target
    )
    v_tiles = add_internal_tensor(
        tensors,
        allocator,
        f"{prefix}_v_tiles",
        (heads, tokens, head_width),
        dtype,
        storage_bytes=heads * v_head_bytes,
        alignment=256,
        layout="matrix_b",
    )
    k_tile_stage = add_internal_tensor(
        tensors,
        allocator,
        f"{prefix}_k_tile_stage",
        (target.kt, target.nt),
        dtype,
    )
    v_tile_stage = add_internal_tensor(
        tensors,
        allocator,
        f"{prefix}_v_tile_stage",
        (target.kt, target.nt),
        dtype,
    )
    scores = add_internal_tensor(
        tensors,
        allocator,
        f"{prefix}_scores",
        (heads, tokens, tokens),
        dtype,
    )
    probabilities = add_internal_tensor(
        tensors,
        allocator,
        f"{prefix}_probabilities",
        (heads, tokens, tokens),
        dtype,
    )
    attention_heads = add_internal_tensor(
        tensors,
        allocator,
        f"{prefix}_attention_heads",
        (heads, tokens, head_width),
        dtype,
    )
    concatenated = add_internal_tensor(
        tensors,
        allocator,
        f"{prefix}_concatenated",
        (tokens, width),
        dtype,
    )
    projection_shift = parse_int(
        operator.attributes.get("projection_shift", 0),
        f"operator {operator.name}.projection_shift",
        0,
        31,
    )
    score_shift = parse_int(
        operator.attributes.get("score_shift", 0),
        f"operator {operator.name}.score_shift",
        0,
        31,
    )
    value_shift = parse_int(
        operator.attributes.get("value_shift", 2),
        f"operator {operator.name}.value_shift",
        0,
        31,
    )
    output_shift = parse_int(
        operator.attributes.get("output_shift", 0),
        f"operator {operator.name}.output_shift",
        0,
        31,
    )
    projection_requant = tensors[requant_by_shift[projection_shift]]
    score_requant = tensors[requant_by_shift[score_shift]]
    value_requant = tensors[requant_by_shift[value_shift]]
    output_requant = tensors[requant_by_shift[output_shift]]
    tasks: list[VirtualTask] = [
        make_matrix_task(
            f"{operator.name}_q_projection",
            source,
            weight_q,
            q,
            projection_requant,
            target=target,
            m=tokens,
            n=width,
            k=width,
            high_level_node=operator.name,
        ),
        make_matrix_task(
            f"{operator.name}_k_projection",
            source,
            weight_k,
            k,
            projection_requant,
            target=target,
            m=tokens,
            n=width,
            k=width,
            high_level_node=operator.name,
        ),
        make_matrix_task(
            f"{operator.name}_v_projection",
            source,
            weight_v,
            v,
            projection_requant,
            target=target,
            m=tokens,
            n=width,
            k=width,
            high_level_node=operator.name,
        ),
    ]

    k_tile_elements = (
        heads
        * ((head_width + target.kt - 1) // target.kt)
        * ((tokens + target.nt - 1) // target.nt)
        * target.kt
        * target.nt
    )
    v_tile_elements = (
        heads
        * ((tokens + target.kt - 1) // target.kt)
        * ((head_width + target.nt - 1) // target.nt)
        * target.kt
        * target.nt
    )
    tasks.extend(
        [
            VirtualTask(
                name=f"{operator.name}_fill_k_tiles",
                engine="dma",
                opcode="FILL",
                reads=(),
                writes=(k_tiles.name,),
                descriptor={
                    "common": {
                        "dst": k_tiles.name,
                        "dst_dtype": dtype,
                    },
                    "dma": {
                        "rank": 1,
                        "shape": [k_tile_elements],
                        "fill_value": 0,
                    },
                },
                high_level_node=operator.name,
            ),
            VirtualTask(
                name=f"{operator.name}_fill_v_tiles",
                engine="dma",
                opcode="FILL",
                reads=(),
                writes=(v_tiles.name,),
                descriptor={
                    "common": {
                        "dst": v_tiles.name,
                        "dst_dtype": dtype,
                    },
                    "dma": {
                        "rank": 1,
                        "shape": [v_tile_elements],
                        "fill_value": 0,
                    },
                },
                high_level_node=operator.name,
            ),
        ]
    )

    head_row_bytes = element_bytes(dtype, head_width)
    full_row_bytes = element_bytes(dtype, width)
    token_row_bytes = element_bytes(dtype, tokens)
    q_previous: str | None = None
    k_previous: str | None = None
    v_previous: str | None = None
    for head in range(heads):
        q_name = f"{operator.name}_pack_q_head_{head}"
        q_task = VirtualTask(
            name=q_name,
            engine="dma",
            opcode="PACK",
            reads=(q.name,),
            writes=(q_heads.name,),
            descriptor={
                "common": {
                    "src0": {
                        "addr": q.l1_addr + head * head_row_bytes,
                        "space": "l1",
                        "dtype": dtype,
                        "region_bytes": (
                            q.storage_bytes - head * head_row_bytes
                        ),
                    },
                    "dst": {
                        "addr": (
                            q_heads.l1_addr
                            + head * tokens * head_row_bytes
                        ),
                        "space": "l1",
                        "dtype": dtype,
                        "region_bytes": tokens * head_row_bytes,
                    },
                },
                "dma": {
                    "rank": 1,
                    "shape": [tokens],
                    "src_stride_bytes": [0],
                    "dst_stride_bytes": [0],
                    "segment_count": tokens,
                    "segment_bytes": head_row_bytes,
                    "segment_stride": full_row_bytes,
                    "burst_beats": 16,
                    "max_outstanding": 8,
                },
            },
            extra_after=() if q_previous is None else (q_previous,),
            high_level_node=operator.name,
        )
        tasks.append(q_task)
        q_previous = q_name

        k_pack_name = f"{operator.name}_pack_k_head_{head}"
        k_pack_task = VirtualTask(
            name=k_pack_name,
            engine="dma",
            opcode="PACK",
            reads=(k.name,),
            writes=(k_heads.name,),
            descriptor={
                "common": {
                    "src0": {
                        "addr": k.l1_addr + head * head_row_bytes,
                        "space": "l1",
                        "dtype": dtype,
                        "region_bytes": (
                            k.storage_bytes - head * head_row_bytes
                        ),
                    },
                    "dst": {
                        "addr": (
                            k_heads.l1_addr
                            + head * tokens * head_row_bytes
                        ),
                        "space": "l1",
                        "dtype": dtype,
                        "region_bytes": tokens * head_row_bytes,
                    },
                },
                "dma": {
                    "rank": 1,
                    "shape": [tokens],
                    "src_stride_bytes": [0],
                    "dst_stride_bytes": [0],
                    "segment_count": tokens,
                    "segment_bytes": head_row_bytes,
                    "segment_stride": full_row_bytes,
                    "burst_beats": 16,
                    "max_outstanding": 8,
                },
            },
            high_level_node=operator.name,
        )
        tasks.append(k_pack_task)

        k_transpose_name = f"{operator.name}_transpose_k_head_{head}"
        k_transpose_task = VirtualTask(
            name=k_transpose_name,
            engine="dma",
            opcode="TRANSPOSE_2D",
            reads=(k_heads.name,),
            writes=(k_transposed.name,),
            descriptor={
                "common": {
                    "src0": {
                        "addr": (
                            k_heads.l1_addr
                            + head * tokens * head_row_bytes
                        ),
                        "space": "l1",
                        "dtype": dtype,
                        "region_bytes": tokens * head_row_bytes,
                    },
                    "dst": {
                        "addr": (
                            k_transposed.l1_addr
                            + head * tokens * head_row_bytes
                        ),
                        "space": "l1",
                        "dtype": dtype,
                        "region_bytes": tokens * head_row_bytes,
                    },
                },
                "dma": {
                    "rank": 2,
                    "shape": [tokens, head_width],
                    "src_stride_bytes": [head_row_bytes, 0],
                    "dst_stride_bytes": [token_row_bytes, 0],
                    "burst_beats": 16,
                    "max_outstanding": 8,
                },
            },
            high_level_node=operator.name,
        )
        tasks.append(k_transpose_task)
        k_previous = k_transpose_name

        k_tiles_k = (head_width + target.kt - 1) // target.kt
        k_tiles_n = (tokens + target.nt - 1) // target.nt
        for k_outer in range(k_tiles_k):
            valid_k = min(target.kt, head_width - k_outer * target.kt)
            for n_outer in range(k_tiles_n):
                valid_n = min(target.nt, tokens - n_outer * target.nt)
                source_element = (
                    head * head_width * tokens
                    + k_outer * target.kt * tokens
                    + n_outer * target.nt
                )
                destination_element = (
                    head * (k_head_bytes * 8 // DTYPE_BITS[dtype])
                    + (
                        (k_outer * k_tiles_n + n_outer)
                        * target.kt
                        * target.nt
                    )
                )
                tile_suffix = f"{head}_{k_outer}_{n_outer}"
                stage_name = (
                    f"{operator.name}_pack_k_tile_{tile_suffix}"
                )
                stage_task = VirtualTask(
                    name=stage_name,
                    engine="dma",
                    opcode="PACK",
                    reads=(k_transposed.name,),
                    writes=(k_tile_stage.name,),
                    descriptor={
                        "common": {
                            "src0": {
                                "addr": (
                                    k_transposed.l1_addr
                                    + element_byte_offset(
                                        source_element, dtype
                                    )
                                ),
                                "space": "l1",
                                "dtype": dtype,
                                "region_bytes": (
                                    k_transposed.storage_bytes
                                    - element_byte_offset(
                                        source_element, dtype
                                    )
                                ),
                            },
                            "dst": k_tile_stage.name,
                        },
                        "dma": {
                            "rank": 1,
                            "shape": [valid_k],
                            "src_stride_bytes": [0],
                            "dst_stride_bytes": [0],
                            "segment_count": valid_k,
                            "segment_bytes": element_bytes(
                                dtype, valid_n
                            ),
                            "segment_stride": token_row_bytes,
                        },
                    },
                    high_level_node=operator.name,
                )
                tasks.append(stage_task)

                split_name = (
                    f"{operator.name}_split_k_tile_{tile_suffix}"
                )
                split_task = VirtualTask(
                    name=split_name,
                    engine="dma",
                    opcode="SPLIT",
                    reads=(k_tile_stage.name,),
                    writes=(k_tiles.name,),
                    descriptor={
                        "common": {
                            "src0": k_tile_stage.name,
                            "dst": {
                                "addr": (
                                    k_tiles.l1_addr
                                    + element_byte_offset(
                                        destination_element, dtype
                                    )
                                ),
                                "space": "l1",
                                "dtype": dtype,
                                "region_bytes": (
                                    k_tiles.storage_bytes
                                    - element_byte_offset(
                                        destination_element, dtype
                                    )
                                ),
                            },
                        },
                        "dma": {
                            "rank": 1,
                            "shape": [valid_k],
                            "src_stride_bytes": [0],
                            "dst_stride_bytes": [0],
                            "segment_count": valid_k,
                            "segment_bytes": element_bytes(
                                dtype, valid_n
                            ),
                            "segment_stride": element_bytes(
                                dtype, target.nt
                            ),
                        },
                    },
                    high_level_node=operator.name,
                )
                tasks.append(split_task)
                k_previous = split_name

        v_pack_name = f"{operator.name}_pack_v_head_{head}"
        v_pack_task = VirtualTask(
            name=v_pack_name,
            engine="dma",
            opcode="PACK",
            reads=(v.name,),
            writes=(v_heads.name,),
            descriptor={
                "common": {
                    "src0": {
                        "addr": v.l1_addr + head * head_row_bytes,
                        "space": "l1",
                        "dtype": dtype,
                        "region_bytes": (
                            v.storage_bytes - head * head_row_bytes
                        ),
                    },
                    "dst": {
                        "addr": (
                            v_heads.l1_addr
                            + head * tokens * head_row_bytes
                        ),
                        "space": "l1",
                        "dtype": dtype,
                        "region_bytes": tokens * head_row_bytes,
                    },
                },
                "dma": {
                    "rank": 1,
                    "shape": [tokens],
                    "src_stride_bytes": [0],
                    "dst_stride_bytes": [0],
                    "segment_count": tokens,
                    "segment_bytes": head_row_bytes,
                    "segment_stride": full_row_bytes,
                    "burst_beats": 16,
                    "max_outstanding": 8,
                },
            },
            high_level_node=operator.name,
        )
        tasks.append(v_pack_task)
        v_previous = v_pack_name

        v_tiles_k = (tokens + target.kt - 1) // target.kt
        v_tiles_n = (head_width + target.nt - 1) // target.nt
        for k_outer in range(v_tiles_k):
            valid_k = min(target.kt, tokens - k_outer * target.kt)
            for n_outer in range(v_tiles_n):
                valid_n = min(
                    target.nt, head_width - n_outer * target.nt
                )
                source_element = (
                    head * tokens * head_width
                    + k_outer * target.kt * head_width
                    + n_outer * target.nt
                )
                destination_element = (
                    head * (v_head_bytes * 8 // DTYPE_BITS[dtype])
                    + (
                        (k_outer * v_tiles_n + n_outer)
                        * target.kt
                        * target.nt
                    )
                )
                tile_suffix = f"{head}_{k_outer}_{n_outer}"
                stage_name = (
                    f"{operator.name}_pack_v_tile_{tile_suffix}"
                )
                stage_task = VirtualTask(
                    name=stage_name,
                    engine="dma",
                    opcode="PACK",
                    reads=(v_heads.name,),
                    writes=(v_tile_stage.name,),
                    descriptor={
                        "common": {
                            "src0": {
                                "addr": (
                                    v_heads.l1_addr
                                    + element_byte_offset(
                                        source_element, dtype
                                    )
                                ),
                                "space": "l1",
                                "dtype": dtype,
                                "region_bytes": (
                                    v_heads.storage_bytes
                                    - element_byte_offset(
                                        source_element, dtype
                                    )
                                ),
                            },
                            "dst": v_tile_stage.name,
                        },
                        "dma": {
                            "rank": 1,
                            "shape": [valid_k],
                            "src_stride_bytes": [0],
                            "dst_stride_bytes": [0],
                            "segment_count": valid_k,
                            "segment_bytes": element_bytes(
                                dtype, valid_n
                            ),
                            "segment_stride": head_row_bytes,
                        },
                    },
                    high_level_node=operator.name,
                )
                tasks.append(stage_task)

                split_name = (
                    f"{operator.name}_split_v_tile_{tile_suffix}"
                )
                split_task = VirtualTask(
                    name=split_name,
                    engine="dma",
                    opcode="SPLIT",
                    reads=(v_tile_stage.name,),
                    writes=(v_tiles.name,),
                    descriptor={
                        "common": {
                            "src0": v_tile_stage.name,
                            "dst": {
                                "addr": (
                                    v_tiles.l1_addr
                                    + element_byte_offset(
                                        destination_element, dtype
                                    )
                                ),
                                "space": "l1",
                                "dtype": dtype,
                                "region_bytes": (
                                    v_tiles.storage_bytes
                                    - element_byte_offset(
                                        destination_element, dtype
                                    )
                                ),
                            },
                        },
                        "dma": {
                            "rank": 1,
                            "shape": [valid_k],
                            "src_stride_bytes": [0],
                            "dst_stride_bytes": [0],
                            "segment_count": valid_k,
                            "segment_bytes": element_bytes(
                                dtype, valid_n
                            ),
                            "segment_stride": element_bytes(
                                dtype, target.nt
                            ),
                        },
                    },
                    high_level_node=operator.name,
                )
                tasks.append(split_task)
                v_previous = split_name

    qk = make_matrix_task(
        f"{operator.name}_qk",
        q_heads,
        k_tiles,
        scores,
        score_requant,
        target=target,
        m=tokens,
        n=tokens,
        k=head_width,
        batch_count=heads,
        a_batch_stride=tokens * head_row_bytes,
        b_batch_stride=k_head_bytes,
        c_batch_stride=tokens * token_row_bytes,
        high_level_node=operator.name,
    )
    qk.extra_after = tuple(
        name for name in (q_previous, k_previous) if name is not None
    )
    tasks.append(qk)

    rows = heads * tokens
    requested_score_scale = parse_float(
        operator.attributes.get("score_scale", 1.0),
        f"operator {operator.name}.score_scale",
    )
    (
        softmax_input_scale,
        _query_weight_scale,
        _key_weight_scale,
    ) = attention_score_scale_plan(
        requested_score_scale,
        dtype,
        f"operator {operator.name}.score_scale",
    )

    softmax_scale = parse_float(
        operator.attributes.get("softmax_output_scale", 0.25),
        f"operator {operator.name}.softmax_output_scale",
    )
    tasks.append(
        VirtualTask(
            name=f"{operator.name}_softmax",
            engine="complex",
            opcode="SOFTMAX",
            reads=(scores.name,),
            writes=(probabilities.name,),
            descriptor={
                "common": {
                    "src0": scores.name,
                    "dst": probabilities.name,
                    "round_mode": "nearest_even",
                    "saturate_enable": True,
                    "scale_mode": "per_tensor",
                    "internal_fp32_enable": True,
                },
                "complex": {
                    "rows": rows,
                    "length": tokens,
                    "valid_length": tokens,
                    "function": "softmax",
                    "src0_row_stride_bytes": token_row_bytes,
                    "dst_row_stride_bytes": token_row_bytes,
                    "src0_scale": softmax_input_scale,
                    "src1_scale": 0.0,
                    "src2_scale": 0.0,
                    "dst_scale": softmax_scale,
                    "epsilon": 0.0,
                    "input_clip_min": -16.0,
                    "input_clip_max": 16.0,
                    "scratch_request_elems": tokens,
                },
            },
            high_level_node=operator.name,
        )
    )
    attention_value = make_matrix_task(
        f"{operator.name}_attention_value",
        probabilities,
        v_tiles,
        attention_heads,
        value_requant,
        target=target,
        m=tokens,
        n=head_width,
        k=tokens,
        batch_count=heads,
        a_batch_stride=tokens * token_row_bytes,
        b_batch_stride=v_head_bytes,
        c_batch_stride=tokens * head_row_bytes,
        high_level_node=operator.name,
    )
    if v_previous is not None:
        attention_value.extra_after = (v_previous,)
    tasks.append(attention_value)

    concat_previous: str | None = None
    for head in range(heads):
        concat_name = f"{operator.name}_concat_head_{head}"
        concat = VirtualTask(
            name=concat_name,
            engine="dma",
            opcode="SPLIT",
            reads=(attention_heads.name,),
            writes=(concatenated.name,),
            descriptor={
                "common": {
                    "src0": {
                        "addr": (
                            attention_heads.l1_addr
                            + head * tokens * head_row_bytes
                        ),
                        "space": "l1",
                        "dtype": dtype,
                        "region_bytes": tokens * head_row_bytes,
                    },
                    "dst": {
                        "addr": concatenated.l1_addr + head * head_row_bytes,
                        "space": "l1",
                        "dtype": dtype,
                        "region_bytes": (
                            concatenated.storage_bytes
                            - head * head_row_bytes
                        ),
                    },
                },
                "dma": {
                    "rank": 1,
                    "shape": [tokens],
                    "src_stride_bytes": [0],
                    "dst_stride_bytes": [0],
                    "segment_count": tokens,
                    "segment_bytes": head_row_bytes,
                    "segment_stride": full_row_bytes,
                    "burst_beats": 16,
                    "max_outstanding": 8,
                },
            },
            extra_after=(
                (concat_previous,) if concat_previous is not None else ()
            ),
            high_level_node=operator.name,
        )
        tasks.append(concat)
        concat_previous = concat_name

    projection = make_matrix_task(
        f"{operator.name}_output_projection",
        concatenated,
        weight_o,
        output,
        output_requant,
        target=target,
        m=tokens,
        n=width,
        k=width,
        high_level_node=operator.name,
    )
    if concat_previous is not None:
        projection.extra_after = (concat_previous,)
    tasks.append(projection)
    return tasks


def lower_conv2d_operator(
    operator: OperatorInfo,
    tensors: dict[str, TensorInfo],
    allocator: AddressAllocator,
    target: TargetConfig,
    requant_by_shift: Mapping[int, str],
) -> list[VirtualTask]:
    source = tensors[operator.inputs[0]]
    kernel = tensors[operator.inputs[1]]
    output = tensors[operator.outputs[0]]
    bias = tensors[operator.inputs[2]] if len(operator.inputs) == 3 else None
    try:
        geometry = conv_lowering.infer_conv2d(
            source.shape,
            kernel.shape,
            {
                key: value
                for key, value in operator.attributes.items()
                if key
                in {
                    "strides",
                    "dilations",
                    "padding",
                    "groups",
                    "data_format",
                }
            },
        )
    except conv_lowering.ConvLoweringError as error:
        raise fail(f"operator {operator.name}", str(error)) from error
    im2col = add_internal_tensor(
        tensors,
        allocator,
        f"__{operator.name}_im2col",
        geometry.im2col_shape,
        source.dtype,
    )
    shift = parse_int(
        operator.attributes.get("output_shift", 0),
        f"operator {operator.name}.output_shift",
        0,
        31,
    )
    requant = None if output.dtype == "int32" else tensors[requant_by_shift[shift]]

    def placement(tensor: TensorInfo) -> conv_lowering.TensorPlacement:
        if tensor.l1_addr is None:
            raise fail("lowering", f"{tensor.name} has no L1 address")
        return conv_lowering.TensorPlacement(
            name=tensor.name,
            addr=tensor.l1_addr,
            region_bytes=tensor.storage_bytes,
            space="l1",
            dtype=tensor.dtype,
        )

    try:
        lowered = conv_lowering.lower_conv2d(
            operator.name,
            source.shape,
            kernel.shape,
            placement(source),
            placement(im2col),
            placement(kernel),
            placement(output),
            strides=geometry.strides,
            dilations=geometry.dilations,
            padding=geometry.padding,
            groups=1,
            kernel_values=kernel.data,
            bias_tensor=None if bias is None else placement(bias),
            requant_tensor=None if requant is None else placement(requant),
        )
    except conv_lowering.ConvLoweringError as error:
        raise fail(f"operator {operator.name}", str(error)) from error

    result: list[VirtualTask] = []
    for raw in lowered.operations:
        engine = str(raw["engine"])
        opcode = str(raw["opcode"])
        descriptor = dict(raw["descriptor"])
        if opcode == "FILL":
            reads: tuple[str, ...] = ()
            writes = (im2col.name,)
        elif engine == "dma":
            reads = (source.name,)
            writes = (im2col.name,)
        else:
            matrix_fields = dict(
                as_object(
                    descriptor.get("matrix", {}),
                    f"operator {operator.name}.matrix",
                )
            )
            matrix_fields["requant_shift"] = (
                0 if output.dtype == "int32" else shift
            )
            descriptor["matrix"] = matrix_fields
            values = [im2col.name, kernel.name]
            if bias is not None:
                values.append(bias.name)
            if requant is not None:
                values.append(requant.name)
            reads = tuple(values)
            writes = (output.name,)
        result.append(
            VirtualTask(
                name=str(raw["name"]),
                engine=engine,
                opcode=opcode,
                reads=reads,
                writes=writes,
                descriptor=descriptor,
                extra_after=tuple(raw.get("depends_on", [])),
                high_level_node=operator.name,
            )
        )
    if any(task.opcode.upper().startswith("CONV") for task in result):
        raise fail(
            f"operator {operator.name}",
            "Conv2D lowering emitted an unsupported convolution opcode",
        )
    return result


def lower_simple_operator(
    operator: OperatorInfo,
    tensors: dict[str, TensorInfo],
    allocator: AddressAllocator,
    target: TargetConfig,
    requant_by_shift: Mapping[int, str],
) -> list[VirtualTask]:
    kind = operator.op_type.lower()
    sources = [tensors[name] for name in operator.inputs]
    destination = tensors[operator.outputs[0]]

    if kind in ("gather", "take"):
        table, indices = sources
        return [
            VirtualTask(
                name=operator.name,
                engine="dma",
                opcode="GATHER_ND",
                reads=(table.name, indices.name),
                writes=(destination.name,),
                descriptor={
                    "common": {
                        "src0": tensor_reference(table, "ddr"),
                        "aux0": indices.name,
                        "dst": destination.name,
                    },
                    "dma": {
                        "block_count": operator.attributes["_block_count"],
                        "block_bytes": operator.attributes["_block_bytes"],
                    },
                },
                planning={
                    "ddr_resident_source": True,
                    "fixed_record_bytes": operator.attributes["_block_bytes"],
                },
                high_level_node=operator.name,
            )
        ]

    if kind == "shortconvstateupdate":
        state, new_values = sources
        if len(state.shape) == 3:
            tiles, _history_rows, width = state.shape
        else:
            tiles = state.shape[0] // 3
            width = state.shape[1]
        row_bytes = logical_tensor_bytes((width,), state.dtype)
        tasks: list[VirtualTask] = []
        for tile in range(tiles):
            for destination_row, (source_tensor, source_row) in enumerate(
                ((state, 1), (state, 2), (new_values, 0))
            ):
                source_element_offset = (
                    tile * width
                    if source_tensor is new_values
                    else (tile * 3 + source_row) * width
                )
                destination_element_offset = (tile * 3 + destination_row) * width
                source_ref = _offset_inline_reference(
                    source_tensor.name,
                    tensors,
                    element_offset=source_element_offset,
                    alignment=16,
                    location=operator.name,
                )
                destination_ref = _offset_inline_reference(
                    destination.name,
                    tensors,
                    element_offset=destination_element_offset,
                    alignment=16,
                    location=operator.name,
                )
                name = f"{operator.name}_tile_{tile}_row_{destination_row}"
                tasks.append(
                    VirtualTask(
                        name=name,
                        engine="dma",
                        opcode="COPY_1D",
                        reads=(source_tensor.name,),
                        writes=(destination.name,),
                        descriptor={
                            "common": {
                                "src0": source_ref,
                                "dst": destination_ref,
                            },
                            "dma": {
                                "rank": 1,
                                "shape": [width],
                                "src_stride_bytes": [0],
                                "dst_stride_bytes": [0],
                                "burst_beats": 16,
                                "max_outstanding": 8,
                            },
                        },
                        extra_after=(tasks[-1].name,) if tasks else (),
                        high_level_node=operator.name,
                        read_spans=((
                            source_tensor.name,
                            element_byte_offset(
                                source_element_offset, source_tensor.dtype
                            ),
                            row_bytes,
                        ),),
                        write_spans=((
                            destination.name,
                            element_byte_offset(
                                destination_element_offset, destination.dtype
                            ),
                            row_bytes,
                        ),),
                    )
                )
        return tasks

    if kind == "fp32reducemac":
        source, scale = sources
        if len(source.shape) == 3:
            tiles, rows, width = source.shape
        else:
            rows = int(operator.attributes["rows"])
            tiles = source.shape[0] // rows
            width = source.shape[1]
        output_row_bytes = logical_tensor_bytes((width,), destination.dtype)
        input_tile_elements = rows * width
        tasks = [
            VirtualTask(
                name=f"{operator.name}_clear",
                engine="dma",
                opcode="FILL",
                reads=(),
                writes=(destination.name,),
                descriptor={
                    "common": {
                        "dst": destination.name,
                        "dst_dtype": "int32",
                    },
                    "dma": {
                        "rank": 1,
                        "shape": [tiles * width],
                        "fill_value": 0,
                    },
                },
                high_level_node=operator.name,
                write_spans=((
                    destination.name,
                    0,
                    tiles * output_row_bytes,
                ),),
            )
        ]
        for tile in range(tiles):
            source_element_offset = tile * input_tile_elements
            destination_element_offset = tile * width
            source_ref = _offset_inline_reference(
                source.name,
                tensors,
                element_offset=source_element_offset,
                alignment=16,
                location=operator.name,
            )
            scale_ref = _offset_inline_reference(
                scale.name,
                tensors,
                element_offset=source_element_offset,
                alignment=16,
                location=operator.name,
            )
            destination_ref = _offset_inline_reference(
                destination.name,
                tensors,
                element_offset=destination_element_offset,
                alignment=16,
                location=operator.name,
            )
            name = f"{operator.name}_tile_{tile}"
            tasks.append(
                VirtualTask(
                    name=name,
                    engine="complex",
                    opcode="FP32_REDUCE_MAC",
                    reads=(source.name, scale.name, destination.name),
                    writes=(destination.name,),
                    descriptor={
                        "common": {
                            "src0": source_ref,
                            "src1": scale_ref,
                            "dst": destination_ref,
                        },
                        "complex": {
                            "rows": rows,
                            "length": width,
                            "valid_length": width,
                            "src0_i32": True,
                            "src1_broadcast": "none",
                        },
                    },
                    extra_after=(tasks[-1].name,),
                    high_level_node=operator.name,
                    read_spans=(
                        (
                            source.name,
                            element_byte_offset(
                                source_element_offset, source.dtype
                            ),
                            input_tile_elements * 4,
                        ),
                        (
                            scale.name,
                            element_byte_offset(
                                source_element_offset, scale.dtype
                            ),
                            input_tile_elements * 4,
                        ),
                        (
                            destination.name,
                            element_byte_offset(
                                destination_element_offset, destination.dtype
                            ),
                            output_row_bytes,
                        ),
                    ),
                    write_spans=((
                        destination.name,
                        element_byte_offset(
                            destination_element_offset, destination.dtype
                        ),
                        output_row_bytes,
                    ),),
                )
            )
        return tasks

    if kind == "fp32mac":
        source = sources[0]
        scale = sources[1]
        row_scale = sources[2] if len(sources) == 4 else None
        accumulator = sources[-1]
        rows, width = vector_dimensions(source.shape)
        initialize = make_dma_copy_task(
            f"{operator.name}_initialize",
            accumulator,
            destination,
            high_level_node=operator.name,
        )
        common = {
            "src0": source.name,
            "src1": scale.name,
            "dst": destination.name,
        }
        if row_scale is not None:
            common["src2"] = row_scale.name
        mac = VirtualTask(
            name=operator.name,
            engine="complex",
            opcode="FP32_MAC",
            reads=tuple(
                [source.name, scale.name]
                + ([] if row_scale is None else [row_scale.name])
                + [destination.name]
            ),
            writes=(destination.name,),
            descriptor={
                "common": common,
                "complex": {
                    "rows": rows,
                    "length": width,
                    "valid_length": width,
                    "src0_i32": operator.attributes["src0_i32"],
                    "src1_broadcast": operator.attributes["src1_broadcast"],
                },
            },
            extra_after=(initialize.name,),
            high_level_node=operator.name,
        )
        return [initialize, mac]

    if kind == "fp32sum":
        source = sources[0]
        rows, width = vector_dimensions(source.shape)
        segments = (width + 255) // 256
        tasks: list[VirtualTask] = []
        for segment in range(segments):
            start = segment * 256
            count = min(256, width - start)
            source_ref = _offset_inline_reference(
                source.name,
                tensors,
                element_offset=start,
                alignment=16,
                location=operator.name,
            )
            role = (
                "single"
                if segments == 1
                else "reduce0_final"
                if segment + 1 == segments
                else "reduce0_partial"
            )
            task = VirtualTask(
                name=(
                    operator.name
                    if segments == 1
                    else f"{operator.name}_segment_{segment}"
                ),
                engine="complex",
                opcode="FP32_SUM",
                reads=(source.name,),
                writes=(destination.name,),
                descriptor={
                    "common": {"src0": source_ref, "dst": destination.name},
                    "complex": {
                        "rows": rows,
                        "length": count,
                        "valid_length": count,
                        "slice_role": role,
                    },
                },
                extra_after=(tasks[-1].name,) if tasks else (),
                high_level_node=operator.name,
                read_spans=((
                    source.name,
                    element_byte_offset(start, source.dtype),
                    logical_tensor_bytes((count,), source.dtype),
                ),),
                write_spans=((
                    destination.name,
                    0,
                    logical_tensor_bytes((rows,), destination.dtype),
                ),),
            )
            tasks.append(task)
        return tasks

    if kind == "argmax":
        source = sources[0]
        rows, width = vector_dimensions(source.shape)
        segments = (width + 255) // 256
        tasks: list[VirtualTask] = []
        for segment in range(segments):
            start = segment * 256
            count = min(256, width - start)
            source_ref = _offset_inline_reference(
                source.name,
                tensors,
                element_offset=start,
                alignment=16,
                location=operator.name,
            )
            role = (
                "single"
                if segments == 1
                else "reduce0_final"
                if segment + 1 == segments
                else "reduce0_partial"
            )
            task = VirtualTask(
                name=(
                    operator.name
                    if segments == 1
                    else f"{operator.name}_segment_{segment}"
                ),
                engine="complex",
                opcode="ARGMAX",
                reads=(source.name,),
                writes=(destination.name,),
                descriptor={
                    "common": {"src0": source_ref, "dst": destination.name},
                    "complex": {
                        "rows": rows,
                        "length": count,
                        "valid_length": count,
                        "slice_role": role,
                        "fp32_input": operator.attributes["fp32_input"],
                    },
                },
                extra_after=(tasks[-1].name,) if tasks else (),
                high_level_node=operator.name,
                read_spans=((
                    source.name,
                    element_byte_offset(start, source.dtype),
                    logical_tensor_bytes((count,), source.dtype),
                ),),
                write_spans=((
                    destination.name,
                    0,
                    logical_tensor_bytes((rows,), destination.dtype),
                ),),
            )
            tasks.append(task)
        return tasks

    if kind in ("reducesum", "reducemax", "reducesumsquare"):
        source = sources[0]
        rows, width = vector_dimensions(source.shape)
        function = {
            "reducesum": "stat_sum",
            "reducemax": "stat_max",
            "reducesumsquare": "stat_sumsq",
        }[kind]

        def stat(
            name: str,
            src: Any,
            dst: Any,
            count: int,
            read: str,
            write: str,
            fn: str,
            row_count: int = 1,
        ) -> VirtualTask:
            return VirtualTask(
                name=name,
                engine="complex",
                opcode="STAT",
                reads=(read,),
                writes=(write,),
                descriptor={
                    "common": {"src0": src, "dst": dst},
                    "complex": {
                        "rows": row_count,
                        "length": count,
                        "valid_length": count,
                        "function": fn,
                    },
                },
                high_level_node=operator.name,
            )

        if width <= 256:
            return [
                stat(
                    operator.name,
                    source.name,
                    destination.name,
                    width,
                    source.name,
                    destination.name,
                    function,
                    rows,
                )
            ]
        segments = (width + 255) // 256
        # Each partial occupies a 16-byte inline-reference slot.  Neutral
        # padding lets the final STAT consume all four words per slot.
        partial = add_internal_tensor(
            tensors,
            allocator,
            f"__{operator.name}_partials",
            (segments * 4,),
            "int32",
        )
        neutral = 0x80000000 if kind == "reducemax" else 0
        tasks = [
            VirtualTask(
                name=f"{operator.name}_clear_partials",
                engine="dma",
                opcode="FILL",
                reads=(),
                writes=(partial.name,),
                descriptor={
                    "common": {"dst": partial.name, "dst_dtype": "int32"},
                    "dma": {
                        "rank": 1,
                        "shape": [segments * 4],
                        "fill_value": neutral,
                    },
                },
                high_level_node=operator.name,
            )
        ]
        for segment in range(segments):
            start = segment * 256
            src = _offset_inline_reference(
                source.name,
                tensors,
                element_offset=start,
                alignment=16,
                location=operator.name,
            )
            dst = _offset_inline_reference(
                partial.name,
                tensors,
                element_offset=segment * 4,
                alignment=16,
                location=operator.name,
            )
            task = stat(
                f"{operator.name}_segment_{segment}",
                src,
                dst,
                min(256, width - start),
                source.name,
                partial.name,
                function,
            )
            task.extra_after = (tasks[-1].name,)
            tasks.append(task)
        merge = stat(
            operator.name,
            partial.name,
            destination.name,
            segments * 4,
            partial.name,
            destination.name,
            "stat_max" if kind == "reducemax" else "stat_sum",
        )
        merge.extra_after = (tasks[-1].name,)
        tasks.append(merge)
        return tasks

    if kind in ("matmul", "linear"):
        left, right = sources
        shift = parse_int(
            operator.attributes.get("output_shift", 0),
            f"operator {operator.name}.output_shift",
            0,
            31,
        )
        if _matrix_blocking_requested(
            operator,
            m=left.shape[0],
            n=right.shape[1],
            k=left.shape[1],
        ):
            return lower_blocked_matmul(
                operator,
                left,
                right,
                destination,
                allocator,
                target,
                requant_by_shift,
                tensors,
            )
        return [
            make_matrix_task(
                operator.name,
                left,
                right,
                destination,
                (
                    None
                    if destination.dtype == "int32"
                    else tensors[requant_by_shift[shift]]
                ),
                target=target,
                m=left.shape[0],
                n=right.shape[1],
                k=left.shape[1],
                high_level_node=operator.name,
            )
        ]

    if kind in ("add", "mul"):
        left, right = sources
        quant_params_name = operator.attributes.get("quant_params")
        if quant_params_name is not None and left.dtype == "int4":
            raise fail(
                f"operator {operator.name}",
                "Complex Engine rescaled Mul does not support INT4",
            )
        if quant_params_name is not None:
            if not isinstance(quant_params_name, str):
                raise fail(
                    f"operator {operator.name}.quant_params",
                    f"must name the fixed-point parameter constant for {kind.title()}",
                )
            if quant_params_name not in tensors:
                raise fail(
                    f"operator {operator.name}.quant_params",
                    f"unknown tensor {quant_params_name!r}",
                )
            quant_params = tensors[quant_params_name]
            if (
                quant_params.kind != "constant"
                or quant_params.dtype != "int32"
                or quant_params.shape != (16,)
            ):
                raise fail(
                    f"operator {operator.name}.quant_params",
                    "must be a 16-element INT32 constant",
                )
            if product(left.shape) == 1 and left.shape != right.shape:
                raise fail(
                    f"operator {operator.name}",
                    f"integer rescaled {kind.title()} requires a broadcast operand as input1",
                )
            if (
                left.shape != destination.shape
                and left.shape[-1] == destination.shape[-1]
                and product(left.shape) == destination.shape[-1]
            ):
                raise fail(
                    f"operator {operator.name}",
                    f"integer rescaled {kind.title()} requires a broadcast operand as input1",
                )
            if left.shape == right.shape:
                broadcast = "none"
            elif product(right.shape) == 1:
                broadcast = "scalar"
            else:
                broadcast = "feature"
            rows, length = vector_dimensions(destination.shape)
            row_bytes = logical_tensor_bytes(
                (destination.shape[-1],), destination.dtype
            )
            return [
                VirtualTask(
                    name=operator.name,
                    engine="complex",
                    opcode=(
                        "ADD_RESCALE" if kind == "add" else "MUL_RESCALE"
                    ),
                    reads=(left.name, right.name, quant_params.name),
                    writes=(destination.name,),
                    descriptor={
                        "common": {
                            "src0": left.name,
                            "src1": right.name,
                            "dst": destination.name,
                            "quant_params": quant_params.name,
                        },
                        "complex": {
                            "rows": rows,
                            "length": length,
                            "valid_length": length,
                            "function": (
                                "add_rescale"
                                if kind == "add"
                                else "mul_rescale"
                            ),
                            "src0_row_stride_bytes": row_bytes,
                            "src1_row_stride_bytes": (
                                0 if broadcast != "none" else row_bytes
                            ),
                            "dst_row_stride_bytes": row_bytes,
                            "src1_broadcast": broadcast,
                        },
                    },
                    high_level_node=operator.name,
                )
            ]
        scalar_broadcast = False
        feature = False
        if product(left.shape) == 1:
            left, right = right, left
            scalar_broadcast = True
        elif product(right.shape) == 1:
            scalar_broadcast = True
        elif (
            left.shape != destination.shape
            and left.shape[-1] == destination.shape[-1]
            and product(left.shape) == destination.shape[-1]
        ):
            left, right = right, left
            feature = True
        elif (
            right.shape != destination.shape
            and right.shape[-1] == destination.shape[-1]
            and product(right.shape) == destination.shape[-1]
        ):
            feature = True
        rows, length = vector_dimensions(destination.shape)
        source_element_stride = element_bytes(left.dtype)
        destination_element_stride = element_bytes(destination.dtype)
        source_row_stride = logical_tensor_bytes(
            (destination.shape[-1],), left.dtype
        )
        destination_row_stride = logical_tensor_bytes(
            (destination.shape[-1],), destination.dtype
        )
        saturate_enable = operator.attributes.get(
            "saturate_enable",
            True,
        )
        if not isinstance(saturate_enable, bool):
            raise fail(
                f"operator {operator.name}.saturate_enable",
                "must be a boolean",
            )
        if not saturate_enable and kind != "add":
            raise fail(
                f"operator {operator.name}.saturate_enable",
                "wraparound is only available for vector Add",
            )
        common: dict[str, Any] = {
            "src0": left.name,
            "dst": destination.name,
            "saturate_enable": saturate_enable,
            "scale_mode": "per_tensor",
        }
        vector: dict[str, Any] = {
            "rows": rows,
            "length": length,
            "valid_length": length,
            "src0_elem_stride_bytes": source_element_stride,
            "src0_row_stride_bytes": source_row_stride,
            "dst_elem_stride_bytes": destination_element_stride,
            "dst_row_stride_bytes": destination_row_stride,
            "src2_scale_bits": 0,
        }
        if kind == "add":
            vector["overflow_mode"] = (
                "saturate" if saturate_enable else "wrap"
            )
        reads = [left.name]
        if not scalar_broadcast:
            common["src1"] = right.name
            vector.update(
                {
                    "src1_elem_stride_bytes": source_element_stride,
                    "src1_row_stride_bytes": (
                        logical_tensor_bytes(
                            (destination.shape[-1],), right.dtype
                        )
                        if feature
                        else source_row_stride
                    ),
                }
            )
            if feature:
                vector["broadcast1"] = "feature"
            reads.append(right.name)
        else:
            common["src1"] = right.name
            vector["broadcast1"] = "scalar"
            vector["src1_elem_stride_bytes"] = element_bytes(right.dtype)
            vector["src1_row_stride_bytes"] = 0
            reads.append(right.name)
        if kind == "add" and "scale" in operator.attributes:
            scale = parse_float(
                operator.attributes["scale"],
                f"operator {operator.name}.scale",
            )
            if scale <= 0.0:
                raise fail(
                    f"operator {operator.name}.scale",
                    "must be positive",
                )
            bits = float_bits(scale)
            vector["src0_scale_bits"] = bits
            vector["src1_scale_bits"] = bits
            vector["dst_scale_bits"] = bits
        return [
            VirtualTask(
                name=operator.name,
                engine="vector",
                opcode="ADD" if kind == "add" else "MUL",
                reads=tuple(reads),
                writes=(destination.name,),
                descriptor={"common": common, "vector": vector},
                high_level_node=operator.name,
            )
        ]

    if kind in ("requantize", "fp32requantize"):
        source = sources[0]
        quant_params_name = operator.attributes.get("quant_params")
        if not isinstance(quant_params_name, str) or quant_params_name not in tensors:
            raise fail(
                f"operator {operator.name}.quant_params",
                "must name a fixed 16-element INT32 constant",
            )
        quant_params = tensors[quant_params_name]
        if (
            quant_params.kind != "constant"
            or quant_params.dtype != "int32"
            or quant_params.shape != (16,)
        ):
            raise fail(
                f"operator {operator.name}.quant_params",
                "must be a 16-element INT32 constant",
            )
        rows, length = vector_dimensions(source.shape)
        return [
            VirtualTask(
                name=operator.name,
                engine="complex",
                opcode=(
                    "FP32_REQUANTIZE"
                    if kind == "fp32requantize"
                    else "REQUANTIZE"
                ),
                reads=(source.name, quant_params.name),
                writes=(destination.name,),
                descriptor={
                    "common": {
                        "src0": source.name,
                        "dst": destination.name,
                        "quant_params": quant_params.name,
                    },
                    "complex": {
                        "rows": rows,
                        "length": length,
                        "valid_length": length,
                        "function": (
                            "fp32_requantize"
                            if kind == "fp32requantize"
                            else "requantize"
                        ),
                        "src0_row_stride_bytes": logical_tensor_bytes(
                            (length,), source.dtype
                        ),
                        "dst_row_stride_bytes": logical_tensor_bytes(
                            (length,), destination.dtype
                        ),
                    },
                },
                high_level_node=operator.name,
            )
        ]

    if kind == "relu":
        source = sources[0]
        rows, length = vector_dimensions(source.shape)
        element_stride = element_bytes(source.dtype)
        row_stride = logical_tensor_bytes((length,), source.dtype)
        vector: dict[str, Any] = {
            "rows": rows,
            "length": length,
            "valid_length": length,
            "src0_elem_stride_bytes": element_stride,
            "src0_row_stride_bytes": row_stride,
            "dst_elem_stride_bytes": element_stride,
            "dst_row_stride_bytes": row_stride,
            "src1_scale_bits": 0,
            "src2_scale_bits": 0,
        }
        if "scale" in operator.attributes:
            scale = parse_float(
                operator.attributes["scale"],
                f"operator {operator.name}.scale",
            )
            if scale <= 0.0:
                raise fail(
                    f"operator {operator.name}.scale",
                    "must be positive",
                )
            bits = float_bits(scale)
            vector["src0_scale_bits"] = bits
            vector["dst_scale_bits"] = bits
        return [
            VirtualTask(
                name=operator.name,
                engine="vector",
                opcode="RELU",
                reads=(source.name,),
                writes=(destination.name,),
                descriptor={
                    "common": {
                        "src0": source.name,
                        "dst": destination.name,
                        "saturate_enable": True,
                        "scale_mode": "per_tensor",
                    },
                    "vector": vector,
                },
                high_level_node=operator.name,
            )
        ]

    if kind in (
        "softmax",
        "gelu",
        "sigmoid",
        "tanh",
        "silu",
        "layernorm",
        "rmsnorm",
    ):
        source = sources[0]
        rows, length = vector_dimensions(source.shape)
        row_stride = logical_tensor_bytes((length,), source.dtype)
        function = {
            "softmax": "softmax",
            "gelu": "gelu",
            "sigmoid": "sigmoid",
            "tanh": "tanh",
            "silu": "silu",
            "layernorm": "layernorm",
            "rmsnorm": "rmsnorm",
        }[kind]
        common: dict[str, Any] = {
            "src0": source.name,
            "dst": destination.name,
            "round_mode": "nearest_even",
            "saturate_enable": True,
            "scale_mode": "per_tensor",
            "internal_fp32_enable": True,
        }
        reads = [source.name]
        quant_params_name = operator.attributes.get("quant_params")
        if quant_params_name is not None:
            if kind not in (
                "softmax", "gelu", "sigmoid", "tanh", "silu",
                "layernorm", "rmsnorm",
            ):
                raise fail(
                    f"operator {operator.name}.quant_params",
                    "is only valid for Complex activation, Softmax, and normalization functions",
                )
            if not isinstance(quant_params_name, str) or quant_params_name not in tensors:
                raise fail(
                    f"operator {operator.name}.quant_params",
                    "must name a fixed 16-element INT32 constant",
                )
            quant_params = tensors[quant_params_name]
            if (
                quant_params.kind != "constant"
                or quant_params.dtype != "int32"
                or quant_params.shape != (16,)
            ):
                raise fail(
                    f"operator {operator.name}.quant_params",
                    "must be a 16-element INT32 constant",
                )
            common["quant_params"] = quant_params.name
            common["scale_mode"] = "none"
            reads.append(quant_params.name)
        if kind in ("layernorm", "rmsnorm"):
            common["src1"] = sources[1].name
            reads.append(sources[1].name)
        if kind == "layernorm":
            common["src2"] = sources[2].name
            reads.append(sources[2].name)
        complex_fields = {
            "rows": rows,
            "length": length,
            "valid_length": length,
            "function": function,
            "src0_row_stride_bytes": row_stride,
            "src1_row_stride_bytes": 0,
            "src2_row_stride_bytes": 0,
            "dst_row_stride_bytes": row_stride,
            "src0_scale": parse_float(
                0.0 if quant_params_name is not None else
                operator.attributes.get("input_scale", 1.0),
                f"operator {operator.name}.input_scale",
            ),
            "src1_scale": (
                parse_float(
                    0.0 if quant_params_name is not None else
                    operator.attributes.get("gamma_scale", 1.0),
                    f"operator {operator.name}.gamma_scale",
                )
                if kind in ("layernorm", "rmsnorm")
                else 0.0
            ),
            "src2_scale": (
                parse_float(
                    0.0 if quant_params_name is not None else
                    operator.attributes.get("beta_scale", 1.0),
                    f"operator {operator.name}.beta_scale",
                )
                if kind == "layernorm"
                else 0.0
            ),
            "dst_scale": parse_float(
                0.0 if quant_params_name is not None else
                operator.attributes.get("output_scale", 1.0),
                f"operator {operator.name}.output_scale",
            ),
            "epsilon": (
                parse_float(
                    0.0 if quant_params_name is not None else
                    operator.attributes.get("epsilon", 1e-5),
                    f"operator {operator.name}.epsilon",
                )
                if kind in ("layernorm", "rmsnorm")
                else 0.0
            ),
            "input_clip_min": (
                0.0
                if kind in ("layernorm", "rmsnorm") or quant_params_name is not None
                else parse_float(
                    operator.attributes.get("clip_min", -16.0),
                    f"operator {operator.name}.clip_min",
                )
            ),
            "input_clip_max": (
                0.0
                if kind in ("layernorm", "rmsnorm") or quant_params_name is not None
                else parse_float(
                    operator.attributes.get("clip_max", 16.0),
                    f"operator {operator.name}.clip_max",
                )
            ),
            "scratch_request_elems": (
                length if kind in ("softmax", "layernorm", "rmsnorm") else 0
            ),
        }
        return [
            VirtualTask(
                name=operator.name,
                engine="complex",
                opcode="SOFTMAX" if kind == "softmax" else (
                    "NORM" if kind in ("layernorm", "rmsnorm") else "ACT"
                ),
                reads=tuple(reads),
                writes=(destination.name,),
                descriptor={
                    "common": common,
                    "complex": complex_fields,
                },
                high_level_node=operator.name,
            )
        ]

    if kind == "rope":
        source, coefficients = sources
        rows, length = vector_dimensions(source.shape)
        row_stride = logical_tensor_bytes((length,), source.dtype)
        return [
            VirtualTask(
                name=operator.name,
                engine="complex",
                opcode="ROPE",
                reads=(source.name, coefficients.name),
                writes=(destination.name,),
                descriptor={
                    "common": {
                        "src0": source.name,
                        "src1": coefficients.name,
                        "dst": destination.name,
                    },
                    "complex": {
                        "rows": rows,
                        "length": length,
                        "valid_length": length,
                        "function": "rope",
                        "src0_row_stride_bytes": row_stride,
                        "src1_row_stride_bytes": row_stride,
                        "dst_row_stride_bytes": row_stride,
                    },
                },
                high_level_node=operator.name,
            )
        ]

    if kind == "reshape":
        source = sources[0]
        return [
            make_dma_copy_task(
                operator.name,
                source,
                destination,
                high_level_node=operator.name,
            )
        ]

    if kind == "transpose":
        source = sources[0]
        perm = tuple(operator.attributes["_perm"])
        if len(source.shape) != 2 or perm != (1, 0):
            raise fail(
                f"operator {operator.name}",
                "device Transpose currently supports rank-2 perm [1,0]",
            )
        source_row = logical_tensor_bytes((source.shape[1],), source.dtype)
        destination_row = logical_tensor_bytes(
            (source.shape[0],), source.dtype
        )
        return [
            VirtualTask(
                name=operator.name,
                engine="dma",
                opcode="TRANSPOSE_2D",
                reads=(source.name,),
                writes=(destination.name,),
                descriptor={
                    "common": {
                        "src0": source.name,
                        "dst": destination.name,
                    },
                    "dma": {
                        "rank": 2,
                        "shape": list(source.shape),
                        "src_stride_bytes": [source_row, 0],
                        "dst_stride_bytes": [destination_row, 0],
                        "burst_beats": 16,
                        "max_outstanding": 8,
                    },
                },
                high_level_node=operator.name,
            )
        ]

    if kind == "concat":
        axis = int(operator.attributes["_axis"])
        if axis != len(destination.shape) - 1:
            raise fail(
                f"operator {operator.name}",
                "device Concat currently supports the last axis",
            )
        rows = product(destination.shape[:-1])
        destination_row = logical_tensor_bytes(
            (destination.shape[-1],), destination.dtype
        )
        result: list[VirtualTask] = []
        column_offset = 0
        previous: str | None = None
        for index, source in enumerate(sources):
            source_row = logical_tensor_bytes(
                (source.shape[-1],), source.dtype
            )
            destination_offset = element_byte_offset(
                column_offset, destination.dtype
            )
            name = f"{operator.name}_part_{index}"
            result.append(
                VirtualTask(
                    name=name,
                    engine="dma",
                    opcode="COPY_ND",
                    reads=(source.name,),
                    writes=(destination.name,),
                    descriptor={
                        "common": {
                            "src0": source.name,
                            "dst": {
                                "addr": destination.l1_addr
                                + destination_offset,
                                "space": "l1",
                                "dtype": destination.dtype,
                                "region_bytes": (
                                    destination.storage_bytes
                                    - destination_offset
                                ),
                            },
                        },
                        "dma": {
                            "rank": 2,
                            "shape": [rows, source.shape[-1]],
                            "src_stride_bytes": [source_row, 0],
                            "dst_stride_bytes": [destination_row, 0],
                            "burst_beats": 16,
                            "max_outstanding": 8,
                        },
                    },
                    extra_after=() if previous is None else (previous,),
                    high_level_node=operator.name,
                )
            )
            previous = name
            column_offset += source.shape[-1]
        return result

    if kind == "multiheadattention":
        return lower_multi_head_attention(
            operator, tensors, allocator, target, requant_by_shift
        )
    if kind == "conv2d":
        return lower_conv2d_operator(
            operator, tensors, allocator, target, requant_by_shift
        )
    raise fail(
        f"operator {operator.name}",
        f"lowering is not implemented for {operator.op_type}",
    )


def constant_block_bases(
    tensors: Mapping[str, TensorInfo],
    arena: ConstantArena,
) -> tuple[int, int]:
    l1_base: int | None = None
    ddr_base: int | None = None
    for name, (offset, _size, _dtype, _layout) in arena.entries.items():
        tensor = tensors[name]
        if tensor.ddr_offset is None:
            raise fail("constants", f"constant {name!r} has no DDR address")
        candidate_ddr = tensor.ddr_offset - offset
        if ddr_base is None:
            ddr_base = candidate_ddr
        elif ddr_base != candidate_ddr:
            raise fail("constants", "constant DDR image is not contiguous")
        if tensor.l1_addr is not None:
            candidate_l1 = tensor.l1_addr - offset
            if l1_base is None:
                l1_base = candidate_l1
            elif l1_base != candidate_l1:
                raise fail("constants", "constant L1 image is not contiguous")
    if ddr_base is None:
        raise fail("constants", "constant arena has no entries")
    return 0 if l1_base is None else l1_base, ddr_base


def lower_model_tasks(
    tensors: dict[str, TensorInfo],
    operators: Sequence[OperatorInfo],
    outputs: Sequence[str],
    allocator: AddressAllocator,
    target: TargetConfig,
    arena: ConstantArena,
    constant_image: bytes,
    requant_by_shift: Mapping[int, str],
    *,
    include_runtime_transfers: bool = True,
    direct_plans: Mapping[str, DirectGemmPlan] | None = None,
) -> list[VirtualTask]:
    selected_direct = dict(direct_plans or {})
    direct_post_operators = {
        name: plan
        for plan in selected_direct.values()
        for name in plan.post_op_names
    }
    if selected_direct and not include_runtime_transfers:
        raise fail(
            "lowering",
            "DIRECT_GEMM host panel conversion is unavailable in streaming mode",
        )
    constant_l1, constant_ddr = constant_block_bases(tensors, arena)
    tasks: list[VirtualTask] = []
    if include_runtime_transfers:
        direct_input_names = {
            plan.source_name for plan in selected_direct.values()
        }
        for tensor in list(tensors.values()):
            if tensor.kind != "input":
                continue
            # A Direct-only input is converted into its packed A panel by the
            # CPU runtime.  Loading the unused row-major copy into L1 would
            # add DMA commands without supplying any execution unit.
            if (
                tensor.name in direct_input_names
                and all(name in selected_direct for name in tensor.consumers)
            ):
                continue
            if tensor.ddr_offset is None:
                raise fail(
                    "lowering", f"input {tensor.name} has no DDR address"
                )
            source_ref = tensor_reference(tensor, "ddr")
            destination_ref = tensor_reference(tensor, "l1")
            transfer_count = product(tensor.shape)
            if tensor.dtype == "int4":
                source_ref["dtype"] = "int8"
                destination_ref["dtype"] = "int8"
                transfer_count = tensor.storage_bytes
            tasks.append(
                VirtualTask(
                    name=f"__load_input_{tensor.name}",
                    engine="dma",
                    opcode="COPY_1D",
                    reads=(f"__host_{tensor.name}",),
                    writes=(tensor.name,),
                    descriptor={
                        "common": {
                            "src0": source_ref,
                            "dst": destination_ref,
                        },
                        "dma": {
                            "rank": 1,
                            "shape": [transfer_count],
                            "src_stride_bytes": [0],
                            "dst_stride_bytes": [0],
                            "burst_beats": 16,
                            "max_outstanding": 8,
                        },
                    },
                    high_level_node="__runtime",
                )
            )
        # Move constants independently so a consumer can start as soon as
        # its own block is resident.  The DMA engine may then prefetch a later
        # weight while Matrix or Complex executes the preceding operation.
        # Padding between arena entries is never referenced and is therefore
        # intentionally not transferred.
        for index, (name, entry) in enumerate(arena.entries.items()):
            offset, byte_count, _dtype, layout = entry
            if tensors[name].l1_addr is None:
                continue
            tasks.append(
                VirtualTask(
                    name=f"__load_constant_{index}",
                    engine="dma",
                    opcode="COPY_1D",
                    reads=(f"__constant_image_ddr:{name}",),
                    writes=(name,),
                    descriptor={
                        "common": {
                            "src0": {
                                "addr": constant_ddr + offset,
                                "space": "ddr",
                                "base_select": "weight",
                                "dtype": "int8",
                                "region_bytes": byte_count,
                            },
                            "dst": {
                                "addr": constant_l1 + offset,
                                "space": "l1",
                                "dtype": "int8",
                                "region_bytes": byte_count,
                            },
                        },
                        "dma": {
                            "rank": 1,
                            "shape": [byte_count],
                            "src_stride_bytes": [0],
                            "dst_stride_bytes": [0],
                            "burst_beats": 16,
                            "max_outstanding": 8,
                        },
                    },
                    planning={
                        "constant_name": name,
                        "constant_offset": offset,
                        "constant_bytes": byte_count,
                        "constant_layout": layout,
                    },
                    write_spans=((name, 0, byte_count),),
                    high_level_node="__runtime",
                )
            )
        for plan in selected_direct.values():
            packed_a = tensors[plan.packed_a_name]
            tasks.append(
                make_direct_panel_dma_task(
                    f"__direct_load_{plan.operator_name}_a",
                    packed_a,
                    direction="load",
                    high_level_node="__runtime",
                )
            )
    runtime_load_count = len(tasks)
    for operator in operators:
        if operator.name in direct_post_operators:
            continue
        plan = selected_direct.get(operator.name)
        if plan is not None:
            tasks.extend(make_direct_matrix_tasks(plan, tensors, target))
            for post_name in plan.post_op_names:
                post_operator = next(
                    item for item in operators if item.name == post_name
                )
                tasks.extend(
                    make_direct_complex_tasks(plan, post_operator, tensors, target)
                )
            if plan.compact_c and not plan.post_op_names:
                tasks.append(make_direct_compact_c_copy_task(plan, tensors))
        else:
            tasks.extend(
                lower_simple_operator(
                    operator, tensors, allocator, target, requant_by_shift
                )
            )
    if include_runtime_transfers and runtime_load_count:
        load_tasks = tasks[:runtime_load_count]
        compute_tasks = tasks[runtime_load_count:]
        # Direct B is column-panel contiguous. Transfer a complete consumer
        # window at a time, retaining the allocated L1 image and every byte
        # exactly once. Precise Matrix read spans gate only the required panel
        # load, allowing later panels to arrive during earlier computation.
        load_tasks = split_direct_panel_loads(load_tasks, {
            plan.packed_weight_name: direct_panel_b_tile_bytes(
                plan.k, plan.weight_dtype, plan.dtype
            ) for plan in selected_direct.values()
        }, target.task_entries)
        first_compute_use: dict[str, int] = {}
        first_span_use: dict[str, list[tuple[int, int, int]]] = {}
        for compute_index, task in enumerate(compute_tasks):
            for name in task.reads:
                first_compute_use.setdefault(name, compute_index)
            for name, start, count in task.read_spans:
                first_span_use.setdefault(name, []).append(
                    (start, start + count, compute_index)
                )

        # A fused Direct panel must be admitted as a Matrix/Complex pipeline.
        # Preload its small static Complex parameter records with the Matrix
        # operands, so a later parameter DMA cannot split a ready panel chain
        # and leave either compute engine idle.
        for plan in selected_direct.values():
            matrix_index = next(
                (
                    index
                    for index, task in enumerate(compute_tasks)
                    if task.high_level_node == plan.operator_name
                    and task.engine == "matrix"
                ),
                None,
            )
            if matrix_index is None:
                continue
            post_names = set(plan.post_op_names)
            for task in compute_tasks:
                if task.high_level_node not in post_names:
                    continue
                for name in task.reads:
                    tensor = tensors.get(name)
                    if tensor is not None and tensor.kind == "constant":
                        first_compute_use[name] = min(
                            first_compute_use.get(name, matrix_index),
                            matrix_index,
                        )

        # An arena may contain a generic helper parameter that no selected
        # instruction references.  Per-block loading lets us leave those
        # bytes in DDR instead of issuing a useless DMA command.
        load_tasks = [
            task
            for task in load_tasks
            if any(name in first_compute_use for name in task.writes)
        ]

        # One physical DMA engine already serializes these transfers.  Make
        # that order explicit and sort blocks by first compute use.  Each
        # compute task then only needs the latest load in the chain that
        # covers its inputs; transitive dependency reduction removes earlier
        # input/parameter waits and avoids EVENT_JOIN inflation.
        never_used = len(compute_tasks) + len(load_tasks)

        def first_load_use(task: VirtualTask) -> int:
            if task.planning.get("direct_panel_prefetch"):
                return min((index
                    for name, start, count in task.write_spans
                    for read_start, read_end, index in first_span_use.get(name, ())
                    if start < read_end and read_start < start + count),
                    default=never_used)
            return min((first_compute_use.get(name, never_used)
                        for name in task.writes), default=never_used)

        original_load_index = {
            task.name: index for index, task in enumerate(load_tasks)
        }
        load_tasks.sort(
            key=lambda task: (
                first_load_use(task),
                original_load_index[task.name],
            )
        )
        chained_loads: list[VirtualTask] = []
        previous_load: str | None = None
        for load_index, task in enumerate(load_tasks):
            dependencies = list(task.extra_after)
            if previous_load is not None and previous_load not in dependencies:
                dependencies.append(previous_load)
            planning = dict(task.planning)
            planning.update(
                {
                    "prefetch_order": load_index,
                    "prefetch_first_compute_use": first_load_use(task),
                    "runtime_load_chain": True,
                }
            )
            chained_loads.append(
                replace(
                    task,
                    extra_after=tuple(dependencies),
                    planning=planning,
                )
            )
            previous_load = task.name
        tasks = [*chained_loads, *compute_tasks]
    if include_runtime_transfers:
        direct_outputs = {
            plan.destination_name
            for plan in selected_direct.values()
            if not plan.compact_c
        }
        for plan in selected_direct.values():
            if plan.compact_c:
                continue
            packed_c = tensors[plan.packed_c_name]
            tasks.append(
                make_direct_panel_dma_task(
                    f"__direct_store_{plan.operator_name}_c",
                    packed_c,
                    direction="store",
                    high_level_node="__runtime",
                )
            )
        for index, name in enumerate(outputs):
            if name in direct_outputs:
                continue
            tensor = tensors[name]
            if tensor.ddr_offset is None:
                raise fail("lowering", f"output {name} has no DDR address")
            source_ref = tensor_reference(tensor, "l1")
            destination_ref = tensor_reference(tensor, "ddr")
            transfer_count = product(tensor.shape)
            if tensor.dtype == "int4":
                source_ref["dtype"] = "int8"
                destination_ref["dtype"] = "int8"
                transfer_count = tensor.storage_bytes
            tasks.append(
                VirtualTask(
                    name=f"__store_output_{name}",
                    engine="dma",
                    opcode="COPY_1D",
                    reads=(name,),
                    writes=(f"__host_{name}",),
                    descriptor={
                        "common": {
                            "src0": source_ref,
                            "dst": destination_ref,
                        },
                        "dma": {
                            "rank": 1,
                            "shape": [transfer_count],
                            "src_stride_bytes": [0],
                            "dst_stride_bytes": [0],
                            "burst_beats": 16,
                            "max_outstanding": 8,
                        },
                    },
                    flags={
                        "irq_on_success": index == len(outputs) - 1,
                        "irq_on_error": index == len(outputs) - 1,
                    },
                    high_level_node="__runtime",
                )
            )
    return tasks


def annotate_cross_engine_pipelines(
    tasks: Sequence[VirtualTask],
    tensors: Mapping[str, TensorInfo] | None = None,
) -> list[VirtualTask]:
    """Mark L1-resident Matrix results consumed by the Complex engine.

    The marker changes inline tiling and admission order. Tensor data remains
    in its allocated L1 region, and event dependencies still provide the
    producer/consumer visibility boundary.
    """

    complex_reads = {
        name
        for task in tasks
        if task.engine == "complex"
        for name in task.reads
    }
    result: list[VirtualTask] = []
    consumer_row_tiles: dict[str, int] = {}
    for task in tasks:
        if task.engine != "matrix" or not (set(task.writes) & complex_reads):
            result.append(task)
            continue
        planning = dict(task.planning)
        if task.opcode == "DIRECT_GEMM":
            compact_c = bool(planning.get("compact_c", False))
            planning.update(
                {
                    "pipeline_consumer_engine": "complex",
                    "pipeline_tile_elements": (
                        int(planning["logical_n"])
                        if compact_c else 256
                    ),
                    "pipeline_storage": (
                        "direct_compact_c"
                        if compact_c else "direct_panel_c_in_place"
                    ),
                }
            )
        else:
            fields = task.descriptor.get("matrix", {})
            row_tile = matrix_complex_row_tile(
                int(fields.get("k", 1)), int(fields.get("n", 1)),
                DTYPE_BITS[tensors[task.reads[0]].dtype]
                if tensors is not None and task.reads else 32,
                DTYPE_BITS[tensors[task.writes[0]].dtype]
                if tensors is not None and task.writes else 32,
            )
            for name in task.writes:
                consumer_row_tiles[name] = min(
                    row_tile, consumer_row_tiles.get(name, row_tile)
                )
            planning.update(
                {
                    "pipeline_consumer_engine": "complex",
                    "pipeline_row_tile": row_tile,
                    "pipeline_storage": "l1_resident",
                }
            )
        result.append(replace(task, planning=planning))
    return [
        replace(task, planning={
            **task.planning,
            "pipeline_row_tile": min(consumer_row_tiles[name]
                                     for name in task.reads
                                     if name in consumer_row_tiles),
            "pipeline_producer_engine": "matrix",
        }) if task.engine == "complex" and
             any(name in consumer_row_tiles for name in task.reads)
        else task
        for task in result
    ]


def storage_root(name: str, tensors: Mapping[str, TensorInfo]) -> str:
    visited: set[str] = set()
    current = name
    while current in tensors and tensors[current].alias_of is not None:
        if current in visited:
            raise fail("lowering", f"alias cycle involving {name!r}")
        visited.add(current)
        alias = tensors[current].alias_of
        assert alias is not None
        current = alias
    if current in tensors and tensors[current].storage_id is not None:
        return f"storage:{tensors[current].storage_id}"
    return current


def task_dependencies(
    tasks: Sequence[VirtualTask],
    tensors: Mapping[str, TensorInfo],
) -> dict[str, tuple[str, ...]]:
    names: set[str] = set()
    dependencies: dict[str, tuple[str, ...]] = {}
    last_writers: dict[str, list[tuple[int, int, str]]] = {}
    readers: dict[str, list[tuple[int, int, str]]] = {}

    def accesses(
        task: VirtualTask,
        *,
        write: bool,
    ) -> list[tuple[str, int, int]]:
        task_names = task.writes if write else task.reads
        explicit = task.write_spans if write else task.read_spans
        by_name: dict[str, list[tuple[int, int]]] = {}
        for name, byte_offset, byte_count in explicit:
            if name not in task_names:
                raise fail(
                    f"task {task.name}",
                    f"access span names undeclared tensor {name!r}",
                )
            if byte_offset < 0 or byte_count <= 0:
                raise fail(
                    f"task {task.name}",
                    f"invalid access span for {name!r}",
                )
            tensor = tensors.get(name)
            if (
                tensor is not None
                and byte_offset + byte_count > tensor.storage_bytes
            ):
                raise fail(
                    f"task {task.name}",
                    f"access span exceeds tensor {name!r}",
                )
            by_name.setdefault(name, []).append(
                (byte_offset, byte_offset + byte_count)
            )

        result: list[tuple[str, int, int]] = []
        for name in task_names:
            root = storage_root(name, tensors)
            tensor = tensors.get(name)
            base = (
                int(tensor.l1_addr)
                if tensor is not None and tensor.l1_addr is not None
                else 0
            )
            spans = by_name.get(name)
            if spans is None:
                size = (
                    int(tensor.storage_bytes)
                    if tensor is not None and tensor.storage_bytes > 0
                    else 1 << 62
                )
                spans = [(0, size)]
            result.extend(
                (root, base + start, base + end)
                for start, end in spans
            )
        return result

    def overlaps(
        left_start: int,
        left_end: int,
        right_start: int,
        right_end: int,
    ) -> bool:
        return left_start < right_end and right_start < left_end

    for task in tasks:
        if task.name in names:
            raise fail("lowering", f"duplicate task name {task.name!r}")
        names.add(task.name)
        ordered: list[str] = []

        def add_dependency(name: str | None) -> None:
            if name is not None and name != task.name and name not in ordered:
                ordered.append(name)

        for name in task.extra_after:
            if name not in names:
                raise fail(
                    f"task {task.name}",
                    f"extra dependency {name!r} is not an earlier task",
                )
            add_dependency(name)
        read_accesses = accesses(task, write=False)
        write_accesses = accesses(task, write=True)
        for root, start, end in sorted(read_accesses + write_accesses):
            for old_start, old_end, writer in last_writers.get(root, ()):
                if overlaps(start, end, old_start, old_end):
                    add_dependency(writer)
        for root, start, end in sorted(write_accesses):
            for old_start, old_end, reader in readers.get(root, ()):
                if overlaps(start, end, old_start, old_end):
                    add_dependency(reader)

        dependencies[task.name] = tuple(ordered)
        for root, start, end in sorted(write_accesses):
            retained_writers = subtract_access_interval(last_writers.get(root, ()), start, end)
            retained_writers.append((start, end, task.name))
            last_writers[root] = retained_writers
            readers[root] = subtract_access_interval(readers.get(root, ()), start, end)
        for root, start, end in sorted(read_accesses):
            current_readers = [(start, end, task.name)]
            for write_root, write_start, write_end in write_accesses:
                if write_root == root:
                    current_readers = subtract_access_interval(current_readers, write_start, write_end)
            readers.setdefault(root, []).extend(current_readers)
    return dependencies


def schedule_parallel_admission(
    tasks: Sequence[VirtualTask],
    dependencies: Mapping[str, tuple[str, ...]],
) -> list[VirtualTask]:
    """Topologically interleave ready work from different engines.

    A newly available successor on another engine is admitted immediately.
    Events still gate execution on producer completion; this ordering simply
    ensures both sides of a pipeline coexist in the finite Task Table window.
    """

    by_name = {task.name: task for task in tasks}
    original_index = {task.name: index for index, task in enumerate(tasks)}
    successors: dict[str, list[str]] = {task.name: [] for task in tasks}
    remaining = {task.name: len(dependencies[task.name]) for task in tasks}
    for name, values in dependencies.items():
        for dependency in values:
            if dependency not in successors:
                raise fail(
                    f"task {name}",
                    f"dependency {dependency!r} is absent from the schedule",
                )
            successors[dependency].append(name)
    ready = [task.name for task in tasks if remaining[task.name] == 0]
    result: list[VirtualTask] = []
    previous_name: str | None = None
    previous_engine: str | None = None
    previous_compute_engine: str | None = None
    while ready:
        def priority(name: str) -> tuple[int, int, int, int, int, int, int, int]:
            task = by_name[name]
            previous_planning = (
                by_name[previous_name].planning
                if previous_name is not None
                else {}
            )
            previous_group = previous_planning.get(
                "complex_slice_group",
                previous_planning.get("admission_pipeline_group"),
            )
            task_group = task.planning.get(
                "complex_slice_group",
                task.planning.get("admission_pipeline_group"),
            )
            same_atomic_group = (
                previous_group is not None
                and task_group == previous_group
            )
            direct_cross_engine = (
                previous_name is not None
                and previous_name in dependencies[name]
                and task.engine != previous_engine
            )
            direct_compute_consumer = (
                direct_cross_engine
                and task.engine in ("matrix", "vector", "complex")
            )
            ready_prefetch = (
                task.engine == "dma"
                and task.planning.get("runtime_load_chain") is True
                and int(
                    task.planning.get("prefetch_first_compute_use", 0)
                ) > 0
            )
            different_engine = task.engine != previous_engine
            different_compute_engine = (
                task.engine in ("matrix", "vector", "complex")
                and task.engine != previous_compute_engine
            )
            return (
                0 if same_atomic_group else 1,
                0 if direct_compute_consumer else 1,
                # Admit a useful future load before unrelated compute when
                # the finite Task Table is the limiting window.  Its event
                # still gates the consumer, so this only creates an earlier
                # opportunity for DMA/compute overlap; it cannot bypass a
                # true data dependency.  Keep immediate producer/consumer
                # handoff ahead of prefetch to avoid delaying ready work.
                # After one speculative DMA admission, expose an available
                # compute task before filling the finite table with a load
                # chain whose first consumer is much later.
                0 if ready_prefetch and previous_engine != "dma" else 1,
                # Among independently ready loads, fill the earliest-use
                # tile first rather than consume the finite window with a
                # distant weight block. RAW/WAR/WAW events remain unchanged.
                int(task.planning.get("prefetch_first_compute_use", 0))
                if ready_prefetch else 0,
                0 if different_compute_engine else 1,
                0 if different_engine else 1,
                0 if direct_cross_engine else 1,
                original_index[name],
            )

        selected = min(ready, key=priority)
        ready.remove(selected)
        selected_task = by_name[selected]
        result.append(selected_task)
        previous_name = selected
        previous_engine = selected_task.engine
        if selected_task.engine in ("matrix", "vector", "complex"):
            previous_compute_engine = selected_task.engine
        for successor in successors[selected]:
            remaining[successor] -= 1
            if remaining[successor] == 0:
                ready.append(successor)
    if len(result) != len(tasks):
        raise fail("scheduler", "task dependency graph contains a cycle")
    return result


def remove_redundant_task_dependencies(
    tasks: Sequence[VirtualTask],
    dependencies: Mapping[str, tuple[str, ...]],
) -> dict[str, tuple[str, ...]]:
    """Remove prerequisites already guaranteed by another prerequisite."""

    ancestors: dict[str, set[str]] = {}
    result: dict[str, tuple[str, ...]] = {}
    for task in tasks:
        direct = dependencies[task.name]
        redundant = {
            candidate
            for candidate in direct
            if any(
                candidate != other
                and candidate in ancestors.get(other, set())
                for other in direct
            )
        }
        retained = tuple(
            dependency
            for dependency in direct
            if dependency not in redundant
        )
        result[task.name] = retained

        task_ancestors: set[str] = set()
        for dependency in retained:
            task_ancestors.add(dependency)
            task_ancestors.update(ancestors.get(dependency, set()))
        ancestors[task.name] = task_ancestors
    return result


def expand_dependency_joins(
    tasks: Sequence[VirtualTask],
    dependencies: Mapping[str, tuple[str, ...]],
) -> tuple[list[VirtualTask], dict[str, tuple[str, ...]]]:
    """Reduce wide wait sets while producers are still being admitted.

    A join emitted only immediately before its final consumer keeps every
    producer event live until that point. Large Matrix tiles can have more
    than 255 independent producers, so a late left-fold exhausts the public
    event ID space even though every EVENT_JOIN consumes two events. Anchor
    each fold node immediately after its newest input instead. The running
    aggregate then replaces old producer events throughout the remaining
    admission stream.
    """

    expanded: list[VirtualTask] = []
    result_dependencies: dict[str, tuple[str, ...]] = {}
    used_names = {task.name for task in tasks}
    task_position = {task.name: index for index, task in enumerate(tasks)}
    joins_after: dict[int, list[VirtualTask]] = {}
    ready_position = dict(task_position)
    join_index = 0

    for task in tasks:
        values = sorted(
            dependencies[task.name],
            key=lambda name: task_position[name],
        )
        if len(values) <= 2:
            result_dependencies[task.name] = tuple(values)
            continue

        aggregate = values[0]
        for current in values[1:-1]:
            while True:
                join_name = f"__event_join_{join_index}"
                join_index += 1
                if join_name not in used_names:
                    break
            used_names.add(join_name)
            join = VirtualTask(
                name=join_name,
                engine="control",
                opcode="EVENT_JOIN",
                reads=(),
                writes=(),
                descriptor={},
                high_level_node="__scheduler",
            )
            anchor = max(ready_position[aggregate], task_position[current])
            joins_after.setdefault(anchor, []).append(join)
            result_dependencies[join_name] = (aggregate, current)
            ready_position[join_name] = anchor
            aggregate = join_name
        result_dependencies[task.name] = (aggregate, values[-1])

    for index, task in enumerate(tasks):
        expanded.append(task)
        expanded.extend(joins_after.get(index, ()))
    return expanded, result_dependencies


def event_object(event_id: int) -> dict[str, int]:
    return {"id": event_id, "generation": 0}


def _task_tensor_reference(
    value: Any,
    tensors: Mapping[str, TensorInfo],
    location: str,
) -> dict[str, Any]:
    if isinstance(value, str):
        if value not in tensors:
            raise fail(location, f"unknown tensor {value!r}")
        return tensor_reference(tensors[value], "l1")
    record = dict(as_object(value, location))
    if "addr" not in record or "dtype" not in record:
        raise fail(location, "tensor reference needs addr and dtype")
    record.setdefault("space", "l1")
    return record


def _outer_indices(shape: Sequence[int]) -> Iterable[tuple[int, ...]]:
    count = product(shape)
    for linear in range(count):
        remainder = linear
        result = [0] * len(shape)
        for axis in range(len(shape) - 1, -1, -1):
            result[axis] = remainder % shape[axis]
            remainder //= shape[axis]
        yield tuple(result)


def expand_inline_dma_copy_nd(
    task: VirtualTask,
    tensors: Mapping[str, TensorInfo],
) -> list[VirtualTask]:
    """Split a strided COPY_ND into addressable COPY_1D row operations."""

    dma = as_object(task.descriptor.get("dma", {}), f"task {task.name}.dma")
    shape = tuple(
        parse_int(value, f"task {task.name}.shape[{index}]", 1, 0xFFFFFFFF)
        for index, value in enumerate(as_list(dma.get("shape"), f"task {task.name}.shape"))
    )
    rank = parse_int(dma.get("rank", len(shape)), f"task {task.name}.rank", 1, 5)
    if rank != len(shape):
        raise fail(f"task {task.name}.rank", "must equal the shape rank")
    if rank == 1:
        return [task]
    src_strides = tuple(
        parse_int(value, f"task {task.name}.src_stride_bytes[{index}]", 0)
        for index, value in enumerate(
            as_list(dma.get("src_stride_bytes"), f"task {task.name}.src_stride_bytes")
        )
    )
    dst_strides = tuple(
        parse_int(value, f"task {task.name}.dst_stride_bytes[{index}]", 0)
        for index, value in enumerate(
            as_list(dma.get("dst_stride_bytes"), f"task {task.name}.dst_stride_bytes")
        )
    )
    if len(src_strides) != rank or len(dst_strides) != rank:
        raise fail(
            f"task {task.name}",
            "COPY_ND stride arrays must have one entry per dimension",
        )
    common = as_object(task.descriptor.get("common", {}), f"task {task.name}.common")
    source = _task_tensor_reference(
        common.get("src0"), tensors, f"task {task.name}.src0"
    )
    destination = _task_tensor_reference(
        common.get("dst"), tensors, f"task {task.name}.dst"
    )
    if source["dtype"] != destination["dtype"]:
        raise fail(
            f"task {task.name}",
            "strided COPY_ND with dtype conversion must be lowered explicitly",
        )
    result: list[VirtualTask] = []
    previous: str | None = None
    for row_index, indices in enumerate(_outer_indices(shape[:-1])):
        source_offset = sum(
            index * src_strides[axis] for axis, index in enumerate(indices)
        )
        destination_offset = sum(
            index * dst_strides[axis] for axis, index in enumerate(indices)
        )
        name = f"{task.name}__row_{row_index}"
        source_ref = dict(source)
        destination_ref = dict(destination)
        source_ref["addr"] = int(source["addr"]) + source_offset
        destination_ref["addr"] = int(destination["addr"]) + destination_offset
        row_dma = {
            "rank": 1,
            "shape": [shape[-1]],
            "src_stride_bytes": [0],
            "dst_stride_bytes": [0],
        }
        dependencies = task.extra_after if previous is None else (previous,)
        result.append(
            VirtualTask(
                name=name,
                engine="dma",
                opcode="COPY_1D",
                reads=task.reads,
                writes=task.writes,
                descriptor={
                    "common": {"src0": source_ref, "dst": destination_ref},
                    "dma": row_dma,
                },
                flags=task.flags if row_index == product(shape[:-1]) - 1 else {},
                extra_after=dependencies,
                high_level_node=task.high_level_node,
            )
        )
        previous = name
    return result


def _vector_chunk_reference(
    value: Any,
    tensors: Mapping[str, TensorInfo],
    *,
    broadcast: str,
    row: int,
    feature: int,
    full_length: int,
    location: str,
) -> dict[str, Any]:
    reference = _task_tensor_reference(value, tensors, location)
    dtype = str(reference["dtype"]).lower()
    if dtype not in DTYPE_BITS:
        raise fail(f"{location}.dtype", "must be an integer NPU dtype")
    if dtype == "int4":
        if broadcast in ("none", "feature") and feature % 2:
            raise fail(
                location,
                "packed INT4 vector chunk must start at an even feature",
            )
        if broadcast == "none":
            byte_offset = row * ((full_length + 1) // 2) + feature // 2
        elif broadcast == "scalar":
            byte_offset = 0
        elif broadcast == "row":
            byte_offset = row
        elif broadcast == "feature":
            byte_offset = feature // 2
        else:
            raise fail(location, f"unsupported vector broadcast {broadcast!r}")
    elif broadcast == "none":
        byte_offset = (row * full_length + feature) * DTYPE_BITS[dtype] // 8
    elif broadcast == "scalar":
        byte_offset = 0
    elif broadcast == "row":
        byte_offset = row * DTYPE_BITS[dtype] // 8
    elif broadcast == "feature":
        byte_offset = feature * DTYPE_BITS[dtype] // 8
    else:
        raise fail(location, f"unsupported vector broadcast {broadcast!r}")
    reference["addr"] = int(reference["addr"]) + byte_offset
    if int(reference["addr"]) & 0xF:
        raise fail(
            f"{location}.addr",
            "vector chunk address must remain 16-byte aligned",
        )
    if "region_bytes" in reference:
        reference["region_bytes"] = max(
            0, int(reference["region_bytes"]) - byte_offset
        )
    return reference


def expand_inline_vector_task(
    task: VirtualTask,
    tensors: Mapping[str, TensorInfo],
) -> list[VirtualTask]:
    """Split oversized vector work into addressable inline chunks."""

    vector = dict(
        as_object(task.descriptor.get("vector", {}), f"task {task.name}.vector")
    )
    rows = parse_int(vector.get("rows"), f"task {task.name}.rows", 1)
    length = parse_int(vector.get("length"), f"task {task.name}.length", 1)
    if rows <= 32 and length <= 32:
        return [task]
    common = dict(
        as_object(task.descriptor.get("common", {}), f"task {task.name}.common")
    )
    if length > 32:
        row_ranges = [(row, 1) for row in range(rows)]
        feature_ranges = [
            (feature, min(32, length - feature))
            for feature in range(0, length, 32)
        ]
    else:
        row_ranges = [
            (row, min(32, rows - row))
            for row in range(0, rows, 32)
        ]
        feature_ranges = [(0, length)]

    result: list[VirtualTask] = []
    previous: str | None = None
    for row_start, row_count in row_ranges:
        for feature_start, feature_count in feature_ranges:
            chunk_common = dict(common)
            for key, default_broadcast in (
                ("src0", "none"),
                ("src1", "none"),
                ("src2", "none"),
                ("dst", "none"),
            ):
                if key not in common:
                    continue
                broadcast = (
                    "none"
                    if key == "dst"
                    else str(
                        vector.get(
                            f"broadcast{key[-1]}",
                            default_broadcast,
                        )
                    ).lower()
                )
                chunk_common[key] = _vector_chunk_reference(
                    common[key],
                    tensors,
                    broadcast=broadcast,
                    row=row_start,
                    feature=feature_start,
                    full_length=length,
                    location=f"task {task.name}.{key}",
                )
            if "aux0" in common:
                chunk_common["aux0"] = _vector_chunk_reference(
                    common["aux0"],
                    tensors,
                    broadcast="none",
                    row=row_start,
                    feature=feature_start,
                    full_length=length,
                    location=f"task {task.name}.aux0",
                )
            chunk_vector = {
                key: value
                for key, value in vector.items()
                if not key.endswith("_stride_bytes")
            }
            chunk_vector["rows"] = row_count
            chunk_vector["length"] = feature_count
            chunk_vector["valid_length"] = feature_count
            name = (
                f"{task.name}__rows_{row_start}_{row_count}"
                f"__features_{feature_start}_{feature_count}"
            )
            dependencies = task.extra_after if previous is None else (previous,)
            result.append(
                VirtualTask(
                    name=name,
                    engine="vector",
                    opcode=task.opcode,
                    reads=task.reads,
                    writes=task.writes,
                    descriptor={
                        "common": chunk_common,
                        "vector": chunk_vector,
                    },
                    flags=(
                        task.flags
                        if (
                            row_start,
                            row_count,
                            feature_start,
                            feature_count,
                        )
                        == (
                            row_ranges[-1][0],
                            row_ranges[-1][1],
                            feature_ranges[-1][0],
                            feature_ranges[-1][1],
                        )
                        else {}
                    ),
                    extra_after=dependencies,
                    high_level_node=task.high_level_node,
                )
            )
            previous = name
    return result


def _offset_inline_reference(
    value: Any,
    tensors: Mapping[str, TensorInfo],
    *,
    element_offset: int,
    alignment: int,
    location: str,
) -> dict[str, Any]:
    reference = _task_tensor_reference(value, tensors, location)
    dtype = str(reference["dtype"]).lower()
    bit_offset = element_offset * DTYPE_BITS[dtype]
    if bit_offset % 8:
        raise fail(location, "chunk begins in the middle of a byte")
    byte_offset = bit_offset // 8
    reference["addr"] = int(reference["addr"]) + byte_offset
    if int(reference["addr"]) % alignment:
        raise fail(
            f"{location}.addr",
            f"chunk address must remain {alignment}-byte aligned",
        )
    if "region_bytes" in reference:
        reference["region_bytes"] = max(
            0, int(reference["region_bytes"]) - byte_offset
        )
    return reference


def expand_inline_complex_task(
    task: VirtualTask,
    tensors: Mapping[str, TensorInfo],
) -> list[VirtualTask]:
    """Split Complex work into independent chunks or a staged reduction."""

    fields = dict(
        as_object(
            task.descriptor.get("complex", {}),
            f"task {task.name}.complex",
        )
    )
    rows = parse_int(fields.get("rows"), f"task {task.name}.rows", 1)
    length = parse_int(fields.get("length"), f"task {task.name}.length", 1)
    row_limit = min(32, int(task.planning.get("pipeline_row_tile", 32)))
    if rows <= row_limit and length <= 256:
        return [task]
    staged_reduction = length > 256 and task.opcode in ("SOFTMAX", "NORM")
    if length > 256 and task.opcode not in (
        "ACT",
        "ADD_RESCALE",
        "MUL_RESCALE",
        "REQUANTIZE",
        "FP32_ADD",
        "FP32_MAC",
        "FP32_MUL_SCALE",
        "SOFTMAX",
        "NORM",
    ):
        raise fail(
            f"task {task.name}.length",
            f"{task.opcode} length {length} exceeds 256; splitting the "
            "feature axis would change the operation result",
        )
    common = dict(
        as_object(task.descriptor.get("common", {}), f"task {task.name}.common")
    )
    if staged_reduction:
        if length > 4096:
            raise fail(
                f"task {task.name}.length",
                f"{task.opcode} staged reduction supports at most 4096 elements",
            )
        if "quant_params" not in common:
            raise fail(
                f"task {task.name}.quant_params",
                f"wide {task.opcode} requires compile-time quantization parameters",
            )
        if task.opcode == "SOFTMAX" and (
            str(fields.get("mask_mode", "none")).lower() != "none"
            or "aux0" in common
        ):
            raise fail(
                f"task {task.name}.mask_mode",
                "staged quantized Softmax currently requires an unmasked input",
            )
        if task.opcode == "NORM" and (
            str(fields.get("function", "layernorm")).lower() == "layernorm"
        ):
            raise fail(
                f"task {task.name}.function",
                "wide LayerNorm requires a sliced gamma/beta parameter layout; "
                "use RMSNorm or keep the width at 256 or less",
            )
    if length > 256:
        row_ranges = [(row, 1) for row in range(rows)]
        feature_ranges = [
            (feature, min(256, length - feature))
            for feature in range(0, length, 256)
        ]
    else:
        row_ranges = [
            (row, min(row_limit, rows - row))
            for row in range(0, rows, row_limit)
        ]
        feature_ranges = [(0, length)]

    result: list[VirtualTask] = []
    if staged_reduction:
        phases = (
            ("reduce0", "reduce1", "output")
            if task.opcode == "SOFTMAX"
            else ("reduce0", "output")
        )
        source_name = task.reads[0]
        destination_name = task.writes[0]
        source_dtype = tensors[source_name].dtype
        destination_dtype = tensors[destination_name].dtype
        base_read_offset = next(
            (
                span_offset
                for span_name, span_offset, _span_bytes in task.read_spans
                if span_name == source_name
            ),
            0,
        )
        base_write_offset = next(
            (
                span_offset
                for span_name, span_offset, _span_bytes in task.write_spans
                if span_name == destination_name
            ),
            0,
        )
        feature_ranges = [
            (feature, min(256, length - feature))
            for feature in range(0, length, 256)
        ]
        previous_slice_name: str | None = None
        for row_start in range(rows):
            row_byte_offset = element_byte_offset(
                row_start * length, source_dtype
            )
            if row_byte_offset % 16:
                raise fail(
                    f"task {task.name}.length",
                    "each staged reduction row must begin on a 16-byte boundary",
                )
            for phase in phases:
                for feature_index, (feature_start, feature_count) in enumerate(
                    feature_ranges
                ):
                    phase_final = feature_index == len(feature_ranges) - 1
                    slice_role = (
                        f"{phase}_{'final' if phase_final else 'partial'}"
                    )
                    source_offset = row_start * length + feature_start
                    chunk_common = dict(common)
                    for key in ("src0", "dst"):
                        if key in common:
                            chunk_common[key] = _offset_inline_reference(
                                common[key],
                                tensors,
                                element_offset=source_offset,
                                alignment=16,
                                location=f"task {task.name}.{key}",
                            )
                    if task.opcode == "NORM" and "src1" in common:
                        chunk_common["src1"] = _offset_inline_reference(
                            common["src1"],
                            tensors,
                            element_offset=feature_start,
                            alignment=16,
                            location=f"task {task.name}.src1",
                        )
                    chunk_fields = dict(fields)
                    chunk_fields.update(
                        {
                            "rows": 1,
                            "length": feature_count,
                            "valid_length": feature_count,
                            "slice_role": slice_role,
                            "src0_row_stride_bytes": logical_tensor_bytes(
                                (feature_count,), source_dtype
                            ),
                            "dst_row_stride_bytes": logical_tensor_bytes(
                                (feature_count,), destination_dtype
                            ),
                            "scratch_request_elems": feature_count,
                        }
                    )
                    if task.opcode == "NORM":
                        chunk_fields["src1_row_stride_bytes"] = 0
                        chunk_fields["src2_row_stride_bytes"] = 0
                    name = (
                        f"{task.name}__row_{row_start}__{phase}"
                        f"_{feature_start}_{feature_count}"
                    )
                    is_last = (
                        row_start == rows - 1
                        and phase == phases[-1]
                        and phase_final
                    )
                    dependencies = (
                        task.extra_after
                        if previous_slice_name is None
                        else (previous_slice_name,)
                    )
                    output_phase = phase == "output"
                    read_span = (
                        source_name,
                        base_read_offset
                        + element_byte_offset(source_offset, source_dtype),
                        logical_tensor_bytes((feature_count,), source_dtype),
                    )
                    writes: tuple[str, ...] = ()
                    write_spans: tuple[tuple[str, int, int], ...] = ()
                    if output_phase:
                        writes = task.writes
                        write_spans = ((
                            destination_name,
                            base_write_offset
                            + element_byte_offset(
                                source_offset, destination_dtype
                            ),
                            logical_tensor_bytes(
                                (feature_count,), destination_dtype
                            ),
                        ),)
                    result.append(
                        VirtualTask(
                            name=name,
                            engine="complex",
                            opcode=task.opcode,
                            reads=task.reads,
                            writes=writes,
                            descriptor={
                                "common": chunk_common,
                                "complex": chunk_fields,
                            },
                            flags=task.flags if is_last else {},
                            planning={
                                **task.planning,
                                "complex_slice_group": task.name,
                                "complex_slice_phase": phase,
                                "complex_slice_role": slice_role,
                                "logical_row": row_start,
                                "logical_length": length,
                            },
                            extra_after=dependencies,
                            high_level_node=task.high_level_node,
                            read_spans=(read_span,),
                            write_spans=write_spans,
                        )
                    )
                    previous_slice_name = name
        return result

    for row_start, row_count in row_ranges:
        for feature_start, feature_count in feature_ranges:
            chunk_common = dict(common)
            source_offset = row_start * length + feature_start
            for key in ("src0", "dst"):
                if key in common:
                    chunk_common[key] = _offset_inline_reference(
                        common[key],
                        tensors,
                        element_offset=source_offset,
                        alignment=16,
                        location=f"task {task.name}.{key}",
                    )
            if task.opcode in ("ADD_RESCALE", "MUL_RESCALE") and "src1" in common:
                broadcast = str(fields.get("src1_broadcast", "none")).lower()
                if broadcast == "scalar":
                    source1_offset = 0
                elif broadcast == "row":
                    source1_offset = row_start
                elif broadcast == "feature":
                    source1_offset = feature_start
                else:
                    source1_offset = source_offset
                chunk_common["src1"] = _offset_inline_reference(
                    common["src1"],
                    tensors,
                    element_offset=source1_offset,
                    alignment=16,
                    location=f"task {task.name}.src1",
                )
            elif task.opcode in ("FP32_ADD", "FP32_MAC", "FP32_MUL_SCALE") and "src1" in common:
                source1_offset = (
                    feature_start
                    if task.opcode in ("FP32_MAC", "FP32_MUL_SCALE")
                    and str(fields.get("src1_broadcast", "none")).lower()
                    == "feature"
                    else source_offset
                )
                chunk_common["src1"] = _offset_inline_reference(
                    common["src1"],
                    tensors,
                    element_offset=source1_offset,
                    alignment=16,
                    location=f"task {task.name}.src1",
                )
                if task.opcode in ("FP32_MAC", "FP32_MUL_SCALE") and "src2" in common:
                    chunk_common["src2"] = _offset_inline_reference(
                        common["src2"],
                        tensors,
                        element_offset=row_start * 4,
                        alignment=16,
                        location=f"task {task.name}.src2",
                    )
            elif task.opcode == "ROPE" and "src1" in common:
                chunk_common["src1"] = _offset_inline_reference(
                    common["src1"],
                    tensors,
                    element_offset=source_offset,
                    alignment=16,
                    location=f"task {task.name}.src1",
                )
            elif task.opcode == "SOFTMAX" and "aux0" in common:
                mask_mode = str(fields.get("mask_mode", "none")).lower()
                if mask_mode == "boolean":
                    mask_offset = source_offset
                elif mask_mode == "valid_length":
                    mask_offset = row_start
                else:
                    mask_offset = 0
                chunk_common["aux0"] = _offset_inline_reference(
                    common["aux0"],
                    tensors,
                    element_offset=mask_offset,
                    alignment=16,
                    location=f"task {task.name}.aux0",
                )
            if task.opcode in ("STAT", "FP32_SUM", "ARGMAX") and "dst" in common:
                chunk_common["dst"] = _offset_inline_reference(
                    common["dst"],
                    tensors,
                    element_offset=row_start,
                    alignment=16,
                    location=f"task {task.name}.dst",
                )
            chunk_fields = dict(fields)
            chunk_fields["rows"] = row_count
            chunk_fields["length"] = feature_count
            chunk_fields["valid_length"] = feature_count
            name = (
                f"{task.name}__rows_{row_start}_{row_count}"
                f"__features_{feature_start}_{feature_count}"
            )
            is_last = (
                row_start,
                row_count,
                feature_start,
                feature_count,
            ) == (
                row_ranges[-1][0],
                row_ranges[-1][1],
                feature_ranges[-1][0],
                feature_ranges[-1][1],
            )
            source_name = task.reads[0]
            destination_name = task.writes[0]
            source_dtype = tensors[source_name].dtype
            destination_dtype = tensors[destination_name].dtype
            base_read_offset = next(
                (
                    span_offset
                    for span_name, span_offset, _span_bytes in task.read_spans
                    if span_name == source_name
                ),
                0,
            )
            base_write_offset = next(
                (
                    span_offset
                    for span_name, span_offset, _span_bytes in task.write_spans
                    if span_name == destination_name
                ),
                0,
            )
            read_span = (
                source_name,
                base_read_offset +
                element_byte_offset(source_offset, source_dtype),
                logical_tensor_bytes(
                    (row_count, feature_count), source_dtype
                ),
            )
            if task.opcode in ("STAT", "FP32_SUM", "ARGMAX"):
                write_span = (
                    destination_name,
                    base_write_offset +
                    element_byte_offset(row_start, destination_dtype),
                    logical_tensor_bytes((row_count,), destination_dtype),
                )
            else:
                write_span = (
                    destination_name,
                    base_write_offset +
                    element_byte_offset(source_offset, destination_dtype),
                    logical_tensor_bytes(
                        (row_count, feature_count), destination_dtype
                    ),
                )
            result.append(
                VirtualTask(
                    name=name,
                    engine="complex",
                    opcode=task.opcode,
                    reads=task.reads,
                    writes=task.writes,
                    descriptor={
                        "common": chunk_common,
                        "complex": chunk_fields,
                    },
                    flags=task.flags if is_last else {},
                    extra_after=task.extra_after,
                    high_level_node=task.high_level_node,
                    read_spans=(read_span,),
                    write_spans=(write_span,),
                )
            )
    return result


def _matrix_b_batch_elements(
    k: int,
    n: int,
    target: TargetConfig,
) -> int:
    return (
        ((k + target.kt - 1) // target.kt)
        * ((n + target.nt - 1) // target.nt)
        * target.kt
        * target.nt
    )


def expand_inline_matrix_task(
    task: VirtualTask,
    tensors: Mapping[str, TensorInfo],
    target: TargetConfig,
) -> list[VirtualTask]:
    """Split Matrix M rows and BMM batches without changing packed-B layout."""

    # DIRECT_GEMM has its own 14-bit K field and panel strides derived from
    # M/N/K.  Its packed storage cannot use the scalar Matrix row splitter.
    if task.opcode == "DIRECT_GEMM":
        return [task]

    fields = dict(
        as_object(
            task.descriptor.get("matrix", {}),
            f"task {task.name}.matrix",
        )
    )
    m = parse_int(fields.get("m"), f"task {task.name}.m", 1)
    n = parse_int(fields.get("n"), f"task {task.name}.n", 1)
    k = parse_int(fields.get("k", 1), f"task {task.name}.k", 1)
    batch_count = parse_int(
        fields.get("batch_count", 1),
        f"task {task.name}.batch_count",
        1,
    )
    if n > 64 or k > 64:
        dimension = "N" if n > 64 else "K"
        value = n if n > 64 else k
        raise fail(
            f"task {task.name}.{dimension.lower()}",
            f"Matrix {dimension}={value} exceeds 64; the inline command has "
            "no packed-B stride field, so this axis cannot be split safely",
        )
    row_limit = (
        int(task.planning.get("pipeline_row_tile", 32))
        if task.planning.get("pipeline_consumer_engine") == "complex"
        else 64
    )
    if m <= row_limit and batch_count <= 64:
        return [task]
    common = dict(
        as_object(task.descriptor.get("common", {}), f"task {task.name}.common")
    )
    source = common.get("src0")
    weight = common.get("src1")
    destination = common.get("dst")
    if task.opcode != "GEMM_ZERO" and (source is None or weight is None):
        raise fail(f"task {task.name}", "Matrix source and weight are required")
    if destination is None:
        raise fail(f"task {task.name}.dst", "Matrix destination is required")

    if batch_count > 1 and m <= row_limit:
        batch_ranges = [
            (batch, min(64, batch_count - batch))
            for batch in range(0, batch_count, 64)
        ]
        row_ranges = [(0, m)]
    elif batch_count > 1:
        batch_ranges = [(batch, 1) for batch in range(batch_count)]
        row_ranges = [
            (row, min(row_limit, m - row))
            for row in range(0, m, row_limit)
        ]
    else:
        batch_ranges = [(0, 1)]
        row_ranges = [
            (row, min(row_limit, m - row))
            for row in range(0, m, row_limit)
        ]

    b_batch_elements = _matrix_b_batch_elements(k, n, target)
    result: list[VirtualTask] = []
    for batch_start, batch_chunk in batch_ranges:
        for row_start, row_count in row_ranges:
            chunk_common = dict(common)
            if source is not None:
                chunk_common["src0"] = _offset_inline_reference(
                    source,
                    tensors,
                    element_offset=batch_start * m * k + row_start * k,
                    alignment=64,
                    location=f"task {task.name}.src0",
                )
            if weight is not None:
                chunk_common["src1"] = _offset_inline_reference(
                    weight,
                    tensors,
                    element_offset=batch_start * b_batch_elements,
                    alignment=64,
                    location=f"task {task.name}.src1",
                )
            chunk_common["dst"] = _offset_inline_reference(
                destination,
                tensors,
                element_offset=batch_start * m * n + row_start * n,
                alignment=64,
                location=f"task {task.name}.dst",
            )
            chunk_fields = dict(fields)
            chunk_fields["m"] = row_count
            chunk_fields["batch_count"] = batch_chunk
            opcode = task.opcode
            if batch_count > 1 and batch_chunk == 1:
                opcode = "GEMM"
            name = (
                f"{task.name}__batch_{batch_start}_{batch_chunk}"
                f"__rows_{row_start}_{row_count}"
            )
            is_last = (
                batch_start,
                batch_chunk,
                row_start,
                row_count,
            ) == (
                batch_ranges[-1][0],
                batch_ranges[-1][1],
                row_ranges[-1][0],
                row_ranges[-1][1],
            )
            result.append(
                VirtualTask(
                    name=name,
                    engine="matrix",
                    opcode=opcode,
                    reads=task.reads,
                    writes=task.writes,
                    descriptor={
                        "common": chunk_common,
                        "matrix": chunk_fields,
                    },
                    flags=task.flags if is_last else {},
                    planning=dict(task.planning),
                    extra_after=task.extra_after,
                    read_spans=(
                        tuple(
                            (
                                task.reads[0],
                                element_byte_offset(
                                    batch * m * k + row_start * k,
                                    tensors[task.reads[0]].dtype,
                                ),
                                logical_tensor_bytes(
                                    (row_count, k),
                                    tensors[task.reads[0]].dtype,
                                ),
                            )
                            for batch in range(
                                batch_start,
                                batch_start + batch_chunk,
                            )
                        )
                        if source is not None and task.reads
                        else ()
                    ),
                    write_spans=tuple(
                        (
                            task.writes[0],
                            element_byte_offset(
                                batch * m * n + row_start * n,
                                tensors[task.writes[0]].dtype,
                            ),
                            logical_tensor_bytes(
                                (row_count, n),
                                tensors[task.writes[0]].dtype,
                            ),
                        )
                        for batch in range(
                            batch_start,
                            batch_start + batch_chunk,
                        )
                    ),
                    high_level_node=task.high_level_node,
                )
            )
    return result


def expand_inline_tasks(
    tasks: Sequence[VirtualTask],
    tensors: Mapping[str, TensorInfo],
    target: TargetConfig,
) -> list[VirtualTask]:
    result: list[VirtualTask] = []
    final_name: dict[str, str] = {}
    for task in tasks:
        rewritten = replace(
            task,
            extra_after=tuple(
                final_name.get(dependency, dependency)
                for dependency in task.extra_after
            ),
        )
        if rewritten.engine == "dma" and rewritten.opcode == "COPY_ND":
            emitted = expand_inline_dma_copy_nd(rewritten, tensors)
        elif rewritten.engine == "matrix":
            emitted = expand_inline_matrix_task(rewritten, tensors, target)
        elif rewritten.engine == "vector":
            emitted = expand_inline_vector_task(rewritten, tensors)
        elif rewritten.engine == "complex":
            emitted = expand_inline_complex_task(rewritten, tensors)
        else:
            emitted = [rewritten]
        result.extend(emitted)
        final_name[task.name] = emitted[-1].name
    return result


def validate_relocatable_global_references(
    tasks: Sequence[VirtualTask],
) -> None:
    """Require each DDR reference to carry a named selector and 24-bit offset."""

    def visit(value: Any, location: str) -> None:
        if isinstance(value, Mapping):
            if str(value.get("space", "")).lower() == "ddr":
                selector = value.get("base_select")
                if selector not in DDR_REGION_SELECTORS:
                    raise fail(
                        f"{location}.base_select",
                        "must be input, weight, work, output, or kv",
                    )
                offset = parse_int(
                    value.get("addr"),
                    f"{location}.addr",
                    0,
                    DDR_REGION_OFFSET_LIMIT - 1,
                )
                region_bytes = parse_int(
                    value.get("region_bytes", 0),
                    f"{location}.region_bytes",
                    0,
                    DDR_REGION_OFFSET_LIMIT,
                )
                if region_bytes > DDR_REGION_OFFSET_LIMIT - offset:
                    raise fail(
                        f"{location}.region_bytes",
                        "reference exceeds the selector's 24-bit offset "
                        "range",
                    )
            for name, nested in value.items():
                visit(nested, f"{location}.{name}")
        elif isinstance(value, (list, tuple)):
            for index, nested in enumerate(value):
                visit(nested, f"{location}[{index}]")

    for task in tasks:
        visit(task.descriptor, f"task {task.name}")


def build_low_ir(
    tensors: Mapping[str, TensorInfo],
    tasks: Sequence[VirtualTask],
    target: TargetConfig,
    *,
    tasks_are_inline: bool = False,
    include_tensor_table: bool = True,
    ordered_serial: bool = False,
) -> tuple[dict[str, Any], list[VirtualTask]]:
    inline_tasks = (
        list(tasks)
        if tasks_are_inline
        else expand_inline_tasks(tasks, tensors, target)
    )
    validate_relocatable_global_references(inline_tasks)
    if ordered_serial:
        if not all(task.flags.get("ordered", False) for task in inline_tasks):
            raise fail(
                "scheduler",
                "ordered serial mode requires every task to be ordered",
            )
        base_dependencies = {task.name: () for task in inline_tasks}
    else:
        base_dependencies = task_dependencies(inline_tasks, tensors)
        base_dependencies = remove_redundant_task_dependencies(
            inline_tasks, base_dependencies
        )
        inline_tasks = schedule_parallel_admission(
            inline_tasks, base_dependencies
        )
    base_task_by_name = {task.name: task for task in inline_tasks}
    cross_engine_edges = sum(
        base_task_by_name[dependency].engine != task.engine
        for task in inline_tasks
        for dependency in base_dependencies[task.name]
    )
    matrix_complex_edges = sum(
        base_task_by_name[dependency].engine == "matrix"
        and task.engine == "complex"
        for task in inline_tasks
        for dependency in base_dependencies[task.name]
    )
    dma_compute_edges = sum(
        base_task_by_name[dependency].engine == "dma"
        and task.engine in ("matrix", "vector", "complex")
        for task in inline_tasks
        for dependency in base_dependencies[task.name]
    )
    adjacent_cross_engine_pairs = sum(
        previous.name in base_dependencies[current.name]
        and previous.engine != current.engine
        for previous, current in zip(inline_tasks, inline_tasks[1:])
    )
    adjacent_independent_engine_pairs = sum(
        previous.name not in base_dependencies[current.name]
        and previous.engine != current.engine
        for previous, current in zip(inline_tasks, inline_tasks[1:])
    )
    dma_compute_overlap_candidates = sum(
        task.engine == "dma"
        and task.planning.get("runtime_load_chain") is True
        and int(task.planning.get("prefetch_first_compute_use", 0)) > 0
        for task in inline_tasks
    )
    runtime_load_count = sum(
        task.planning.get("runtime_load_chain") is True
        for task in inline_tasks
    )
    constant_prefetch_blocks = sum(
        "constant_name" in task.planning
        for task in inline_tasks
    )
    expanded, dependencies = expand_dependency_joins(
        inline_tasks, base_dependencies
    )
    used_as_dependency = {
        dependency
        for values in dependencies.values()
        for dependency in values
    }
    remaining_event_producers = [0] * (len(expanded) + 1)
    for index in range(len(expanded) - 1, -1, -1):
        remaining_event_producers[index] = (
            remaining_event_producers[index + 1]
            + (1 if expanded[index].name in used_as_dependency else 0)
        )
    task_index = {
        task.name: index for index, task in enumerate(expanded)
    }
    last_consumer: dict[str, int] = {
        name: max(
            index
            for index, task in enumerate(expanded)
            if name in dependencies[task.name]
        )
        for name in used_as_dependency
    }
    event_by_task: dict[str, dict[str, int]] = {}
    rearm_before: dict[int, list[int]] = {}
    active_events: list[tuple[int, int]] = []
    reusable_events: list[int] = []
    rearmed_events: list[int] = []
    next_unused_event = 0
    for index, task in enumerate(expanded):
        still_active: list[tuple[int, int]] = []
        for end_index, event_id in active_events:
            if end_index < index:
                reusable_events.append(event_id)
            else:
                still_active.append((end_index, event_id))
        active_events = still_active
        reusable_events.sort()
        if task.name not in used_as_dependency:
            continue
        if next_unused_event <= npu_assembler.MAX_EVENT_ID:
            event_id = next_unused_event
            next_unused_event += 1
        else:
            if not rearmed_events and reusable_events:
                group_size = min(
                    CMD_FIFO_MAX_BURST_COMMANDS,
                    len(reusable_events),
                    remaining_event_producers[index],
                )
                rearm_before[index] = reusable_events[:group_size]
                rearmed_events.extend(reusable_events[:group_size])
                del reusable_events[:group_size]
            if not rearmed_events:
                raise fail(
                    "scheduler",
                    "more than 255 dependency events are live at the same time",
                )
            event_id = rearmed_events.pop(0)
        event_by_task[task.name] = event_object(event_id)
        active_events.append((last_consumer[task.name], event_id))

    scheduled: list[VirtualTask] = []
    scheduled_dependencies: dict[str, tuple[str, ...]] = {}
    forced_signal: dict[str, dict[str, int]] = {}
    used_names = set(task_index)
    rearm_index = 0
    for index, task in enumerate(expanded):
        for event_id in rearm_before.get(index, []):
            while True:
                rearm_name = f"__event_rearm_{rearm_index}"
                rearm_index += 1
                if rearm_name not in used_names:
                    break
            used_names.add(rearm_name)
            rearm_task = VirtualTask(
                name=rearm_name,
                engine="control",
                opcode="EVENT_REARM",
                reads=(),
                writes=(),
                descriptor={"control": {}},
                high_level_node="__scheduler",
            )
            scheduled.append(rearm_task)
            scheduled_dependencies[rearm_name] = ()
            forced_signal[rearm_name] = event_object(event_id)
        scheduled.append(task)
        scheduled_dependencies[task.name] = dependencies[task.name]

    low_tensors: dict[str, Any] = {}
    if include_tensor_table:
        for tensor in tensors.values():
            if tensor.l1_addr is None:
                continue
            low_tensors[tensor.name] = {
                "addr": tensor.l1_addr,
                "space": "l1",
                "dtype": tensor.dtype,
                "region_bytes": tensor.storage_bytes,
            }

    operations: list[dict[str, Any]] = []
    command_id_capacity = npu_assembler.MAX_COMMAND_ID + 1
    command_id_reuse = len(scheduled) > command_id_capacity
    for command_index, task in enumerate(scheduled):
        command_id = command_index % command_id_capacity
        waits = [
            event_by_task[name]
            for name in scheduled_dependencies[task.name]
        ]
        signal: dict[str, int] | str = forced_signal.get(
            task.name, event_by_task.get(task.name, "none")
        )
        fields = dict(task.descriptor)
        if task.engine == "control" and task.opcode == "EVENT_JOIN":
            if len(waits) != 2 or isinstance(signal, str):
                raise fail("scheduler", "EVENT_JOIN fields are incomplete")
            fields = {
                "control": {
                    "join_mode": 0,
                }
            }
        operation: dict[str, Any] = {
            "name": task.name,
            "command_id": command_id,
            "engine": task.engine,
            "opcode": task.opcode,
            "wait_events": waits,
            "signal_event": signal,
            "user_tag": command_id,
            "fields": fields,
        }
        if task.flags:
            operation["flags"] = task.flags
        if task.planning:
            operation["planning"] = dict(task.planning)
        operations.append(operation)

    low_ir = {
        "schema_version": 1,
        "target": {
            "name": "single-core",
            "command_format": npu_assembler.COMMAND_FORMAT,
            "axi_addr_bits": target.axi_addr_bits,
            "relocatable_gaddr": True,
            "l1_base": target.l1_base,
            "l1_bytes": target.l1_bytes,
            "l1_banks": target.l1_banks,
            "l1_bank_statistics": l1_bank_statistics(target),
            "ddr_bytes": target.ddr_bytes,
            "mt": target.mt,
            "kt": target.kt,
            "nt": target.nt,
            "base_mul_rows": target.base_mul_rows,
            "base_mul_cols": target.base_mul_cols,
            "arithmetic_group_rows": target.arithmetic_group_rows,
            "arithmetic_group_columns": (
                target.arithmetic_group_columns
            ),
            "arithmetic_group_count": target.arithmetic_group_count,
            "outer_pe_count": target.outer_pe_count,
            "outer_base_multiplier_count": (
                target.outer_base_multiplier_count
            ),
            "task_entries": target.task_entries,
            "compiler_managed_command_id_reuse": command_id_reuse,
            "instruction_schedule": {
                "policy": (
                    "ordered_serial"
                    if ordered_serial
                    else "dependency_ready_engine_interleave"
                ),
                "cross_engine_dependency_edges": cross_engine_edges,
                "matrix_complex_dependency_edges": matrix_complex_edges,
                "dma_compute_dependency_edges": dma_compute_edges,
                "adjacent_cross_engine_pairs": adjacent_cross_engine_pairs,
                "adjacent_independent_engine_pairs": (
                    adjacent_independent_engine_pairs
                ),
                "dma_compute_overlap_candidates": (
                    dma_compute_overlap_candidates
                ),
                "runtime_load_count": runtime_load_count,
                "constant_prefetch_blocks": constant_prefetch_blocks,
            },
        },
        "tensors": low_tensors,
        "operations": operations,
    }
    return low_ir, scheduled


def sha256_bytes(content: bytes) -> str:
    return model_artifacts.sha256_bytes(content)


def canonical_json(value: Any) -> bytes:
    return model_artifacts.canonical_json(value)


def runtime_metadata(
    model_name: str,
    tensors: Mapping[str, TensorInfo],
    outputs: Sequence[str],
    tasks: Sequence[VirtualTask],
    assembled: Sequence[npu_assembler.CompiledOperation],
    target: TargetConfig,
    arena: ConstantArena,
    constant_image: bytes,
    memory_schedule: Mapping[str, Any] | None = None,
    direct_plans: Mapping[str, DirectGemmPlan] | None = None,
) -> dict[str, Any]:
    l1_base, ddr_base = constant_block_bases(tensors, arena)
    streaming = memory_schedule is not None
    if streaming:
        l1_allocation_end = (
            int(memory_schedule["l1_base"])
            + int(memory_schedule["peak_l1_bytes"])
        )
    else:
        l1_allocation_end = max(
            (
                int(tensor.l1_addr) + int(tensor.allocation_bytes)
                for tensor in tensors.values()
                if tensor.l1_addr is not None
            ),
            default=target.l1_base,
        )
    command_by_name = {
        operation.name: operation.command_id for operation in assembled
    }
    inputs = [
        tensor
        for tensor in tensors.values()
        if tensor.kind == "input"
    ]
    bindings = lambda values: [
        {
            "name": tensor.name,
            "base_select": DDR_REGION_SELECTORS[tensor.ddr_region],
            "region_offset": tensor.ddr_offset,
            "l1_addr": 0 if streaming else tensor.l1_addr,
            "shape": list(tensor.shape),
            "dtype": tensor.dtype,
            "bytes": tensor.storage_bytes,
        }
        for tensor in values
    ]
    command_batch_limit = min(
        target.task_entries, CMD_FIFO_MAX_BURST_COMMANDS
    )
    batches: list[list[int]] = []
    current_batch: list[int] = []
    current_batch_is_rearm: bool | None = None

    def finish_batch() -> None:
        nonlocal current_batch_is_rearm
        if current_batch:
            batches.append(list(current_batch))
            current_batch.clear()
        current_batch_is_rearm = None

    for operation in assembled:
        is_rearm = (
            operation.engine == "control"
            and operation.opcode
            == npu_assembler.OPCODES["control"]["EVENT_REARM"]
        )
        if (
            current_batch
            and current_batch_is_rearm is not None
            and is_rearm != current_batch_is_rearm
        ):
            finish_batch()
        if not current_batch:
            current_batch_is_rearm = is_rearm
        current_batch.append(operation.command_id)
        if len(current_batch) == command_batch_limit:
            finish_batch()
    finish_batch()
    batch_contains_rearm: list[bool] = []
    operation_offset = 0
    for batch in batches:
        batch_operations = assembled[
            operation_offset : operation_offset + len(batch)
        ]
        batch_contains_rearm.append(
            any(
                operation.engine == "control"
                and operation.opcode
                == npu_assembler.OPCODES["control"]["EVENT_REARM"]
                for operation in batch_operations
            )
        )
        operation_offset += len(batch)
    if operation_offset != len(assembled):
        raise fail("runtime", "command batches do not cover the program")

    batch_execution: list[dict[str, Any]] = []
    for index, batch in enumerate(batches):
        contains_rearm = batch_contains_rearm[index]
        batch_execution.append(
            {
                "command_ids": batch,
                "host_sync_before": (
                    index != 0
                    and (
                        contains_rearm
                        or batch_contains_rearm[index - 1]
                    )
                ),
                "host_sync_after": (
                    index == len(batches) - 1
                    or contains_rearm
                    or batch_contains_rearm[index + 1]
                ),
                "contains_event_rearm": contains_rearm,
            }
        )
    result = {
        "runtime_version": 2,
        "model_name": model_name,
        "command_format": npu_assembler.COMMAND_FORMAT,
        "command_bits": 128,
        "command_count": len(assembled),
        "command_id_capacity": npu_assembler.MAX_COMMAND_ID + 1,
        "command_ids_reused_after_host_ack": (
            len(assembled) > npu_assembler.MAX_COMMAND_ID + 1
        ),
        "external_descriptor_bytes": 0,
        "constant_base_select": DDR_REGION_SELECTORS["weight"],
        "constant_region_offset": ddr_base,
        "constant_base_l1": (
            align_up(target.l1_base, 256) if streaming else l1_base
        ),
        "constant_bytes": len(constant_image),
        "constant_sha256": sha256_bytes(constant_image),
        "l1_base": target.l1_base,
        "l1_bytes": target.l1_bytes,
        "l1_banks": target.l1_banks,
        "l1_bank_statistics": l1_bank_statistics(target),
        "ddr_bytes": target.ddr_bytes,
        "l1_allocation_end": l1_allocation_end,
        "l1_headroom_bytes": target.l1_bytes - l1_allocation_end,
        "task_entries": target.task_entries,
        "mt": target.mt,
        "kt": target.kt,
        "nt": target.nt,
        "base_mul_rows": target.base_mul_rows,
        "base_mul_cols": target.base_mul_cols,
        "arithmetic_group_rows": target.arithmetic_group_rows,
        "arithmetic_group_columns": target.arithmetic_group_columns,
        "arithmetic_group_count": target.arithmetic_group_count,
        "outer_pe_count": target.outer_pe_count,
        "outer_base_multiplier_count": target.outer_base_multiplier_count,
        "command_fifo_max_burst_commands": CMD_FIFO_MAX_BURST_COMMANDS,
        "batches": batches,
        "batch_execution": batch_execution,
        "inputs": bindings(inputs),
        "outputs": bindings([tensors[name] for name in outputs]),
        "operations": [
            {
                "name": task.name,
                "command_id": command_by_name[task.name],
                "high_level_node": task.high_level_node,
                "engine": task.engine,
                "opcode": task.opcode,
                **(
                    {"planning": task.planning}
                    if task.planning
                    else {}
                ),
            }
            for task in tasks
        ],
        "memory_plan": [
            {
                "name": tensor.name,
                "kind": tensor.kind,
                "shape": list(tensor.shape),
                "dtype": tensor.dtype,
                "layout": tensor.layout,
                "bytes": tensor.storage_bytes,
                "allocation_bytes": tensor.allocation_bytes,
                "l1_addr": None if streaming else tensor.l1_addr,
                "base_select": (
                    None
                    if tensor.ddr_region is None
                    else DDR_REGION_SELECTORS[tensor.ddr_region]
                ),
                "ddr_region": tensor.ddr_region,
                "region_offset": tensor.ddr_offset,
                "alias_of": tensor.alias_of,
                "storage_id": tensor.storage_id,
                "reused_from": tensor.reused_from,
            }
            for tensor in tensors.values()
            if tensor.l1_addr is not None
        ],
    }
    direct_rows: list[dict[str, Any]] = []
    for plan in (direct_plans or {}).values():
        if plan.compact_c:
            continue
        source = tensors[plan.source_name]
        destination = tensors[plan.destination_name]
        packed_a = tensors[plan.packed_a_name]
        packed_c = tensors[plan.packed_c_name]
        if (
            source.ddr_region is None
            or source.ddr_offset is None
            or destination.ddr_region is None
            or destination.ddr_offset is None
            or packed_a.ddr_region is None
            or packed_a.ddr_offset is None
            or packed_c.ddr_region is None
            or packed_c.ddr_offset is None
        ):
            raise fail("runtime", f"Direct plan {plan.operator_name} has no DDR storage")
        direct_rows.append(
            {
                "operator_name": plan.operator_name,
                "m": plan.m,
                "n": plan.n,
                "k": plan.k,
                "dtype": plan.dtype,
                "weight_dtype": plan.weight_dtype,
                "b_int4": plan.dtype == "int8" and plan.weight_dtype == "int4",
                "output_dtype": destination.dtype,
                "compact_a": plan.compact_a,
                "source_base_select": DDR_REGION_SELECTORS[source.ddr_region],
                "source_region_offset": source.ddr_offset,
                "source_bytes": source.storage_bytes,
                "destination_base_select": DDR_REGION_SELECTORS[destination.ddr_region],
                "destination_region_offset": destination.ddr_offset,
                "destination_bytes": destination.storage_bytes,
                "packed_a_base_select": DDR_REGION_SELECTORS[packed_a.ddr_region],
                "packed_a_region_offset": packed_a.ddr_offset,
                "packed_a_bytes": packed_a.storage_bytes,
                "packed_c_base_select": DDR_REGION_SELECTORS[packed_c.ddr_region],
                "packed_c_region_offset": packed_c.ddr_offset,
                "packed_c_bytes": packed_c.storage_bytes,
            }
        )
    result["direct_panels"] = direct_rows
    if memory_schedule is not None:
        result["memory_schedule"] = dict(memory_schedule)
    return result


def _compile_model_document_mode(
    document: Mapping[str, Any],
    target: TargetConfig,
    *,
    source_name: str,
    streaming: bool,
) -> CompilationResult:
    model_name, tensors, operators, outputs = parse_model_document(document)
    # Host-visible Direct panels require static L1 placement.  If the first
    # compilation attempt overflows L1, the finite-L1 retry keeps the same
    # mathematical GEMM but selects the Scalar block schedule instead.
    selected_direct = (
        {} if streaming else direct_gemm_plans(tensors, operators, target)
    )
    direct_operator_names = set(selected_direct)
    direct_only_l1_names = {
        plan.source_name
        for plan in selected_direct.values()
        if all(
            consumer in direct_operator_names
            for consumer in tensors[plan.source_name].consumers
        )
    }
    direct_only_l1_names.update(
        plan.destination_name
        for plan in selected_direct.values()
        if not plan.compact_c
    )
    direct_only_l1_names.update(
        plan.matrix_destination_name
        for plan in selected_direct.values()
        if not plan.compact_c or plan.post_op_names
    )
    direct_post_names = {
        name
        for plan in selected_direct.values()
        for name in plan.post_op_names
    }
    compact_direct_post_names = {
        name
        for plan in selected_direct.values()
        if plan.compact_c
        for name in plan.post_op_names
    }
    direct_only_l1_names.update(
        output
        for operator in operators
        if operator.name in direct_post_names
        and operator.name not in compact_direct_post_names
        for output in operator.outputs
    )
    arena, requant_by_shift = prepare_constant_arena(
        tensors, operators, target, selected_direct
    )
    allocator, ddr_allocators, constant_image = allocate_model_storage(
        tensors,
        operators,
        outputs,
        target,
        arena,
        streaming=streaming,
        l1_excluded_names=direct_only_l1_names,
    )
    allocate_direct_panel_tensors(
        tensors, allocator, ddr_allocators, selected_direct
    )
    tasks = lower_model_tasks(
        tensors,
        operators,
        outputs,
        allocator,
        target,
        arena,
        constant_image,
        requant_by_shift,
        include_runtime_transfers=not streaming,
        direct_plans=selected_direct,
    )
    tasks = annotate_cross_engine_pipelines(tasks, tensors)
    if not streaming and any(
        task.planning.get("block_method") == "block_outer_product"
        for task in tasks
    ):
        raise L1CapacityError(
            "blocked Matrix operators use working-set L1 scheduling"
        )
    memory_schedule: Mapping[str, Any] | None = None
    if streaming:
        allocate_streaming_backings(tensors, ddr_allocators)
        inline_tasks = expand_inline_tasks(tasks, tensors, target)
        inline_tasks = forward_resident_matrix_consumers(
            inline_tasks, tensors, outputs
        )
        try:
            schedule = l1_memory_scheduler.schedule_finite_l1(
                inline_tasks,
                tensors,
                target,
                outputs,
            )
        except l1_memory_scheduler.L1MemoryScheduleError as error:
            raise L1CapacityError(f"L1 allocation: {error}") from error
        tasks = list(schedule.tasks)
        memory_schedule = schedule.metadata
        low_ir, expanded_tasks = build_low_ir(
            tensors,
            tasks,
            target,
            tasks_are_inline=True,
            include_tensor_table=False,
            ordered_serial=(
                schedule.metadata["execution_order"]
                == "ordered_instructions"
            ),
        )
    else:
        low_ir, expanded_tasks = build_low_ir(tensors, tasks, target)
    assembled, command_image = npu_assembler.compile_document(low_ir)
    runtime = runtime_metadata(
        model_name,
        tensors,
        outputs,
        expanded_tasks,
        assembled,
        target,
        arena,
        constant_image,
        memory_schedule,
        selected_direct,
    )
    runtime["instruction_schedule"] = dict(
        low_ir["target"]["instruction_schedule"]
    )
    runtime["axi_addr_bits"] = target.axi_addr_bits
    runtime["ddr_region_capacity_bytes"] = target.ddr_bytes
    runtime["ddr_regions"] = {
        name: {
            "selector": selector,
            "bytes": ddr_allocators[name].cursor,
        }
        for name, selector in DDR_REGION_SELECTORS.items()
    }
    runtime["command_bytes"] = len(command_image)
    runtime["command_sha256"] = sha256_bytes(command_image)
    return CompilationResult(
        source_name=source_name,
        model_name=model_name,
        tensors=tensors,
        operators=operators,
        tasks=expanded_tasks,
        low_ir=low_ir,
        assembled_operations=assembled,
        command_image=command_image,
        constant_image=constant_image,
        runtime=runtime,
    )


def compile_model_document(
    document: Mapping[str, Any],
    target: TargetConfig,
    *,
    source_name: str = "model.json",
) -> CompilationResult:
    validate_target(target)
    try:
        return _compile_model_document_mode(
            document,
            target,
            source_name=source_name,
            streaming=False,
        )
    except L1CapacityError:
        return _compile_model_document_mode(
            document,
            target,
            source_name=source_name,
            streaming=True,
        )


def c_identifier(value: str) -> str:
    return model_artifacts.c_identifier(value)


def c_string(value: str) -> str:
    return model_artifacts.c_string(value)


def c_byte_array(content: bytes, name: str) -> str:
    return model_artifacts.c_byte_array(content, name)


def build_model_c_header(
    stem: str,
    result: CompilationResult,
) -> bytes:
    return model_artifacts.build_model_c_header(
        stem, result, max_rank=MAX_RANK
    )


def build_model_manifest(
    source_path: Path,
    result: CompilationResult,
    file_contents: Mapping[str, bytes],
) -> bytes:
    return model_artifacts.build_model_manifest(
        source_path, result, file_contents
    )


def output_artifacts(
    input_path: Path,
    target: TargetConfig,
    emit_raw: bool,
    cli_options: argparse.Namespace | None = None,
) -> tuple[dict[str, bytes], CompilationResult]:
    requested_format = (
        "auto"
        if cli_options is None
        else str(cli_options.input_format)
    )
    model_format = detect_format(input_path, requested_format)
    document_holder: dict[str, Mapping[str, Any]] = {}

    if model_format == "json":
        loader = load_json_document
    else:
        if cli_options is None:
            raise ModelCompileError(
                "framework model import requires frontend options"
            )
        frontend_options = options_from_namespace(cli_options)

        def loader(path: Path) -> Mapping[str, Any]:
            document = load_framework_document(path, frontend_options)
            document_holder["document"] = document
            return document

    def compile_with_source_metadata(
        document: Mapping[str, Any],
        configuration: TargetConfig,
        *,
        source_name: str,
    ) -> CompilationResult:
        result = compile_model_document(
            document, configuration, source_name=source_name
        )
        frontend = document.get("frontend")
        if isinstance(frontend, dict):
            result.runtime["frontend"] = dict(frontend)
        return result

    files, result = model_artifacts.output_artifacts(
        input_path,
        target,
        emit_raw,
        load_document=loader,
        compile_document=compile_with_source_metadata,
        max_rank=MAX_RANK,
    )
    if emit_raw and "document" in document_holder:
        files.pop(f"{input_path.stem}.manifest.json")
        files[f"{input_path.stem}.model.json"] = canonical_json(
            document_holder["document"]
        )
        files[f"{input_path.stem}.manifest.json"] = build_model_manifest(
            input_path, result, files
        )
    return files, result


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    return model_artifacts.unique_object(
        pairs, error_type=ModelCompileError
    )


def load_json_document(path: Path) -> Mapping[str, Any]:
    return model_artifacts.load_json_document(
        path, error_type=ModelCompileError
    )


def parse_cli_int(value: str) -> int:
    return model_artifacts.parse_cli_int(value)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return model_artifacts.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    return model_artifacts.run_cli(
        argv,
        target_type=TargetConfig,
        output_artifacts_fn=output_artifacts,
        error_type=ModelCompileError,
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        ModelCompileError,
        FrontendError,
        npu_assembler.CompileError,
        conv_lowering.ConvLoweringError,
        OSError,
    ) as error:
        raise SystemExit(f"NPU model compiler failed: {error}") from error
