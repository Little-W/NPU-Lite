#!/usr/bin/env python3
"""Schedule system-memory transfers for models that do not fit in L1.

The high-level compiler first lowers operators with logical L1 addresses.  This
module gives lowered staging tensors a lifetime-based physical L1 allocation,
so an output-block group keeps its A, B, and C blocks resident across all of
the group's compute tasks.  Existing staging DMA work is rewritten directly
between the tensor's relocatable system-memory region and that resident L1
allocation.  Non-staging operands use a small task-local scratch area.

Keeping this pass independent from ``npu_model_compiler`` avoids another large
section in that module.  The pass uses the public attributes of TensorInfo,
VirtualTask, and TargetConfig, and receives the task class from its input.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import l1_bank_allocator
from memory_access_hazards import subtract_access_interval


DTYPE_BITS = {"int4": 4, "int8": 8, "int16": 16, "int32": 32}
REFERENCE_KEYS = ("src0", "src1", "src2", "dst", "aux0", "aux1")


class L1MemoryScheduleError(ValueError):
    """The finite-L1 transfer schedule cannot be represented."""


@dataclass(frozen=True)
class LogicalSegment:
    tensor_name: str
    byte_offset: int
    byte_count: int
    dtype: str
    layout: str


@dataclass
class SegmentUse:
    segment: LogicalSegment
    read: bool = False
    write: bool = False
    l1_addr: int = 0


@dataclass(frozen=True)
class MemoryScheduleResult:
    tasks: tuple[Any, ...]
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class ResidentAllocation:
    segment: LogicalSegment
    l1_addr: int
    first_task: int
    last_task: int


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def _element_count_for_bytes(byte_count: int, dtype: str) -> int:
    bits = DTYPE_BITS[dtype]
    numerator = byte_count * 8
    if numerator % bits:
        raise L1MemoryScheduleError(
            f"{dtype} transfer size {byte_count} bytes is not element aligned"
        )
    return numerator // bits


def _positive_descriptor_integer(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def _task_reference_element_count(task: Any, key: str) -> int | None:
    """Return the inline instruction's contiguous element count when known."""

    descriptor = task.descriptor
    if task.engine == "dma" and task.opcode == "COPY_1D":
        if key not in ("src0", "dst"):
            return None
        fields = descriptor.get("dma", {})
        if not isinstance(fields, Mapping):
            return None
        rank = _positive_descriptor_integer(fields.get("rank", 1))
        shape = fields.get("shape")
        if (
            rank != 1
            or not isinstance(shape, Sequence)
            or isinstance(shape, (str, bytes))
            or len(shape) != 1
        ):
            return None
        return _positive_descriptor_integer(shape[0])

    if task.engine == "vector":
        fields = descriptor.get("vector", {})
        if not isinstance(fields, Mapping):
            return None
        rows = _positive_descriptor_integer(fields.get("rows"))
        length = _positive_descriptor_integer(fields.get("length"))
        if rows is None or length is None:
            return None
        if key == "dst":
            broadcast = "none"
        elif key == "aux0" and task.opcode == "SELECT":
            broadcast = "none"
        elif key in ("src0", "src1", "src2"):
            broadcast = str(
                fields.get(f"broadcast{key[-1]}", "none")
            ).lower()
        else:
            return None
        if broadcast == "none":
            return rows * length
        if broadcast == "scalar":
            return 1
        if broadcast == "row":
            return rows
        if broadcast == "feature":
            return length
        return None

    if task.engine == "complex":
        fields = descriptor.get("complex", {})
        if not isinstance(fields, Mapping):
            return None
        rows = _positive_descriptor_integer(fields.get("rows"))
        length = _positive_descriptor_integer(fields.get("length"))
        if rows is None or length is None:
            return None
        if task.opcode in ("ACT", "NORM", "SOFTMAX") and key in ("src0", "dst"):
            return rows * length
        if (
            task.opcode == "ADD_RESCALE"
            and key in ("src0", "src1", "dst")
        ):
            return rows * length
    return None


def _task_dma_reference_byte_count(task: Any, key: str) -> int | None:
    if task.engine != "dma" or key not in ("src0", "dst", "aux0"):
        return None
    fields = task.descriptor.get("dma", {})
    if not isinstance(fields, Mapping):
        return None
    if task.opcode in ("GATHER_ND", "SCATTER_ND"):
        count = _positive_descriptor_integer(fields.get("block_count"))
        block_bytes = _positive_descriptor_integer(fields.get("block_bytes"))
        if count is None or block_bytes is None:
            return None
        if key == "aux0":
            return count * 4
        if key == ("dst" if task.opcode == "GATHER_ND" else "src0"):
            return count * block_bytes
        # The global indexed side does not form one contiguous segment.
        return None
    if task.opcode in ("PACK", "SPLIT"):
        count = _positive_descriptor_integer(fields.get("segment_count"))
        segment_bytes = _positive_descriptor_integer(
            fields.get("segment_bytes")
        )
        stride = _positive_descriptor_integer(fields.get("segment_stride"))
        if count is None or segment_bytes is None or stride is None:
            return None
        contiguous = count * segment_bytes
        spaced = (count - 1) * stride + segment_bytes
        if task.opcode == "PACK":
            return spaced if key == "src0" else contiguous
        return contiguous if key == "src0" else spaced
    return None


def _task_reference_byte_count(
    task: Any,
    key: str,
    dtype: str,
) -> int | None:
    dma_bytes = _task_dma_reference_byte_count(task, key)
    if dma_bytes is not None:
        return dma_bytes
    if task.engine == "dma":
        common = task.descriptor.get("common", {})
        reference = common.get(key) if isinstance(common, Mapping) else None
        if isinstance(reference, Mapping):
            dtype = str(reference.get("dtype", dtype)).lower()
    if task.engine == "vector" and dtype == "int4":
        fields = task.descriptor.get("vector", {})
        if not isinstance(fields, Mapping):
            return None
        rows = _positive_descriptor_integer(fields.get("rows"))
        length = _positive_descriptor_integer(fields.get("length"))
        if rows is None or length is None:
            return None
        if key == "dst" or (key == "aux0" and task.opcode == "SELECT"):
            broadcast = "none"
        elif key in ("src0", "src1", "src2"):
            broadcast = str(fields.get(f"broadcast{key[-1]}", "none")).lower()
        else:
            return None
        if broadcast == "none":
            return rows * ((length + 1) // 2)
        if broadcast == "scalar":
            return 1
        if broadcast == "row":
            return rows
        if broadcast == "feature":
            return (length + 1) // 2
        return None
    elements = _task_reference_element_count(task, key)
    if elements is None:
        return None
    bits = DTYPE_BITS.get(dtype)
    if bits is None:
        return None
    if task.engine == "complex" and task.opcode in ("NORM", "SOFTMAX"):
        # A row chunk produces only its own output span. Spilling the whole
        # tensor would overwrite other chunks with uninitialized scratch data.
        fields = task.descriptor.get("complex", {})
        row_bytes = (int(fields["length"]) * bits + 7) // 8
        if (int(fields["rows"]) > 1 and
                int(fields.get(f"{key}_row_stride_bytes", row_bytes)) != row_bytes):
            return None
    total_bits = elements * bits
    return (total_bits + 7) // 8


def _reference_tensor(
    value: Any,
    tensors: Mapping[str, Any],
    *,
    location: str,
) -> tuple[Any, int]:
    if isinstance(value, str):
        tensor = tensors.get(value)
        if tensor is None:
            raise L1MemoryScheduleError(
                f"{location}: unknown tensor {value!r}"
            )
        return tensor, 0
    if not isinstance(value, Mapping):
        raise L1MemoryScheduleError(
            f"{location}: tensor reference must be a name or object"
        )
    if str(value.get("space", "l1")).lower() != "l1":
        raise L1MemoryScheduleError(
            f"{location}: lowered engine operands must use logical L1"
        )
    address = int(value.get("addr", -1))
    candidates: list[tuple[int, str, Any]] = []
    for name, tensor in tensors.items():
        base = tensor.l1_addr
        size = int(tensor.storage_bytes)
        if base is None or size <= 0:
            continue
        if int(base) <= address < int(base) + size:
            candidates.append((size, name, tensor))
    if not candidates:
        raise L1MemoryScheduleError(
            f"{location}: logical address 0x{address:x} has no tensor"
        )
    _size, _name, tensor = min(candidates)
    return tensor, address - int(tensor.l1_addr)


def _task_segment_uses(
    task: Any,
    tensors: Mapping[str, Any],
) -> tuple[dict[str, SegmentUse], dict[str, LogicalSegment]]:
    descriptor = task.descriptor
    common = descriptor.get("common", {})
    if not isinstance(common, Mapping):
        raise L1MemoryScheduleError(
            f"task {task.name}: common fields must be an object"
        )
    key_segments: dict[str, LogicalSegment] = {}
    uses: dict[LogicalSegment, SegmentUse] = {}
    for key in REFERENCE_KEYS:
        if key not in common:
            continue
        if task.engine == "dma" and (
            (task.opcode == "GATHER_ND" and key == "src0")
            or (task.opcode == "SCATTER_ND" and key == "dst")
        ):
            # Indexed DMA keeps its sparse global-memory side in DDR.
            continue
        tensor, reference_offset = _reference_tensor(
            common[key],
            tensors,
            location=f"task {task.name}.{key}",
        )
        byte_count = _task_reference_byte_count(
            task, key, tensor.dtype
        )
        if byte_count is None:
            byte_offset = 0
            byte_count = int(tensor.storage_bytes)
        else:
            byte_offset = reference_offset
        if byte_offset < 0 or byte_count <= 0:
            raise L1MemoryScheduleError(
                f"task {task.name}.{key}: invalid tensor segment"
            )
        if byte_offset + byte_count > int(tensor.storage_bytes):
            raise L1MemoryScheduleError(
                f"task {task.name}.{key}: bytes 0x{byte_offset:x}.."
                f"0x{byte_offset + byte_count:x} exceed tensor "
                f"{tensor.name!r} size 0x{int(tensor.storage_bytes):x}"
            )
        segment = LogicalSegment(
            tensor_name=tensor.name,
            byte_offset=byte_offset,
            byte_count=byte_count,
            dtype=tensor.dtype,
            layout=tensor.layout,
        )
        key_segments[key] = segment
        use = uses.setdefault(segment, SegmentUse(segment))
        if key == "dst":
            use.write = True
            if tensor.name in task.reads:
                use.read = True
        else:
            use.read = True
    return {
        f"{item.tensor_name}:{item.byte_offset}:{item.byte_count}": use
        for item, use in uses.items()
    }, key_segments


def _allocate_task_segments(
    task: Any,
    uses: Mapping[str, SegmentUse],
    key_segments: Mapping[str, LogicalSegment],
    *,
    l1_base: int,
    l1_limit: int,
    stable_matrix_accumulator: bool = True,
) -> tuple[int, dict[LogicalSegment, SegmentUse]]:
    cursor = _align_up(l1_base, 256)
    by_segment: dict[LogicalSegment, SegmentUse] = {}
    pending = [
        SegmentUse(
            segment=use.segment,
            read=use.read,
            write=use.write,
        )
        for use in uses.values()
    ]
    if (
        stable_matrix_accumulator
        and task.engine == "matrix"
        and task.opcode
        in ("GEMM_ZERO_LOCAL", "GEMM_ACCUM_HOLD", "GEMM_ACCUM")
        and "dst" in key_segments
    ):
        accumulator = key_segments["dst"]
        accumulator_use = next(
            use for use in pending if use.segment == accumulator
        )
        alignment = (
            256 if accumulator.layout == "matrix_b" else 64
        )
        accumulator_use.l1_addr = _align_up(cursor, alignment)
        cursor = (
            accumulator_use.l1_addr + accumulator.byte_count
        )
        if cursor > l1_limit:
            required = cursor - _align_up(l1_base, 256)
            available = l1_limit - _align_up(l1_base, 256)
            raise L1MemoryScheduleError(
                f"L1 task allocation for {task.name!r} needs at least "
                f"0x{required:x} bytes; 0x{max(0, available):x} bytes "
                "are available"
            )
        by_segment[accumulator] = accumulator_use
        pending.remove(accumulator_use)
    if (
        task.engine == "complex"
        and task.opcode == "NORM"
        and str(task.descriptor["complex"].get("function", "layernorm")).lower()
        == "layernorm"
        and "src1" in key_segments
        and "src2" in key_segments
    ):
        gamma = key_segments["src1"]
        beta = key_segments["src2"]
        gamma_use = next(
            use for use in pending if use.segment == gamma
        )
        beta_use = next(
            use for use in pending if use.segment == beta
        )
        gamma_use.l1_addr = _align_up(cursor, 64)
        beta_use.l1_addr = _align_up(
            gamma_use.l1_addr + gamma.byte_count, 64
        )
        cursor = beta_use.l1_addr + beta.byte_count
        if cursor > l1_limit:
            required = cursor - _align_up(l1_base, 256)
            available = l1_limit - _align_up(l1_base, 256)
            raise L1MemoryScheduleError(
                f"L1 task allocation for {task.name!r} needs at least "
                f"0x{required:x} bytes; 0x{max(0, available):x} bytes "
                "are available"
            )
        by_segment[gamma] = gamma_use
        by_segment[beta] = beta_use
        pending.remove(gamma_use)
        pending.remove(beta_use)

    for use in sorted(
        pending,
        key=lambda item: (
            0 if item.segment.layout == "matrix_b" else 1,
            -item.segment.byte_count,
            item.segment.tensor_name,
            item.segment.byte_offset,
        ),
    ):
        alignment = 256 if use.segment.layout == "matrix_b" else 64
        address = _align_up(cursor, alignment)
        end = address + use.segment.byte_count
        if end > l1_limit:
            required = end - _align_up(l1_base, 256)
            available = l1_limit - _align_up(l1_base, 256)
            raise L1MemoryScheduleError(
                f"L1 task allocation for {task.name!r} needs at least "
                f"0x{required:x} bytes; 0x{max(0, available):x} bytes "
                "are available"
            )
        use.l1_addr = address
        by_segment[use.segment] = use
        cursor = end
    return cursor, by_segment


def _system_reference(tensor: Any, segment: LogicalSegment) -> dict[str, Any]:
    if tensor.ddr_region is None or tensor.ddr_offset is None:
        raise L1MemoryScheduleError(
            f"tensor {tensor.name!r} has no system-memory backing"
        )
    return {
        "addr": int(tensor.ddr_offset) + segment.byte_offset,
        "space": "ddr",
        "base_select": tensor.ddr_region,
        "dtype": segment.dtype,
        "region_bytes": segment.byte_count,
    }


def _l1_reference(
    segment: LogicalSegment,
    use: SegmentUse,
    *,
    reference_offset: int = 0,
) -> dict[str, Any]:
    if reference_offset < segment.byte_offset:
        raise L1MemoryScheduleError("reference precedes its L1 segment")
    relative = reference_offset - segment.byte_offset
    if relative >= segment.byte_count:
        raise L1MemoryScheduleError("reference exceeds its L1 segment")
    return {
        "addr": use.l1_addr + relative,
        "space": "l1",
        "dtype": segment.dtype,
        "region_bytes": segment.byte_count - relative,
    }


def _transfer_task(
    task_type: type,
    *,
    name: str,
    tensor: Any,
    segment: LogicalSegment,
    use: SegmentUse,
    load: bool,
    previous: str | None,
    high_level_node: str,
    ordered_serial: bool = True,
) -> Any:
    l1_reference = _l1_reference(
        segment,
        use,
        reference_offset=segment.byte_offset,
    )
    system_reference = _system_reference(tensor, segment)
    if segment.dtype == "int4":
        l1_reference["dtype"] = "int8"
        system_reference["dtype"] = "int8"
    source = system_reference if load else l1_reference
    destination = l1_reference if load else system_reference
    elements = (
        segment.byte_count
        if segment.dtype == "int4"
        else _element_count_for_bytes(segment.byte_count, segment.dtype)
    )
    return task_type(
        name=name,
        engine="dma",
        opcode="COPY_1D",
        reads=(
            (f"__system_{tensor.ddr_region}_{tensor.name}",)
            if load
            else (tensor.name,)
        ),
        writes=(
            (tensor.name,)
            if load
            else (f"__system_{tensor.ddr_region}_{tensor.name}",)
        ),
        descriptor={
            "common": {"src0": source, "dst": destination},
            "dma": {
                "rank": 1,
                "shape": [elements],
                "src_stride_bytes": [0],
                "dst_stride_bytes": [0],
                "burst_beats": 16,
                "max_outstanding": 8,
            },
        },
        flags={"ordered": True} if ordered_serial else {},
        extra_after=(
            (() if previous is None else (previous,))
            if ordered_serial
            else ()
        ),
        high_level_node=high_level_node,
    )


def _rewrite_task(
    task: Any,
    tensors: Mapping[str, Any],
    key_segments: Mapping[str, LogicalSegment],
    uses: Mapping[LogicalSegment, SegmentUse],
    *,
    previous: str | None,
) -> Any:
    descriptor = copy.deepcopy(task.descriptor)
    common = descriptor.get("common", {})
    for key, segment in key_segments.items():
        original = common[key]
        if isinstance(original, str):
            reference_offset = segment.byte_offset
        else:
            tensor, offset = _reference_tensor(
                original,
                tensors,
                location=f"task {task.name}.{key}",
            )
            if tensor.name != segment.tensor_name:
                raise L1MemoryScheduleError(
                    f"task {task.name}.{key}: tensor changed during rewrite"
                )
            reference_offset = offset
        common[key] = _l1_reference(
            segment,
            uses[segment],
            reference_offset=reference_offset,
        )
    descriptor["common"] = common
    return replace(
        task,
        descriptor=descriptor,
        flags={**task.flags, "ordered": True},
        extra_after=() if previous is None else (previous,),
    )


def _merge_free_ranges(
    ranges: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for address, size in sorted(ranges):
        if size <= 0:
            continue
        if merged and merged[-1][0] + merged[-1][1] == address:
            previous_address, previous_size = merged[-1]
            merged[-1] = (previous_address, previous_size + size)
        else:
            merged.append((address, size))
    return merged


def _allocate_working_set_impl(
    tasks: Sequence[Any],
    tensors: Mapping[str, Any],
    *,
    l1_base: int,
    l1_limit: int,
    banks: int = 16,
    bank_coloring: bool = True,
    retain_handoff: bool = True,
    retain_parameters: bool = True,
) -> tuple[
    dict[str, ResidentAllocation],
    dict[int, dict[LogicalSegment, SegmentUse]],
    int,
    dict[int, set[str]],
]:
    """Linear-scan allocate resident tensors and one-cycle scratch bundles."""

    readers = l1_bank_allocator.reader_engines(tasks)
    parameter_names: set[str] = set()
    if retain_parameters:
        # Small immutable configuration tables should not occupy a fresh
        # scratch slot (and trigger a DDR reload) for every Matrix row tile.
        # Leave ordinary weights and coupled Norm gamma/beta allocations to
        # their existing layout policies. This budget is compiler placement,
        # not an additional hardware cache or a model-specific register bank.
        budget = max(0, (l1_limit - l1_base) // 64)
        for name, tensor in tensors.items():
            reserved_bytes = _align_up(int(tensor.storage_bytes), 64)
            if (tensor.kind != "constant" or tensor.alias_of is not None or
                    tensor.storage_bytes <= 0 or tensor.storage_bytes > 4096 or
                    reserved_bytes > budget or
                    any(name in task.writes for task in tasks) or
                    any(other.name != name and (other.alias_of == name or
                        tensor.storage_id is not None and other.storage_id == tensor.storage_id)
                        for other in tensors.values())):
                continue
            uses = [task for task in tasks if name in task.reads]
            if len(uses) < 2 or any(task.engine not in ("matrix", "complex") for task in uses):
                continue
            keys = [key for task in uses for key, ref in task.descriptor.get("common", {}).items()
                    if key in REFERENCE_KEYS
                    if ref == name or isinstance(ref, Mapping) and
                    _reference_tensor(ref, tensors, location=f"task {task.name}.{key}")[0].name == name]
            if not keys or any(key != "aux1" for key in keys):
                continue
            parameter_names.add(name)
            budget -= reserved_bytes
    lifetimes: dict[str, list[int]] = {}
    scratch_inputs: dict[
        int, tuple[Any, dict[str, SegmentUse], dict[str, LogicalSegment], int]
    ] = {}
    for task_index, task in enumerate(tasks):
        for name in (*task.reads, *task.writes):
            tensor = tensors.get(name)
            if tensor is None or (tensor.kind != "internal" and name not in parameter_names):
                continue
            lifetime = lifetimes.setdefault(name, [task_index, task_index])
            lifetime[0] = min(lifetime[0], task_index)
            lifetime[1] = max(lifetime[1], task_index)

        if task.engine == "dma" and task.opcode not in (
            "GATHER_ND",
            "SCATTER_ND",
        ):
            continue
        raw_uses, key_segments = _task_segment_uses(task, tensors)
        scratch_raw_uses = {
            name: use
            for name, use in raw_uses.items()
            if tensors[use.segment.tensor_name].kind != "internal" and
               use.segment.tensor_name not in parameter_names
        }
        scratch_key_segments = {
            key: segment
            for key, segment in key_segments.items()
            if tensors[segment.tensor_name].kind != "internal" and
               segment.tensor_name not in parameter_names
        }
        scratch_end, _uses = _allocate_task_segments(
            task,
            scratch_raw_uses,
            scratch_key_segments,
            l1_base=0,
            l1_limit=1 << 62,
        )
        scratch_inputs[task_index] = (
            task,
            scratch_raw_uses,
            scratch_key_segments,
            _align_up(scratch_end, 256),
        )

    # Keep one completed block alive while the next Matrix block starts.
    # Otherwise linear-scan immediately aliases the two output buffers and
    # recreates a Matrix -> Complex -> Matrix barrier through physical WAR.
    # The alias pass still protects later reuse; this is a software lifetime
    # decision and does not change hardware memory capacity or bank ports.
    handoff_last: dict[int, int] = {}
    if retain_handoff:
        next_matrix: int | None = None
        for index in range(len(tasks) - 1, -1, -1):
            task = tasks[index]
            if task.engine == "matrix":
                next_matrix = index
            elif (task.planning.get("pipeline_storage") ==
                  "resident_matrix_row_block" and next_matrix is not None):
                handoff_last[index] = next_matrix
                for name in task.reads:
                    if name in lifetimes:
                        lifetimes[name][1] = max(lifetimes[name][1], next_matrix)

    requests: list[tuple[int, int, str, int, int]] = []
    for name, (first_task, last_task) in lifetimes.items():
        tensor = tensors[name]
        requests.append(
            (
                first_task,
                last_task,
                f"tensor:{name}",
                int(tensor.storage_bytes),
                256 if tensor.layout == "matrix_b" else 64,
            )
        )
    for task_index, (_task, _raw, _keys, size) in scratch_inputs.items():
        if size:
            requests.append(
                (task_index, handoff_last.get(task_index, task_index),
                 f"scratch:{task_index}", size, 256)
            )

    cursor = _align_up(l1_base, 256)
    active: list[tuple[int, str, int, int]] = []
    free_ranges: list[tuple[int, int]] = []
    request_addresses: dict[str, int] = {}
    address_owners: dict[int, set[str]] = {}

    for first_task, last_task, key, size, alignment in sorted(
        requests,
        key=lambda item: (item[0], 0 if item[2].startswith("tensor:") else 1, item[2]),
    ):
        still_active: list[tuple[int, str, int, int]] = []
        for active_last, active_key, address, active_size in active:
            if active_last < first_task:
                free_ranges.append((address, active_size))
            else:
                still_active.append(
                    (active_last, active_key, address, active_size)
                )
        active = still_active
        free_ranges = _merge_free_ranges(free_ranges)

        addresses = {active_key.removeprefix("tensor:"): address
                     for _last, active_key, address, _size in active
                     if active_key.startswith("tensor:")}
        peers = (l1_bank_allocator.peers_for(key.removeprefix("tensor:"), addresses, readers)
                 if bank_coloring and key.startswith("tensor:") else [])
        selected_index: int | None = None
        selected_cost = 0
        selected_address = 0
        selected_waste = 0
        for index, (free_address, free_size) in enumerate(free_ranges):
            address = l1_bank_allocator.choose_address(
                free_address, size, alignment, free_address + free_size, peers, banks)
            end = address + size
            if end > free_address + free_size:
                continue
            waste = free_size - size
            cost = l1_bank_allocator.placement_cost(address, peers, banks)
            if selected_index is None or (cost, waste) < (selected_cost, selected_waste):
                selected_cost = cost
                selected_index = index
                selected_address = address
                selected_waste = waste

        if selected_index is None:
            selected_address = l1_bank_allocator.choose_address(
                cursor, size, alignment, l1_limit, peers, banks)
            end = selected_address + size
            if end > l1_limit:
                raise L1MemoryScheduleError(
                    "resident L1 working set needs at least "
                    f"0x{end - _align_up(l1_base, 256):x} bytes; "
                    f"0x{max(0, l1_limit - _align_up(l1_base, 256)):x} "
                    "bytes are available"
                )
            if cursor < selected_address:
                free_ranges.append((cursor, selected_address - cursor))
            cursor = end
        else:
            free_address, free_size = free_ranges.pop(selected_index)
            free_end = free_address + free_size
            if free_address < selected_address:
                free_ranges.append(
                    (free_address, selected_address - free_address)
                )
            selected_end = selected_address + size
            if selected_end < free_end:
                free_ranges.append((selected_end, free_end - selected_end))
            free_ranges = _merge_free_ranges(free_ranges)

        request_addresses[key] = selected_address
        address_owners.setdefault(selected_address, set()).add(key)
        active.append((last_task, key, selected_address, size))

    allocations: dict[str, ResidentAllocation] = {}
    for name, (first_task, last_task) in lifetimes.items():
        tensor = tensors[name]
        size = int(tensor.storage_bytes)
        segment = LogicalSegment(
            tensor_name=name,
            byte_offset=0,
            byte_count=size,
            dtype=tensor.dtype,
            layout=tensor.layout,
        )
        allocations[name] = ResidentAllocation(
            segment=segment,
            l1_addr=request_addresses[f"tensor:{name}"],
            first_task=first_task,
            last_task=last_task,
        )

    scratch_uses: dict[int, dict[LogicalSegment, SegmentUse]] = {}
    for task_index, (task, raw_uses, key_segments, size) in scratch_inputs.items():
        if not size:
            scratch_uses[task_index] = {}
            continue
        address = request_addresses[f"scratch:{task_index}"]
        _end, uses = _allocate_task_segments(
            task,
            raw_uses,
            key_segments,
            l1_base=address,
            l1_limit=address + size,
        )
        scratch_uses[task_index] = uses

    return allocations, scratch_uses, cursor, address_owners


def _allocate_working_set(tasks, tensors, *, l1_base, l1_limit,
                          banks=16, bank_coloring=True):
    # Prefer overlap, then compact placement, and finally ordinary reuse when
    # a tight working set cannot hold two concurrent publication blocks.
    last_error = None
    for retain_handoff in (True, False):
        for retain_parameters in (True, False):
            for colored in ((True, False) if bank_coloring else (False,)):
                try:
                    return _allocate_working_set_impl(
                        tasks, tensors, l1_base=l1_base, l1_limit=l1_limit,
                        banks=banks, bank_coloring=colored,
                        retain_handoff=retain_handoff,
                        retain_parameters=retain_parameters,
                    )
                except L1MemoryScheduleError as error:
                    last_error = error
    assert last_error is not None
    raise last_error


def _resident_use(allocation: ResidentAllocation) -> SegmentUse:
    return SegmentUse(
        segment=allocation.segment,
        read=True,
        write=True,
        l1_addr=allocation.l1_addr,
    )


def _rewrite_task_with_residency(
    task: Any,
    tensors: Mapping[str, Any],
    key_segments: Mapping[str, LogicalSegment],
    scratch_uses: Mapping[LogicalSegment, SegmentUse],
    resident: Mapping[str, ResidentAllocation],
    *,
    previous: str | None,
    ordered_serial: bool = True,
) -> Any:
    descriptor = copy.deepcopy(task.descriptor)
    common = descriptor.get("common", {})
    for key, segment in key_segments.items():
        original = common[key]
        if isinstance(original, str):
            reference_offset = segment.byte_offset
        else:
            tensor, reference_offset = _reference_tensor(
                original,
                tensors,
                location=f"task {task.name}.{key}",
            )
            if tensor.name != segment.tensor_name:
                raise L1MemoryScheduleError(
                    f"task {task.name}.{key}: tensor changed during rewrite"
                )
        allocation = resident.get(segment.tensor_name)
        if allocation is not None:
            common[key] = _l1_reference(
                allocation.segment,
                _resident_use(allocation),
                reference_offset=reference_offset,
            )
        else:
            common[key] = _l1_reference(
                segment,
                scratch_uses[segment],
                reference_offset=reference_offset,
            )
    descriptor["common"] = common
    flags = dict(task.flags)
    if ordered_serial:
        flags["ordered"] = True
    else:
        flags.pop("ordered", None)
    return replace(
        task,
        descriptor=descriptor,
        flags=flags,
        extra_after=(
            (() if previous is None else (previous,))
            if ordered_serial
            else task.extra_after
        ),
    )


def _matrix_destination_name(task: Any) -> str | None:
    if task.engine != "matrix" or not task.writes:
        return None
    return str(task.writes[0])


def _matrix_accumulator_signature(task: Any) -> tuple[Any, ...] | None:
    common = task.descriptor.get("common", {})
    matrix = task.descriptor.get("matrix", {})
    destination = common.get("dst") if isinstance(common, Mapping) else None
    if not isinstance(matrix, Mapping):
        return None
    if isinstance(destination, str):
        return (
            "tensor",
            destination,
            int(matrix.get("m", 0)),
            int(matrix.get("n", 0)),
        )
    if not isinstance(destination, Mapping):
        return None
    return (
        str(destination.get("space", "l1")).lower(),
        int(destination.get("addr", -1)),
        str(destination.get("dtype", "")),
        int(destination.get("region_bytes", 0)),
        int(matrix.get("m", 0)),
        int(matrix.get("n", 0)),
    )


def _ordinary_accumulator_task(task: Any) -> Any:
    if task.opcode == "GEMM_ZERO_LOCAL":
        return replace(task, opcode="GEMM_ZERO")
    if task.opcode == "GEMM_ACCUM_HOLD":
        return replace(task, opcode="GEMM_ACCUM")
    return task


def _analyze_local_psum_sequences(
    tasks: Sequence[Any],
) -> tuple[list[Any], list[tuple[int, ...]], int, int]:
    """Keep local partial sums only when every C reference stays identical."""

    result = list(tasks)
    active_destination: str | None = None
    active_indices: list[int] = []
    stable_sequences: list[tuple[int, ...]] = []
    stable_count = 0
    fallback_count = 0

    def finish(indices: Sequence[int], complete: bool) -> None:
        nonlocal stable_count, fallback_count

        sequence_signatures = [
            _matrix_accumulator_signature(result[index])
            for index in indices
        ]
        signatures = set(sequence_signatures)
        has_hold = any(
            result[index].opcode == "GEMM_ACCUM_HOLD"
            for index in indices
        )
        if (
            complete
            and has_hold
            and None not in signatures
            and len(signatures) == 1
        ):
            stable_count += 1
            stable_sequences.append(tuple(indices))
            return
        for index in indices:
            result[index] = _ordinary_accumulator_task(result[index])
        fallback_count += 1

    for index, task in enumerate(result):
        destination_name = _matrix_destination_name(task)
        if (
            destination_name is not None
            and task.opcode == "GEMM_ZERO_LOCAL"
        ):
            if active_indices:
                finish(active_indices, False)
            active_destination = destination_name
            active_indices = [index]
            continue
        if (
            destination_name is not None
            and task.opcode == "GEMM_ACCUM_HOLD"
        ):
            if (
                active_indices
                and destination_name == active_destination
            ):
                active_indices.append(index)
            else:
                if active_indices:
                    finish(active_indices, False)
                    active_destination = None
                    active_indices = []
                finish([index], False)
            continue
        if (
            destination_name is not None
            and task.opcode == "GEMM_ACCUM"
            and active_indices
        ):
            if destination_name == active_destination:
                active_indices.append(index)
                finish(active_indices, True)
            else:
                finish(active_indices, False)
            active_destination = None
            active_indices = []
            continue

        if (
            active_indices
            and active_destination is not None
            and (
                active_destination in task.reads
                or active_destination in task.writes
            )
        ):
            finish(active_indices, False)
            active_destination = None
            active_indices = []

    if active_indices:
        finish(active_indices, False)
    return result, stable_sequences, stable_count, fallback_count


def _validate_local_psum_sequences(
    tasks: Sequence[Any],
) -> tuple[list[Any], int, int]:
    result, _sequences, stable_count, fallback_count = (
        _analyze_local_psum_sequences(tasks)
    )
    return result, stable_count, fallback_count


def _prepare_local_psum_sequences(
    tasks: Sequence[Any],
    tensors: Mapping[str, Any],
    target: Any,
) -> tuple[list[Any], dict[int, tuple[str, int]], int, int]:
    """Validate local groups before any transfer task is generated."""

    result, sequences, stable_count, fallback_count = (
        _analyze_local_psum_sequences(tasks)
    )
    stable_sequences: list[tuple[tuple[int, ...], int]] = []
    for sequence in sequences:
        accumulator_addr: int | None = None
        try:
            for index in sequence:
                task = result[index]
                raw_uses, key_segments = _task_segment_uses(
                    task, tensors
                )
                _task_end, allocated = _allocate_task_segments(
                    task,
                    raw_uses,
                    key_segments,
                    l1_base=int(target.l1_base),
                    l1_limit=int(target.l1_bytes),
                )
                accumulator = key_segments.get("dst")
                if accumulator is None or accumulator not in allocated:
                    raise L1MemoryScheduleError(
                        f"task {task.name!r} has no local accumulator"
                    )
                task_accumulator_addr = allocated[
                    accumulator
                ].l1_addr
                if accumulator_addr is None:
                    accumulator_addr = task_accumulator_addr
                elif task_accumulator_addr != accumulator_addr:
                    raise L1MemoryScheduleError(
                        "a local partial-sum group uses different "
                        "accumulator addresses"
                    )
        except L1MemoryScheduleError:
            for index in sequence:
                result[index] = _ordinary_accumulator_task(
                    result[index]
                )
            stable_count -= 1
            fallback_count += 1
        else:
            if accumulator_addr is None:
                raise L1MemoryScheduleError(
                    "a local partial-sum group has no accumulator address"
                )
            stable_sequences.append((sequence, accumulator_addr))

    roles: dict[int, tuple[str, int]] = {}
    for sequence, accumulator_addr in stable_sequences:
        for index in sequence:
            opcode = result[index].opcode
            if opcode == "GEMM_ZERO_LOCAL":
                role = "zero"
            elif opcode == "GEMM_ACCUM_HOLD":
                role = "hold"
            else:
                role = "final"
            roles[index] = (role, accumulator_addr)
    return result, roles, stable_count, fallback_count


def _rewrite_dma_for_working_set(
    task: Any,
    tensors: Mapping[str, Any],
    resident: Mapping[str, ResidentAllocation],
    *,
    previous: str | None,
    ordered_serial: bool = True,
) -> tuple[Any, bool]:
    descriptor = copy.deepcopy(task.descriptor)
    common = descriptor.get("common", {})
    uses_l1 = False
    for key in REFERENCE_KEYS:
        if key not in common:
            continue
        if task.opcode == "SCATTER_ND" and key == "dst":
            continue
        original_reference = common[key]
        tensor, byte_offset = _reference_tensor(
            original_reference,
            tensors,
            location=f"task {task.name}.{key}",
        )
        byte_count = _task_reference_byte_count(task, key, tensor.dtype)
        if byte_count is None:
            byte_count = int(tensor.storage_bytes) - byte_offset
        if (
            byte_count <= 0
            or byte_offset + byte_count > int(tensor.storage_bytes)
        ):
            raise L1MemoryScheduleError(
                f"task {task.name}.{key}: invalid tensor reference"
            )
        allocation = resident.get(tensor.name)
        if allocation is not None:
            common[key] = _l1_reference(
                allocation.segment,
                _resident_use(allocation),
                reference_offset=byte_offset,
            )
            uses_l1 = True
        else:
            segment = LogicalSegment(
                tensor_name=tensor.name,
                byte_offset=byte_offset,
                byte_count=byte_count,
                dtype=tensor.dtype,
                layout=tensor.layout,
            )
            common[key] = _system_reference(tensor, segment)
        if (
            isinstance(original_reference, Mapping)
            and "dtype" in original_reference
        ):
            # Preserve an explicit transport view.  Packed INT4 staging uses
            # INT8 byte references because DMA does not address nibbles.
            common[key]["dtype"] = original_reference["dtype"]
    descriptor["common"] = common
    flags = dict(task.flags)
    if ordered_serial:
        flags["ordered"] = True
    else:
        flags.pop("ordered", None)
    return (
        replace(
            task,
            descriptor=descriptor,
            flags=flags,
            extra_after=(
                (() if previous is None else (previous,))
                if ordered_serial
                else task.extra_after
            ),
        ),
        uses_l1,
    )


def _rewrite_dma_to_system(
    task: Any,
    tensors: Mapping[str, Any],
    *,
    previous: str | None,
) -> Any:
    """Compatibility helper for tests that require both endpoints in DDR."""

    rewritten, _uses_l1 = _rewrite_dma_for_working_set(
        task, tensors, {}, previous=previous, ordered_serial=True
    )
    return rewritten


def _l1_access_intervals(task: Any) -> tuple[
    list[tuple[int, int]], list[tuple[int, int]]
]:
    """Return physical-L1 read and write intervals for one task."""
    common = task.descriptor.get("common", {})
    if not isinstance(common, Mapping):
        return [], []
    reads: list[tuple[int, int]] = []
    writes: list[tuple[int, int]] = []
    for key, reference in common.items():
        if not isinstance(reference, Mapping):
            continue
        if str(reference.get("space", "")).lower() != "l1":
            continue
        try:
            start = int(reference["addr"])
            size = int(reference.get("region_bytes", 0))
        except (KeyError, TypeError, ValueError):
            continue
        if start < 0 or size <= 0:
            continue
        interval = (start, start + size)
        if str(key).lower() == "dst":
            writes.append(interval)
        else:
            reads.append(interval)
    return reads, writes


def _attach_l1_alias_dependencies(tasks: Sequence[Any]) -> list[Any]:
    """Preserve L1 alias hazards while allowing independent engines to overlap."""
    last_writers: list[tuple[int, int, str]] = []
    readers: list[tuple[int, int, str]] = []
    result: list[Any] = []

    def overlaps(left: tuple[int, int], right: tuple[int, int]) -> bool:
        return left[0] < right[1] and right[0] < left[1]

    for task in tasks:
        reads, writes = _l1_access_intervals(task)
        dependencies = list(task.extra_after)

        def add(name: str) -> None:
            if name != task.name and name not in dependencies:
                dependencies.append(name)

        for interval in [*reads, *writes]:
            for old_start, old_end, writer in last_writers:
                if overlaps(interval, (old_start, old_end)):
                    add(writer)
        for interval in writes:
            for old_start, old_end, reader in readers:
                if overlaps(interval, (old_start, old_end)):
                    add(reader)

        result.append(replace(task, extra_after=tuple(dependencies)))
        for start, end in writes:
            last_writers = subtract_access_interval(last_writers, start, end)
            last_writers.append((start, end, task.name))
            readers = subtract_access_interval(readers, start, end)
        current_readers = [(start, end, task.name) for start, end in reads]
        for start, end in writes:
            current_readers = subtract_access_interval(current_readers, start, end)
        readers.extend(current_readers)
    return result


def schedule_finite_l1(
    tasks: Sequence[Any],
    tensors: Mapping[str, Any],
    target: Any,
    output_names: Sequence[str],
) -> MemoryScheduleResult:
    """Keep lowered working sets resident and stream remaining operands."""

    if not tasks:
        raise L1MemoryScheduleError("cannot schedule an empty task list")
    task_type = type(tasks[0])
    (
        prepared_tasks,
        stable_sequences,
        stable_psum_count,
        fallback_psum_count,
    ) = _analyze_local_psum_sequences(tasks)
    local_psum_roles: dict[int, str] = {}
    for sequence in stable_sequences:
        for task_index in sequence:
            opcode = prepared_tasks[task_index].opcode
            local_psum_roles[task_index] = (
                "zero"
                if opcode == "GEMM_ZERO_LOCAL"
                else "hold"
                if opcode == "GEMM_ACCUM_HOLD"
                else "final"
            )
    schedule_base = _align_up(int(target.l1_base), 256)
    (
        resident,
        scratch_uses_by_task,
        working_set_peak_end,
        resident_address_owners,
    ) = _allocate_working_set(
        prepared_tasks,
        tensors,
        l1_base=int(target.l1_base),
        l1_limit=int(target.l1_bytes),
        banks=int(target.l1_banks),
        bank_coloring=bool(target.l1_bank_coloring),
    )
    scheduled: list[Any] = []
    previous: str | None = None
    seen_loads: set[tuple[str, int, int]] = set()
    initialized_parameters: set[str] = set()
    address_owners: dict[int, set[tuple[str, int, int]]] = {
        address: {(name, 0, 0) for name in names}
        for address, names in resident_address_owners.items()
    }
    # Physical L1 address reuse needs explicit interval hazards, not a global
    # chain.  Keeping every task ordered serialized DMA, Matrix and Complex
    # even when their working sets are disjoint, which leaves the MIF idle
    # between stages.  The alias pass below adds only the required RAW/WAR/WAW
    # edges before the generic dependency scheduler interleaves engines.
    ordered_serial = False
    load_count = 0
    reload_count = 0
    spill_count = 0
    peak_end = working_set_peak_end
    last_output_store: int | None = None
    direct_dma_count = 0
    resident_dma_count = 0

    for task_index, task in enumerate(prepared_tasks):
        for name in task.reads:
            if (name in initialized_parameters or name not in resident or
                    tensors[name].kind != "constant"):
                continue
            allocation = resident[name]
            transfer = _transfer_task(
                task_type, name=f"__l1_parameter_{task_index:04d}_{name}",
                tensor=tensors[name], segment=allocation.segment,
                use=_resident_use(allocation), load=True, previous=previous,
                high_level_node=task.high_level_node, ordered_serial=ordered_serial,
            )
            scheduled.append(transfer)
            previous = transfer.name
            initialized_parameters.add(name)
            load_count += 1
        if task.engine == "dma" and task.opcode not in (
            "GATHER_ND",
            "SCATTER_ND",
        ):
            rewritten_dma, uses_l1 = _rewrite_dma_for_working_set(
                task,
                tensors,
                resident,
                previous=previous,
                ordered_serial=ordered_serial,
            )
            scheduled.append(rewritten_dma)
            previous = rewritten_dma.name
            if uses_l1:
                resident_dma_count += 1
            else:
                direct_dma_count += 1
            if any(name in output_names for name in task.writes):
                last_output_store = len(scheduled) - 1
            continue
        raw_uses, key_segments = _task_segment_uses(task, tensors)
        uses = scratch_uses_by_task[task_index]
        local_psum_plan = local_psum_roles.get(task_index)
        if local_psum_plan is not None:
            local_psum_role = local_psum_plan
            accumulator = key_segments.get("dst")
            if accumulator is None:
                raise L1MemoryScheduleError(
                    f"task {task.name!r} has no local accumulator"
                )
            accumulator_use = uses.get(accumulator)
            if accumulator_use is not None:
                accumulator_use.read = False
                if local_psum_role != "final":
                    accumulator_use.write = False
        for segment, use in uses.items():
            owner = (
                segment.tensor_name,
                segment.byte_offset,
                segment.byte_count,
            )
            address_owners.setdefault(use.l1_addr, set()).add(owner)

        for transfer_index, use in enumerate(
            sorted(uses.values(), key=lambda item: item.l1_addr)
        ):
            if not use.read:
                continue
            segment = use.segment
            tensor = tensors[segment.tensor_name]
            identity = (
                segment.tensor_name,
                segment.byte_offset,
                segment.byte_count,
            )
            is_reload = identity in seen_loads
            prefix = "reload" if is_reload else "load"
            transfer = _transfer_task(
                task_type,
                name=(
                    f"__l1_{prefix}_{task_index:04d}_{transfer_index:02d}_"
                    f"{segment.tensor_name}"
                ),
                tensor=tensor,
                segment=segment,
                use=use,
                load=True,
                previous=previous,
                high_level_node=task.high_level_node,
                ordered_serial=ordered_serial,
            )
            scheduled.append(transfer)
            previous = transfer.name
            seen_loads.add(identity)
            if is_reload:
                reload_count += 1
            else:
                load_count += 1

        rewritten = _rewrite_task_with_residency(
            task,
            tensors,
            key_segments,
            uses,
            resident,
            previous=previous,
            ordered_serial=ordered_serial,
        )
        scheduled.append(rewritten)
        previous = rewritten.name
        if task.engine == "dma":
            resident_dma_count += 1

        for transfer_index, use in enumerate(
            sorted(uses.values(), key=lambda item: item.l1_addr)
        ):
            if not use.write:
                continue
            segment = use.segment
            tensor = tensors[segment.tensor_name]
            transfer = _transfer_task(
                task_type,
                name=(
                    f"__l1_spill_{task_index:04d}_{transfer_index:02d}_"
                    f"{segment.tensor_name}"
                ),
                tensor=tensor,
                segment=segment,
                use=use,
                load=False,
                previous=previous,
                high_level_node=task.high_level_node,
                ordered_serial=ordered_serial,
            )
            scheduled.append(transfer)
            previous = transfer.name
            spill_count += 1
            if segment.tensor_name in output_names:
                last_output_store = len(scheduled) - 1

    if not ordered_serial:
        scheduled = _attach_l1_alias_dependencies(scheduled)

    if last_output_store is not None:
        scheduled[last_output_store] = replace(
            scheduled[last_output_store],
            flags={
                **scheduled[last_output_store].flags,
                "irq_on_success": True,
                "irq_on_error": True,
            },
        )

    reused_addresses = sum(
        1 for owners in address_owners.values() if len(owners) > 1
    )
    metadata = {
        "mode": "working_set_streaming",
        "bank_coloring": bool(target.l1_bank_coloring),
        "resident_bank_phases": {
            name: l1_bank_allocator.bank_phase(allocation.l1_addr, int(target.l1_banks))
            for name, allocation in resident.items()
        },
        "execution_order": (
            "ordered_instructions"
            if ordered_serial
            else "dependency_scheduled"
        ),
        "l1_base": schedule_base,
        "l1_limit": int(target.l1_bytes),
        "peak_l1_bytes": peak_end - schedule_base,
        "resident_working_set_bytes": peak_end - schedule_base,
        "resident_tensor_count": len(resident),
        "resident_parameter_names": sorted(initialized_parameters),
        "resident_parameter_bytes": sum(resident[name].segment.byte_count
                                        for name in initialized_parameters),
        "load_task_count": load_count,
        "reload_task_count": reload_count,
        "spill_task_count": spill_count,
        "direct_system_dma_task_count": direct_dma_count,
        "direct_l1_dma_task_count": resident_dma_count,
        "reused_l1_address_count": reused_addresses,
        "local_psum_stable_sequence_count": stable_psum_count,
        "local_psum_fallback_sequence_count": fallback_psum_count,
        "source_task_count": len(tasks),
        "scheduled_task_count": len(scheduled),
        "system_backed_tensor_count": sum(
            1
            for tensor in tensors.values()
            if tensor.ddr_region is not None and tensor.ddr_offset is not None
        ),
    }
    return MemoryScheduleResult(tuple(scheduled), metadata)
