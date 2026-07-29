#!/usr/bin/env python3
"""Schedule system-memory transfers for models that do not fit in L1.

The high-level compiler first lowers operators with logical L1 addresses.  This
module replaces compute operands with a task-local physical L1 allocation and
inserts DMA reads and writes around each compute task.  Existing DMA work runs
between relocatable system-memory regions.  Tensor contents are therefore
preserved while the same small set of L1 addresses can be reused by later
tasks.

Keeping this pass independent from ``npu_model_compiler`` avoids another large
section in that module.  The pass uses the public attributes of TensorInfo,
VirtualTask, and TargetConfig, and receives the task class from its input.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence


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
        if task.opcode == "ACT" and key in ("src0", "dst"):
            return rows * length
        if (
            task.opcode == "ADD_RESCALE"
            and key in ("src0", "src1", "dst")
        ):
            return rows * length
    return None


def _task_reference_byte_count(
    task: Any,
    key: str,
    dtype: str,
) -> int | None:
    elements = _task_reference_element_count(task, key)
    if elements is None:
        return None
    bits = DTYPE_BITS.get(dtype)
    if bits is None:
        return None
    total_bits = elements * bits
    if total_bits % 8:
        # A task-local transfer cannot preserve an unrelated half-byte.
        return None
    if (
        task.engine == "dma"
        and task.opcode == "COPY_1D"
        and dtype == "int4"
    ):
        fields = task.descriptor.get("dma", {})
        nibble_key = "src_nibble" if key == "src0" else "dst_nibble"
        nibble = (
            fields.get(nibble_key, 0)
            if isinstance(fields, Mapping)
            else None
        )
        if (
            isinstance(nibble, bool)
            or not isinstance(nibble, int)
            or nibble != 0
        ):
            return None
    return total_bits // 8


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
) -> Any:
    l1_reference = _l1_reference(
        segment,
        use,
        reference_offset=segment.byte_offset,
    )
    system_reference = _system_reference(tensor, segment)
    source = system_reference if load else l1_reference
    destination = l1_reference if load else system_reference
    elements = _element_count_for_bytes(
        segment.byte_count, segment.dtype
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
        flags={"ordered": True},
        extra_after=() if previous is None else (previous,),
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


def _rewrite_dma_to_system(
    task: Any,
    tensors: Mapping[str, Any],
    *,
    previous: str | None,
) -> Any:
    if task.opcode in ("GATHER_ND", "SCATTER_ND"):
        raise L1MemoryScheduleError(
            f"DMA opcode {task.opcode!r} requires an L1 index operand"
        )
    descriptor = copy.deepcopy(task.descriptor)
    common = descriptor.get("common", {})
    for key in REFERENCE_KEYS:
        if key not in common:
            continue
        tensor, byte_offset = _reference_tensor(
            common[key],
            tensors,
            location=f"task {task.name}.{key}",
        )
        if tensor.ddr_region is None or tensor.ddr_offset is None:
            raise L1MemoryScheduleError(
                f"tensor {tensor.name!r} has no system-memory backing"
            )
        byte_count = _task_reference_byte_count(
            task, key, tensor.dtype
        )
        if byte_count is None:
            byte_count = int(tensor.storage_bytes) - byte_offset
        if (
            byte_count <= 0
            or byte_offset + byte_count > int(tensor.storage_bytes)
        ):
            raise L1MemoryScheduleError(
                f"task {task.name}.{key}: bytes 0x{byte_offset:x}.."
                f"0x{byte_offset + byte_count:x} exceed tensor "
                f"{tensor.name!r} size 0x{int(tensor.storage_bytes):x}"
            )
        common[key] = {
            "addr": int(tensor.ddr_offset) + byte_offset,
            "space": "ddr",
            "base_select": tensor.ddr_region,
            "dtype": tensor.dtype,
            "region_bytes": byte_count,
        }
    descriptor["common"] = common
    return replace(
        task,
        descriptor=descriptor,
        flags={**task.flags, "ordered": True},
        extra_after=() if previous is None else (previous,),
    )


def schedule_finite_l1(
    tasks: Sequence[Any],
    tensors: Mapping[str, Any],
    target: Any,
    output_names: Sequence[str],
) -> MemoryScheduleResult:
    """Insert task-local DMA transfers and assign physical L1 addresses."""

    if not tasks:
        raise L1MemoryScheduleError("cannot schedule an empty task list")
    task_type = type(tasks[0])
    (
        prepared_tasks,
        local_psum_roles,
        stable_psum_count,
        fallback_psum_count,
    ) = _prepare_local_psum_sequences(tasks, tensors, target)
    scheduled: list[Any] = []
    previous: str | None = None
    seen_loads: set[tuple[str, int, int]] = set()
    address_owners: dict[int, set[tuple[str, int, int]]] = {}
    load_count = 0
    reload_count = 0
    spill_count = 0
    peak_end = _align_up(int(target.l1_base), 256)
    last_output_store: int | None = None
    direct_dma_count = 0

    for task_index, task in enumerate(prepared_tasks):
        if task.engine == "dma":
            rewritten_dma = _rewrite_dma_to_system(
                task,
                tensors,
                previous=previous,
            )
            scheduled.append(rewritten_dma)
            previous = rewritten_dma.name
            direct_dma_count += 1
            if any(name in output_names for name in task.writes):
                last_output_store = len(scheduled) - 1
            continue
        raw_uses, key_segments = _task_segment_uses(task, tensors)
        try:
            task_end, uses = _allocate_task_segments(
                task,
                raw_uses,
                key_segments,
                l1_base=int(target.l1_base),
                l1_limit=int(target.l1_bytes),
            )
        except L1MemoryScheduleError:
            if (
                task.engine != "matrix"
                or task.opcode
                not in (
                    "GEMM_ZERO_LOCAL",
                    "GEMM_ACCUM_HOLD",
                    "GEMM_ACCUM",
                )
            ):
                raise
            task_end, uses = _allocate_task_segments(
                task,
                raw_uses,
                key_segments,
                l1_base=int(target.l1_base),
                l1_limit=int(target.l1_bytes),
                stable_matrix_accumulator=False,
            )
        peak_end = max(peak_end, task_end)
        local_psum_plan = local_psum_roles.get(task_index)
        if local_psum_plan is not None:
            local_psum_role, expected_accumulator_addr = (
                local_psum_plan
            )
            accumulator = key_segments.get("dst")
            if accumulator is None or accumulator not in uses:
                raise L1MemoryScheduleError(
                    f"task {task.name!r} has no local accumulator"
                )
            accumulator_use = uses[accumulator]
            if accumulator_use.l1_addr != expected_accumulator_addr:
                raise L1MemoryScheduleError(
                    f"task {task.name!r} moved its local accumulator"
                )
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
            )
            scheduled.append(transfer)
            previous = transfer.name
            seen_loads.add(identity)
            if is_reload:
                reload_count += 1
            else:
                load_count += 1

        rewritten = _rewrite_task(
            task,
            tensors,
            key_segments,
            uses,
            previous=previous,
        )
        scheduled.append(rewritten)
        previous = rewritten.name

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
            )
            scheduled.append(transfer)
            previous = transfer.name
            spill_count += 1
            if segment.tensor_name in output_names:
                last_output_store = len(scheduled) - 1

    if last_output_store is not None:
        scheduled[last_output_store] = replace(
            scheduled[last_output_store],
            flags={
                **scheduled[last_output_store].flags,
                "irq_on_success": True,
                "irq_on_error": True,
            },
        )

    scratch_base = _align_up(int(target.l1_base), 256)
    reused_addresses = sum(
        1 for owners in address_owners.values() if len(owners) > 1
    )
    metadata = {
        "mode": "task_streaming",
        "execution_order": "ordered_instructions",
        "l1_base": scratch_base,
        "l1_limit": int(target.l1_bytes),
        "peak_l1_bytes": peak_end - scratch_base,
        "load_task_count": load_count,
        "reload_task_count": reload_count,
        "spill_task_count": spill_count,
        "direct_system_dma_task_count": direct_dma_count,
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
