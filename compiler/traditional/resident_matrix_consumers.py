"""Forward complete Matrix row blocks to Complex consumers in L1.

This pass operates before finite-L1 relocation. It removes a system-memory
round trip only when every reader is covered by a complete Matrix output
block. Row reductions require all feature columns and never publish partial
statistics. Strided blocks, fanout and explicit ordering keep the old path.
"""
from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any, Mapping, Sequence


def _address(reference: Any, tensors: Mapping[str, Any]) -> int | None:
    if isinstance(reference, str):
        tensor = tensors.get(reference)
        return None if tensor is None else tensor.l1_addr
    if isinstance(reference, Mapping) and reference.get("space", "l1") == "l1":
        return reference.get("addr")
    return None


def _complete_row_writer(tasks: Sequence[Any], stage: Any, start: int,
                         count: int, tensors: Mapping[str, Any]) -> Any | None:
    """Find the last actual writer of this span, not the last whole-buffer user.

    Earlier partial sums are harmless only when a complete final Matrix write
    supersedes them. Any later overlapping DMA/partial/strided write keeps the
    materialization barrier. Do not infer publication from task names.
    """
    for task in reversed(tasks):
        if stage.name not in task.writes:
            continue
        spans = [(offset, size) for name, offset, size in task.write_spans
                 if name == stage.name] or [(0, stage.storage_bytes)]
        if not any(offset < start + count and start < offset + size
                   for offset, size in spans):
            continue
        if not any(offset <= start and start + count <= offset + size
                   for offset, size in spans):
            return None
        fields = task.descriptor.get("matrix", {})
        common = task.descriptor.get("common", {})
        bits = {"int4": 4, "int8": 8, "int16": 16, "int32": 32}.get(stage.dtype, 0)
        rows, columns = int(fields.get("m", 0)), int(fields.get("n", 0))
        row_bytes = (columns * bits + 7) // 8
        address = _address(common.get("dst"), tensors)
        if (task.engine != "matrix" or
                task.opcode not in ("GEMM", "GEMM_ACCUM", "BMM") or
                fields.get("final_output") is False or
                int(fields.get("batch_count", 1)) != 1 or rows <= 0 or
                row_bytes <= 0 or columns * bits % 8 or
                int(fields.get("ldc_bytes", row_bytes)) != row_bytes or
                address is None):
            return None
        offset = address - stage.l1_addr
        if offset <= start and start + count <= offset + rows * row_bytes:
            return task
        return None
    return None


def _eligible_consumer(task: Any, tensor: Any, tasks: Sequence[Any],
                       tensors: Mapping[str, Any], referenced: set[str]) -> bool:
    if (task.engine != "complex" or task.opcode not in ("ACT", "NORM", "SOFTMAX") or
            not task.reads or task.reads[0] != tensor.name or task.extra_after or
            task.name in referenced or tensor.name in task.writes or
            len(task.read_spans) != 1 or task.read_spans[0][0] != tensor.name):
        return False
    # Gamma/beta and quantization tables may move with the consumer only if
    # they are immutable. The ordinary RAW pass still orders their DMA loads.
    for name in task.reads[1:]:
        parameter = tensors.get(name)
        if (parameter is None or parameter.kind != "constant" or
                parameter.alias_of is not None or any(name in item.writes for item in tasks) or
                any(other.name != name and (other.alias_of == name or
                    parameter.storage_id is not None and
                    other.storage_id == parameter.storage_id)
                    for other in tensors.values())):
            return False
    if task.opcode == "ACT":
        return True
    fields = task.descriptor.get("complex", {})
    common = task.descriptor.get("common", {})
    length = int(fields.get("length", 0))
    bits = {"int4": 4, "int8": 8, "int16": 16, "int32": 32}.get(tensor.dtype, 0)
    row_bits = length * bits
    if (not tensor.shape or length != tensor.shape[-1] or not 0 < length <= 256 or
            row_bits % 8 or row_bits == 0 or
            int(fields.get("valid_length", length)) != length or
            fields.get("slice_role", "none") != "none"):
        return False
    _, start, count = task.read_spans[0]
    if start % (row_bits // 8) or count % (row_bits // 8):
        return False
    if task.opcode == "SOFTMAX":
        return (fields.get("function", "softmax") == "softmax" and
                fields.get("mask_mode", "none") == "none" and "aux0" not in common)
    return fields.get("function") in ("layernorm", "rmsnorm")


def forward_resident_matrix_consumers(
    tasks: Sequence[Any], tensors: Mapping[str, Any], output_names: Sequence[str],
) -> list[Any]:
    """Publish whole-K blocks without weakening memory or reduction hazards.

    The normal RAW/WAR/WAW passes still order the inserted consumer against
    its Matrix producer and the next reuse of the physical staging buffer.
    No activation scale, packed weight, tensor extent or instruction changes.
    """
    positions = {task.name: index for index, task in enumerate(tasks)}
    referenced = {name for task in tasks for name in task.extra_after}
    insertions: dict[int, list[Any]] = {}
    removed: set[str] = set()
    for name, tensor in tensors.items():
        if (name in output_names or tensor.kind == "internal" or tensor.layout != "linear" or
                tensor.alias_of is not None or any(
                    other.name != name and (other.alias_of == name or
                    tensor.storage_id is not None and
                    other.storage_id == tensor.storage_id)
                    for other in tensors.values())):
            continue
        readers = [task for task in tasks if name in task.reads]
        stores = [task for task in tasks if name in task.writes]
        if not readers or not stores or tensor.l1_addr is None:
            continue
        if any(not _eligible_consumer(task, tensor, tasks, tensors, referenced)
               for task in readers):
            continue
        blocks: list[tuple[Any, Any, int, int, int]] = []
        for store in stores:
            if (store.engine != "dma" or store.opcode != "SPLIT" or
                    len(store.reads) != 1 or store.writes != (name,) or
                    store.extra_after or store.flags or store.name in referenced):
                break
            stage = tensors.get(store.reads[0])
            fields = store.descriptor.get("dma", {})
            common = store.descriptor.get("common", {})
            size = int(fields.get("segment_bytes", 0))
            count = int(fields.get("segment_count", 0))
            if (stage is None or stage.kind != "internal" or stage.layout != "linear" or
                    stage.dtype != tensor.dtype or stage.l1_addr is None or
                    size <= 0 or count <= 0 or
                    int(fields.get("segment_stride", 0)) != size):
                break
            src = _address(common.get("src0"), tensors)
            dst = _address(common.get("dst"), tensors)
            if src is None or dst is None:
                break
            start, stage_offset = dst - tensor.l1_addr, src - stage.l1_addr
            byte_count = size * count
            if (start < 0 or start + byte_count > tensor.storage_bytes or
                    stage_offset < 0 or
                    stage_offset + byte_count > stage.storage_bytes):
                break
            blocks.append((store, stage, start, byte_count, stage_offset))
        if len(blocks) != len(stores):
            continue
        pending: list[tuple[int, Any]] = []
        for consumer in readers:
            _, start, count = consumer.read_spans[0]
            matching = [block for block in blocks
                        if block[2] <= start and start + count <= block[2] + block[3]]
            if len(matching) != 1:
                break
            store, stage, block_start, _block_count, stage_offset = matching[0]
            if positions[consumer.name] <= positions[store.name]:
                break
            offset = stage_offset + start - block_start
            producer = _complete_row_writer(tasks[:positions[store.name]], stage,
                                            offset, count, tensors)
            if producer is None:
                break
            if consumer.opcode != "ACT":
                # A flattened contiguous span is insufficient for reduction:
                # it must also preserve the producer's complete row shape.
                matrix = producer.descriptor.get("matrix", {})
                columns = int(matrix.get("n", 0))
                row_bytes = tensor.shape[-1] * {
                    "int4": 4, "int8": 8, "int16": 16, "int32": 32,
                }[tensor.dtype] // 8
                writer_addr = _address(producer.descriptor.get("common", {}).get("dst"), tensors)
                if (columns != tensor.shape[-1] or writer_addr is None or
                        (stage.l1_addr + offset - writer_addr) % row_bytes):
                    break
            common = consumer.descriptor.get("common", {})
            # The logical span must describe the actual contiguous operand.
            fields = consumer.descriptor.get("complex", {})
            width = {"int4": 4, "int8": 8, "int16": 16, "int32": 32}.get(tensor.dtype)
            rows, length = int(fields.get("rows", 0)), int(fields.get("length", 0))
            row_bytes = (length * width + 7) // 8 if width else 0
            if (row_bytes * rows != count or
                    int(fields.get("src0_row_stride_bytes", row_bytes)) != row_bytes or
                    _address(common.get("src0"), tensors) != tensor.l1_addr + start or
                    (stage.l1_addr + offset) % 64):
                break
            descriptor = copy.deepcopy(consumer.descriptor)
            descriptor["common"]["src0"] = {
                "addr": stage.l1_addr + offset, "space": "l1",
                "dtype": stage.dtype, "region_bytes": count,
            }
            forwarded = replace(
                consumer, reads=(stage.name, *consumer.reads[1:]), descriptor=descriptor,
                read_spans=((stage.name, offset, count),),
                planning={**consumer.planning,
                          "pipeline_storage": "resident_matrix_row_block",
                          "pipeline_producer_engine": "matrix",
                          "resident_reduction_full_row": consumer.opcode != "ACT",
                          "resident_forwarded_bytes": count},
            )
            pending.append((positions[producer.name], forwarded))
        if len(pending) != len(readers):
            continue
        # Require full coverage; a retained or externally observed intermediate
        # must continue to be materialized by its original stores.
        spans = sorted((task.read_spans[0][1], task.read_spans[0][2]) for task in readers)
        cursor = 0
        complete = True
        for start, count in spans:
            if start != cursor:
                complete = False
                break
            cursor += count
        if not complete or cursor != tensor.storage_bytes:
            continue
        removed.update(task.name for task in [*stores, *readers])
        for index, task in pending:
            insertions.setdefault(index, []).append(task)
    result: list[Any] = []
    for index, task in enumerate(tasks):
        if task.name not in removed:
            result.append(task)
        result.extend(insertions.get(index, ()))
    return result
