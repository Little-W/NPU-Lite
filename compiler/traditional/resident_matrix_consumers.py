"""Forward complete Matrix row blocks to unary Complex consumers in L1.

This pass operates before finite-L1 relocation. It removes a system-memory
round trip only when every reader of the intermediate is a contiguous ACT
tile covered by exactly one complete Matrix output block. Reduction kernels,
strided column blocks, fanout and explicit ordering keep the existing path.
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
        # Unary elementwise operations can consume a completed row block.
        # Softmax/Norm require a feature-wide barrier and remain untouched.
        if any(task.engine != "complex" or task.opcode != "ACT" or
               task.reads != (name,) or task.extra_after or
               task.name in referenced or name in task.writes or
               len(task.read_spans) != 1 or task.read_spans[0][0] != name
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
                consumer, reads=(stage.name,), descriptor=descriptor,
                read_spans=((stage.name, offset, count),),
                planning={**consumer.planning,
                          "pipeline_storage": "resident_matrix_row_block",
                          "pipeline_producer_engine": "matrix",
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
