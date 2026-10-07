"""Split resident Direct B loads without changing packing or L1 allocation."""
from dataclasses import replace
from typing import TYPE_CHECKING, Mapping, Sequence

from direct_pipeline_partition import direct_weight_prefetch_ranges

if TYPE_CHECKING:
    from npu_model_compiler import VirtualTask


def split_direct_panel_loads(
    tasks: Sequence["VirtualTask"], panel_bytes: Mapping[str, int],
    task_entries: int,
) -> list["VirtualTask"]:
    """Preserve full coverage and expose independent panel completion events."""
    result = []
    for task in tasks:
        name = task.writes[0] if len(task.writes) == 1 else None
        if name not in panel_bytes:
            result.append(task)
            continue
        total = int(task.descriptor["common"]["src0"]["region_bytes"])
        ranges = direct_weight_prefetch_ranges(total, panel_bytes[name], task_entries)
        if len(ranges) == 1:
            result.append(task)
            continue
        for block_index, (start, count) in enumerate(ranges):
            common = {
                key: {**value, "addr": int(value["addr"]) + start,
                      "region_bytes": count}
                for key, value in task.descriptor["common"].items()
            }
            result.append(replace(
                task,
                name=f"{task.name}_panel{block_index}",
                descriptor={"common": common, "dma": {
                    **task.descriptor["dma"], "shape": [count],
                }},
                write_spans=((name, start, count),),
                planning={**task.planning, "constant_bytes": count,
                          "constant_offset": int(task.planning["constant_offset"]) + start,
                          "direct_panel_prefetch": True},
            ))
    return result
