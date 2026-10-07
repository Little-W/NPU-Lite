"""Conservative rate bounds and buffer lifetimes for tiled NPU pipelines.

Cycle estimates are planning bounds, not CModel or RTL measurements. A tile
must contain its complete reduction and have a known output scale before an
elementwise Complex consumer can run. Row-wide dynamic quantization, RMSNorm
and Softmax need a separate reduction barrier and cannot use this shortcut.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from typing import Sequence


@dataclass(frozen=True)
class GemmBalance:
    macs: int
    transferred_bytes: int
    matrix_cycles: int
    transfer_cycles: int
    required_macs_per_cycle: float
    rate_bound_cycles: int
    limiting_rate: str


def gemm_balance(
    m: int, n: int, k: int, *, weight_bits: int = 4,
    activation_bits: int = 8, output_bits: int = 16,
    physical_pes: int = 4, bytes_per_cycle: int = 8,
    bus_efficiency: Fraction = Fraction(9, 10),
    pe_efficiency: Fraction = Fraction(19, 20),
    extra_transfer_bytes: int = 0,
    actual_transfer_bytes: int | None = None,
) -> GemmBalance:
    """Compare MAC and *actual total traffic* lower bounds for one GEMM.

    The default traffic reads each A/B element once and writes C once. Supply
    actual_transfer_bytes for padding, rereads, profiles and KV traffic; the
    ideal estimate must never be used as proof of achieved DDR throughput.
    PE counts other than four are hypothetical design alternatives here.
    """
    if min(m, n, k, physical_pes, bytes_per_cycle) <= 0:
        raise ValueError("shape, PE count and bus width must be positive")
    if not 0 < bus_efficiency <= 1 or not 0 < pe_efficiency <= 1:
        raise ValueError("efficiencies must be in (0, 1]")
    if output_bits not in (8, 16, 32, 64) or extra_transfer_bytes < 0:
        raise ValueError("invalid output width or extra traffic")
    macs_per_pe = {(4, 8): 8, (8, 8): 4, (6, 8): 4, (16, 16): 1}.get(
        (weight_bits, activation_bits)
    )
    if macs_per_pe is None:
        raise ValueError("unsupported Matrix arithmetic mode")
    ideal_bytes = (
        ceil(m * k * activation_bits / 8)
        + ceil(k * n * weight_bits / 8)
        + ceil(m * n * output_bits / 8)
        + extra_transfer_bytes
    )
    traffic = ideal_bytes if actual_transfer_bytes is None else actual_transfer_bytes
    if traffic <= 0:
        raise ValueError("actual traffic must be positive")
    macs = m * n * k
    matrix = ceil(Fraction(macs, physical_pes * macs_per_pe) / pe_efficiency)
    transfer = ceil(Fraction(traffic, bytes_per_cycle) / bus_efficiency)
    required_rate = float(Fraction(macs * bytes_per_cycle, traffic) * bus_efficiency)
    return GemmBalance(
        macs, traffic, matrix, transfer, required_rate,
        max(matrix, transfer),
        "compute" if matrix > transfer else "memory" if transfer > matrix else "balanced",
    )


@dataclass(frozen=True)
class TileCost:
    load: int
    matrix: int
    complex: int
    store: int


@dataclass(frozen=True)
class PipelineTask:
    name: str
    engine: str
    cycles: int
    dependencies: tuple[str, ...]
    tile: int
    bank: int


def elementwise_tile_tasks(
    costs: Sequence[TileCost], *, banks: int = 2,
    complete_reduction: bool = True, output_scale_known: bool = True,
) -> tuple[PipelineTask, ...]:
    """Build separate input/output reuse events for a Matrix→Complex chain.

    LOAD(t) waits for MATRIX(t-banks), the last reader of its input slot.
    MATRIX(t) waits for STORE(t-banks), the last reader of its output slot.
    Waiting for STORE before LOAD would unnecessarily serialize prefetch.
    Existing source graph dependencies must also be retained by the caller.
    These tasks describe a legal tile pipeline, not executable NPU opcodes.
    """
    if banks < 1:
        raise ValueError("at least one buffer bank is required")
    if not complete_reduction or not output_scale_known:
        raise ValueError("consumer requires a complete reduction and known output scale")
    tasks = []
    for tile, cost in enumerate(costs):
        if min(cost.load, cost.matrix, cost.complex, cost.store) < 0:
            raise ValueError("negative stage duration")
        reuse = tile - banks
        load_deps = (f"matrix:{reuse}",) if reuse >= 0 else ()
        matrix_deps = (f"load:{tile}",) + ((f"store:{reuse}",) if reuse >= 0 else ())
        for engine, duration, deps in (
            ("load", cost.load, load_deps),
            ("matrix", cost.matrix, matrix_deps),
            ("complex", cost.complex, (f"matrix:{tile}",)),
            ("store", cost.store, (f"complex:{tile}",)),
        ):
            tasks.append(PipelineTask(
                f"{engine}:{tile}", engine, duration, deps, tile, tile % banks,
            ))
    return tuple(tasks)


def estimate_pipeline(
    tasks: Sequence[PipelineTask], *, full_duplex_dma: bool = False,
) -> dict[str, object]:
    """Earliest-ready resource schedule with explicit per-slot dependencies.

    DMA defaults to a shared resource. Full-duplex is an optimistic option
    requiring hardware evidence; L1 contention and command issue latency are
    not included. The caller must compare these bounds against measurements.
    """
    pending = {task.name: task for task in tasks}
    if len(pending) != len(tasks):
        raise ValueError("duplicate task name")
    if any(dep not in pending for task in tasks for dep in task.dependencies):
        raise ValueError("unknown dependency")
    completed: dict[str, tuple[int, int]] = {}
    resource_free: dict[str, int] = {}
    while pending:
        ready = [task for task in pending.values() if all(
            dep in completed for dep in task.dependencies
        )]
        if not ready:
            raise ValueError("cyclic task graph")

        def resource(task: PipelineTask) -> str:
            return "dma" if not full_duplex_dma and task.engine in ("load", "store") else task.engine

        def start(task: PipelineTask) -> int:
            return max(resource_free.get(resource(task), 0), max(
                (completed[dep][1] for dep in task.dependencies), default=0,
            ))

        task = min(ready, key=lambda item: (start(item), item.tile, item.name))
        begin = start(task)
        end = begin + task.cycles
        resource_free[resource(task)] = end
        completed[task.name] = begin, end
        del pending[task.name]
    matrix_complex_overlap = sum(
        max(0, min(completed[m.name][1], completed[c.name][1])
            - max(completed[m.name][0], completed[c.name][0]))
        for m in tasks if m.engine == "matrix"
        for c in tasks if c.engine == "complex"
    )
    return {
        "estimated_cycles": max((end for _, end in completed.values()), default=0),
        "matrix_complex_overlap_cycles": matrix_complex_overlap,
        "intervals": completed,
        "is_measurement": False,
    }
