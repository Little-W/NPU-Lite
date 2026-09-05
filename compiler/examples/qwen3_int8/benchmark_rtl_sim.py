"""Verify and profile Qwen-shaped MatMul programs on the complete VCS RTL."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import resource
import time
from pathlib import Path

import numpy as np

from run import CModelRuntime, RelaxMatmulTemplates, REPOSITORY, _DLTensor, _RuntimeModel, pack_matrix_b


def benchmark(rows: int, inner: int, columns: int, column_block: int,
              *, direct: bool, batch_control: bool) -> dict:
    templates = RelaxMatmulTemplates(direct_array_enable=direct)
    source = (np.arange(rows * inner) % 17 - 8).astype(np.int8).reshape(rows, inner)
    weight = (np.arange(inner * columns) % 23 - 11).astype(np.int8).reshape(inner, columns)
    blocks = []
    for start in range(0, columns, column_block or columns):
        block = weight[:, start:start + (column_block or columns)]
        template = templates.get(rows, inner, block.shape[1])
        blocks.append((template, template.constant_image(pack_matrix_b(block))))
    build = REPOSITORY / ".work/qwen3_int8"
    runtime_library = ctypes.CDLL(os.environ.get(
        "QWEN3_CMODEL_LIBRARY", str(build / "libqwen3_cmodel.so")), mode=ctypes.RTLD_GLOBAL)
    runtime_library.npu_tvm_runtime_invoke.argtypes = [
        ctypes.POINTER(_RuntimeModel), ctypes.POINTER(ctypes.POINTER(_DLTensor)),
        ctypes.c_int32, ctypes.POINTER(ctypes.POINTER(_DLTensor)), ctypes.c_int32,
    ]
    runtime_library.npu_tvm_runtime_invoke.restype = ctypes.c_int32
    rtl = ctypes.CDLL(os.environ.get("QWEN3_RTL_SIM_LIBRARY", str(build / "libqwen3_rtl_sim.so")))
    rtl.qwen3_rtl_sim_platform_init.restype = ctypes.c_int
    rtl.qwen3_rtl_sim_platform_shutdown.restype = None
    rtl.qwen3_rtl_sim_last_error.restype = ctypes.c_char_p
    for name in ("cycles", "memory_reads", "memory_writes", "exchanges",
                 "last_task_error", "last_submit_error"):
        getattr(rtl, f"qwen3_rtl_sim_{name}").restype = ctypes.c_uint64
    rtl.qwen3_rtl_sim_protocol_error.restype = ctypes.c_int
    rtl.qwen3_rtl_sim_profile.argtypes = [ctypes.c_uint32]
    rtl.qwen3_rtl_sim_profile.restype = ctypes.c_uint64
    previous = os.environ.get("QWEN3_RTL_SIM_BATCH_CONTROL")
    previous_simv = os.environ.get("QWEN3_RTL_SIMV")
    os.environ["QWEN3_RTL_SIM_BATCH_CONTROL"] = "1" if batch_control else "0"
    threads = int(os.environ.get("QWEN3_RTL_SIM_THREADS") or "0")
    os.environ.setdefault("QWEN3_RTL_SIMV", str(build / (
        "qwen3_rtl_simv_fgp" if threads else "qwen3_rtl_simv")))
    child_cpu_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start_lifecycle = time.perf_counter()
    try:
        if rtl.qwen3_rtl_sim_platform_init() != 0:
            raise RuntimeError(rtl.qwen3_rtl_sim_last_error().decode())
        runtime = CModelRuntime.__new__(CModelRuntime)
        runtime._library = runtime_library
        runtime._closed = False
        start_cycle = rtl.qwen3_rtl_sim_cycles()
        start_wall = time.perf_counter()
        outputs = [runtime.invoke(template, constants, source) for template, constants in blocks]
        wall = time.perf_counter() - start_wall
        cycles = rtl.qwen3_rtl_sim_cycles() - start_cycle
        exchanges = rtl.qwen3_rtl_sim_exchanges()
        np.testing.assert_array_equal(np.concatenate(outputs, axis=1),
                                      source.astype(np.int32) @ weight.astype(np.int32))
        dma, matrix, compute, scalar = [rtl.qwen3_rtl_sim_profile(i) for i in range(4)]
        if (rtl.qwen3_rtl_sim_protocol_error() or rtl.qwen3_rtl_sim_last_task_error()
                or rtl.qwen3_rtl_sim_last_submit_error() or rtl.qwen3_rtl_sim_last_error()):
            raise RuntimeError("RTL benchmark reported a device or protocol error")
        direct_macs = sum(template.rows * template.inner * template.columns
                          for template, _ in blocks if template.result.runtime["direct_panels"])
        result = {
            "shape_mkn": [rows, inner, columns], "column_block": column_block,
            "direct_enabled": direct, "batch_control": batch_control,
            "fgp_worker_threads": threads, "simulator": os.environ["QWEN3_RTL_SIMV"],
            "runtime_invocations": len(blocks),
            "commands": sum(len(t.result.command_image) // 16 for t, _ in blocks),
            "direct_commands": sum(task.opcode == "DIRECT_GEMM" for t, _ in blocks
                                   for task in t.result.tasks),
            "cycles": cycles, "npu_ms_100mhz": cycles / 100000,
            "wall_seconds": wall, "control_exchanges": exchanges,
            "dma_read_bytes": rtl.qwen3_rtl_sim_memory_reads() * 8,
            "dma_write_bytes": rtl.qwen3_rtl_sim_memory_writes() * 8,
            "dma_busy_cycles": dma, "matrix_busy_cycles": matrix,
            "direct_compute_cycles": compute, "scalar_issue_cycles": scalar,
            "direct_multiply_slot_utilization": direct_macs / (compute * 1024) if compute else None,
            "direct_compute_over_matrix_busy": compute / matrix if compute else None,
            "useful_macs_over_direct_peak_cycles": rows * inner * columns / (cycles * 1024),
            "integer_reference_match": True,
        }
    finally:
        rtl.qwen3_rtl_sim_platform_shutdown()
        if previous is None:
            os.environ.pop("QWEN3_RTL_SIM_BATCH_CONTROL", None)
        else:
            os.environ["QWEN3_RTL_SIM_BATCH_CONTROL"] = previous
        if previous_simv is None:
            os.environ.pop("QWEN3_RTL_SIMV", None)
    child_cpu_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    child_cpu = (child_cpu_after.ru_utime + child_cpu_after.ru_stime
                 - child_cpu_before.ru_utime - child_cpu_before.ru_stime)
    lifecycle_wall = time.perf_counter() - start_lifecycle
    result.update(simulator_lifecycle_wall_seconds=lifecycle_wall,
                  simulator_child_cpu_seconds=child_cpu,
                  simulator_lifecycle_mean_cpu_cores=child_cpu / lifecycle_wall)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--inner", type=int, default=1024)
    parser.add_argument("--columns", type=int, default=384)
    parser.add_argument("--column-block", type=int, default=64)
    parser.add_argument("--scalar", action="store_true")
    parser.add_argument("--legacy-control", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.rows, args.inner, args.columns) < 1 or args.column_block < 0:
        parser.error("matrix dimensions must be positive; column block must be nonnegative")
    result = benchmark(args.rows, args.inner, args.columns, args.column_block,
                       direct=not args.scalar, batch_control=not args.legacy_control)
    encoded = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    print(encoded, end="", flush=True)


if __name__ == "__main__":
    main()
