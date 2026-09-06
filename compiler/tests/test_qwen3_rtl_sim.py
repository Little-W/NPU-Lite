from __future__ import annotations

import ctypes
import os
import pty
import subprocess
import sys
import termios
import unittest
from pathlib import Path

import numpy as np


COMPILER = Path(__file__).resolve().parents[1]
EXAMPLE = COMPILER / "examples" / "qwen3_int8"
for candidate in (
    EXAMPLE,
    COMPILER / "traditional",
    COMPILER / "tvm_backend",
):
    sys.path.insert(0, str(candidate))

from run import (  # noqa: E402
    CModelRuntime,
    QwenInt8Error,
    RelaxMatmulTemplates,
    _DLTensor,
    _RuntimeModel,
    pack_matrix_b,
)


RTL_LIBRARY = os.environ.get("QWEN3_RTL_SIM_LIBRARY")
CMODEL_LIBRARY = os.environ.get("QWEN3_CMODEL_LIBRARY")


@unittest.skipUnless(
    RTL_LIBRARY and CMODEL_LIBRARY,
    "set QWEN3_RTL_SIM_LIBRARY and QWEN3_CMODEL_LIBRARY to run RTL simulation",
)
class Qwen3RtlSimTests(unittest.TestCase):
    def test_batched_control_preserves_rtl_cycles_and_reduces_exchanges(self) -> None:
        from benchmark_rtl_sim import benchmark

        legacy = benchmark(1, 32, 16, 0, direct=False, batch_control=False)
        batched = benchmark(1, 32, 16, 0, direct=False, batch_control=True)
        for key in ("cycles", "dma_read_bytes", "dma_write_bytes",
                    "dma_busy_cycles", "matrix_busy_cycles", "scalar_issue_cycles"):
            self.assertEqual(legacy[key], batched[key], key)
        self.assertLess(batched["control_exchanges"], legacy["control_exchanges"] / 2)
        self.assertGreater(batched["scalar_issue_cycles"], 0)
        print(f"QWEN3_CONTROL legacy={legacy['control_exchanges']} "
              f"batched={batched['control_exchanges']} cycles={batched['cycles']}")

    def test_direct_prefill_k_tail_runs_through_rtl(self) -> None:
        from benchmark_rtl_sim import benchmark

        result = benchmark(16, 19, 32, 32, direct=True, batch_control=True)
        self.assertEqual(result["direct_commands"], 2)
        self.assertEqual(result["direct_compute_cycles"], 160)
        self.assertEqual(result["scalar_issue_cycles"], 0)
        self.assertAlmostEqual(result["direct_multiply_slot_utilization"], 19 / 20)

    def test_vcs_process_does_not_modify_terminal_mode(self) -> None:
        script = """
import ctypes
import sys
import termios

ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)
rtl = ctypes.CDLL(sys.argv[2])
rtl.qwen3_rtl_sim_platform_init.argtypes = []
rtl.qwen3_rtl_sim_platform_init.restype = ctypes.c_int
rtl.qwen3_rtl_sim_platform_shutdown.argtypes = []
rtl.qwen3_rtl_sim_platform_shutdown.restype = None
before = termios.tcgetattr(0)
if rtl.qwen3_rtl_sim_platform_init() != 0:
    raise SystemExit(2)
during = termios.tcgetattr(0)
rtl.qwen3_rtl_sim_platform_shutdown()
after = termios.tcgetattr(0)
if before != during or before != after:
    raise SystemExit(3)
"""
        master, slave = pty.openpty()
        try:
            before = termios.tcgetattr(slave)
            process = subprocess.run(
                [sys.executable, "-c", script, CMODEL_LIBRARY, RTL_LIBRARY],
                stdin=slave,
                stdout=slave,
                stderr=slave,
                check=False,
                timeout=90,
            )
            after = termios.tcgetattr(slave)
        finally:
            os.close(master)
            os.close(slave)
        self.assertEqual(process.returncode, 0)
        self.assertEqual(after, before)

    def test_complete_matmul_runs_through_rtl_and_reports_cycles(self) -> None:
        runtime_library = ctypes.CDLL(CMODEL_LIBRARY, mode=ctypes.RTLD_GLOBAL)
        runtime_library.npu_tvm_runtime_invoke.argtypes = [
            ctypes.POINTER(_RuntimeModel),
            ctypes.POINTER(ctypes.POINTER(_DLTensor)),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(_DLTensor)),
            ctypes.c_int32,
        ]
        runtime_library.npu_tvm_runtime_invoke.restype = ctypes.c_int32

        rtl_library = ctypes.CDLL(RTL_LIBRARY)
        rtl_library.qwen3_rtl_sim_platform_init.argtypes = []
        rtl_library.qwen3_rtl_sim_platform_init.restype = ctypes.c_int
        rtl_library.qwen3_rtl_sim_platform_shutdown.argtypes = []
        rtl_library.qwen3_rtl_sim_platform_shutdown.restype = None
        rtl_library.qwen3_rtl_sim_cycles.argtypes = []
        rtl_library.qwen3_rtl_sim_cycles.restype = ctypes.c_uint64
        rtl_library.qwen3_rtl_sim_last_error.argtypes = []
        rtl_library.qwen3_rtl_sim_last_error.restype = ctypes.c_char_p
        for counter in (
            "memory_reads",
            "memory_writes",
            "last_query",
            "last_query_argument",
            "last_query_snapshot",
            "last_task_error",
            "last_submit_error",
        ):
            function = getattr(rtl_library, f"qwen3_rtl_sim_{counter}")
            function.argtypes = []
            function.restype = ctypes.c_uint64
        rtl_library.qwen3_rtl_sim_protocol_error.argtypes = []
        rtl_library.qwen3_rtl_sim_protocol_error.restype = ctypes.c_int

        status = rtl_library.qwen3_rtl_sim_platform_init()
        if status != 0:
            detail = rtl_library.qwen3_rtl_sim_last_error()
            self.fail(
                "RTL platform initialization failed: "
                + (detail.decode("utf-8") if detail else "unknown error")
            )
        try:
            template = RelaxMatmulTemplates().get(1, 16, 8)
            source = np.array(
                [[3, -2, 1, 4, -3, 2, 0, 1, -1, 2, 3, -4, 1, 0, 2, -2]],
                dtype=np.int8,
            )
            weight = np.arange(-64, 64, dtype=np.int8).reshape(16, 8)
            constants = template.constant_image(pack_matrix_b(weight))

            runtime = CModelRuntime.__new__(CModelRuntime)
            runtime._library = runtime_library
            runtime._closed = False
            start_cycles = int(rtl_library.qwen3_rtl_sim_cycles())
            try:
                outputs = runtime.invoke_many(template.result, constants, [source])
            except QwenInt8Error as error:
                detail = rtl_library.qwen3_rtl_sim_last_error()
                counters = {
                    name: int(getattr(rtl_library, f"qwen3_rtl_sim_{name}")())
                    for name in (
                        "memory_reads",
                        "memory_writes",
                        "last_query",
                        "last_query_argument",
                        "last_query_snapshot",
                        "last_task_error",
                        "last_submit_error",
                    )
                }
                counters["protocol_error"] = int(
                    rtl_library.qwen3_rtl_sim_protocol_error()
                )
                counters["cycles"] = int(rtl_library.qwen3_rtl_sim_cycles())
                self.fail(
                    f"{error}; RTL detail: "
                    + (detail.decode("utf-8") if detail else "none")
                    + f"; RTL counters: {counters}"
                )
            elapsed_cycles = int(rtl_library.qwen3_rtl_sim_cycles()) - start_cycles

            expected = source.astype(np.int32) @ weight.astype(np.int32)
            self.assertEqual(len(outputs), 1)
            np.testing.assert_array_equal(outputs[0], expected)
            self.assertGreater(elapsed_cycles, 0)
            self.assertEqual(
                int(rtl_library.qwen3_rtl_sim_last_task_error()), 0
            )
            self.assertEqual(
                int(rtl_library.qwen3_rtl_sim_last_submit_error()), 0
            )
            print(f"QWEN3_RTL_SIM cycles={elapsed_cycles}")
        finally:
            rtl_library.qwen3_rtl_sim_platform_shutdown()


if __name__ == "__main__":
    unittest.main()
