from __future__ import annotations

import ctypes
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


COMPILER = Path(__file__).resolve().parents[1]
REPOSITORY = COMPILER.parent
sys.path.insert(0, str(COMPILER / "tvm_backend"))
sys.path.insert(0, str(COMPILER / "traditional"))
sys.path.insert(0, str(COMPILER / "tests"))

from test_tvm_mixed_host_cmodel_e2e import (  # noqa: E402
    _make_joint_fcompile,
    _tvm_runtime_libraries,
)
import tvm_relax_backend  # noqa: E402

try:
    import tvm  # noqa: E402
    from tvm import relax  # noqa: E402
    from tvm.relax.backend.contrib.transformer_npu import (  # noqa: E402
        partition_for_transformer_npu,
        set_artifact_callback,
    )

    TVM_IMPORT_ERROR: Exception | None = None
except (ImportError, OSError) as error:  # pragma: no cover - environment gate
    tvm = None
    relax = None
    partition_for_transformer_npu = None
    set_artifact_callback = None
    TVM_IMPORT_ERROR = error


ROWS = 64
INNER = 1024
COLS = 64
RNG = np.random.default_rng(0x4E5055)
INPUT = RNG.integers(-3, 4, size=(ROWS, INNER), dtype=np.int8)
WEIGHT = RNG.integers(-3, 4, size=(INNER, COLS), dtype=np.int8)


def _build_large_matmul_module():
    builder = relax.BlockBuilder()
    input_tensor = relax.Var(
        "input",
        relax.TensorType((ROWS, INNER), "int8"),
    )
    weight = relax.const(WEIGHT)
    with builder.function("main", [input_tensor]):
        with builder.dataflow():
            output = builder.emit(
                relax.op.matmul(input_tensor, weight, out_dtype="int32")
            )
            output = builder.emit_output(output)
        builder.emit_func_output(output)
    return builder.get()


def _install_counter_signatures(native_library):
    names = (
        "cycles",
        "core_active_cycles",
        "matrix_mac_active_cycles",
        "matrix_accum_active_cycles",
        "matrix_overlap_cycles",
        "matrix_hazard_stall_cycles",
        "matrix_operand_stall_cycles",
        "submitted_bursts",
        "submitted_beats",
        "responses",
    )
    counters = {}
    for name in names:
        function = getattr(native_library, f"tvm_npu_test_{name}")
        function.argtypes = []
        function.restype = ctypes.c_uint64
        counters[name] = function
    return counters


@unittest.skipIf(
    tvm is None,
    f"TVM checkout is not importable: {TVM_IMPORT_ERROR}",
)
class TvmLargeMatrixCModelEndToEndTests(unittest.TestCase):
    def test_large_matmul_uses_direct_array_at_high_slot_utilization(self) -> None:
        c_compiler = shutil.which("cc")
        cxx_compiler = shutil.which("c++")
        if c_compiler is None or cxx_compiler is None:
            self.skipTest("C and C++ compilers are required")

        driver = REPOSITORY / "driver"
        cmodel = REPOSITORY / "cmodel"
        common = cmodel / "examples" / "common"
        platform_source = COMPILER / "tests" / "tvm_mixed_host_cmodel_platform.c"

        temporary_root = REPOSITORY / ".work" / "tvm_large_matrix_temp"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as temporary:
            temporary_directory = Path(temporary)
            artifact_directory = temporary_directory / "artifacts"
            base_callback = tvm_relax_backend.make_artifact_callback(
                artifact_dir=artifact_directory,
                emit_raw=True,
                embed_artifacts=False,
            )
            descriptions = []
            artifacts = []

            def artifact_callback(description, options):
                descriptions.append(description)
                artifact = base_callback(description, options)
                artifacts.append(artifact)
                return artifact

            previous_callback = set_artifact_callback(artifact_callback)
            try:
                partitioned = partition_for_transformer_npu(
                    _build_large_matmul_module()
                )
                lowered = relax.transform.RunCodegen(
                    {
                        "transformer_npu": {
                            "array_rows": 16,
                            "array_cols": 16,
                            "direct_array_enable": 1,
                        }
                    }
                )(partitioned)
            finally:
                set_artifact_callback(previous_callback)

            self.assertEqual(len(descriptions), 1)
            self.assertEqual(len(artifacts), 1)
            artifact = artifacts[0]
            runtime_path = (
                artifact_directory / f"{artifact['artifact_key']}.runtime.json"
            )
            runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
            direct_operations = [
                operation
                for operation in runtime["operations"]
                if operation["engine"] == "matrix"
                and operation["opcode"] == "DIRECT_GEMM"
            ]
            matrix_operations = [
                operation
                for operation in runtime["operations"]
                if operation["engine"] == "matrix"
            ]
            self.assertEqual(matrix_operations, direct_operations)
            self.assertEqual(len(direct_operations), 16)
            dma_operations = [
                operation
                for operation in runtime["operations"]
                if operation["engine"] == "dma"
            ]
            event_join_operations = [
                operation
                for operation in runtime["operations"]
                if operation["engine"] == "control"
                and operation["opcode"] == "EVENT_JOIN"
            ]
            self.assertEqual(len(dma_operations), 3)
            self.assertEqual(len(event_join_operations), 14)
            self.assertEqual(
                artifact["command_count"],
                len(direct_operations)
                + len(dma_operations)
                + len(event_join_operations),
            )
            self.assertEqual(
                runtime["instruction_schedule"][
                    "constant_prefetch_blocks"
                ],
                1,
            )
            available_mac_slots = sum(
                int(operation["planning"]["m"])
                * int(operation["planning"]["n"])
                * ((int(operation["planning"]["k"]) + 3) // 4)
                * 4
                for operation in direct_operations
            )
            logical_macs = ROWS * INNER * COLS
            slot_utilization = logical_macs / available_mac_slots
            self.assertGreaterEqual(slot_utilization, 0.95)

            model_source = artifact_directory / f"{artifact['artifact_key']}_model.c"
            entry_source = artifact_directory / f"{artifact['artifact_key']}.tvm_entry.c"
            executable = relax.build(
                lowered,
                tvm.target.Target("llvm" if tvm.runtime.enabled("llvm") else "c"),
            )
            addon_sources = [
                model_source,
                entry_source,
                *sorted((driver / "src").glob("*.c")),
                *sorted((cmodel / "src").glob("*.c")),
                common / "cmodel_driver_backend.c",
                platform_source,
            ]
            library_path = temporary_directory / "tvm_large_matrix_cmodel.so"
            export_workspace = temporary_directory / "tvm-export"
            export_workspace.mkdir()
            executable.export_library(
                str(library_path),
                fcompile=_make_joint_fcompile(
                    c_compiler,
                    cxx_compiler,
                    temporary_directory / "objects",
                    _tvm_runtime_libraries(),
                ),
                addons=[str(source) for source in addon_sources],
                workspace_dir=str(export_workspace),
                options=[
                    f"-I{artifact_directory}",
                    f"-I{driver / 'include'}",
                    f"-I{driver / 'src'}",
                    f"-I{cmodel / 'include'}",
                    f"-I{cmodel / 'src'}",
                    f"-I{common}",
                ],
            )

            native_library = ctypes.CDLL(str(library_path), mode=ctypes.RTLD_GLOBAL)
            initialize = native_library.tvm_npu_test_platform_init
            initialize.argtypes = []
            initialize.restype = ctypes.c_int
            shutdown = native_library.tvm_npu_test_platform_shutdown
            shutdown.argtypes = []
            shutdown.restype = None
            counters = _install_counter_signatures(native_library)

            self.assertEqual(initialize(), 0)
            try:
                loaded = tvm.runtime.load_module(str(library_path))
                vm = relax.VirtualMachine(loaded, tvm.cpu())
                result = vm["main"](tvm.runtime.tensor(INPUT, tvm.cpu()))
                expected = INPUT.astype(np.int32) @ WEIGHT.astype(np.int32)
                np.testing.assert_array_equal(result.numpy(), expected)

                values = {name: int(function()) for name, function in counters.items()}
                self.assertGreater(values["cycles"], 0)
                self.assertGreater(values["core_active_cycles"], 0)
                self.assertGreater(values["matrix_mac_active_cycles"], 0)
                self.assertGreater(values["submitted_bursts"], 0)
                self.assertGreater(values["responses"], 0)

                matrix_active = (
                    values["matrix_mac_active_cycles"]
                    + values["matrix_accum_active_cycles"]
                    - values["matrix_overlap_cycles"]
                )
                e2e_cycles = values["cycles"]
                matrix_time_share = matrix_active / e2e_cycles
                ideal_compute_cycles = (
                    logical_macs + 1024 - 1
                ) // 1024
                compulsory_memory_bytes = (
                    INPUT.nbytes + WEIGHT.nbytes + expected.nbytes
                )
                compulsory_memory_cycles = (
                    compulsory_memory_bytes + 8 - 1
                ) // 8
                roofline_time_share_ceiling = (
                    ideal_compute_cycles
                    / max(ideal_compute_cycles, compulsory_memory_cycles)
                )
                self.assertEqual(
                    values["matrix_operand_stall_cycles"],
                    0,
                    "the grouped L1 schedule must not stall Matrix operand service",
                )
                report = {
                    "source": "TVM Relax",
                    "shape": [ROWS, INNER, COLS],
                    "command_count": int(artifact["command_count"]),
                    "e2e_cycles": e2e_cycles,
                    "matrix_active_cycles": matrix_active,
                    "matrix_mac_active_cycles": values["matrix_mac_active_cycles"],
                    "matrix_accum_active_cycles": values["matrix_accum_active_cycles"],
                    "matrix_overlap_cycles": values["matrix_overlap_cycles"],
                    "matrix_hazard_stall_cycles": values["matrix_hazard_stall_cycles"],
                    "matrix_operand_stall_cycles": values["matrix_operand_stall_cycles"],
                    "direct_command_count": len(direct_operations),
                    "logical_macs": logical_macs,
                    "available_mac_slots": available_mac_slots,
                    "direct_array_slot_utilization": slot_utilization,
                    "matrix_path_time_share": matrix_time_share,
                    "ideal_compute_cycles": ideal_compute_cycles,
                    "compulsory_memory_bytes": compulsory_memory_bytes,
                    "compulsory_memory_cycles": compulsory_memory_cycles,
                    "roofline_matrix_time_share_ceiling": (
                        roofline_time_share_ceiling
                    ),
                    "counter_snapshot": values,
                }
                report_path = REPOSITORY / ".work" / "tvm_cmodel_large_matrix_utilization.json"
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(
                    json.dumps(report, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                print(
                    "TVM_CMODEL_LARGE_MATRIX_UTILIZATION "
                    f"shape={ROWS}x{INNER}x{COLS} "
                    f"commands={artifact['command_count']} "
                    f"e2e_cycles={e2e_cycles} "
                    f"matrix_active_cycles={matrix_active} "
                    f"slot={slot_utilization:.6f} "
                    f"matrix_time_share={matrix_time_share:.6f} "
                    f"roofline_ceiling={roofline_time_share_ceiling:.6f} "
                    f"report={report_path}"
                )
            finally:
                shutdown()


if __name__ == "__main__":
    unittest.main()
