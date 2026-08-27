from __future__ import annotations

import ctypes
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
INNER = 511
COLUMNS = 64
RNG = np.random.default_rng(0x44495245)
INPUT = RNG.integers(-3, 4, size=(ROWS, INNER), dtype=np.int8)
WEIGHT = RNG.integers(-3, 4, size=(INNER, COLUMNS), dtype=np.int8)


def _build_direct_module():
    builder = relax.BlockBuilder()
    input_tensor = relax.Var(
        "input", relax.TensorStructInfo((ROWS, INNER), "int8")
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


@unittest.skipIf(
    tvm is None,
    f"TVM checkout is not importable: {TVM_IMPORT_ERROR}",
)
class TvmDirectArrayRelaxEndToEndTests(unittest.TestCase):
    def test_relax_aot_uses_direct_array_and_restores_row_major_output(self) -> None:
        c_compiler = shutil.which("cc")
        cxx_compiler = shutil.which("c++")
        if c_compiler is None or cxx_compiler is None:
            self.skipTest("C and C++ compilers are required")

        driver = REPOSITORY / "driver"
        cmodel = REPOSITORY / "cmodel"
        common = cmodel / "examples" / "common"
        platform_source = COMPILER / "tests" / "tvm_mixed_host_cmodel_platform.c"
        temporary_root = REPOSITORY / ".work" / "tvm_direct_relax_temp"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as temporary:
            temporary_directory = Path(temporary)
            artifact_directory = temporary_directory / "artifacts"
            base_callback = tvm_relax_backend.make_artifact_callback(
                artifact_dir=artifact_directory,
                emit_raw=True,
                embed_artifacts=False,
            )
            artifacts: list[dict] = []

            def artifact_callback(description, options):
                artifact = base_callback(description, options)
                artifacts.append(artifact)
                return artifact

            previous_callback = set_artifact_callback(artifact_callback)
            try:
                partitioned = partition_for_transformer_npu(
                    _build_direct_module()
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

            self.assertEqual(len(artifacts), 1)
            artifact = artifacts[0]
            key = artifact["artifact_key"]
            model_source = artifact_directory / f"{key}_model.c"
            entry_source = artifact_directory / f"{key}.tvm_entry.c"
            asm_source = artifact_directory / f"{key}.npuasm.json"
            self.assertIn("DIRECT_GEMM", asm_source.read_text(encoding="utf-8"))

            executable = relax.build(
                lowered,
                tvm.target.Target(
                    "llvm" if tvm.runtime.enabled("llvm") else "c"
                ),
            )
            addon_sources = [
                model_source,
                entry_source,
                *sorted((driver / "src").glob("*.c")),
                *sorted((cmodel / "src").glob("*.c")),
                common / "cmodel_driver_backend.c",
                platform_source,
            ]
            library_path = temporary_directory / "tvm_direct_array_relax.so"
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

            native_library = ctypes.CDLL(
                str(library_path), mode=ctypes.RTLD_GLOBAL
            )
            initialize = native_library.tvm_npu_test_platform_init
            initialize.argtypes = []
            initialize.restype = ctypes.c_int
            shutdown = native_library.tvm_npu_test_platform_shutdown
            shutdown.argtypes = []
            shutdown.restype = None
            self.assertEqual(initialize(), 0)
            try:
                loaded = tvm.runtime.load_module(str(library_path))
                vm = relax.VirtualMachine(loaded, tvm.cpu())
                result = vm["main"](tvm.runtime.tensor(INPUT, tvm.cpu()))
                expected = INPUT.astype(np.int32) @ WEIGHT.astype(np.int32)
                np.testing.assert_array_equal(result.numpy(), expected)
            finally:
                shutdown()


if __name__ == "__main__":
    unittest.main()
