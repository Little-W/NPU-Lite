from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parent
sys.path.insert(0, str(ROOT / "tvm_backend"))
sys.path.insert(0, str(ROOT / "traditional"))

import tvm_relax_backend


ROWS = 17
INNER = 511
COLUMNS = 19


def _input_value(row: int, column: int) -> int:
    return ((row * 5 + column * 3) % 7) - 3


def _weight_value(row: int, column: int) -> int:
    return ((row * 11 + column * 7) % 7) - 3


def _direct_matmul_description() -> dict:
    return {
        "schema_version": 1,
        "attrs": {
            "Codegen": "transformer_npu",
            "global_symbol": "direct_array_projection",
        },
        "inputs": [
            {
                "name": "input",
                "shape": [ROWS, INNER],
                "dtype": "int8",
            }
        ],
        "constants": [
            {
                "name": "weight",
                "shape": [INNER, COLUMNS],
                "dtype": "int8",
                "data": [
                    _weight_value(row, column)
                    for row in range(INNER)
                    for column in range(COLUMNS)
                ],
            }
        ],
        "nodes": [
            {
                "name": "projection",
                "composite": "transformer_npu.matmul",
                "op": "relax.matmul",
                "inputs": ["input", "weight"],
                "outputs": [
                    {
                        "name": "output",
                        "shape": [ROWS, COLUMNS],
                        "dtype": "int32",
                    }
                ],
                "attrs": {"out_dtype": "int32", "output_shift": 0},
            }
        ],
        "outputs": [
            {
                "name": "output",
                "shape": [ROWS, COLUMNS],
                "dtype": "int32",
            }
        ],
    }


class TvmDirectArrayCModelEndToEndTests(unittest.TestCase):
    def test_generated_direct_array_entry_packs_and_restores_panels(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")

        cmodel = REPOSITORY / "cmodel"
        driver = REPOSITORY / "driver"
        common = cmodel / "examples" / "common"
        subprocess.run(
            [make, "-C", str(cmodel), "build/libnpu_cmodel.a"],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [make, "-C", str(driver), "build/libnpu_driver.a"],
            check=True,
            capture_output=True,
            text=True,
        )

        temporary_root = REPOSITORY / ".work" / "tvm_direct_array_temp"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as temporary:
            output_directory = Path(temporary)
            callback = tvm_relax_backend.make_artifact_callback(
                artifact_dir=output_directory,
                emit_raw=True,
                embed_artifacts=False,
            )
            artifact = callback(
                _direct_matmul_description(),
                {
                    "array_rows": 16,
                    "array_cols": 16,
                    "direct_array_enable": 1,
                },
            )
            key = artifact["artifact_key"]
            entry_symbol = artifact["entry_symbol"]
            package = f"{key}_model"
            model_source = output_directory / f"{package}.c"
            entry_source = output_directory / f"{key}.tvm_entry.c"
            runtime_json = output_directory / f"{key}.runtime.json"
            runner = output_directory / "tvm_direct_array_cmodel_runner"

            self.assertTrue(model_source.is_file())
            self.assertTrue(entry_source.is_file())
            self.assertIn("DIRECT_GEMM", (output_directory / f"{key}.npuasm.json").read_text(encoding="utf-8"))
            self.assertIn("direct_panels", runtime_json.read_text(encoding="utf-8"))

            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    "-fno-fast-math",
                    "-ffp-contract=off",
                    "-fexcess-precision=standard",
                    f"-DTEST_ENTRY_SYMBOL={entry_symbol}",
                    f"-DTEST_WEIGHT_ENTRY_SYMBOL={entry_symbol}_with_weights",
                    f"-DTEST_MODEL_WEIGHT_SYMBOL={package}_weights",
                    f"-DTEST_MODEL_WEIGHT_BYTES={artifact['weight_bytes']}",
                    "-DTEST_DYNAMIC_INPUT=1",
                    f"-DTEST_INPUT_ROWS={ROWS}",
                    f"-DTEST_INPUT_COLUMNS={INNER}",
                    f"-DTEST_OUTPUT_COLUMNS={COLUMNS}",
                    "-I",
                    str(output_directory),
                    "-I",
                    str(driver / "include"),
                    "-I",
                    str(cmodel / "include"),
                    "-I",
                    str(common),
                    str(ROOT / "tests" / "tvm_aot_cmodel_runner.c"),
                    str(common / "cmodel_driver_backend.c"),
                    str(model_source),
                    str(entry_source),
                    str(driver / "build" / "libnpu_driver.a"),
                    str(cmodel / "build" / "libnpu_cmodel.a"),
                    "-lm",
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            completed = subprocess.run(
                [str(runner)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn(
                f"TVM AOT INT8 MatMul: {ROWS*COLUMNS}/{ROWS*COLUMNS} INT32 outputs correct",
                completed.stdout,
            )


if __name__ == "__main__":
    unittest.main()
