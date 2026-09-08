from __future__ import annotations

import json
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


def int8_matmul_description() -> dict:
    return {
        "schema_version": 1,
        "attrs": {
            "Codegen": "transformer_npu",
            "global_symbol": "fused_int8_projection",
        },
        "inputs": [
            {
                "name": "input",
                "shape": [2, 3],
                "dtype": "int8",
            }
        ],
        "constants": [
            {
                "name": "weight",
                "shape": [3, 4],
                "dtype": "int8",
                "data": [
                    2,
                    -1,
                    3,
                    0,
                    -4,
                    5,
                    1,
                    2,
                    6,
                    2,
                    -3,
                    4,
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
                        "shape": [2, 4],
                        "dtype": "int32",
                    }
                ],
                "attrs": {
                    "out_dtype": "int32",
                    "output_shift": 0,
                },
            }
        ],
        "outputs": [
            {
                "name": "output",
                "shape": [2, 4],
                "dtype": "int32",
            }
        ],
    }


def int8_qmatmul_description() -> dict:
    return {
        "schema_version": 1,
        "attrs": {
            "Codegen": "transformer_npu",
            "global_symbol": "fused_int8_qprojection",
        },
        "inputs": [
            {
                "name": "input",
                "shape": [2, 3],
                "dtype": "int8",
            }
        ],
        "constants": [
            {
                "name": "weight",
                "shape": [3, 4],
                "dtype": "int8",
                "data": [
                    2,
                    -1,
                    3,
                    0,
                    -4,
                    5,
                    1,
                    2,
                    6,
                    2,
                    -3,
                    4,
                ],
            }
        ],
        "nodes": [
            {
                "name": "projection_accumulator",
                "composite": "transformer_npu.matmul",
                "op": "relax.matmul",
                "inputs": ["input", "weight"],
                "outputs": [
                    {
                        "name": "accumulator",
                        "shape": [2, 4],
                        "dtype": "int32",
                    }
                ],
                "attrs": {
                    "out_dtype": "int32",
                    "output_shift": 0,
                },
            },
            {
                "name": "projection",
                "composite": "transformer_npu.qrequant",
                "op": "transformer_npu.requantize",
                "inputs": ["accumulator"],
                "outputs": [
                    {
                        "name": "output",
                        "shape": [2, 4],
                        "dtype": "int8",
                    }
                ],
                "attrs": {
                    "accumulator_scale": 0.25,
                    "output_scale": 1.0,
                    "output_zero_point": 0,
                    "activation_min": -10,
                    "activation_max": 10,
                },
            },
        ],
        "outputs": ["output"],
    }


def int8_qadd_description() -> dict:
    return {
        "schema_version": 1,
        "attrs": {
            "Codegen": "transformer_npu",
            "global_symbol": "fused_int8_qadd",
        },
        "inputs": [
            {"name": "left", "shape": [2, 4], "dtype": "int8"},
            {"name": "right", "shape": [2, 4], "dtype": "int8"},
        ],
        "constants": [],
        "nodes": [
            {
                "name": "qadd",
                "composite": "transformer_npu.qadd",
                "op": "relax.add",
                "inputs": ["left", "right"],
                "outputs": [
                    {"name": "output", "shape": [2, 4], "dtype": "int8"}
                ],
                "attrs": {
                    "input0_scale": 0.5,
                    "input0_zero_point": 3,
                    "input1_scale": 0.25,
                    "input1_zero_point": 1,
                    "output_scale": 1.0,
                    "output_zero_point": 0,
                    "activation_min": 0,
                    "activation_max": 6,
                },
            }
        ],
        "outputs": ["output"],
    }


def int8_qmul_description() -> dict:
    return {
        "schema_version": 1,
        "attrs": {
            "Codegen": "transformer_npu",
            "global_symbol": "fused_int8_qmul",
        },
        "inputs": [
            {"name": "left", "shape": [2, 4], "dtype": "int8"},
            {"name": "right", "shape": [2, 4], "dtype": "int8"},
        ],
        "constants": [],
        "nodes": [
            {
                "name": "qmul",
                "composite": "transformer_npu.qmul",
                "op": "relax.multiply",
                "inputs": ["left", "right"],
                "outputs": [
                    {"name": "output", "shape": [2, 4], "dtype": "int8"}
                ],
                "attrs": {
                    "input0_scale": 0.5,
                    "input0_zero_point": 3,
                    "input1_scale": 0.25,
                    "input1_zero_point": 1,
                    "output_scale": 0.5,
                    "output_zero_point": -2,
                    "activation_min": -100,
                    "activation_max": 100,
                },
            }
        ],
        "outputs": ["output"],
    }


def int8_qsigmoid_description() -> dict:
    return {
        "schema_version": 1,
        "attrs": {
            "Codegen": "transformer_npu",
            "global_symbol": "fused_int8_qsigmoid",
        },
        "inputs": [
            {"name": "input", "shape": [2, 4], "dtype": "int8"},
        ],
        "constants": [],
        "nodes": [
            {
                "name": "qsigmoid",
                "composite": "transformer_npu.qsigmoid",
                "op": "relax.sigmoid",
                "inputs": ["input"],
                "outputs": [
                    {"name": "output", "shape": [2, 4], "dtype": "int8"}
                ],
                "attrs": {
                    "input_scale": 1.0,
                    "input_zero_point": 10,
                    "output_scale": 0.00390625,
                    "output_zero_point": -128,
                    "clip_min": -16.0,
                    "clip_max": 16.0,
                },
            }
        ],
        "outputs": ["output"],
    }


def int8_qsoftmax_description() -> dict:
    return {
        "schema_version": 1,
        "attrs": {
            "Codegen": "transformer_npu",
            "global_symbol": "fused_int8_qsoftmax",
        },
        "inputs": [
            {"name": "input", "shape": [2, 4], "dtype": "int8"},
        ],
        "constants": [],
        "nodes": [
            {
                "name": "qsoftmax",
                "composite": "transformer_npu.qsoftmax",
                "op": "relax.nn.softmax",
                "inputs": ["input"],
                "outputs": [
                    {"name": "output", "shape": [2, 4], "dtype": "int8"}
                ],
                "attrs": {
                    "axis": -1,
                    "input_scale": 0.3,
                    "input_zero_point": -7,
                    "output_scale": 0.00390625,
                    "output_zero_point": -128,
                },
            }
        ],
        "outputs": ["output"],
    }


def int8_qlayernorm_description() -> dict:
    return {
        "schema_version": 1,
        "attrs": {
            "Codegen": "transformer_npu",
            "global_symbol": "fused_int8_qlayernorm",
        },
        "inputs": [
            {"name": "input", "shape": [2, 4], "dtype": "int8"},
        ],
        "constants": [
            {
                "name": "gamma",
                "shape": [4],
                "dtype": "int8",
                "data": [4, 4, 4, 4],
            },
            {
                "name": "beta",
                "shape": [4],
                "dtype": "int8",
                "data": [-2, -2, -2, -2],
            },
        ],
        "nodes": [
            {
                "name": "qlayernorm",
                "composite": "transformer_npu.qlayernorm",
                "op": "relax.nn.layer_norm",
                "inputs": ["input", "gamma", "beta"],
                "outputs": [
                    {"name": "output", "shape": [2, 4], "dtype": "int8"}
                ],
                "attrs": {
                    "axes": [-1],
                    "epsilon": 1.0e-4,
                    "center": True,
                    "scale": True,
                    "input_scale": 1.0,
                    "input_zero_point": 5,
                    "gamma_scale": 1.0,
                    "gamma_zero_point": 3,
                    "beta_scale": 1.0,
                    "beta_zero_point": -2,
                    "output_scale": 1.0,
                    "output_zero_point": 10,
                },
            }
        ],
        "outputs": ["output"],
    }


class TvmAotCModelEndToEndTests(unittest.TestCase):
    def test_quantized_matmul_runs_through_driver_and_cmodel(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")

        cmodel = REPOSITORY / "cmodel"
        driver = REPOSITORY / "driver"
        common = cmodel / "examples" / "common"
        cmodel_library = cmodel / "build" / "libnpu_cmodel.a"
        driver_library = driver / "build" / "libnpu_driver.a"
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

        with tempfile.TemporaryDirectory() as temporary:
            output_directory = Path(temporary)
            callback = tvm_relax_backend.make_artifact_callback(
                artifact_dir=output_directory,
                emit_raw=False,
                embed_artifacts=False,
            )
            artifact = callback(int8_qmatmul_description(), {})
            key = artifact["artifact_key"]
            entry_symbol = artifact["entry_symbol"]
            runner = output_directory / "tvm_qmatmul_cmodel_runner"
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
                    "-DTEST_QMATMUL=1",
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
                    str(output_directory / f"{key}_model.c"),
                    str(output_directory / f"{key}.tvm_entry.c"),
                    str(driver_library),
                    str(cmodel_library),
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
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                completed.returncode,
                0,
                msg=completed.stdout + completed.stderr,
            )
            self.assertIn(
                "TVM AOT INT8 quantized MatMul: 8/8 outputs correct",
                completed.stdout,
            )

    def test_external_resident_weights_run_without_init_copy(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")

        cmodel = REPOSITORY / "cmodel"
        driver = REPOSITORY / "driver"
        common = cmodel / "examples" / "common"
        cmodel_library = cmodel / "build" / "libnpu_cmodel.a"
        driver_library = driver / "build" / "libnpu_driver.a"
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

        with tempfile.TemporaryDirectory() as temporary:
            output_directory = Path(temporary)
            artifact = tvm_relax_backend.make_artifact_callback(
                artifact_dir=output_directory,
                embed_artifacts=False,
                external_weights=True,
            )(int8_matmul_description(), {})
            key = artifact["artifact_key"]
            manifest = json.loads(
                (output_directory / f"{key}.manifest.json").read_text()
            )
            generated = manifest["generated_entry"]
            runner = output_directory / "external_weight_runner"
            subprocess.run(
                [
                    c_compiler,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    f"-DTEST_GENERATED_INIT_SYMBOL={artifact['generated_init_symbol']}",
                    f"-DTEST_GENERATED_RUN_TOKEN_SYMBOL={artifact['generated_run_token_symbol']}",
                    f"-DTEST_GENERATED_DEINIT_SYMBOL={artifact['generated_deinit_symbol']}",
                    f"-DTEST_WEIGHT_BYTES={artifact['weight_bytes']}",
                    f"-DTEST_WEIGHT_REGION_OFFSET={generated['weight_region_offset']}",
                    f"-DTEST_WEIGHT_REGION_BYTES={generated['weight_region_bytes']}",
                    "-I",
                    str(output_directory),
                    "-I",
                    str(driver / "include"),
                    "-I",
                    str(cmodel / "include"),
                    "-I",
                    str(common),
                    str(
                        ROOT
                        / "tests"
                        / "tvm_external_weight_generated_aot_runner.c"
                    ),
                    str(ROOT / "tests" / "tvm_generated_cmodel_platform.c"),
                    str(common / "cmodel_driver_backend.c"),
                    str(output_directory / f"{key}_model.c"),
                    str(output_directory / f"{key}.generated_entry.c"),
                    str(driver_library),
                    str(cmodel_library),
                    "-lm",
                    "-o",
                    str(runner),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            completed = subprocess.run(
                [str(runner), str(output_directory / f"{key}.const.bin")],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                completed.returncode,
                0,
                completed.stdout + completed.stderr,
            )
            self.assertIn(
                "2/2 external-resident weight tokens correct",
                completed.stdout,
            )

    def test_fixed_point_mul_runs_through_driver_and_cmodel(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")

        cmodel = REPOSITORY / "cmodel"
        driver = REPOSITORY / "driver"
        common = cmodel / "examples" / "common"
        cmodel_library = cmodel / "build" / "libnpu_cmodel.a"
        driver_library = driver / "build" / "libnpu_driver.a"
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

        with tempfile.TemporaryDirectory() as temporary:
            output_directory = Path(temporary)
            callback = tvm_relax_backend.make_artifact_callback(
                artifact_dir=output_directory,
                emit_raw=False,
                embed_artifacts=False,
            )
            artifact = callback(int8_qmul_description(), {})
            key = artifact["artifact_key"]
            entry_symbol = artifact["entry_symbol"]
            runner = output_directory / "tvm_qmul_cmodel_runner"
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
                    "-DTEST_QMUL=1",
                    "-DTEST_INPUT_COLUMNS=4",
                    "-DTEST_OUTPUT_COLUMNS=4",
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
                    str(output_directory / f"{key}_model.c"),
                    str(output_directory / f"{key}.tvm_entry.c"),
                    str(driver_library),
                    str(cmodel_library),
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
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                completed.returncode,
                0,
                msg=completed.stdout + completed.stderr,
            )
            self.assertIn(
                "TVM AOT INT8 fixed-point Mul: 8/8 outputs correct",
                completed.stdout,
            )

    def test_quantized_layernorm_runs_through_driver_and_cmodel(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")

        cmodel = REPOSITORY / "cmodel"
        driver = REPOSITORY / "driver"
        common = cmodel / "examples" / "common"
        cmodel_library = cmodel / "build" / "libnpu_cmodel.a"
        driver_library = driver / "build" / "libnpu_driver.a"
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

        with tempfile.TemporaryDirectory() as temporary:
            output_directory = Path(temporary)
            callback = tvm_relax_backend.make_artifact_callback(
                artifact_dir=output_directory,
                emit_raw=False,
                embed_artifacts=False,
            )
            artifact = callback(int8_qlayernorm_description(), {})
            key = artifact["artifact_key"]
            entry_symbol = artifact["entry_symbol"]
            runner = output_directory / "tvm_qlayernorm_cmodel_runner"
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
                    "-DTEST_QNORM=1",
                    "-DTEST_INPUT_COLUMNS=4",
                    "-DTEST_OUTPUT_COLUMNS=4",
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
                    str(output_directory / f"{key}_model.c"),
                    str(output_directory / f"{key}.tvm_entry.c"),
                    str(driver_library),
                    str(cmodel_library),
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
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                completed.returncode,
                0,
                msg=completed.stdout + completed.stderr,
            )
            self.assertIn(
                "TVM AOT INT8 quantized LayerNorm: 8/8 outputs correct",
                completed.stdout,
            )

    def test_fixed_point_softmax_runs_through_driver_and_cmodel(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")

        cmodel = REPOSITORY / "cmodel"
        driver = REPOSITORY / "driver"
        common = cmodel / "examples" / "common"
        cmodel_library = cmodel / "build" / "libnpu_cmodel.a"
        driver_library = driver / "build" / "libnpu_driver.a"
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

        with tempfile.TemporaryDirectory() as temporary:
            output_directory = Path(temporary)
            callback = tvm_relax_backend.make_artifact_callback(
                artifact_dir=output_directory,
                emit_raw=False,
                embed_artifacts=False,
            )
            artifact = callback(int8_qsoftmax_description(), {})
            key = artifact["artifact_key"]
            entry_symbol = artifact["entry_symbol"]
            runner = output_directory / "tvm_qsoftmax_cmodel_runner"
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
                    "-DTEST_QSOFTMAX=1",
                    "-DTEST_INPUT_COLUMNS=4",
                    "-DTEST_OUTPUT_COLUMNS=4",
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
                    str(output_directory / f"{key}_model.c"),
                    str(output_directory / f"{key}.tvm_entry.c"),
                    str(driver_library),
                    str(cmodel_library),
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
                "TVM AOT INT8 fixed-point Softmax: 8/8 outputs correct",
                completed.stdout,
            )

    def test_fixed_point_sigmoid_runs_through_driver_and_cmodel(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")

        cmodel = REPOSITORY / "cmodel"
        driver = REPOSITORY / "driver"
        common = cmodel / "examples" / "common"
        cmodel_library = cmodel / "build" / "libnpu_cmodel.a"
        driver_library = driver / "build" / "libnpu_driver.a"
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

        with tempfile.TemporaryDirectory() as temporary:
            output_directory = Path(temporary)
            callback = tvm_relax_backend.make_artifact_callback(
                artifact_dir=output_directory,
                emit_raw=False,
                embed_artifacts=False,
            )
            artifact = callback(int8_qsigmoid_description(), {})
            key = artifact["artifact_key"]
            entry_symbol = artifact["entry_symbol"]
            runner = output_directory / "tvm_qsigmoid_cmodel_runner"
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
                    "-DTEST_QACT=1",
                    "-DTEST_INPUT_COLUMNS=4",
                    "-DTEST_OUTPUT_COLUMNS=4",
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
                    str(output_directory / f"{key}_model.c"),
                    str(output_directory / f"{key}.tvm_entry.c"),
                    str(driver_library),
                    str(cmodel_library),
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
                "TVM AOT INT8 fixed-point Sigmoid: 8/8 outputs correct",
                completed.stdout,
            )

    def test_fixed_point_add_runs_through_driver_and_cmodel(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")

        cmodel = REPOSITORY / "cmodel"
        driver = REPOSITORY / "driver"
        common = cmodel / "examples" / "common"
        cmodel_library = cmodel / "build" / "libnpu_cmodel.a"
        driver_library = driver / "build" / "libnpu_driver.a"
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

        with tempfile.TemporaryDirectory() as temporary:
            output_directory = Path(temporary)
            callback = tvm_relax_backend.make_artifact_callback(
                artifact_dir=output_directory,
                emit_raw=False,
                embed_artifacts=False,
            )
            artifact = callback(int8_qadd_description(), {})
            key = artifact["artifact_key"]
            entry_symbol = artifact["entry_symbol"]
            runner = output_directory / "tvm_qadd_cmodel_runner"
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
                    "-DTEST_QADD=1",
                    "-DTEST_INPUT_COLUMNS=4",
                    "-DTEST_OUTPUT_COLUMNS=4",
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
                    str(output_directory / f"{key}_model.c"),
                    str(output_directory / f"{key}.tvm_entry.c"),
                    str(driver_library),
                    str(cmodel_library),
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
                "TVM AOT INT8 fixed-point Add: 8/8 outputs correct",
                completed.stdout,
            )

    def test_generated_aot_package_runs_through_driver_and_cmodel(
        self,
    ) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")

        cmodel = REPOSITORY / "cmodel"
        driver = REPOSITORY / "driver"
        common = cmodel / "examples" / "common"
        cmodel_library = cmodel / "build" / "libnpu_cmodel.a"
        driver_library = driver / "build" / "libnpu_driver.a"
        subprocess.run(
            [
                make,
                "-C",
                str(cmodel),
                "build/libnpu_cmodel.a",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [
                make,
                "-C",
                str(driver),
                "build/libnpu_driver.a",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        with tempfile.TemporaryDirectory() as temporary:
            output_directory = Path(temporary)
            callback = tvm_relax_backend.make_artifact_callback(
                artifact_dir=output_directory,
                emit_raw=False,
                embed_artifacts=False,
            )
            artifact = callback(
                int8_matmul_description(),
                {
                    "array_rows": 16,
                    "array_cols": 16,
                },
            )
            key = artifact["artifact_key"]
            entry_symbol = artifact["entry_symbol"]
            package = f"{key}_model"
            model_source = output_directory / f"{package}.c"
            entry_source = output_directory / f"{key}.tvm_entry.c"
            runner = output_directory / "tvm_aot_cmodel_runner"

            self.assertEqual(artifact["c_source"], "")
            self.assertTrue(model_source.is_file())
            self.assertTrue(entry_source.is_file())
            self.assertGreater(artifact["command_count"], 0)
            self.assertGreater(artifact["weight_bytes"], 0)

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
                    str(driver_library),
                    str(cmodel_library),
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
                "TVM AOT INT8 MatMul: 8/8 INT32 outputs correct",
                completed.stdout,
            )


if __name__ == "__main__":
    unittest.main()
