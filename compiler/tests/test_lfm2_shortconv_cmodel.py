from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tvm_backend"))
sys.path.insert(0, str(ROOT / "traditional"))

import npu_model_compiler
import tvm_relax_backend


def tensor(name: str, shape: list[int], dtype: str) -> dict:
    return {"name": name, "shape": shape, "dtype": dtype}


def shortconv_description() -> dict:
    float_words = {
        1.0: 0x3F800000,
        2.0: 0x40000000,
        -1.0: -0x40800000,
    }
    scales = [
        float_words[value]
        for _tile in range(4)
        for value in (1.0, 2.0, -1.0)
        for _column in range(256)
    ]
    return {
        "schema_version": 1,
        "attrs": {
            "Codegen": "transformer_npu",
            "global_symbol": "lfm2_shortconv_core",
        },
        "inputs": [
            tensor("state", [4, 3, 256], "int32"),
            tensor("b_gate", [4, 256], "int8"),
            tensor("c_gate", [4, 256], "int8"),
            tensor("x_gate", [4, 256], "int8"),
        ],
        "constants": [
            {
                **tensor("conv_scales", [4, 3, 256], "int32"),
                "data": scales,
            }
        ],
        "nodes": [
            {
                "name": "input_gate_mul",
                "op": "relax.multiply",
                "inputs": ["b_gate", "x_gate"],
                "outputs": [tensor("new_values", [4, 256], "int32")],
            },
            {
                "name": "update_state",
                "op": "transformer_npu.shortconv_state_update",
                "inputs": ["state", "new_values"],
                "outputs": [tensor("next_state", [4, 3, 256], "int32")],
            },
            {
                "name": "depthwise_conv",
                "op": "transformer_npu.fp32_reduce_mac",
                "inputs": ["next_state", "conv_scales"],
                "outputs": [tensor("conv_fp32", [4, 256], "int32")],
            },
            {
                "name": "quantize_conv",
                "op": "transformer_npu.fp32_requantize",
                "inputs": ["conv_fp32"],
                "outputs": [tensor("conv_int8", [4, 256], "int8")],
                "attrs": {
                    "output_scale": 1.0,
                    "output_zero_point": 0,
                },
            },
            {
                "name": "output_gate_mul",
                "op": "relax.multiply",
                "inputs": ["c_gate", "conv_int8"],
                "outputs": [tensor("gated_output", [4, 256], "int32")],
            },
            {
                "name": "quantize_output",
                "op": "transformer_npu.requantize",
                "inputs": ["gated_output"],
                "outputs": [tensor("output_int8", [4, 256], "int8")],
                "attrs": {
                    "accumulator_scale": 0.5,
                    "output_scale": 1.0,
                    "output_zero_point": 0,
                },
            },
        ],
        "outputs": ["next_state", "conv_fp32", "output_int8"],
    }


class LFM2ShortConvCModelTests(unittest.TestCase):
    def test_tvm_generated_shortconv_core_runs_in_cmodel(self) -> None:
        c_compiler = shutil.which("cc")
        make = shutil.which("make")
        if c_compiler is None or make is None:
            self.skipTest("C compiler or make is unavailable")

        repository = ROOT.parent
        cmodel = repository / "cmodel"
        cmodel_library = cmodel / "build" / "libnpu_cmodel.a"
        subprocess.run(
            [make, "-C", str(cmodel), "build/libnpu_cmodel.a"],
            check=True,
            capture_output=True,
            text=True,
        )

        with tempfile.TemporaryDirectory() as temporary:
            case_directory = Path(temporary)
            source_path = case_directory / "shortconv.json"
            source_path.write_text(
                json.dumps(shortconv_description()), encoding="utf-8"
            )
            files, result = tvm_relax_backend.output_artifacts(
                source_path,
                npu_model_compiler.TargetConfig(),
                False,
            )
            for name, content in files.items():
                (case_directory / name).write_bytes(content)

            state_copies = [
                task
                for task in result.tasks
                if task.high_level_node == "update_state"
                and task.opcode == "COPY_1D"
            ]
            reductions = [
                task
                for task in result.tasks
                if task.high_level_node == "depthwise_conv"
                and task.opcode == "FP32_REDUCE_MAC"
            ]
            self.assertEqual(len(state_copies), 12)
            self.assertEqual(len(reductions), 4)
            for node_name in ("input_gate_mul", "output_gate_mul"):
                self.assertEqual(
                    sum(
                        task.opcode == "MUL"
                        and task.high_level_node == node_name
                        for task in result.tasks
                    ),
                    32,
                )
            self.assertTrue(
                any(
                    task.high_level_node == "quantize_conv"
                    and task.opcode == "FP32_REQUANTIZE"
                    for task in result.tasks
                )
            )
            self.assertTrue(
                any(
                    task.high_level_node == "quantize_output"
                    and task.opcode == "REQUANTIZE"
                    for task in result.tasks
                )
            )

            runner = case_directory / "shortconv_runner"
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
                    "-I",
                    str(cmodel / "include"),
                    "-I",
                    str(case_directory),
                    str(ROOT / "tests" / "lfm2_shortconv_cmodel_runner.c"),
                    str(case_directory / "shortconv_model.c"),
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
                "LFM2 full ShortConv core: 1024/1024 channels correct",
                completed.stdout,
            )
            self.assertIn("cycles=125495", completed.stdout)


if __name__ == "__main__":
    unittest.main()
