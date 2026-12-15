from __future__ import annotations
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
import npu_model_compiler as compiler
from compiler.examples.qwen3_int8.host_kernels import (
    ARGMAX,
    FP32_MAC,
    HEAD_NORM_ROPE,
    RMSNORM,
    ROPE,
    SOFTMAX,
    causal_segment_lengths,
    compile_host_template,
    rms_integer_limit,
)
from compiler.examples.qwen3_int8.export_deployment import rope_coefficients
from compiler.examples.qwen3_int8.run import (
    CModelRuntime,
    RelaxMatmulTemplates,
    _build_cmodel_library,
    pack_matrix_b,
)

ROOT = Path(__file__).resolve().parents[2]


class QwenHostKernelTests(unittest.TestCase):
    def test_dependency_free_int8_attention_matmul_template(self):
        query = np.arange(64, dtype=np.int8).reshape(1, 64)
        keys = (
            np.arange(30 * 64, dtype=np.int16).reshape(30, 64) % 17 - 8
        ).astype(np.int8)
        template = RelaxMatmulTemplates(dtype="int8").get(1, 64, 30)
        constants = template.constant_image(
            pack_matrix_b(keys.T, dtype="int8")
        )
        with CModelRuntime() as runtime:
            actual = runtime.invoke(template, constants, query)
        expected = query.astype(np.int32) @ keys.astype(np.int32).T
        np.testing.assert_array_equal(actual, expected)

    def test_raw_binary32_argmax_uses_static_slices_and_first_maximum(self):
        width = 600
        template = compile_host_template(ARGMAX, width)
        operations = [
            operation
            for operation in template.result.assembled_operations
            if operation.engine_opcode == 0x8D
        ]
        self.assertEqual(len(operations), 3)
        self.assertTrue(all((operation.payload >> 13) & 1
                            for operation in operations))
        values = np.linspace(-3.0, 2.0, width, dtype=np.float32)
        values[500] = np.float32(9.0)
        values[501] = np.float32(9.0)
        with CModelRuntime() as runtime:
            actual = runtime.invoke_many(
                template.result,
                template.result.constant_image,
                [values.view(np.int32).reshape(1, width)],
            )[0]
        self.assertEqual(actual.item(), 500)

        vocabulary = compile_host_template(ARGMAX, 151936)
        vocabulary_operations = [
            operation
            for operation in vocabulary.result.assembled_operations
            if operation.engine_opcode == 0x8D
        ]
        self.assertEqual(len(vocabulary_operations), 594)
        self.assertGreater(vocabulary.result.runtime["l1_headroom_bytes"], 0)

    def test_fp32_mac_template_accumulates_matrix_int32_results(self):
        width = 257
        template = compile_host_template(FP32_MAC, width)
        operations = [
            operation
            for operation in template.result.assembled_operations
            if operation.engine_opcode == 0x8B
        ]
        self.assertEqual(len(operations), 2)
        self.assertEqual(template.parameter_segments, ())
        self.assertEqual(len(template.result.runtime["inputs"]), 4)
        source = np.resize(
            np.asarray([1, 2, -3, 4], dtype=np.int32), width
        ).reshape(1, width)
        scale_values = np.full((1, width), 0.5, dtype=np.float32)
        row_scale = np.zeros((1, 4), dtype=np.int32)
        row_scale[0, 0] = np.float32(2.0).view(np.int32)
        accumulator_values = np.ones((1, width), dtype=np.float32)
        with CModelRuntime() as runtime:
            actual = runtime.invoke_many(
                template.result,
                template.result.constant_image,
                [
                    source, scale_values.view(np.int32), row_scale,
                    accumulator_values.view(np.int32),
                ],
            )[0]
        expected = (
            source.astype(np.float32) * scale_values * np.float32(2.0)
            + accumulator_values
        )
        np.testing.assert_array_equal(actual.view(np.float32), expected)

    def test_fp32_mac_template_supports_prefill_rows(self):
        template = compile_host_template(FP32_MAC, 1024, rows=16)
        self.assertEqual(template.rows, 16)
        self.assertEqual(
            [entry["shape"] for entry in template.result.runtime["inputs"]],
            [[16, 1024], [1, 1024], [16, 4], [16, 1024]],
        )

    def test_fp32_mac_broadcasts_feature_and_per_row_scales(self):
        rows, width = 2, 512
        document = {
            "schema_version": 1,
            "model": {"name": "fp32_group_dequant"},
            "inputs": [
                {"name": "x", "shape": [rows, width], "dtype": "int32"},
                {"name": "weight_scale", "shape": [1, width], "dtype": "int32"},
                {"name": "row_scale", "shape": [rows, 4], "dtype": "int32"},
                {"name": "acc", "shape": [rows, width], "dtype": "int32"},
            ],
            "operators": [{
                "name": "scaled_mac",
                "type": "FP32Mac",
                "inputs": ["x", "weight_scale", "row_scale", "acc"],
                "outputs": ["out"],
                "attributes": {"src0_i32": True},
            }],
            "outputs": ["out"],
        }
        program = compiler.compile_model_document(
            document, compiler.TargetConfig(ddr_bytes=1 << 24)
        )
        source = np.resize(
            np.asarray([1, 2, -3, 4], dtype=np.int32), rows * width
        ).reshape(rows, width)
        weight_scale = np.linspace(
            0.25, 0.5, width, dtype=np.float32
        ).reshape(1, width)
        row_scale_values = np.asarray([0.5, 2.0], dtype=np.float32)
        row_scale = np.zeros((rows, 4), dtype=np.int32)
        row_scale[:, 0] = row_scale_values.view(np.int32)
        accumulator = np.ones((rows, width), dtype=np.float32)
        with CModelRuntime() as runtime:
            actual = runtime.invoke_many(
                program,
                program.constant_image,
                [source, weight_scale.view(np.int32), row_scale,
                 accumulator.view(np.int32)],
            )[0].view(np.float32)
        expected = (
            source.astype(np.float32) * weight_scale * row_scale_values[:, None]
            + accumulator
        )
        np.testing.assert_array_equal(actual, expected)

    def test_complete_rmsnorm_uses_static_sliced_npu_program(self):
        width = 1024
        template = compile_host_template(RMSNORM, width)
        operations = [
            operation
            for operation in template.result.assembled_operations
            if operation.engine_opcode == 0x82
        ]
        self.assertEqual(len(operations), 8)
        self.assertEqual(len(template.parameter_segments), 1)
        with CModelRuntime() as runtime:
            values = np.ones((1, width), dtype=np.int16)
            gamma = np.ones((width,), dtype=np.int16)
            actual = runtime.invoke_many(
                template.result,
                template.result.constant_image,
                [values, gamma],
            )[0]
        np.testing.assert_array_equal(actual, values)

    def test_softmax_template_uses_static_three_phase_slices(self):
        template = compile_host_template(SOFTMAX, 1024)
        operations = [
            operation
            for operation in template.result.assembled_operations
            if operation.engine_opcode == 0x81
        ]
        self.assertEqual(len(operations), 12)
        self.assertEqual(template.parameter_segments, ())
        self.assertEqual(
            [operation.planning["complex_slice_phase"]
             for operation in template.result.tasks
             if operation.opcode == "SOFTMAX"],
            ["reduce0"] * 4 + ["reduce1"] * 4 + ["output"] * 4,
        )

    def test_rope_template_and_compiled_q15_table(self):
        table = rope_coefficients(8, 128, 1.0e6)
        self.assertEqual(table.shape, (8, 128))
        np.testing.assert_array_equal(table[0, :64], 32767)
        np.testing.assert_array_equal(table[0, 64:], 0)
        template = compile_host_template(ROPE, 128)
        self.assertEqual(template.parameter_segments, ())
        operations = [
            operation
            for operation in template.result.assembled_operations
            if operation.engine_opcode == 0x83
        ]
        self.assertEqual(len(operations), 1)

    def test_head_norm_rope_keeps_intermediate_in_l1(self):
        template = compile_host_template(HEAD_NORM_ROPE, 128)
        self.assertEqual(len(template.parameter_segments), 1)
        operations = [
            operation
            for operation in template.result.assembled_operations
            if operation.engine == "complex"
        ]
        self.assertEqual(
            [operation.engine_opcode for operation in operations],
            [0x82, 0x83],
        )
        self.assertIn(operations[0].signal_event, operations[1].wait_events)
        normalized = next(
            row
            for row in template.result.runtime["memory_plan"]
            if row["name"] == "normalized"
        )
        self.assertIsNone(normalized["ddr_region"])
        self.assertIsNotNone(normalized["l1_addr"])
        self.assertNotIn(
            "normalized",
            [row["name"] for row in template.result.runtime["outputs"]],
        )

    def test_integer_stat_tail_negative_max_and_bound(self):
        with CModelRuntime() as runtime:
            for width in (257, 1031, 3072):
                for operation in ("ReduceSum", "ReduceMax", "ReduceSumSquare"):
                    document = {"schema_version": 1, "model": {"name": "stat_tail"},
                        "inputs": [{"name": "x", "shape": [1, width], "dtype": "int16"}],
                        "operators": [{"name": "reduce", "type": operation, "inputs": ["x"],
                            "outputs": ["out"], "attributes": {"input_abs_max": 100}}], "outputs": ["out"]}
                    program = compiler.compile_model_document(document, compiler.TargetConfig())
                    values = -(np.arange(width) % 100 + 1).astype(np.int16).reshape(1, -1)
                    actual = runtime.invoke_many(program, program.constant_image, [values])[0].item()
                    expected = (int(values.max()) if operation == "ReduceMax" else
                                int(np.sum(values.astype(np.int64) ** (2 if operation == "ReduceSumSquare" else 1))))
                    self.assertEqual(actual, expected, (operation, width))
            document["operators"][0]["attributes"] = {}
            with self.assertRaisesRegex(ValueError, "exact INT32"):
                compiler.compile_model_document(document, compiler.TargetConfig())
            width = 1024; limit = rms_integer_limit(width)
            program = compile_host_template(1, width).result
            values = np.full((1, width), -limit, dtype=np.int16)
            actual = runtime.invoke_many(program, program.constant_image, [values])[0].item()
            self.assertEqual(actual, width * limit * limit)
            self.assertLessEqual(actual, 2**31 - 1)
            self.assertGreater(width * (limit + 1)**2, 2**31 - 1)

    def test_swiglu_intermediate_stays_in_l1(self):
        program = compile_host_template(4, 3072).result
        row = next(row for row in program.runtime["memory_plan"] if row["name"] == "activated")
        self.assertEqual(row["bytes"], 6144)
        self.assertIsNone(row["ddr_region"])
        self.assertIsNotNone(row["l1_addr"])
        self.assertEqual(len(program.runtime["inputs"]), 2)
        self.assertEqual(len(program.runtime["outputs"]), 1)
        self.assertNotIn("activated", [row["name"] for row in program.runtime["outputs"]])

    def test_causal_segments_require_global_normalization(self):
        self.assertEqual(causal_segment_lengths(1031, 255, 1031), (256, 0, 0, 0, 0))
        self.assertEqual(causal_segment_lengths(1031, 256, 1031), (256, 1, 0, 0, 0))
        self.assertEqual(causal_segment_lengths(1031, 1028, 513), (256, 256, 1, 0, 0))
        self.assertEqual(causal_segment_lengths(1031, -1, 0), (0, 0, 0, 0, 0))
        scores = np.linspace(-9, 9, 1031)
        for query in (-1, 255, 256, 512, 1030):
            lengths = causal_segment_lengths(len(scores), query, len(scores))
            pieces = [scores[start:start+count] for start, count in zip(range(0, len(scores), 256), lengths)]
            visible = np.concatenate(pieces)
            out = np.zeros_like(scores)
            if len(visible):
                maximum = max(float(p.max()) for p in pieces if len(p))
                denominator = math.fsum(float(np.exp(p-maximum).sum()) for p in pieces)
                for start, p in zip(range(0, len(scores), 256), pieces):
                    out[start:start+len(p)] = np.exp(p-maximum) / denominator
                reference = np.exp(visible-visible.max()); reference /= reference.sum()
                np.testing.assert_allclose(out[:query+1], reference, atol=1e-15)
            self.assertTrue(np.all(out[query+1:] == 0))

    @unittest.skipUnless(shutil.which("c++"), "C++ compiler required")
    def test_native_integer_host_package(self):
        probe = subprocess.run(
            ["c++", "-x", "c++", "-fsyntax-only", "-"],
            input="#include <pcre2.h>\n",
            capture_output=True,
            text=True,
        )
        if probe.returncode != 0:
            self.skipTest("pcre2.h development header is required")
        from compiler.tests.test_qwen3_deployment import write_linear_fixture
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            library = directory / "libqwen3_cmodel.so"
            _build_cmodel_library(library)
            binary = directory / "host_runner"
            result = subprocess.run([
                "c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                "-DQWEN3_CMODEL_PLATFORM", f"-I{ROOT / 'driver/include'}",
                str(Path(__file__).with_name("qwen3_host_runtime_runner.cpp")),
                str(library), "-lpcre2-8", "-licuuc", "-ldl", "-o", str(binary),
            ], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            package = directory / "host.npu"
            write_linear_fixture(
                package,
                column_block=128,
                direct=True,
                host_widths=(1024, 3072),
                rope_positions=8,
                include_linear=False,
            )
            result = subprocess.run([str(binary), str(package), "cmodel", "edges"],
                                    capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("QWEN3_NATIVE_HOST PASS", result.stdout)
            self.assertIn("RESIDUAL_SCALE_EDGE_CASES PASS", result.stdout)
            print(result.stdout)


if __name__ == "__main__":
    unittest.main()
