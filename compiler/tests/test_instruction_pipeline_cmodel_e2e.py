from __future__ import annotations

import sys
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np


COMPILER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMPILER / "tvm_backend"))

from compiler.examples.qwen3_int8.run import (  # noqa: E402
    CModelRuntime,
    pack_int4_rows,
)
from compiler.traditional import integer_requant, npu_model_compiler  # noqa: E402
import tvm_relax_backend  # noqa: E402


def _matrix_silu_description(rows: int) -> dict:
    width = 16
    return {
        "schema_version": 1,
        "codegen": "transformer_npu",
        "attrs": {
            "Codegen": "transformer_npu",
            "global_symbol": f"matrix_silu_pipeline_{rows}",
        },
        "global_symbol": f"matrix_silu_pipeline_{rows}",
        "inputs": [
            {"name": "x", "shape": [rows, width], "dtype": "int8"}
        ],
        "constants": [
            {
                "name": "weight",
                "shape": [width, width],
                "dtype": "int8",
                "data": [1] * (width * width),
            }
        ],
        "nodes": [
            {
                "name": "projection",
                "composite": "transformer_npu.matmul",
                "op": "relax.matmul",
                "inputs": ["x", "weight"],
                "outputs": [
                    {
                        "name": "hidden",
                        "shape": [rows, width],
                        "dtype": "int8",
                    }
                ],
                "attrs": {"out_dtype": "int8", "output_shift": 4},
            },
            {
                "name": "activation",
                "composite": "transformer_npu.silu",
                "op": "relax.nn.silu",
                "inputs": ["hidden"],
                "outputs": [
                    {
                        "name": "y",
                        "shape": [rows, width],
                        "dtype": "int8",
                    }
                ],
                "attrs": {},
            },
        ],
        "outputs": ["y"],
    }


def _direct_matrix_silu_description(
    rows: int,
    inner: int = 32,
    columns: int = 16,
) -> dict:
    return {
        "schema_version": 1,
        "model": {"name": f"direct_matrix_silu_pipeline_{rows}"},
        "inputs": [
            {"name": "x", "shape": [rows, inner], "dtype": "int8"}
        ],
        "constants": [
            {
                "name": "weight",
                "shape": [inner, columns],
                "dtype": "int8",
                "data": [
                    ((index * 5) % 7) - 3
                    for index in range(inner * columns)
                ],
            }
        ],
        "operators": [
            {
                "name": "projection",
                "type": "MatMul",
                "inputs": ["x", "weight"],
                "outputs": ["hidden"],
                "attributes": {"output_dtype": "int32"},
            },
            {
                "name": "activation",
                "type": "SiLU",
                "inputs": ["hidden"],
                "outputs": ["y"],
                "attributes": {
                    "input_scale": 0.0078125,
                    "output_scale": 0.015625,
                },
            },
        ],
        "outputs": ["y"],
    }


def _direct_matrix_requant_silu_description(rows: int) -> dict:
    inner = 32
    columns = 16
    requant = integer_requant.prepare_qrequant_parameters(
        0.00390625, 0.015625, -3, "int8"
    )
    activation = integer_requant.prepare_qactivation_parameters(
        0.015625, -3, 0.015625, -3, "int8"
    )
    return {
        "schema_version": 1,
        "model": {"name": f"direct_matrix_requant_silu_{rows}"},
        "inputs": [
            {"name": "x", "shape": [rows, inner], "dtype": "int8"}
        ],
        "constants": [
            {
                "name": "weight",
                "shape": [inner, columns],
                "dtype": "int8",
                "data": [
                    ((index * 11) % 9) - 4
                    for index in range(inner * columns)
                ],
            },
            {
                "name": "requant_params",
                "shape": [16],
                "dtype": "int32",
                "data": list(requant.words()),
            },
            {
                "name": "activation_params",
                "shape": [16],
                "dtype": "int32",
                "data": list(activation.words()),
            },
        ],
        "operators": [
            {
                "name": "projection",
                "type": "MatMul",
                "inputs": ["x", "weight"],
                "outputs": ["accumulator"],
                "attributes": {"output_dtype": "int32"},
            },
            {
                "name": "requantize",
                "type": "Requantize",
                "inputs": ["accumulator"],
                "outputs": ["quantized"],
                "attributes": {
                    "output_dtype": "int8",
                    "quant_params": "requant_params",
                },
            },
            {
                "name": "activation",
                "type": "SiLU",
                "inputs": ["quantized"],
                "outputs": ["y"],
                "attributes": {"quant_params": "activation_params"},
            },
        ],
        "outputs": ["y"],
    }


def _direct_matrix_w4a8_requant_description() -> tuple[dict, object]:
    inner = 32
    columns = 17
    requant = integer_requant.prepare_qrequant_parameters(
        0.25, 1.0, 0, "int4"
    )
    return ({
        "schema_version": 1,
        "model": {"name": "direct_matrix_w4a8_compact_c"},
        "inputs": [
            {"name": "x", "shape": [1, inner], "dtype": "int8"}
        ],
        "constants": [
            {
                "name": "weight",
                "shape": [inner, columns],
                "dtype": "int4",
                "data": [
                    ((index * 5) % 15) - 7
                    for index in range(inner * columns)
                ],
            },
            {
                "name": "requant_params",
                "shape": [16],
                "dtype": "int32",
                "data": list(requant.words()),
            },
        ],
        "operators": [
            {
                "name": "projection",
                "type": "MatMul",
                "inputs": ["x", "weight"],
                "outputs": ["accumulator"],
                "attributes": {"output_dtype": "int32"},
            },
            {
                "name": "requantize",
                "type": "Requantize",
                "inputs": ["accumulator"],
                "outputs": ["y"],
                "attributes": {
                    "output_dtype": "int4",
                    "quant_params": "requant_params",
                },
            },
        ],
        "outputs": ["y"],
    }, requant)


class InstructionPipelineCModelEndToEndTests(unittest.TestCase):
    def test_blocked_matrix_forwards_complete_rows_without_ddr_round_trip(self):
        compiler = tvm_relax_backend.npu_model_compiler
        for rows in (128, 256):
            with self.subTest(rows=rows):
                description = _matrix_silu_description(rows)
                with patch.object(compiler, "forward_resident_matrix_consumers",
                                  side_effect=lambda tasks, *_: list(tasks)):
                    baseline = tvm_relax_backend.compile_relax_function(description)
                candidate = tvm_relax_backend.compile_relax_function(description)
                consumers = [task for task in candidate.tasks
                             if task.planning.get("pipeline_storage") ==
                             "resident_matrix_row_block"]
                self.assertEqual(sum(task.read_spans[0][2] for task in consumers), rows * 16)
                # The original intermediate has no remaining DDR store/load.
                self.assertFalse(any("hidden" in (*task.reads, *task.writes)
                                     for task in candidate.tasks))
                source = ((np.arange(rows * 16, dtype=np.int16) % 31) - 15)
                source = source.astype(np.int8).reshape(rows, 16)
                measurements = []
                with CModelRuntime() as runtime:
                    for model in (baseline, candidate):
                        before = runtime.counters()
                        output = runtime.invoke_many(model, model.constant_image, [source])[0]
                        after = runtime.counters()
                        measurements.append((output.copy(), {
                            name: after[name] - before[name]
                            for name in ("cycles", "dma_active_cycles", "matrix_complex_overlap_cycles")
                        }))
                np.testing.assert_array_equal(measurements[0][0], measurements[1][0])
                self.assertLess(measurements[1][1]["cycles"], measurements[0][1]["cycles"])
                self.assertLess(measurements[1][1]["dma_active_cycles"],
                                measurements[0][1]["dma_active_cycles"])
                self.assertGreater(measurements[1][1]["matrix_complex_overlap_cycles"], 0)

    def test_direct_m1_w4a8_compact_c_requantizes_without_host_panel(
        self,
    ) -> None:
        description, requant = _direct_matrix_w4a8_requant_description()
        result = npu_model_compiler.compile_model_document(
            description,
            npu_model_compiler.TargetConfig(direct_array_enable=True),
        )
        source = ((np.arange(32) * 3) % 15 - 7).astype(np.int8).reshape(1, 32)
        weight = np.asarray(
            description["constants"][0]["data"], dtype=np.int8
        ).reshape(32, 17)
        accumulator = source.astype(np.int32) @ weight.astype(np.int32)
        expected = np.asarray(
            [
                integer_requant.reference_qrequant(int(value), requant)
                for value in accumulator.reshape(-1)
            ],
            dtype=np.int8,
        ).reshape(1, 17)

        with CModelRuntime() as runtime:
            output = runtime.invoke_many(
                result,
                result.constant_image,
                [source],
            )[0]

        np.testing.assert_array_equal(output, pack_int4_rows(expected))
        self.assertEqual(result.runtime["direct_panels"], [])
        matrix = [
            operation
            for operation in result.runtime["operations"]
            if operation["engine"] == "matrix"
        ]
        self.assertTrue(all(op["planning"]["compact_c"] for op in matrix))
        complex_ops = [
            operation
            for operation in result.runtime["operations"]
            if operation["engine"] == "complex"
        ]
        self.assertEqual(len(complex_ops), 1)
        self.assertEqual(
            complex_ops[0]["planning"]["pipeline_storage"],
            "direct_compact_c_to_linear",
        )
        self.assertEqual(int(output[0, -1]) & 0xF0, 0)

    def test_next_weight_prefetch_overlaps_matrix_execution(self) -> None:
        rows = 64
        width = 64
        document = {
            "schema_version": 1,
            "model": {"name": "dma_matrix_prefetch"},
            "inputs": [
                {"name": "x", "shape": [rows, width], "dtype": "int8"}
            ],
            "constants": [
                {
                    "name": name,
                    "shape": [width, width],
                    "dtype": "int8",
                    "data": [value] * (width * width),
                }
                for name, value in (("weight0", 1), ("weight1", -1))
            ],
            "operators": [
                {
                    "name": name,
                    "type": "MatMul",
                    "inputs": ["x", weight],
                    "outputs": [output],
                    "attributes": {"output_dtype": "int32"},
                }
                for name, weight, output in (
                    ("projection0", "weight0", "y0"),
                    ("projection1", "weight1", "y1"),
                )
            ],
            "outputs": ["y0", "y1"],
        }
        result = npu_model_compiler.compile_model_document(
            document,
            npu_model_compiler.TargetConfig(
                direct_array_enable=False,
                task_entries=2,
            ),
        )
        relevant = [
            operation.name
            for operation in result.assembled_operations
            if operation.name.startswith("__load_")
            or operation.engine == "matrix"
        ]
        self.assertEqual(
            relevant[:5],
            [
                "__load_input_x",
                "__load_constant_0",
                "projection0",
                "__load_constant_1",
                "projection1",
            ],
        )
        constant_loads = [
            operation
            for operation in result.runtime["operations"]
            if operation["name"].startswith("__load_constant_")
        ]
        self.assertEqual(
            [operation["planning"]["constant_name"]
             for operation in constant_loads],
            ["weight0", "weight1"],
        )
        schedule = result.runtime["instruction_schedule"]
        self.assertEqual(schedule["constant_prefetch_blocks"], 2)
        self.assertGreaterEqual(
            schedule["dma_compute_overlap_candidates"], 1
        )

        source = np.arange(rows * width, dtype=np.int16)
        source = ((source % 31) - 15).astype(np.int8).reshape(rows, width)
        with CModelRuntime() as runtime:
            counters_before = runtime.counters()
            outputs = runtime.invoke_many(
                result,
                result.constant_image,
                [source],
            )
            counters_after = runtime.counters()

        row_sums = source.astype(np.int32).sum(axis=1, keepdims=True)
        np.testing.assert_array_equal(
            outputs[0], np.repeat(row_sums, width, axis=1)
        )
        np.testing.assert_array_equal(
            outputs[1], np.repeat(-row_sums, width, axis=1)
        )
        overlap_cycles = (
            counters_after["dma_compute_overlap_cycles"]
            - counters_before["dma_compute_overlap_cycles"]
        )
        self.assertGreater(
            overlap_cycles,
            0,
            "the second weight DMA must overlap the first Matrix command",
        )
        print(f"DMA_MATRIX_PIPELINE overlap_cycles={overlap_cycles}")

    def test_matrix_and_complex_chunks_execute_concurrently(self) -> None:
        rows = 64
        width = 16
        result = tvm_relax_backend.compile_relax_function(
            _matrix_silu_description(rows)
        )
        reference = tvm_relax_backend.compile_relax_function(
            _matrix_silu_description(32)
        )
        source = np.arange(rows * width, dtype=np.int16)
        source = ((source % 31) - 15).astype(np.int8).reshape(rows, width)

        with CModelRuntime() as runtime:
            counters_before = runtime.counters()
            outputs = runtime.invoke_many(
                result,
                result.constant_image,
                [source],
            )
            counters_after = runtime.counters()
            reference_outputs = [
                runtime.invoke_many(
                    reference,
                    reference.constant_image,
                    [source[row : row + 32]],
                )[0]
                for row in (0, 32)
            ]

        np.testing.assert_array_equal(
            outputs[0],
            np.concatenate(reference_outputs, axis=0),
        )
        matrix_cycles = (
            counters_after["matrix_mac_active_cycles"]
            - counters_before["matrix_mac_active_cycles"]
        )
        overlap_cycles = (
            counters_after["matrix_complex_overlap_cycles"]
            - counters_before["matrix_complex_overlap_cycles"]
        )
        self.assertGreater(matrix_cycles, 0)
        self.assertGreater(
            overlap_cycles,
            0,
            "the second Matrix row tile must overlap the first Complex tile",
        )
        print(
            "MATRIX_COMPLEX_PIPELINE "
            f"matrix_mac_cycles={matrix_cycles} "
            f"overlap_cycles={overlap_cycles}"
        )

    def test_direct_matrix_panel_streams_into_complex(self) -> None:
        rows = 32
        inner = 32
        description = _direct_matrix_silu_description(rows)
        direct = npu_model_compiler.compile_model_document(
            description,
            npu_model_compiler.TargetConfig(direct_array_enable=True),
        )
        reference = npu_model_compiler.compile_model_document(
            description,
            npu_model_compiler.TargetConfig(direct_array_enable=False),
        )
        source = ((np.arange(rows * inner) * 3) % 9 - 4).astype(np.int8)
        source = source.reshape(rows, inner)

        direct_operations = [
            operation
            for operation in direct.runtime["operations"]
            if operation["engine"] in ("matrix", "complex")
        ]
        self.assertEqual(
            [operation["engine"] for operation in direct_operations],
            ["matrix", "complex", "matrix", "complex"],
        )
        self.assertEqual(len(direct.runtime["direct_panels"]), 1)
        self.assertEqual(
            {
                operation.get("planning", {}).get("pipeline_storage")
                for operation in direct_operations
                if operation["engine"] == "complex"
            },
            {"direct_panel_c_in_place"},
        )

        with CModelRuntime() as runtime:
            counters_before = runtime.counters()
            direct_output = runtime.invoke_many(
                direct,
                direct.constant_image,
                [source],
            )[0]
            counters_after = runtime.counters()
            reference_output = runtime.invoke_many(
                reference,
                reference.constant_image,
                [source],
            )[0]

        np.testing.assert_array_equal(direct_output, reference_output)
        overlap_cycles = (
            counters_after["matrix_complex_overlap_cycles"]
            - counters_before["matrix_complex_overlap_cycles"]
        )
        self.assertGreater(
            overlap_cycles,
            0,
            "the second Direct Matrix tile must overlap the first packed-panel Complex tile",
        )
        print(f"DIRECT_MATRIX_COMPLEX_PIPELINE overlap_cycles={overlap_cycles}")

    def test_direct_matrix_panel_tail_activation_matches_linear_layout(self) -> None:
        rows = 17
        inner = 19
        columns = 19
        description = _direct_matrix_silu_description(rows, inner, columns)
        direct = npu_model_compiler.compile_model_document(
            description,
            npu_model_compiler.TargetConfig(direct_array_enable=True),
        )
        reference = npu_model_compiler.compile_model_document(
            description,
            npu_model_compiler.TargetConfig(direct_array_enable=False),
        )
        source = ((np.arange(rows * inner) * 3) % 9 - 4).astype(np.int8)
        source = source.reshape(rows, inner)

        with CModelRuntime() as runtime:
            direct_output = runtime.invoke_many(
                direct,
                direct.constant_image,
                [source],
            )[0]
            reference_output = runtime.invoke_many(
                reference,
                reference.constant_image,
                [source],
            )[0]

        np.testing.assert_array_equal(direct_output, reference_output)
        panel_operations = [
            operation
            for operation in direct.runtime["operations"]
            if operation["engine"] == "complex"
        ]
        self.assertEqual(len(panel_operations), 4)
        self.assertEqual(
            [operation["planning"]["logical_m"] for operation in panel_operations],
            [16, 1, 16, 1],
        )
        self.assertEqual(
            [operation["planning"]["logical_n"] for operation in panel_operations],
            [16, 16, 3, 3],
        )

    def test_direct_matrix_requantize_activation_pipeline(self) -> None:
        rows = 32
        description = _direct_matrix_requant_silu_description(rows)
        direct = npu_model_compiler.compile_model_document(
            description,
            npu_model_compiler.TargetConfig(direct_array_enable=True),
        )
        reference = npu_model_compiler.compile_model_document(
            description,
            npu_model_compiler.TargetConfig(direct_array_enable=False),
        )
        source = ((np.arange(rows * 32) * 7) % 17 - 8).astype(np.int8)
        source = source.reshape(rows, 32)

        operations = [
            operation
            for operation in direct.runtime["operations"]
            if operation["engine"] in ("matrix", "complex")
        ]
        self.assertEqual(
            [(operation["engine"], operation["opcode"])
             for operation in operations[:4]],
            [
                ("matrix", "DIRECT_GEMM"),
                ("complex", "REQUANTIZE"),
                ("complex", "ACT"),
                ("matrix", "DIRECT_GEMM"),
            ],
        )
        self.assertEqual(direct.runtime["direct_panels"][0]["output_dtype"], "int8")
        self.assertEqual(
            [
                operation["planning"]["pipeline_stage"]
                for operation in operations
                if operation["engine"] == "complex"
            ],
            [0, 1, 0, 1],
        )

        with CModelRuntime() as runtime:
            counters_before = runtime.counters()
            direct_output = runtime.invoke_many(
                direct, direct.constant_image, [source]
            )[0]
            counters_after = runtime.counters()
            reference_output = runtime.invoke_many(
                reference, reference.constant_image, [source]
            )[0]

        np.testing.assert_array_equal(direct_output, reference_output)
        overlap_cycles = (
            counters_after["matrix_complex_overlap_cycles"]
            - counters_before["matrix_complex_overlap_cycles"]
        )
        self.assertGreater(overlap_cycles, 0)
        print(
            "DIRECT_MATRIX_REQUANT_ACT_PIPELINE "
            f"overlap_cycles={overlap_cycles}"
        )


if __name__ == "__main__":
    unittest.main()
