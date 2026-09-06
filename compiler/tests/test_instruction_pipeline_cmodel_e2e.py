from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


COMPILER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMPILER / "tvm_backend"))

from compiler.examples.qwen3_int8.run import CModelRuntime  # noqa: E402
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


class InstructionPipelineCModelEndToEndTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
