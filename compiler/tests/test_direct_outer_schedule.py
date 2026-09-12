from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "traditional"))

import npu_model_compiler as compiler


class DirectOuterScheduleTests(unittest.TestCase):
    def test_w4a8_panel_uses_eight_k_lanes_and_paired_columns(self) -> None:
        values = [
            ((row * 5 + column * 3) & 15) - 8
            for row in range(17)
            for column in range(16)
        ]
        packed = compiler.pack_direct_panel_b_values(
            values, 17, 16, "int4", "int8"
        )
        self.assertEqual(len(packed), 192)
        self.assertEqual(
            compiler.direct_panel_group_count(17, "int8", "int4"), 3
        )
        self.assertEqual(
            compiler.direct_compact_a_bytes(2, 17, "int8", "int4"), 48
        )
        for row in range(17):
            for column in range(16):
                offset = (row // 8) * 64 + (row % 8) * 8 + column // 2
                shift = 4 * (column & 1)
                self.assertEqual(
                    (packed[offset] >> shift) & 15,
                    values[row * 16 + column] & 15,
                )
        self.assertEqual(packed[128 + 8], 0)

    def test_w4a8_k_chunks_match_direct_cache_capacity(self) -> None:
        self.assertEqual(
            compiler.direct_gemm_k_chunks(4608, "int8", 1, "int4"),
            ((0, 4096), (4096, 512)),
        )

    def test_same_dtype_int4_weight_panel_is_rejected(self) -> None:
        values = [
            ((row * 3 + column) & 15) - 8
            for row in range(17)
            for column in range(16)
        ]
        with self.assertRaisesRegex(ValueError, "INT8 activation"):
            compiler.pack_direct_panel_b_values(values, 17, 16, "int4")

    def test_same_dtype_int4_matrix_is_rejected(self) -> None:
        m, k, n = 33, 600, 32
        document = {
            "schema_version": 1,
            "model": {"name": "int4_weight_reuse"},
            "inputs": [{"name": "x", "shape": [m, k], "dtype": "int4"}],
            "constants": [{
                "name": "weight",
                "shape": [k, n],
                "dtype": "int4",
                "data": [1] * (k * n),
            }],
            "operators": [{
                "name": "projection",
                "type": "MatMul",
                "inputs": ["x", "weight"],
                "outputs": ["y"],
                "attributes": {"output_dtype": "int32"},
            }],
            "outputs": ["y"],
        }
        with self.assertRaisesRegex(Exception, "INT8 A and INT4 B"):
            compiler.compile_model_document(document, compiler.TargetConfig())


if __name__ == "__main__":
    unittest.main()
