from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "traditional"))

import npu_model_compiler as compiler


class DirectOuterScheduleTests(unittest.TestCase):
    def test_int4_weight_panel_uses_sixteen_k_lanes(self) -> None:
        values = [
            ((row * 3 + column) & 15) - 8
            for row in range(17)
            for column in range(16)
        ]
        packed = compiler.pack_direct_panel_b_values(values, 17, 16, "int4")
        self.assertEqual(len(packed), 256)
        for row in range(17):
            for column in range(16):
                offset = (row // 16) * 128 + column * 8 + (row % 16) // 2
                shift = 4 * (row & 1)
                self.assertEqual(
                    (packed[offset] >> shift) & 15,
                    values[row * 16 + column] & 15,
                )
        self.assertEqual(packed[128] >> 4, 0)

    def test_int4_schedule_keeps_each_weight_tile_with_all_m_tiles(self) -> None:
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
        result = compiler.compile_model_document(document, compiler.TargetConfig())
        operations = [
            operation
            for operation in result.runtime["operations"]
            if operation["opcode"] == "DIRECT_GEMM"
        ]
        self.assertEqual(len(operations), 12)
        self.assertEqual(
            [
                (
                    operation["planning"]["k_start"],
                    operation["planning"]["tile_origin"],
                    operation["planning"]["topology"],
                    operation["planning"]["m"],
                    operation["planning"]["n"],
                )
                for operation in operations
            ],
            [
                (0, [0, 0], "4x4", 16, 16),
                (0, [16, 0], "4x4", 16, 16),
                (0, [32, 0], "1x16", 1, 16),
                (0, [0, 16], "4x4", 16, 16),
                (0, [16, 16], "4x4", 16, 16),
                (0, [32, 16], "1x16", 1, 16),
                (384, [0, 0], "4x4", 16, 16),
                (384, [16, 0], "4x4", 16, 16),
                (384, [32, 0], "1x16", 1, 16),
                (384, [0, 16], "4x4", 16, 16),
                (384, [16, 16], "4x4", 16, 16),
                (384, [32, 16], "1x16", 1, 16),
            ],
        )
        self.assertEqual(
            [operation["planning"]["k"] for operation in operations],
            [384] * 6 + [216] * 6,
        )
        direct_tasks = [
            task for task in result.tasks if task.opcode == "DIRECT_GEMM"
        ]
        self.assertTrue(all(
            task.descriptor["common"]["src0"]["addr"] % 64 == 0
            for task in direct_tasks
        ))
        self.assertTrue(all(
            operation["planning"]["physical_pe_count"] == 16
            and operation["planning"]["base_multiplier_count"] == 256
            for operation in operations
        ))


if __name__ == "__main__":
    unittest.main()
