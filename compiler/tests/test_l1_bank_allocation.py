from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "traditional"))
import l1_bank_allocator as banks
import l1_memory_scheduler as scheduler
import npu_model_compiler as compiler


class BankAllocationTests(unittest.TestCase):
    def inputs(self, count=2):
        tensors = {name: compiler.TensorInfo(name, (256,), "int8", "input",
                                           consumers=[f"op{index}"])
                   for index, name in enumerate("abc"[:count])}
        operators = [compiler.OperatorInfo(f"op{index}", "MatMul" if index % 2 == 0 else "Add",
                                           (name,), (), {}, index)
                     for index, name in enumerate(tensors)]
        return tensors, operators

    def test_independent_readers_get_distinct_aligned_base_phases(self):
        tensors, operators = self.inputs()
        allocator = compiler.AddressAllocator(0, 4096, "L1 allocation")
        compiler.allocate_high_level_l1(tensors, operators, allocator)
        a, b = tensors.values()
        self.assertEqual((a.l1_addr % 64, b.l1_addr % 64), (0, 0))
        self.assertNotEqual(banks.bank_phase(a.l1_addr, 16), banks.bank_phase(b.l1_addr, 16))
        self.assertGreaterEqual(b.l1_addr, a.l1_addr + a.storage_bytes)
        # Two equal-stride streams stay on different banks throughout a tile.
        for offset in range(0, 256, 8):
            self.assertNotEqual(banks.bank_phase(a.l1_addr + offset, 16),
                                banks.bank_phase(b.l1_addr + offset, 16))

    def test_capacity_fallback_preserves_fitting_working_set(self):
        tensors, operators = self.inputs(3)
        allocator = compiler.AddressAllocator(0, 768, "L1 allocation")
        compiler.allocate_high_level_l1(tensors, operators, allocator)
        self.assertEqual([tensor.l1_addr for tensor in tensors.values()], [0, 256, 512])
        self.assertEqual(allocator.cursor, 768)

    def test_finite_l1_coloring_and_capacity_fallback(self):
        tensors = {name: compiler.TensorInfo(name, (256,), "int8", "internal",
                    l1_addr=4096 + index * 256, storage_bytes=256)
                   for index, name in enumerate(("a", "b"))}
        tasks = [compiler.VirtualTask("load_a", "dma", "COPY_1D", (), ("a",), {}),
                 compiler.VirtualTask("load_b", "dma", "COPY_1D", (), ("b",), {}),
                 compiler.VirtualTask("matrix", "matrix", "GEMM", ("a",), (), {}),
                 compiler.VirtualTask("vector", "vector", "ADD", ("b",), (), {})]
        allocations, _, peak, _ = scheduler._allocate_working_set(
            tasks, tensors, l1_base=0, l1_limit=1024)
        self.assertNotEqual(banks.bank_phase(allocations["a"].l1_addr, 16),
                            banks.bank_phase(allocations["b"].l1_addr, 16))
        self.assertEqual(peak, 576)
        tight, _, peak, _ = scheduler._allocate_working_set(
            tasks, tensors, l1_base=0, l1_limit=512)
        self.assertEqual((tight["a"].l1_addr, tight["b"].l1_addr, peak), (0, 256, 512))

    def test_matrix_b_alignment_and_serial_readers_are_preserved(self):
        self.assertEqual(banks.choose_address(0, 128, 256, 4096, [(0, 1)], 16), 0)
        tensors, operators = self.inputs()
        operators[1].op_type = "MatMul"
        allocator = compiler.AddressAllocator(0, 4096, "L1 allocation")
        compiler.allocate_high_level_l1(tensors, operators, allocator)
        self.assertEqual([tensor.l1_addr for tensor in tensors.values()], [0, 256])

    def test_scatter_stages_source_and_index_but_keeps_sparse_dst_in_ddr(self):
        tensors = {
            "records": compiler.TensorInfo(
                "records", (2, 8), "int8", "input",
                storage_bytes=16, l1_addr=0x4000,
                ddr_region="input", ddr_offset=0x100,
            ),
            "positions": compiler.TensorInfo(
                "positions", (2,), "int32", "input",
                storage_bytes=8, l1_addr=0x4100,
                ddr_region="input", ddr_offset=0x200,
            ),
            "kv": compiler.TensorInfo(
                "kv", (8, 8), "int8", "output",
                storage_bytes=64, l1_addr=0x4200,
                ddr_region="kv", ddr_offset=0x300,
            ),
        }
        scatter = compiler.VirtualTask(
            "scatter", "dma", "SCATTER_ND",
            ("records", "positions"), ("kv",),
            {
                "common": {
                    "src0": "records",
                    "aux0": "positions",
                    "dst": {
                        "addr": 0x300,
                        "space": "ddr",
                        "base_select": "kv",
                        "dtype": "int8",
                        "region_bytes": 64,
                    },
                },
                "dma": {"block_count": 2, "block_bytes": 8},
            },
        )
        result = scheduler.schedule_finite_l1(
            [scatter], tensors,
            compiler.TargetConfig(l1_base=0x1000, l1_bytes=0x2000),
            ("kv",),
        )
        self.assertEqual(
            [task.opcode for task in result.tasks],
            ["COPY_1D", "COPY_1D", "SCATTER_ND"],
        )
        common = result.tasks[-1].descriptor["common"]
        self.assertEqual(common["src0"]["space"], "l1")
        self.assertEqual(common["aux0"]["space"], "l1")
        self.assertEqual(common["dst"]["space"], "ddr")
        self.assertEqual(common["dst"]["base_select"], "kv")


if __name__ == "__main__":
    unittest.main()
