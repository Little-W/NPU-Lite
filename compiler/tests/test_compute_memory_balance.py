from fractions import Fraction
import unittest

from compiler.traditional.compute_memory_balance import (
    TileCost, elementwise_tile_tasks, estimate_pipeline, gemm_balance,
)


class ComputeMemoryBalanceTests(unittest.TestCase):
    def test_decode_and_prefill_need_different_pe_budgets(self):
        decode = gemm_balance(1, 4864, 896, physical_pes=2)
        prefill = gemm_balance(16, 4864, 896, physical_pes=4)
        self.assertEqual(decode.limiting_rate, "memory")
        self.assertEqual(prefill.limiting_rate, "compute")
        self.assertLess(decode.required_macs_per_cycle, 16)
        self.assertGreater(prefill.required_macs_per_cycle, 200)

    def test_profiles_and_rereads_are_part_of_bus_budget(self):
        ideal = gemm_balance(1, 16, 128)
        actual = gemm_balance(1, 16, 128, actual_transfer_bytes=4096)
        self.assertGreater(actual.transfer_cycles, ideal.transfer_cycles)
        self.assertLess(actual.required_macs_per_cycle, ideal.required_macs_per_cycle)
        exact = gemm_balance(1, 16, 128, bus_efficiency=Fraction(1), pe_efficiency=Fraction(1))
        self.assertEqual(exact.matrix_cycles, 64)

    def test_pingpong_reuses_input_after_matrix_and_output_after_store(self):
        tasks = elementwise_tile_tasks([TileCost(10, 20, 15, 5)] * 8)
        by_name = {task.name: task for task in tasks}
        self.assertEqual(by_name["load:2"].dependencies, ("matrix:0",))
        self.assertEqual(by_name["matrix:2"].dependencies, ("load:2", "store:0"))
        serial = estimate_pipeline(elementwise_tile_tasks([TileCost(10, 20, 15, 5)] * 8, banks=1))
        parallel = estimate_pipeline(tasks)
        self.assertLess(parallel["estimated_cycles"], serial["estimated_cycles"])
        self.assertGreater(parallel["matrix_complex_overlap_cycles"], 0)
        for task in tasks:
            begin = parallel["intervals"][task.name][0]
            self.assertTrue(all(parallel["intervals"][dep][1] <= begin for dep in task.dependencies))

    def test_more_banks_can_hide_complex_without_adding_compute_lanes(self):
        costs = [TileCost(8, 32, 30, 8)] * 12
        one = estimate_pipeline(elementwise_tile_tasks(costs, banks=1))
        two = estimate_pipeline(elementwise_tile_tasks(costs, banks=2))
        self.assertLess(two["estimated_cycles"], one["estimated_cycles"])
        self.assertGreater(two["matrix_complex_overlap_cycles"], 0)

    def test_global_reduction_cannot_be_treated_as_elementwise(self):
        for kwargs in ({"complete_reduction": False}, {"output_scale_known": False}):
            with self.assertRaisesRegex(ValueError, "complete reduction"):
                elementwise_tile_tasks([TileCost(1, 2, 3, 1)], **kwargs)


if __name__ == "__main__":
    unittest.main()
