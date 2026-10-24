from __future__ import annotations

import unittest

from compiler.traditional import npu_assembler
from compiler.tvm_backend.quantization_contract import QuantizationContractError
from compiler.tvm_backend.quantized_prefill_linear import plan_quantized_prefill_linear


DDR = {key: (index + 1) << 24 for index, key in enumerate(
    ("source", "weight", "profile", "state", "output", "descriptor", "wide", "shift"))}


class QuantizedPrefillLinearTests(unittest.TestCase):
    def test_real_commands_preserve_each_rows_quantization_state(self):
        plan = plan_quantized_prefill_linear(name="prefill", k=256, n=128,
                                             token_rows=4, ddr=DDR)
        commands, _ = npu_assembler.compile_document(plan.document)
        self.assertEqual(len(commands), len(plan.document["operations"]))
        dynamic = [op for op in plan.document["operations"] if op["opcode"] == "DYNAMIC_A8"]
        self.assertEqual(len(dynamic), 4)
        self.assertEqual(len({op["fields"]["common"]["dst"] for op in dynamic}), 4)
        matrix = [op for op in plan.document["operations"] if op["engine"] == "matrix"]
        self.assertTrue(all(op["fields"]["matrix"]["rows"] == 4 for op in matrix))
        self.assertEqual(plan.traffic["saved_weight_profile_bytes"] * 4,
                         plan.traffic["independent_weight_profile_bytes"] * 3)

    def test_shapes_allocate_disjoint_scratch_and_read_panels_once(self):
        for k, n in ((896, 128), (896, 896), (896, 4864), (4864, 896)):
            with self.subTest(k=k, n=n):
                plan = plan_quantized_prefill_linear(name="decoder", k=k, n=n,
                                                     token_rows=104, ddr=DDR)
                self.assertEqual(plan.rows, 4)
                commands, _ = npu_assembler.compile_document(plan.document)
                self.assertEqual(len(commands), len(plan.document["operations"]))
                intervals = sorted((a, a + size, key) for key, (a, size) in plan.allocations.items())
                for left, right in zip(intervals, intervals[1:]):
                    self.assertLessEqual(left[1], right[0])
                self.assertLessEqual(intervals[-1][1], 1 << 20)
                tensors = plan.document["tensors"]
                read_static = 0
                for op in plan.document["operations"]:
                    if op["engine"] != "dma":
                        continue
                    source = op["fields"]["common"]["src0"]
                    if source.startswith(("weight_ddr_", "profile_ddr_")):
                        self.assertEqual(tensors[source]["space"], "ddr")
                        read_static += op["fields"]["dma"]["count"]
                self.assertEqual(read_static, plan.traffic["shared_weight_profile_bytes"])

    def test_capacity_changes_panel_group_and_batch_without_aliasing(self):
        large = plan_quantized_prefill_linear(name="wide", k=4864, n=896,
                                              token_rows=4, ddr=DDR)
        small = plan_quantized_prefill_linear(name="wide", k=4864, n=896,
                                              token_rows=4, ddr=DDR, l1_bytes=256 << 10)
        self.assertGreater(large.panel_tiles, small.panel_tiles)
        self.assertLessEqual(small.traffic["l1_end"], 256 << 10)
        tail = plan_quantized_prefill_linear(name="tail", k=256, n=7,
                                             token_rows=4, ddr=DDR)
        self.assertEqual(tail.rows, 1)
        padded_tail = plan_quantized_prefill_linear(name="padded_tail", k=256, n=12,
                                                    token_rows=4, ddr=DDR)
        self.assertEqual(padded_tail.rows, 1)
        with self.assertRaises(QuantizationContractError):
            plan_quantized_prefill_linear(name="overflow", k=4864, n=896,
                                          token_rows=4, ddr=DDR, l1_bytes=0x10040)


if __name__ == "__main__":
    unittest.main()
