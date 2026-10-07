"""Validate output-slot lifetimes and row-state order in the MQR4 graph."""
import unittest

from compiler.traditional import npu_assembler
from compiler.tvm_backend.awq_w4a8_lowering import build_mqr4_v2_tiled_document
from compiler.tvm_backend.mqr4_bias_epilogue import add_mqr4_v2_bias_epilogue


def graph(**layout):
    return build_mqr4_v2_tiled_document(
        name="pipe", k=256, n=65,
        source_ddr=0x100000, weight_ddr=0x200000,
        profile_ddr=0x300000, state_ddr=0x400000,
        output_ddr=0x500000, descriptor_ddr=0x600000,
        wide_spill_ddr=0x700000, shift_spill_ddr=0x800000,
        source_l1=0x10000, weight_l1=0x20000, profile_l1=0x30000,
        state_l1=0x40000, codes_l1=0x41000, wide_l1=0x42000,
        shifts_l1=0x43000, summaries_l1=0x44000,
        output_l1=0x45000, output_scale_l1=0x46000, **layout,
    )


class Mqr4FinalPipelineTests(unittest.TestCase):
    def check_lifetimes(self, document):
        ops = {op["name"]: op for op in document["operations"]}
        ancestors = {}
        for name, op in ops.items():
            deps = op.get("depends_on", [])
            self.assertLessEqual(len(deps), 2)
            self.assertTrue(all(dep in ancestors for dep in deps))
            ancestors[name] = set(deps).union(*(ancestors[d] for d in deps))
        for tile in range(5):
            final = f"pipe_final_{tile}"
            store = f"pipe_dma_output_{tile}"
            self.assertIn("pipe_reduce_0", ancestors[final])
            if tile:
                self.assertIn(f"pipe_final_{tile - 1}", ancestors[final])
                self.assertIn(f"pipe_dma_output_{tile - 1}", ancestors[store])
            dst = ops[final]["fields"]["common"]["dst"]
            start = document["tensors"][dst]["addr"]
            count = min(16, 65 - tile * 16) * 2
            for prior in range(tile):
                src = ops[f"pipe_dma_output_{prior}"]["fields"]["common"]["src0"]
                old_start = document["tensors"][src]["addr"]
                old_count = min(16, 65 - prior * 16) * 2
                if start < old_start + old_count and old_start < start + count:
                    self.assertIn(f"pipe_dma_output_{prior}", ancestors[final])
        compiled, _ = npu_assembler.compile_document(document)
        self.assertEqual(len(compiled), len(ops))
        return ops

    def test_contiguous_outputs_do_not_wait_for_previous_dma(self):
        ops = self.check_lifetimes(graph(final_output_l1=0x48000))
        for tile in range(1, 5):
            self.assertEqual(ops[f"pipe_final_{tile}"]["depends_on"],
                             [f"pipe_final_{tile - 1}"])

    def test_pingpong_waits_for_last_reader_only(self):
        ops = self.check_lifetimes(graph(output_l1_alt=0x47000))
        self.assertEqual(ops["pipe_final_1"]["depends_on"], ["pipe_final_0"])
        self.assertEqual(ops["pipe_final_2"]["depends_on"],
                         ["pipe_final_1", "pipe_dma_output_0"])
        self.assertEqual(ops["pipe_final_4"]["depends_on"],
                         ["pipe_final_3", "pipe_dma_output_2"])

    def test_epilogue_preserves_scratch_bank_lifetimes(self):
        for pipelined in (False, True):
            document = graph(output_l1_alt=0x47000)
            options = {"widened_l1_alt": 0x49200,
                       "fp32_output_l1_alt": 0x49300} if pipelined else {}
            result = add_mqr4_v2_bias_epilogue(
                document, name="pipe", n=65, bias_ddr=0x900000,
                ones_ddr=0xa00000, output_ddr=0xb00000,
                widened_l1=0x49000, fp32_output_l1=0x49100,
                ones_l1=0x49400, **options)
            ops = {op["name"]: op for op in result["operations"]}
            for tile in range(1, 5):
                expected = ([f"pipe_final_{tile-1}"] +
                    ([f"pipe_bias_epilogue_widen_{tile-2}"] if tile >= 2 else [])
                    if pipelined else [f"pipe_dma_output_{tile-1}"])
                self.assertEqual(ops[f"pipe_final_{tile}"]["depends_on"], expected)
            commands, _ = npu_assembler.compile_document(result)
            self.assertEqual(len(commands), len(ops))

    def test_single_or_overlapping_buffers_remain_serial(self):
        for layout in ({}, {"output_l1_alt": 0x45000},
                       {"output_l1_alt": 0x45010}):
            ops = self.check_lifetimes(graph(**layout))
            for tile in range(1, 5):
                self.assertEqual(ops[f"pipe_final_{tile}"]["depends_on"],
                                 [f"pipe_dma_output_{tile - 1}"])


if __name__ == "__main__":
    unittest.main()
