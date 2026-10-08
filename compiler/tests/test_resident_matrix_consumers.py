"""Safety gates for publishing whole-K Matrix rows directly to Complex."""
import copy
import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "traditional"))
import npu_model_compiler as compiler
from resident_matrix_consumers import forward_resident_matrix_consumers
import l1_memory_scheduler as memory


class ResidentMatrixConsumerTests(unittest.TestCase):
    def fixture(self):
        tensors = {
            name: compiler.TensorInfo(name, (64, 16), "int8", kind,
                                      storage_bytes=1024, l1_addr=address)
            for name, kind, address in (("a", "internal", 0x1000),
                                        ("b", "internal", 0x1400),
                                        ("stage", "internal", 0x1800),
                                        ("hidden", "intermediate", 0x2000),
                                        ("y", "output", 0x2400))
        }
        product = compiler.VirtualTask("matrix", "matrix", "GEMM", ("a", "b"), ("stage",),
            {"common": {"src0": "a", "src1": "b", "dst": "stage"},
             "matrix": {"m": 64, "n": 16, "k": 16, "final_output": True}})
        store = compiler.VirtualTask("store", "dma", "SPLIT", ("stage",), ("hidden",),
            {"common": {"src0": {"addr": 0x1800}, "dst": {"addr": 0x2000}},
             "dma": {"segment_count": 64, "segment_bytes": 16, "segment_stride": 16}})
        consumers = [compiler.VirtualTask(f"act{row}", "complex", "ACT", ("hidden",), ("y",),
            {"common": {"src0": {"addr": 0x2000 + row * 16},
                        "dst": {"addr": 0x2400 + row * 16}},
             "complex": {"rows": 32, "length": 16, "src0_row_stride_bytes": 16}},
            read_spans=(("hidden", row * 16, 512),),
            write_spans=(("y", row * 16, 512),)) for row in (0, 32)]
        return [product, store, *consumers], tensors

    def test_only_complete_contiguous_rows_can_bypass_materialization(self):
        tasks, tensors = self.fixture()
        original = copy.deepcopy(tasks)
        result = forward_resident_matrix_consumers(tasks, tensors, ("y",))
        self.assertEqual([task.name for task in result], ["matrix", "act0", "act32"])
        self.assertEqual(result[2].read_spans, (("stage", 512, 512),))
        self.assertEqual(result[2].descriptor["common"]["src0"]["addr"], 0x1a00)
        self.assertEqual(tasks, original)

    def test_reduction_fanout_external_output_and_explicit_order_keep_barriers(self):
        for reason in ("norm", "fanout", "external", "order", "partial", "strided", "alias"):
            with self.subTest(reason=reason):
                tasks, tensors = self.fixture()
                outputs = ("y",)
                if reason == "norm": tasks[2] = replace(tasks[2], opcode="NORM")
                if reason == "fanout": tasks.append(replace(tasks[3], name="extra_reader"))
                if reason == "external": outputs += ("hidden",)
                if reason == "order": tasks[2] = replace(tasks[2], extra_after=("store",))
                if reason == "partial": tasks[0].descriptor["matrix"]["final_output"] = False
                if reason == "strided": tasks[1].descriptor["dma"]["segment_stride"] = 32
                if reason == "alias": tensors["hidden"].alias_of = "y"
                self.assertEqual(forward_resident_matrix_consumers(tasks, tensors, outputs), tasks)

    def test_overlap_lifetime_uses_distinct_blocks_and_falls_back_when_tight(self):
        tasks, tensors = self.fixture()
        forwarded = forward_resident_matrix_consumers(tasks, tensors, ("y",))
        tensors["other"] = replace(tensors["stage"], name="other", l1_addr=0x2800)
        second = replace(tasks[0], name="matrix1", writes=("other",),
                         descriptor={"common": {"src0": "a", "src1": "b", "dst": "other"},
                                     "matrix": {"m": 64, "n": 16, "k": 16}})
        stream = [*forwarded, second]
        resident, _, _, _ = memory._allocate_working_set(stream, tensors,
                                                        l1_base=0, l1_limit=8192)
        self.assertNotEqual(resident["stage"].l1_addr, resident["other"].l1_addr)
        compact, _, compact_peak, _ = memory._allocate_working_set_impl(
            stream, tensors, l1_base=0, l1_limit=8192,
            bank_coloring=False, retain_handoff=False)
        fallback, _, peak, _ = memory._allocate_working_set(
            stream, tensors, l1_base=0, l1_limit=compact_peak, bank_coloring=False)
        self.assertEqual(fallback["stage"].l1_addr, compact["stage"].l1_addr)
        self.assertLessEqual(peak, compact_peak)

    def test_publish_each_completed_span_without_waiting_for_later_rows(self):
        tasks, tensors = self.fixture()
        first = replace(tasks[0], name="matrix0",
                        descriptor={"common": {"dst": {"addr": 0x1800}},
                                    "matrix": {"m": 32, "n": 16, "k": 16}},
                        write_spans=(("stage", 0, 512),))
        second = replace(first, name="matrix1",
                         descriptor={"common": {"dst": {"addr": 0x1a00}},
                                     "matrix": {"m": 32, "n": 16, "k": 16}},
                         write_spans=(("stage", 512, 512),))
        result = forward_resident_matrix_consumers([first, second, *tasks[1:]], tensors, ("y",))
        self.assertEqual([task.name for task in result], ["matrix0", "act0", "matrix1", "act32"])

    def test_later_partial_or_nonmatrix_overlap_keeps_materialization(self):
        tasks, tensors = self.fixture()
        for kind in ("partial", "dma", "strided", "short"):
            with self.subTest(kind=kind):
                descriptor = copy.deepcopy(tasks[0].descriptor)
                if kind == "partial": descriptor["matrix"]["final_output"] = False
                if kind == "strided": descriptor["matrix"]["ldc_bytes"] = 32
                if kind == "short": descriptor["matrix"]["m"] = 1
                writer = replace(tasks[0], name="last_writer", descriptor=descriptor,
                                 engine="dma" if kind == "dma" else "matrix")
                sequence = [tasks[0], writer, *tasks[1:]]
                self.assertEqual(forward_resident_matrix_consumers(sequence, tensors, ("y",)), sequence)

    def test_immutable_requant_table_stays_resident_but_mutable_or_aliased_does_not(self):
        tasks, tensors = self.fixture()
        tensors["params"] = compiler.TensorInfo("params", (2,), "int32", "constant",
                                                storage_bytes=8, l1_addr=0x3000)
        descriptor = copy.deepcopy(tasks[0].descriptor)
        descriptor["common"]["aux1"] = "params"
        first = replace(tasks[0], reads=(*tasks[0].reads, "params"), descriptor=descriptor)
        second = replace(first, name="matrix_next")
        def allocation(sequence):
            return memory._allocate_working_set(sequence, tensors, l1_base=0, l1_limit=8192)[0]
        self.assertIn("params", allocation([first, second]))
        changed = replace(first, name="change_params", engine="complex", writes=("params",))
        self.assertNotIn("params", allocation([first, changed, second]))
        tensors["params_alias"] = replace(tensors["params"], name="params_alias", alias_of="params")
        self.assertNotIn("params", allocation([first, second]))


if __name__ == "__main__":
    unittest.main()
