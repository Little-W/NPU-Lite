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

    def reduction_fixture(self, opcode="NORM"):
        tasks, tensors = self.fixture()
        tensors["gamma"] = compiler.TensorInfo("gamma", (16,), "int8", "constant",
                                               storage_bytes=16, l1_addr=0x3000)
        for index in (2, 3):
            descriptor = copy.deepcopy(tasks[index].descriptor)
            descriptor["complex"]["function"] = "rmsnorm" if opcode == "NORM" else "softmax"
            if opcode == "NORM": descriptor["common"]["src1"] = "gamma"
            tasks[index] = replace(tasks[index], opcode=opcode,
                                   reads=("hidden", "gamma") if opcode == "NORM" else ("hidden",),
                                   descriptor=descriptor)
        return tasks, tensors

    def test_complete_row_reduction_preserves_parameters_and_row_boundary(self):
        for opcode in ("NORM", "SOFTMAX"):
            with self.subTest(opcode=opcode):
                tasks, tensors = self.reduction_fixture(opcode)
                result = forward_resident_matrix_consumers(tasks, tensors, ("y",))
                self.assertEqual([task.name for task in result], ["matrix", "act0", "act32"])
                self.assertEqual(result[1].reads,
                                 ("stage", "gamma") if opcode == "NORM" else ("stage",))
                self.assertTrue(result[1].planning["resident_reduction_full_row"])
                self.assertEqual(result[2].descriptor["common"]["src0"]["addr"], 0x1a00)
                self.assertEqual(result[2].descriptor["complex"], tasks[3].descriptor["complex"])

    def test_reduction_dma_extent_is_the_chunk_not_the_remaining_tensor(self):
        tasks, tensors = self.reduction_fixture()
        task = tasks[3]
        raw, _ = memory._task_segment_uses(task, tensors)
        hidden = next(use.segment for use in raw.values() if use.segment.tensor_name == "hidden")
        output = next(use.segment for use in raw.values() if use.segment.tensor_name == "y")
        self.assertEqual((hidden.byte_offset, hidden.byte_count), (512, 512))
        self.assertEqual((output.byte_offset, output.byte_count), (512, 512))
        task.descriptor["complex"]["src0_row_stride_bytes"] = 32
        self.assertIsNone(memory._task_reference_byte_count(task, "src0", "int8"))

    def test_partial_reuse_keeps_hazards_for_the_uncovered_bytes(self):
        def task(name, read=None, write=None):
            common = {}
            if read: common["src0"] = {"space": "l1", "addr": read[0], "region_bytes": read[1]}
            if write: common["dst"] = {"space": "l1", "addr": write[0], "region_bytes": write[1]}
            return compiler.VirtualTask(name, "dma", "COPY_1D", (), (), {"common": common})
        for first in (task("matrix", write=(4096, 1024)),
                      task("matrix", read=(4096, 1024)),
                      task("matrix", read=(4096, 1024), write=(4096, 16))):
            result = memory._attach_l1_alias_dependencies(
                [first, task("gamma", write=(4096, 16)), task("beta", write=(4160, 16))])
            self.assertIn("matrix", result[2].extra_after)
        result = memory._attach_l1_alias_dependencies(
            [task("matrix", write=(4096, 1024)), task("gamma", write=(4096, 16)),
             task("read_gamma", read=(4096, 16)), task("read_tail", read=(4112, 16))])
        self.assertEqual(result[2].extra_after, ("gamma",))
        self.assertEqual(result[3].extra_after, ("matrix",))

    def test_logical_partial_writer_and_reader_hazards_match_physical_ranges(self):
        _tasks, tensors = self.fixture()
        for first_read in (False, True):
            first = compiler.VirtualTask("full", "matrix", "GEMM",
                                         ("stage",) if first_read else (),
                                         () if first_read else ("stage",), {},
                                         read_spans=(("stage", 0, 1024),) if first_read else (),
                                         write_spans=() if first_read else (("stage", 0, 1024),))
            writers = [compiler.VirtualTask(name, "dma", "COPY_1D", (), ("stage",), {},
                                            write_spans=(("stage", offset, 16),))
                       for name, offset in (("head", 0), ("tail", 64))]
            deps = compiler.task_dependencies([first, *writers], tensors)
            self.assertIn("full", deps["tail"])

    def test_reduction_never_publishes_features_slices_masks_or_mutable_parameters(self):
        for reason in ("feature_chunk", "matrix_columns", "partial_valid", "slice",
                       "unaligned_row", "mask", "mask_pointer", "mutable", "alias"):
            with self.subTest(reason=reason):
                tasks, tensors = self.reduction_fixture("SOFTMAX" if reason.startswith("mask") else "NORM")
                fields = tasks[2].descriptor["complex"]
                if reason == "feature_chunk": tensors["hidden"].shape = (32, 32)
                if reason == "matrix_columns":
                    tasks[0].descriptor["matrix"].update(m=128, n=8)
                if reason == "partial_valid": fields["valid_length"] = 15
                if reason == "slice": fields["slice_role"] = "output_final"
                if reason == "unaligned_row":
                    tasks[2] = replace(tasks[2], read_spans=(("hidden", 8, 512),))
                if reason == "mask": fields["mask_mode"] = "causal"
                if reason == "mask_pointer": tasks[2].descriptor["common"]["aux0"] = "gamma"
                if reason == "mutable":
                    tensors["gamma"].kind = "intermediate"
                if reason == "alias":
                    tensors["alias"] = replace(tensors["gamma"], name="alias", alias_of="gamma")
                self.assertEqual(forward_resident_matrix_consumers(tasks, tensors, ("y",)), tasks)


if __name__ == "__main__":
    unittest.main()
