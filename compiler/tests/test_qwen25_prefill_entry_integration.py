"""Compile the reusable decoder prefix; no weights or captured KV are needed."""
import unittest

from compiler.tests.test_qwen25_static_full_token import _fixture, _calibration
from compiler.traditional import npu_assembler
from compiler.tvm_backend import qwen25_static_full_package as package
from compiler.tvm_backend import qwen25_static_full_token as exporter


class PrefillEntryIntegrationTests(unittest.TestCase):
    def test_32k_reusable_graph_has_one_drained_prefix_before_final_projection(self):
        composition, loaded = _fixture()
        document = exporter.build_structural_document(
            composition, loaded, _calibration(), kv_capacity=32768,
            reusable_context=True, reusable_rope_table_offset=0x300000,
        )
        operations = document["operations"]
        entry = document["metadata"]["prefill_entry"]
        count = entry["prefill_command_count"]
        self.assertEqual(entry["prefix_exit_windows"], {"weight": 0, "kv": 0})
        self.assertLess(count, len(operations))
        self.assertEqual(operations[count - 1]["opcode"], "GLOBAL_FENCE")
        self.assertEqual(operations[count - 1]["fields"]["control"]["engine_mask"], 15)
        self.assertFalse(any(op["name"].startswith(("full.final_norm.", "full.lm_head."))
                             for op in operations[:count]))
        self.assertTrue(any(op["name"].startswith("full.layer23.") for op in operations[:count]))
        compiled, image = npu_assembler.compile_document(document)
        prefix = package.validate_prefill_command_prefix(image, count)
        self.assertEqual(prefix["command_bytes"], count * 16)
        self.assertEqual(len(compiled), len(operations))
        full_contract = package.validate_reusable_command_image(image)
        prefix_contract = package.validate_reusable_command_image(image[:count * 16])
        self.assertEqual(prefix_contract, full_contract)  # Every decoder KV/attention record remains.
        self.assertEqual([op["command_id"] for op in operations],
                         [i % 1024 for i in range(len(operations))])


if __name__ == "__main__":
    unittest.main()
