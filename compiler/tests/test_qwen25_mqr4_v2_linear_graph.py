"""Qwen2.5 full-token MQR4 v2 Linear composition gates."""

from __future__ import annotations

import struct
import unittest

from compiler.traditional import npu_assembler
from compiler.tvm_backend import qwen25_mqr4_v2_linear_graph as graph


def _composition() -> dict:
    linears = []
    for layer in range(24):
        root = f"model.layers.{layer}"
        linears.extend(
            [
                {"name": f"{root}.self_attn.q_proj", "n": 896},
                {"name": f"{root}.self_attn.k_proj", "n": 128},
                {"name": f"{root}.self_attn.v_proj", "n": 128},
                {"name": f"{root}.self_attn.o_proj", "n": 896},
                {"name": f"{root}.mlp.gate_proj", "n": 4864},
                {"name": f"{root}.mlp.up_proj", "n": 4864},
                {"name": f"{root}.mlp.down_proj", "n": 896},
            ]
        )
    linears.append({"name": "lm_head", "n": 151936})
    return {"linears": linears}


class Qwen25Mqr4V2LinearGraphTests(unittest.TestCase):
    def test_position0_layer0_uses_external_v2_descriptors_only(self) -> None:
        document = graph.build_decoder_linear_document(_composition(), layer_count=1)
        metadata = document["metadata"]
        self.assertEqual(metadata["diagnostic_contract"], graph.CAPABILITY)
        self.assertEqual(metadata["linear_count"], 7)
        self.assertFalse(metadata["mqr3_fallback"])
        self.assertEqual(metadata["required_command_fields"], [48, 50, 54, 55])
        self.assertLessEqual(metadata["max_l1_end"], 1 << 20)
        self.assertEqual(document["tensors"]["mqr4v2.layer0.q_proj.weight_0"]["addr"],
                         graph.L1_LAYOUT["weight"])
        self.assertEqual(document["tensors"]["mqr4v2.layer0.q_proj.weight_1"]["addr"],
                         graph.L1_LAYOUT["weight_alt"])
        self.assertEqual(metadata["output_scratch_bytes"], 128)
        self.assertTrue(metadata["performance_baseline_only"])
        self.assertFalse(metadata["performance_target_validated"])
        self.assertFalse(metadata["descriptor_pointer_relocation_bound"])

        source = document["operations"]
        self.assertFalse(any(item.get("opcode") == "DIRECT_GEMM" for item in source))
        self.assertEqual(sum(item["opcode"] == "DYNAMIC_A8" for item in source), 7)
        self.assertTrue(any(item["opcode"] == "COPY_1D" for item in source))
        phases = {
            item["fields"]["matrix"]["phase"]
            for item in source
            if item["opcode"] in ("MQR4_GEMM", "MQR4_CONTINUE", "MQR4_INLINE")
        }
        self.assertEqual(phases, {"accum", "reduce", "final"})

        compiled, commands = npu_assembler.compile_document(document)
        self.assertEqual(len(commands), len(compiled) * 16)
        self.assertIn(0x91, {item.engine_opcode for item in compiled})
        self.assertIn(0x47, {item.engine_opcode for item in compiled})
        dynamic = next(item for item in compiled if item.engine_opcode == 0x91)
        self.assertEqual(dynamic.opcode, 50)
        self.assertEqual(struct.unpack_from("<I", dynamic.descriptor, 0x38)[0], 0x11046)
        self.assertEqual(struct.unpack_from("<IIII", dynamic.descriptor, 0x40),
                         (1, 896, 896, 24))
        matrix = [item for item in compiled if item.engine_opcode == 0x47]
        self.assertTrue(matrix)
        self.assertEqual({item.opcode for item in matrix}, {48, 54, 55})
        external = [item for item in matrix if item.opcode == 48]
        self.assertTrue(all(item.descriptor[:4] == bytes((3, 2, 0, 1))
                            for item in external))
        self.assertTrue(all(struct.unpack_from("<I", item.descriptor, 0xB4)[0] == 0
                            for item in external))
        self.assertEqual({struct.unpack_from("<I", item.descriptor, 0x58)[0]
                          for item in external}, {1})
        inline = [item for item in matrix if item.opcode == 55]
        self.assertEqual({(int.from_bytes(item.command, "little") >> 82) & 0x3
                          for item in inline}, {2, 3})
        self.assertTrue(all(not item.descriptor for item in matrix
                            if item.opcode in (54, 55)))

    def test_all_24_decoder_layers_generate_with_tile_local_l1(self) -> None:
        document, commands, descriptors = graph.compile_decoder_linear_images(
            _composition()
        )
        metadata = document["metadata"]
        self.assertEqual(metadata["layer_count"], 24)
        self.assertEqual(metadata["linear_count"], 168)
        self.assertLessEqual(metadata["max_l1_end"], 1 << 20)
        self.assertTrue(all(row["l1_peak_bytes"] <= 1 << 20
                            for row in metadata["layouts"]))
        self.assertFalse(any(item["opcode"] == "DIRECT_GEMM"
                             for item in document["operations"]))
        self.assertEqual(sum(item["opcode"] == "DYNAMIC_A8"
                             for item in document["operations"]), 168)
        self.assertEqual(metadata["command_count"], 95726)
        self.assertEqual(
            metadata["command_field_counts"],
            {"48": 168, "50": 168, "54": 37680, "55": 336},
        )
        self.assertEqual(metadata["descriptor_count"], 336)
        self.assertEqual(len(commands), 95726 * 16)
        self.assertEqual(len(descriptors), 336 * 256)
        self.assertEqual(metadata["weight_window_count"], 14)
        self.assertFalse(any(
            "wide_spill" in item["name"] or "wide_reload" in item["name"]
            or "shifts_spill" in item["name"]
            or "shifts_reload" in item["name"]
            for item in document["operations"]
        ))
        self.assertEqual(
            set(item["fields"]["matrix"]["descriptor_version"]
                for item in document["operations"]
                if item["opcode"] in ("MQR4_GEMM", "MQR4_CONTINUE", "MQR4_INLINE")),
            {3},
        )
        for row in metadata["layouts"]:
            self.assertEqual(row["bytes"]["output"], row["n"] * 2)
            self.assertEqual(row["bytes"]["wide"], row["n"] * 8)
        # Largest decoder shapes explicitly exercise both L1 pressure cases.
        self.assertTrue(any(row["k"] == 4864 and row["n"] == 896
                            for row in metadata["layouts"]))
        self.assertTrue(any(row["k"] == 896 and row["n"] == 4864
                            for row in metadata["layouts"]))


if __name__ == "__main__":
    unittest.main()
