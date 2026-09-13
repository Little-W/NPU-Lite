from __future__ import annotations

import unittest

from compiler.tvm_backend.awq_w4a8_lowering import build_mqr4_v2_tiled_document
from compiler.tvm_backend import qwen25_mqr4_v2_linear_graph as graph
from compiler.tvm_backend import qwen25_static_full_token as full
from compiler.traditional import npu_assembler


def _fragment(name: str = "k_proj", n: int = 48, descriptor: int = 0x4000):
    layout = graph.L1_LAYOUT
    return build_mqr4_v2_tiled_document(
        name=name, k=896, n=n,
        source_ddr=0, weight_ddr=0, profile_ddr=0, state_ddr=0,
        output_ddr=0, descriptor_ddr=descriptor,
        wide_spill_ddr=0, shift_spill_ddr=0,
        source_l1=layout["source"],
        weight_l1=layout["weight"],
        weight_l1_alt=layout["weight_alt"],
        profile_l1=layout["profile"],
        profile_l1_alt=layout["profile_alt"],
        state_l1=layout["state"], codes_l1=layout["codes"],
        wide_l1=layout["wide"], shifts_l1=layout["shift"],
        summaries_l1=layout["summary"], output_l1=layout["output"],
        output_scale_l1=layout["output_scale"],
    )


class Qwen25StaticMqr4LinkTests(unittest.TestCase):
    def test_weight_and_kv_windows_are_scheduled_and_restored(self):
        operations = [
            {"name": "load", "engine": "dma", "opcode": "COPY_1D",
             "fields": {"common": {"src0": "w", "dst": "p"},
                        "dma": {"shape": [64], "count": 64}}},
        ]
        scheduled = full._insert_address_window_controls(
            operations, {"w": 7}, {"p": 2}
        )
        self.assertEqual(
            [item["opcode"] for item in scheduled],
            ["SET_WEIGHT_WINDOW", "SET_KV_WINDOW", "COPY_1D",
             "SET_WEIGHT_WINDOW", "SET_KV_WINDOW"],
        )
        self.assertEqual(scheduled[0]["fields"]["control"]["weight_window"], 7)
        self.assertEqual(scheduled[1]["fields"]["control"]["kv_window"], 2)
        self.assertEqual(scheduled[-2]["fields"]["control"]["weight_window"], 0)
        self.assertEqual(scheduled[-1]["fields"]["control"]["kv_window"], 0)

    def test_shared_dynamic_consumer_keeps_state_event_and_dense_descriptors(self):
        fragment = _fragment()
        full._share_mqr4_dynamic_a8(
            fragment, name="k_proj", projection_offset=1
        )
        operations = fragment["operations"]
        self.assertFalse(any(item["opcode"] == "DYNAMIC_A8" for item in operations))
        ready = next(
            item["name"] for item in operations
            if item["name"].endswith("_reuse_dynamic_ready")
        )
        accum0 = next(item for item in operations if item["name"] == "k_proj_accum_0")
        self.assertIn(ready, accum0["depends_on"])
        pointers = [
            item["fields"]["matrix"]["descriptor_addr"]
            for item in operations if item["opcode"] == "MQR4_GEMM"
        ]
        self.assertEqual(pointers, list(range(0x4000, 0x4000 + 256 * len(pointers), 256)))

    def test_norm_owner_fuses_rms_and_dynamic_a8_without_staging(self):
        fragment = _fragment(name="q_proj")
        full._share_mqr4_dynamic_a8(
            fragment, name="q_proj", projection_offset=0
        )
        self.assertTrue(full._fused_rms_a8_binding(
            fragment, layer=0, projection_offset=0, name="q_proj"
        ))
        producer = next(
            item for item in fragment["operations"]
            if item["name"] == "q_proj_dynamic_a8"
        )
        self.assertEqual(producer["opcode"], "RMS_A8")
        self.assertEqual(
            producer["fields"]["common"],
            {
                "src0": "fused_norm_source",
                "src1": "fused_norm_gamma",
                "src2": "state",
                "quant_params": "fused_norm_qparams",
                "dst": "codes",
            },
        )
        self.assertEqual(
            fragment["tensors"]["fused_norm_source"]["addr"],
            full.vertical.EMBEDDING_L1,
        )
        self.assertEqual(
            fragment["tensors"]["fused_norm_qparams"]["addr"],
            full.vertical.WIDE_NORM_PARAMS_L1,
        )
        self.assertTrue(fragment["metadata"]["dynamic_a8_fused_rmsnorm"])
        compiled, _ = npu_assembler.compile_document(fragment)
        descriptor = next(
            item.descriptor for item in compiled
            if item.name == "q_proj_dynamic_a8"
        )
        self.assertEqual(len(descriptor), 256)
        self.assertEqual(
            int.from_bytes(descriptor[0x4C:0x50], "little"), 25
        )

    def test_post_attention_norm_fusion_uses_residual_and_post_norm_records(self):
        fragment = _fragment(name="gate_proj", n=4864)
        full._share_mqr4_dynamic_a8(
            fragment, name="gate_proj", projection_offset=4
        )
        self.assertTrue(full._fused_rms_a8_binding(
            fragment, layer=3, projection_offset=4, name="gate_proj"
        ))
        producer = next(
            item for item in fragment["operations"]
            if item["name"] == "gate_proj_dynamic_a8"
        )
        self.assertEqual(producer["opcode"], "RMS_A8")
        self.assertEqual(
            fragment["tensors"]["fused_norm_source"]["addr"],
            full.vertical.POST_ATTENTION_RESIDUAL_L1,
        )
        self.assertEqual(
            fragment["tensors"]["fused_norm_gamma"]["addr"],
            full.vertical.POST_NORM_GAMMA_L1,
        )

    def test_formal_namespace_preserves_ping_pong_overlap_dag(self):
        tensors, operations = full._namespace_static_mqr4_fragment(
            _fragment(name="q_proj"), "full.layer0.mqr4.q_proj"
        )
        by_suffix = {
            item["name"].rsplit(".", 1)[-1]: item for item in operations
        }
        self.assertNotIn("ordered", by_suffix["q_proj_dma_weight_1"].get("flags", {}))
        self.assertEqual(
            by_suffix["q_proj_dma_weight_1"]["depends_on"],
            ["full.layer0.mqr4.q_proj.q_proj_dma_state"],
        )
        self.assertEqual(
            by_suffix["q_proj_dma_weight_2"]["depends_on"],
            ["full.layer0.mqr4.q_proj.q_proj_accum_0"],
        )
        self.assertNotEqual(
            tensors["full.layer0.mqr4.q_proj.weight_l1_0_bytes"]["addr"],
            tensors["full.layer0.mqr4.q_proj.weight_l1_1_bytes"]["addr"],
        )

    def test_resident_profile_preload_replaces_per_tile_dma(self):
        fragment = _fragment(name="q_proj", n=48)
        total = full._make_mqr4_profile_resident(
            fragment, name="q_proj"
        )
        operations = fragment["operations"]
        tensors = fragment["tensors"]
        profile_dma = [
            item for item in operations
            if item["name"].startswith("q_proj_dma_profile")
        ]
        self.assertEqual(
            [item["name"] for item in profile_dma],
            ["q_proj_dma_profile_resident"],
        )
        self.assertEqual(profile_dma[0]["fields"]["dma"]["count"], total)
        self.assertEqual(
            tensors["profile_l1_0_bytes"]["addr"],
            full.MQR4_RESIDENT_PROFILE_L1,
        )
        for tile in range(3):
            matrix = next(
                item for item in operations
                if item["name"] == f"q_proj_accum_{tile}"
            )
            self.assertIn(
                ("q_proj_dma_profile_resident" if tile == 0
                 else f"q_proj_dma_weight_{tile}"),
                matrix["depends_on"],
            )
        weight_one = next(
            item for item in operations
            if item["name"] == "q_proj_dma_weight_1"
        )
        self.assertEqual(
            weight_one["depends_on"], ["q_proj_dma_profile_resident"]
        )

    def test_dynamic_reuse_rejects_mismatched_activation_scale(self):
        projections = full.MQR4_LAYER0_PROJECTIONS
        linears = [
            {"name": projection, "k": 4864 if projection == "down_proj" else 896,
             "activation_scale": 0.25}
            for projection in projections
        ]
        linears[1]["activation_scale"] = 0.5
        with self.assertRaisesRegex(
            full.Qwen25StaticFullTokenError, "source/scale contract differs"
        ):
            full._validate_dynamic_a8_reuse_contracts(linears, 1)


if __name__ == "__main__":
    unittest.main()
