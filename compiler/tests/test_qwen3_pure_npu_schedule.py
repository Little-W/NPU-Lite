import unittest

from compiler.examples.qwen3_int8.pure_npu_schedule import (
    LAYER_COUNT,
    VOCAB_CHUNK,
    VOCAB_SIZE,
    build_decode_schedule,
)


class Qwen3PureNpuScheduleTests(unittest.TestCase):
    def test_fp32_requantize_is_an_existing_hardware_primitive(self) -> None:
        schedule = build_decode_schedule(max_context=32)
        hardware = schedule["required_hardware"]
        self.assertIn("COMPLEX_FP32_REQUANTIZE", hardware["existing"])
        self.assertNotIn("COMPLEX_FP32_REQUANTIZE", hardware["to_implement"])
        self.assertIn("COMPLEX_ARGMAX", hardware["existing"])
        self.assertNotIn("COMPLEX_ARGMAX", hardware["to_implement"])
        self.assertIn("PROGRAM_EXEC", hardware["existing"])
        self.assertNotIn("PROGRAM_EXEC", hardware["to_implement"])
        self.assertIn("Matrix compact-A input mode", hardware["existing"])
        self.assertIn(
            "COMPLEX_REQUANTIZE packed INT4 destination",
            hardware["existing"],
        )

    def test_complete_decode_graph_has_no_host_operator(self) -> None:
        schedule = build_decode_schedule()
        operations = schedule["operations"]

        self.assertEqual(schedule["host_fallback_count"], 0)
        self.assertEqual(schedule["runtime_inputs"], [
            "token_id", "position", "valid_context"
        ])
        self.assertFalse(any(op["engine"] == "host" for op in operations))
        self.assertEqual(
            sum(op["macro"] == "GROUPED_LINEAR" for op in operations),
            LAYER_COUNT * 7 + (VOCAB_SIZE + VOCAB_CHUNK - 1) // VOCAB_CHUNK,
        )
        self.assertEqual(
            sum(op["macro"] == "QK_MATMUL" for op in operations),
            LAYER_COUNT,
        )
        self.assertEqual(
            sum(op["macro"] == "PV_MATMUL" for op in operations),
            LAYER_COUNT,
        )
        self.assertEqual(
            sum(op["macro"] == "PACK_ACTIVATION" for op in operations),
            LAYER_COUNT * 4 + 1,
        )

    def test_matrix_inputs_are_prepacked_once_and_reused(self) -> None:
        operations = build_decode_schedule()["operations"]
        by_id = {op["id"]: op for op in operations}
        for layer in range(LAYER_COUNT):
            prefix = f"layer{layer}"
            packed = by_id[f"{prefix}.input_pack_w4"]["outputs"][0]
            self.assertEqual(by_id[f"{prefix}.q"]["inputs"][0], packed)
            self.assertEqual(by_id[f"{prefix}.k"]["inputs"][0], packed)
            self.assertEqual(by_id[f"{prefix}.v"]["inputs"][0], packed)
            pack_params = by_id[f"{prefix}.input_pack_w4"]["parameters"]
            self.assertEqual(pack_params["opcode"], "COMPLEX_REQUANTIZE")
            self.assertFalse(pack_params["cpu_panel_conversion"])
            w8_pack = by_id[f"{prefix}.post_norm_pack_w8"]["parameters"]
            self.assertEqual(w8_pack["layout"], "direct_compact_a_m1")
            self.assertTrue(w8_pack["matrix_compact_a"])
        final_packed = by_id["final_norm_pack_w4"]["outputs"][0]
        for op in operations:
            if (op["id"].startswith("lm_head.") and
                    op["macro"] == "GROUPED_LINEAR"):
                self.assertEqual(op["inputs"][0], final_packed)

    def test_every_grouped_linear_is_static_and_fused(self) -> None:
        for op in build_decode_schedule()["operations"]:
            if op["macro"] != "GROUPED_LINEAR":
                continue
            params = op["parameters"]
            self.assertEqual(params["group_size"], 32)
            self.assertIn(params["weight_bits"], (4, 8))
            self.assertEqual(params["matrix_opcode"], "DIRECT_GEMM")
            self.assertEqual(
                params["accumulate_opcode"], "COMPLEX_FP32_MAC"
            )
            self.assertEqual(
                params["final_opcode"], "COMPLEX_FP32_REQUANTIZE"
            )
            self.assertTrue(params["weight_resident"])
            self.assertFalse(params["cpu_panel_conversion"])

    def test_argmax_reduction_covers_complete_vocabulary(self) -> None:
        argmax = [
            op for op in build_decode_schedule()["operations"]
            if op["macro"] == "ARGMAX_SLICE"
        ]
        self.assertEqual(len(argmax), (VOCAB_SIZE + VOCAB_CHUNK - 1) // VOCAB_CHUNK)
        self.assertEqual(argmax[-1]["parameters"]["slice_role"], "final")
        self.assertEqual(
            sum(op["parameters"]["length"] for op in argmax), VOCAB_SIZE
        )
        self.assertEqual(
            sum(op["parameters"]["instruction_count"] for op in argmax),
            (VOCAB_SIZE + 255) // 256,
        )

    def test_invalid_context_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_decode_schedule(0)


if __name__ == "__main__":
    unittest.main()
