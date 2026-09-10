from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from compiler.tvm_backend.qwen35_native_npu_planner import (
    FORMAT,
    Qwen35PlanError,
    Qwen35TextConfig,
    build_decode_plan,
)


def _config() -> dict[str, object]:
    layers = [
        "linear_attention" if index % 4 != 3 else "full_attention"
        for index in range(24)
    ]
    return {
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 1024,
            "intermediate_size": 3584,
            "num_hidden_layers": 24,
            "layer_types": layers,
            "vocab_size": 248320,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 16,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "mamba_ssm_dtype": "float32",
            "rms_norm_eps": 1.0e-6,
        },
    }


class Qwen35NativeNpuPlannerTests(unittest.TestCase):
    def _load(self, document: dict[str, object]) -> Qwen35TextConfig:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            return Qwen35TextConfig.load(path)

    def test_official_geometry_and_bandwidth_are_accounted(self) -> None:
        config = self._load(_config())
        result = build_decode_plan(config, context_tokens=4096)
        self.assertEqual(result["format"], FORMAT)
        self.assertEqual(result["configuration"]["linear_attention_layers"], 18)
        self.assertEqual(result["configuration"]["full_attention_layers"], 6)
        self.assertEqual(result["weights"]["parameter_count"], 752_393_024)
        self.assertEqual(result["weights"]["matrix_parameter_count"], 751_894_528)
        self.assertEqual(result["weights"]["int4_bytes"], 375_947_264)
        self.assertEqual(result["weights"]["bf16_auxiliary_bytes"], 996_992)
        self.assertEqual(result["state"]["gdn_elements_per_layer"], 262_144)
        self.assertEqual(result["state"]["gdn_fp32_resident_bytes"], 18_874_368)
        self.assertEqual(result["state"]["gdn_bf16_resident_bytes"], 9_437_184)
        self.assertEqual(
            result["state"]["gdn_int8_per_row_resident_bytes"], 4_792_320
        )
        self.assertEqual(
            result["state"]["full_attention_int8_kv_read_bytes"],
            25_165_824,
        )
        candidate = result["bandwidth_lower_bounds"][
            "compact_qparams_bf16_state_candidate"
        ]
        self.assertGreater(candidate["maximum_token_s"], 1.8)
        self.assertLess(candidate["maximum_token_s"], 2.0)
        int8_candidate = result["bandwidth_lower_bounds"][
            "compact_qparams_int8_per_row_state_candidate"
        ]
        self.assertGreater(int8_candidate["maximum_token_s"], 1.8)
        self.assertEqual(
            result["weights"]["compact_record_format"],
            "CQ32_shared_exponent_int8_scale_int4_zero_point",
        )

    def test_recurrent_step_is_present_for_every_linear_layer(self) -> None:
        result = build_decode_plan(self._load(_config()), context_tokens=1)
        recurrent = [
            operation
            for operation in result["operations"]
            if operation["macro"] == "GATED_DELTA_RECURRENT_STEP"
        ]
        self.assertEqual(len(recurrent), 18)
        self.assertTrue(all(item["state_elements"] == 262_144 for item in recurrent))

    def test_rejects_non_fp32_official_state_contract(self) -> None:
        document = _config()
        document["text_config"]["mamba_ssm_dtype"] = "bfloat16"  # type: ignore[index]
        with self.assertRaisesRegex(Qwen35PlanError, "float32"):
            self._load(document)


if __name__ == "__main__":
    unittest.main()
