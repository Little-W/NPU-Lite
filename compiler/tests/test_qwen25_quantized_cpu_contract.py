from __future__ import annotations

import sys
import types
import unittest
import json
import tempfile
import struct
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler" / "traditional"))
sys.path.insert(0, str(ROOT / "compiler" / "examples" / "qwen3_int8"))

from compiler.examples.qwen3_int8 import export_awq_cpu_package as exporter
from compiler.tvm_backend.awq_w4a8_lowering import AwqGemmWeights
from compiler.tvm_backend import qwen25_w4a8_calibration as calibration_api


class Qwen25QuantizedCpuContractTests(unittest.TestCase):
    def test_mqr4_artifact_contract_is_driver_versioned_and_one_mib(self) -> None:
        payload = exporter._mqr4_artifact_contract(128)
        self.assertEqual(len(payload), exporter.MQR4_ARTIFACT_BYTES)
        words = struct.unpack("<16I", payload)
        self.assertEqual(words[:6], (
            exporter.MQR4_ARTIFACT_MAGIC,
            exporter.MQR4_ARTIFACT_VERSION,
            exporter.MQR4_ARTIFACT_BYTES,
            exporter.MQR4_REQUIRED_FLAGS,
            128,
            1 << 20,
        ))
        self.assertEqual(words[6:10], (1, 1, 1, 128))
        self.assertEqual(words[10:], (0,) * 6)
        with self.assertRaisesRegex(Exception, "group size 128"):
            exporter._mqr4_artifact_contract(64)

    def test_reconstruction_profile_carries_per_linear_clipping(self) -> None:
        metadata = {
            "format": exporter.OUTPUT_RECONSTRUCTION_FORMAT,
            "model": {"layers": 1, "group_size": 4},
            "algorithm": {"clipping_ratio": 0.98},
            "channel_smooth": None,
            "weights": [{
                "name": "model.layers.0.mlp.down_proj.weight",
                "array": "scale_0",
                "shape": [2, 3],
            }],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.npz"
            np.savez_compressed(
                path,
                metadata_json=np.asarray(json.dumps(metadata)),
                scale_0=np.full((2, 3), 0.25, dtype=np.float32),
            )
            scales, clipping = exporter._output_reconstruction_scales(
                path, layers=1, group_size=4, channel_smooth_profile=None
            )
        name = "model.layers.0.mlp.down_proj.weight"
        self.assertEqual(scales[name].shape, (2, 3))
        self.assertAlmostEqual(clipping[name], 0.98)

    def test_channel_smooth_identity_preserves_awq_grid(self) -> None:
        weights = AwqGemmWeights(
            codes=np.asarray([[1, 4], [6, 9], [10, 12], [15, 3]], dtype=np.uint8),
            zero_points=np.asarray([[7, 8]], dtype=np.uint8),
            scales=np.asarray([[0.25, 0.125]], dtype=np.float32),
            group_size=4,
        )
        transformed = exporter._requantize_smoothed_awq(
            weights, np.ones(4, dtype=np.float32)
        )
        np.testing.assert_array_equal(transformed.codes, weights.codes)
        np.testing.assert_array_equal(transformed.zero_points, weights.zero_points)
        np.testing.assert_allclose(transformed.scales, weights.scales, rtol=1e-6)

    def test_channel_smooth_group_constant_is_exactly_folded(self) -> None:
        weights = AwqGemmWeights(
            codes=np.asarray([[1, 4], [6, 9], [10, 12], [15, 3]], dtype=np.uint8),
            zero_points=np.asarray([[7, 8]], dtype=np.uint8),
            scales=np.asarray([[0.25, 0.125]], dtype=np.float32),
            group_size=4,
        )
        transformed = exporter._requantize_smoothed_awq(
            weights, np.full(4, 2.0, dtype=np.float32)
        )
        np.testing.assert_array_equal(transformed.codes, weights.codes)
        np.testing.assert_array_equal(transformed.zero_points, weights.zero_points)
        np.testing.assert_allclose(transformed.scales, weights.scales * 2.0, rtol=1e-6)

    def test_lm_head_quantization_uses_composition_shared_scale_blocks(self) -> None:
        values = np.ones(
            (exporter.LM_HEAD_SHARED_REQUANT_COLUMNS + 1, 64),
            dtype=np.float16,
        )
        values[-1, :] = np.float16(7.0)
        weights = exporter.quantize_dense_symmetric_w4(
            values,
            group_size=64,
            shared_output_columns=exporter.LM_HEAD_SHARED_REQUANT_COLUMNS,
        )
        self.assertEqual(weights.codes.shape, (64, values.shape[0]))
        self.assertTrue(np.all(weights.zero_points == 8))
        self.assertTrue(
            np.all(
                weights.scales[0, :-1]
                == weights.scales[0, 0]
            )
        )
        self.assertGreater(weights.scales[0, -1], weights.scales[0, 0])

    def test_cpu_reference_embeds_cmodel_integer_operator_programs(self) -> None:
        config = types.SimpleNamespace(
            hidden_size=896,
            intermediate_size=4864,
            head_dim=64,
            rms_norm_eps=1.0e-6,
        )
        templates = exporter._cpu_host_templates(config)
        inventory = {
            (int(template.operation_kind), int(template.inner))
            for template in templates
        }
        for width in (768, 896, 4096):
            for kind in range(1, 6):
                self.assertIn((kind, width), inventory)
        for width in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
            self.assertIn((6, width), inventory)
        self.assertIn((7, 64), inventory)
        for template in templates:
            if template.operation_kind == 4 and template.inner in (768, 4096):
                self.assertEqual(
                    template.result.runtime["inputs"][0]["dtype"], "int8"
                )
            if template.operation_kind == 6:
                self.assertEqual(len(template.parameter_segments), 1)

    def test_contract_carries_the_cmodel_static_scale_boundaries(self) -> None:
        root = "model.layers.0"
        names = {
            "model.embed_tokens.output",
            "model.norm.output",
            "lm_head.output",
            f"{root}.input",
            f"{root}.input_layernorm.output",
            f"{root}.post_attention_layernorm.input",
            f"{root}.post_attention_layernorm.output",
            f"{root}.self_attn.o_proj.output",
            f"{root}.mlp.gate_proj.output",
            f"{root}.mlp.up_proj.output",
            f"{root}.mlp.act_fn.output",
            f"{root}.mlp.down_proj.input",
            f"{root}.mlp.down_proj.output",
            f"{root}.output",
        }
        calibration = {
            "tensors": [
                {
                    "name": name,
                    "quantization": {"scale": 0.25, "zero_point": 0},
                }
                for name in sorted(names)
            ],
            "attention": {
                "layers": [
                    {
                        "layer": 0,
                        "tensors": {
                            role: {
                                "quantization": {
                                    "scale": 0.125,
                                    "zero_point": 0,
                                }
                            }
                            for role in calibration_api.ATTENTION_TENSOR_ROLES
                        },
                    }
                ]
            },
        }
        composition = {
            "linears": [
                {
                    "name": f"{root}.{section}.{projection}",
                    "output_scale": 0.01,
                }
                for section, projection in (
                    ("self_attn", "q_proj"),
                    ("self_attn", "k_proj"),
                    ("self_attn", "v_proj"),
                    ("self_attn", "o_proj"),
                    ("mlp", "gate_proj"),
                    ("mlp", "up_proj"),
                    ("mlp", "down_proj"),
                )
            ]
        }
        contract = exporter._quant_contract(calibration, composition, 1)
        self.assertEqual(contract.shape, (2, exporter.QUANT_CONTRACT_COLUMNS))
        self.assertAlmostEqual(float(contract[0, 0]), 0.25)
        self.assertAlmostEqual(
            float(contract[1, 0]), 0.25 * exporter.INT8_TO_INT16_SCALE
        )
        self.assertAlmostEqual(float(contract[1, 1]), 0.25)
        self.assertAlmostEqual(float(contract[1, 2]), 0.01)
        self.assertAlmostEqual(float(contract[1, 7]), 0.125)
        self.assertAlmostEqual(float(contract[1, 20]), 0.25 * exporter.INT8_TO_INT16_SCALE)
        self.assertAlmostEqual(float(contract[1, 21]), 0.25 * exporter.INT8_TO_INT16_SCALE)
        self.assertAlmostEqual(float(contract[1, 22]), 0.25 * exporter.INT8_TO_INT16_SCALE)
        self.assertAlmostEqual(
            float(contract[0, 3]), 0.25 * exporter.INT8_TO_INT16_SCALE
        )
        self.assertEqual(
            int(contract[0, 23]),
            exporter.QUANT_PROFILE_FLAGS["llm-balanced-v2"],
        )
        self.assertEqual(
            int(contract[1, 23]),
            exporter.QUANT_FLAG_DYNAMIC_LINEAR_A8
            | exporter.QUANT_FLAG_FP32_SWIGLU,
        )

    def test_static_profile_preserves_legacy_precision_contract(self) -> None:
        root = "model.layers.0"
        names = {
            "model.embed_tokens.output",
            "model.norm.output",
            "lm_head.output",
            f"{root}.input",
            f"{root}.input_layernorm.output",
            f"{root}.post_attention_layernorm.input",
            f"{root}.post_attention_layernorm.output",
            f"{root}.self_attn.o_proj.output",
            f"{root}.mlp.gate_proj.output",
            f"{root}.mlp.up_proj.output",
            f"{root}.mlp.act_fn.output",
            f"{root}.mlp.down_proj.input",
            f"{root}.mlp.down_proj.output",
            f"{root}.output",
        }
        calibration = {
            "tensors": [
                {
                    "name": name,
                    "quantization": {"scale": 0.25, "zero_point": 0},
                }
                for name in sorted(names)
            ],
            "attention": {
                "layers": [
                    {
                        "layer": 0,
                        "tensors": {
                            role: {
                                "quantization": {
                                    "scale": 0.125,
                                    "zero_point": 0,
                                }
                            }
                            for role in calibration_api.ATTENTION_TENSOR_ROLES
                        },
                    }
                ]
            },
        }
        composition = {
            "linears": [
                {
                    "name": f"{root}.{section}.{projection}",
                    "output_scale": 0.01,
                }
                for section, projection in (
                    ("self_attn", "q_proj"),
                    ("self_attn", "k_proj"),
                    ("self_attn", "v_proj"),
                    ("self_attn", "o_proj"),
                    ("mlp", "gate_proj"),
                    ("mlp", "up_proj"),
                    ("mlp", "down_proj"),
                )
            ]
        }
        contract = exporter._quant_contract(
            calibration, composition, 1, quant_profile="static-v1"
        )
        self.assertAlmostEqual(float(contract[0, 3]), 0.25)
        self.assertEqual(int(contract[0, 23]), 0)
        self.assertEqual(int(contract[1, 23]), 0)

    def test_group_dynamic_profile_uses_one_exclusive_activation_scale_mode(self) -> None:
        self.assertEqual(
            exporter.QUANT_PROFILE_FLAGS["llm-group-dynamic-v3"],
            exporter.QUANT_FLAG_GROUP_DYNAMIC_LINEAR_A8
            | exporter.QUANT_FLAG_FP32_SWIGLU
            | exporter.QUANT_FLAG_LM_HEAD_INT16,
        )
        self.assertEqual(
            exporter.QUANT_PROFILE_FLAGS["llm-group-dynamic-v3"]
            & exporter.QUANT_FLAG_DYNAMIC_LINEAR_A8,
            0,
        )

    def test_single_round_profile_extends_group_dynamic_contract(self) -> None:
        flags = exporter.QUANT_PROFILE_FLAGS["llm-group-single-round-v4"]
        self.assertEqual(
            flags,
            exporter.QUANT_FLAG_GROUP_DYNAMIC_LINEAR_A8
            | exporter.QUANT_FLAG_FP32_SWIGLU
            | exporter.QUANT_FLAG_LM_HEAD_INT16
            | exporter.QUANT_FLAG_SINGLE_ROUND_GROUP_ACCUM,
        )
        self.assertEqual(flags & exporter.QUANT_FLAG_DYNAMIC_LINEAR_A8, 0)

    def test_fp32_attention_profile_keeps_w4a8_single_round_contract(self) -> None:
        flags = exporter.QUANT_PROFILE_FLAGS[
            "llm-group-single-round-fp32-attention-v5"
        ]
        self.assertEqual(
            flags,
            exporter.QUANT_FLAG_GROUP_DYNAMIC_LINEAR_A8
            | exporter.QUANT_FLAG_FP32_SWIGLU
            | exporter.QUANT_FLAG_LM_HEAD_INT16
            | exporter.QUANT_FLAG_SINGLE_ROUND_GROUP_ACCUM
            | exporter.QUANT_FLAG_FP32_ATTENTION,
        )
        self.assertEqual(flags & exporter.QUANT_FLAG_DYNAMIC_LINEAR_A8, 0)

    def test_fp32_block_profile_quantizes_only_linear_inputs(self) -> None:
        flags = exporter.QUANT_PROFILE_FLAGS["llm-w4a8-fp32-block-v6"]
        self.assertEqual(
            flags,
            exporter.QUANT_FLAG_GROUP_DYNAMIC_LINEAR_A8
            | exporter.QUANT_FLAG_FP32_SWIGLU
            | exporter.QUANT_FLAG_LM_HEAD_INT16
            | exporter.QUANT_FLAG_SINGLE_ROUND_GROUP_ACCUM
            | exporter.QUANT_FLAG_FP32_ATTENTION
            | exporter.QUANT_FLAG_FP32_BLOCK_OPS,
        )
        self.assertEqual(flags & exporter.QUANT_FLAG_DYNAMIC_LINEAR_A8, 0)

    def test_fp32_group_accum_profile_matches_native_group_contract(self) -> None:
        flags = exporter.QUANT_PROFILE_FLAGS[
            "llm-w4a8-fp32-group-accum-v7"
        ]
        self.assertEqual(
            flags,
            exporter.QUANT_FLAG_GROUP_DYNAMIC_LINEAR_A8
            | exporter.QUANT_FLAG_FP32_SWIGLU
            | exporter.QUANT_FLAG_FP32_ATTENTION
            | exporter.QUANT_FLAG_FP32_BLOCK_OPS
            | exporter.QUANT_FLAG_FP32_GROUP_ACCUM,
        )
        self.assertEqual(flags & exporter.QUANT_FLAG_DYNAMIC_LINEAR_A8, 0)
        self.assertEqual(flags & exporter.QUANT_FLAG_LM_HEAD_INT16, 0)
        self.assertEqual(flags & exporter.QUANT_FLAG_SINGLE_ROUND_GROUP_ACCUM, 0)

    def test_token_dynamic_matrix_profile_uses_common_integer_shift(self) -> None:
        flags = exporter.QUANT_PROFILE_FLAGS[
            "llm-w4a8-token-dynamic-matrix-v8"
        ]
        self.assertTrue(flags & exporter.QUANT_FLAG_DYNAMIC_LINEAR_A8)
        self.assertFalse(flags & exporter.QUANT_FLAG_GROUP_DYNAMIC_LINEAR_A8)
        self.assertTrue(flags & exporter.QUANT_FLAG_SINGLE_ROUND_GROUP_ACCUM)
        self.assertTrue(flags & exporter.QUANT_FLAG_MATRIX_COMMON_SHIFT_ACCUM)
        self.assertFalse(flags & exporter.QUANT_FLAG_FP32_GROUP_ACCUM)

    def test_token_dynamic_fp32_profile_is_arithmetic_control(self) -> None:
        flags = exporter.QUANT_PROFILE_FLAGS[
            "llm-w4a8-token-dynamic-fp32-group-v9"
        ]
        self.assertTrue(flags & exporter.QUANT_FLAG_DYNAMIC_LINEAR_A8)
        self.assertTrue(flags & exporter.QUANT_FLAG_FP32_GROUP_ACCUM)
        self.assertFalse(flags & exporter.QUANT_FLAG_GROUP_DYNAMIC_LINEAR_A8)
        self.assertFalse(flags & exporter.QUANT_FLAG_SINGLE_ROUND_GROUP_ACCUM)
        self.assertFalse(flags & exporter.QUANT_FLAG_MATRIX_COMMON_SHIFT_ACCUM)

    def test_token_dynamic_wide_profile_retains_group_shifts(self) -> None:
        flags = exporter.QUANT_PROFILE_FLAGS[
            "llm-w4a8-token-dynamic-wide-v10"
        ]
        self.assertTrue(flags & exporter.QUANT_FLAG_DYNAMIC_LINEAR_A8)
        self.assertTrue(flags & exporter.QUANT_FLAG_SINGLE_ROUND_GROUP_ACCUM)
        self.assertFalse(flags & exporter.QUANT_FLAG_GROUP_DYNAMIC_LINEAR_A8)
        self.assertFalse(flags & exporter.QUANT_FLAG_FP32_GROUP_ACCUM)
        self.assertFalse(flags & exporter.QUANT_FLAG_MATRIX_COMMON_SHIFT_ACCUM)

    def test_token_dynamic_wide_output_profile_has_no_fp32_group_accum(self) -> None:
        flags = exporter.QUANT_PROFILE_FLAGS[
            "llm-w4a8-token-dynamic-wide-output-v11"
        ]
        self.assertTrue(flags & exporter.QUANT_FLAG_DYNAMIC_LINEAR_A8)
        self.assertTrue(flags & exporter.QUANT_FLAG_SINGLE_ROUND_GROUP_ACCUM)
        self.assertTrue(flags & exporter.QUANT_FLAG_DYNAMIC_LINEAR_OUTPUT)
        self.assertFalse(flags & exporter.QUANT_FLAG_FP32_GROUP_ACCUM)

    def test_mqr4_v20_profile_matches_cmodel_staged_math(self) -> None:
        flags = exporter.QUANT_PROFILE_FLAGS[
            "llm-w4a8-token-dynamic-mqr4-v20"
        ]
        self.assertEqual(flags, exporter.MQR4_QUANT_FLAGS)
        self.assertTrue(flags & exporter.QUANT_FLAG_DYNAMIC_LINEAR_A8)
        self.assertTrue(flags & exporter.QUANT_FLAG_SINGLE_ROUND_GROUP_ACCUM)
        self.assertTrue(flags & exporter.QUANT_FLAG_MATRIX_COMMON_SHIFT_ACCUM)
        self.assertTrue(flags & exporter.QUANT_FLAG_DYNAMIC_LINEAR_OUTPUT)
        self.assertFalse(flags & exporter.QUANT_FLAG_GROUP_DYNAMIC_LINEAR_A8)
        self.assertFalse(flags & exporter.QUANT_FLAG_FP32_GROUP_ACCUM)

if __name__ == "__main__":
    unittest.main()
