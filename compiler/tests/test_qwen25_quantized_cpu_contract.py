from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler" / "traditional"))
sys.path.insert(0, str(ROOT / "compiler" / "examples" / "qwen3_int8"))

from compiler.examples.qwen3_int8 import export_awq_cpu_package as exporter
from compiler.tvm_backend import qwen25_w4a8_calibration as calibration_api


class Qwen25QuantizedCpuContractTests(unittest.TestCase):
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
            f"{root}.mlp.gate_proj.output",
            f"{root}.mlp.up_proj.output",
            f"{root}.mlp.act_fn.output",
            f"{root}.mlp.down_proj.input",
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


if __name__ == "__main__":
    unittest.main()
