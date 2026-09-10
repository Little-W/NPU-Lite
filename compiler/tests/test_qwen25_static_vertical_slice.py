from __future__ import annotations

import unittest

from compiler.traditional import npu_assembler
from compiler.tvm_backend.qwen25_static_vertical_slice import (
    K_PROJ_OUTPUT_L1,
    Q_PROJ_INPUT_L1,
    Q_PROJ_OUTPUT_L1,
    V_PROJ_OUTPUT_L1,
    build_document,
)


def _minimal_q_projection() -> dict:
    return {
        "tensors": {
            "activation_ddr": {
                "addr": 0,
                "space": "ddr",
                "base_select": "input",
                "dtype": "int8",
            },
            "activation_l1": {
                "addr": Q_PROJ_INPUT_L1,
                "space": "l1",
                "dtype": "int8",
            },
            "output_i32_t0": {
                "addr": 0x50000,
                "space": "l1",
                "dtype": "int32",
            },
        },
        "operations": [
            {
                "name": "l0_q_proj_c0_896.activation_dma",
                "engine": "dma",
                "opcode": "COPY_1D",
                "depends_on": [],
                "fields": {
                    "common": {"src0": "activation_ddr", "dst": "activation_l1"},
                    "dma": {"shape": [896], "count": 896},
                },
            },
            {
                "name": "q_projection.marker",
                "engine": "dma",
                "opcode": "FILL",
                "depends_on": ["l0_q_proj_c0_896.activation_dma"],
                "fields": {
                    "common": {"dst": "output_i32_t0", "dst_dtype": "int32"},
                    "dma": {"shape": [1], "count": 1, "fill_value": 7},
                },
            },
        ],
    }


def _minimal_kv_projection(projection: str) -> dict:
    document = _minimal_q_projection()
    old_prefix = "l0_q_proj_c0_896"
    new_prefix = f"l0_{projection}_proj_c0_128"
    document["operations"][0]["name"] = new_prefix + ".activation_dma"
    document["operations"][1]["name"] = projection + "_projection.marker"
    document["operations"][1]["depends_on"] = [new_prefix + ".activation_dma"]
    return document


class Qwen25StaticVerticalSliceTests(unittest.TestCase):
    def test_slice_removes_activation_replay_and_compiles(self) -> None:
        document = build_document(_minimal_q_projection())
        names = [operation["name"] for operation in document["operations"]]
        self.assertNotIn("activation_ddr", document["tensors"])
        self.assertNotIn("l0_q_proj_c0_896.activation_dma", names)
        self.assertEqual(names[0], "full.embedding.gather")
        self.assertEqual(
            document["operations"][-1]["depends_on"],
            ["full.layer0.input_norm.7"],
        )
        self.assertFalse(document["metadata"]["whole_token_executable"])
        self.assertFalse(document["metadata"]["activation_replay"])
        self.assertEqual(document["metadata"]["next_missing_operator"], "layer_0_k_proj")
        compiled, image = npu_assembler.compile_document(document)
        self.assertEqual(len(compiled), 11)
        self.assertEqual(len(image), 11 * 16)

    def test_qkv_outputs_do_not_overlap_and_projections_are_chained(self) -> None:
        segments = [
            {"weight_image": {"offset": 0}, "parameter_image": {"offset": 0}},
            {"weight_image": {"offset": 401408}, "parameter_image": {"offset": 78848}},
            {"weight_image": {"offset": 458752}, "parameter_image": {"offset": 90112}},
        ]
        document = build_document(
            _minimal_q_projection(),
            _minimal_kv_projection("k"),
            _minimal_kv_projection("v"),
            projection_segments=segments,
        )
        self.assertEqual(document["tensors"]["q_output_i32_t0"]["addr"], Q_PROJ_OUTPUT_L1)
        self.assertEqual(document["tensors"]["k_output_i32_t0"]["addr"], K_PROJ_OUTPUT_L1)
        self.assertEqual(document["tensors"]["v_output_i32_t0"]["addr"], V_PROJ_OUTPUT_L1)
        self.assertEqual(document["metadata"]["next_missing_operator"], "layer_0_q_rope")
        self.assertEqual(document["operations"][-2]["depends_on"], ["q_projection.marker"])
        self.assertEqual(document["operations"][-1]["depends_on"], ["k_projection.marker"])
        compiled, image = npu_assembler.compile_document(document)
        self.assertEqual(len(compiled), 13)
        self.assertEqual(len(image), 13 * 16)


if __name__ == "__main__":
    unittest.main()
