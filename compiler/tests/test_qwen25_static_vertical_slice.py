from __future__ import annotations

import unittest

from compiler.traditional import npu_assembler
from compiler.tvm_backend.qwen25_static_vertical_slice import (
    Q_PROJ_INPUT_L1,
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
            "q_marker": {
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
                    "common": {"dst": "q_marker", "dst_dtype": "int32"},
                    "dma": {"shape": [1], "count": 1, "fill_value": 7},
                },
            },
        ],
    }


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


if __name__ == "__main__":
    unittest.main()
