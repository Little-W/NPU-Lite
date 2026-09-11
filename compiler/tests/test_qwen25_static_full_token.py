from __future__ import annotations

import unittest

from compiler.traditional import npu_assembler
from compiler.tvm_backend import qwen25_static_full_token as full_token
from compiler.tvm_backend import qwen25_static_vertical_slice as vertical
from compiler.tvm_backend import qwen25_w4a8_calibration as calibration_api


def _linear_document(label: str, activation_dma: bool, output_start: int) -> dict:
    tensors = {
        "activation_ddr": {
            "addr": 0,
            "space": "ddr",
            "base_select": "input",
            "dtype": "int8",
        },
        "activation_l1": {
            "addr": vertical.Q_PROJ_INPUT_L1,
            "space": "l1",
            "dtype": "int8",
        },
        "output_i32_t0": {
            "addr": vertical.Q_PROJ_OUTPUT_L1 + (output_start // 16) * 64,
            "space": "l1",
            "dtype": "int32",
        },
    }
    marker = {
        "name": f"{label}.marker",
        "engine": "dma",
        "opcode": "FILL",
        "depends_on": [f"{label}.activation_dma"] if activation_dma else [],
        "fields": {
            "common": {"dst": "output_i32_t0", "dst_dtype": "int32"},
            "dma": {"shape": [1], "count": 1, "fill_value": 1},
        },
    }
    operations = [marker]
    if activation_dma:
        operations.insert(
            0,
            {
                "name": f"{label}.activation_dma",
                "engine": "dma",
                "opcode": "COPY_1D",
                "depends_on": [],
                "fields": {
                    "common": {"src0": "activation_ddr", "dst": "activation_l1"},
                    "dma": {"shape": [896], "count": 896},
                },
            },
        )
    return {"tensors": tensors, "operations": operations}


def _fixture() -> tuple[dict, list[tuple[dict, dict]]]:
    linears = []
    loaded = []
    segment_index = 0

    def append_linear(name: str, n: int, boundaries: list[int]) -> None:
        nonlocal segment_index
        linear_index = len(linears)
        linears.append({"name": name, "n": n})
        start = 0
        for local_index, end in enumerate(boundaries):
            label = f"segment{segment_index}"
            segment = {
                "linear_index": linear_index,
                "columns": [start, end],
                "weight_image": {"offset": segment_index * 4096, "size_bytes": 64},
                "parameter_image": {"offset": segment_index * 1024, "size_bytes": 64},
            }
            loaded.append(
                (
                    segment,
                    _linear_document(label, local_index == 0, start),
                )
            )
            segment_index += 1
            start = end

    for layer in range(vertical.QWEN25_LAYERS):
        root = f"model.layers.{layer}"
        append_linear(f"{root}.self_attn.q_proj", 896, [896])
        append_linear(f"{root}.self_attn.k_proj", 128, [128])
        append_linear(f"{root}.self_attn.v_proj", 128, [128])
        append_linear(f"{root}.self_attn.o_proj", 896, [896])
        append_linear(f"{root}.mlp.gate_proj", 4864, [1344, 2688, 4032, 4864])
        append_linear(f"{root}.mlp.up_proj", 4864, [1344, 2688, 4032, 4864])
        append_linear(f"{root}.mlp.down_proj", 896, [416, 832, 896])
    lm_boundaries = list(range(2016, 151936, 2016)) + [151936]
    append_linear("lm_head", 151936, lm_boundaries)
    return {"linears": linears}, loaded


def _calibration() -> dict:
    return {
        "attention": {
            "format": calibration_api.ATTENTION_FORMAT,
            "format_version": calibration_api.ATTENTION_FORMAT_VERSION,
            "execution_contract": {"runtime_dynamic_scale": False},
            "layers": [
                {
                    "layer": layer,
                    "tensors": {
                        role: {"quantization": {"scale": 0.01, "zero_point": 0}}
                        for role in calibration_api.ATTENTION_TENSOR_ROLES
                    },
                }
                for layer in range(vertical.QWEN25_LAYERS)
            ],
        }
    }


class Qwen25StaticFullTokenTests(unittest.TestCase):
    def test_projection_prefetch_drops_future_phase_dependency(self) -> None:
        operations = [
            {
                "name": "phase.0", "engine": "complex", "opcode": "NORM",
                "flags": {"ordered": True},
            },
            {
                "name": "phase.1", "engine": "complex", "opcode": "NORM",
                "depends_on": ["phase.0"],
            },
            {
                "name": "projection.bias", "engine": "dma", "opcode": "COPY_1D",
                "depends_on": ["phase.1"],
            },
            {
                "name": "projection.weight", "engine": "dma", "opcode": "COPY_1D",
                "depends_on": ["projection.bias"],
            },
            {
                "name": "projection.gemm", "engine": "matrix",
                "opcode": "DIRECT_GEMM", "depends_on": ["projection.weight"],
            },
        ]

        self.assertTrue(
            full_token._overlap_first_projection_panel(
                operations,
                phase_prefix="phase.",
                projection_prefix="projection.",
            )
        )
        by_name = {operation["name"]: operation for operation in operations}
        self.assertNotIn("depends_on", by_name["projection.bias"])
        self.assertEqual(
            by_name["projection.weight"]["depends_on"], ["projection.bias"]
        )
        self.assertTrue(by_name["projection.gemm"]["flags"]["ordered"])
        self.assertLess(
            operations.index(by_name["projection.bias"]),
            operations.index(by_name["phase.1"]),
        )

    def test_projection_input_does_not_overlap_awq_parameter_buffers(self) -> None:
        input_start = vertical.Q_PROJ_INPUT_L1
        input_stop = input_start + vertical.QWEN25_HIDDEN
        parameter_buffers = ((0x40, 0x5EC0), (0x8000, 0xDEC0))
        self.assertTrue(
            all(input_stop <= start or input_start >= stop
                for start, stop in parameter_buffers)
        )

    def test_full_structure_compiles_and_remains_fail_closed(self) -> None:
        composition, loaded = _fixture()
        document = full_token.build_structural_document(
            composition, loaded, _calibration()
        )
        metadata = document["metadata"]
        self.assertEqual(metadata["model_layers"], 24)
        self.assertEqual(metadata["composition_linear_count"], 169)
        self.assertFalse(metadata["whole_token_executable"])
        self.assertTrue(metadata["structural_compile_only"])
        self.assertFalse(metadata["activation_replay"])
        self.assertFalse(metadata["runtime_cpu_tensor_math"])
        self.assertFalse(metadata["runtime_cpu_float_math"])
        self.assertFalse(metadata["runtime_dynamic_scale"])
        self.assertEqual(metadata["diagnostic_decode"], "greedy_argmax")
        self.assertFalse(metadata["release_sampling_executable"])
        self.assertEqual(
            metadata["release_sampling_required"],
            {
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "repetition_penalty": 1.1,
                "seed": 42,
            },
        )
        self.assertEqual(len(metadata["attention_static_scales"]), 24)
        self.assertEqual(metadata["runtime_cpu_large_tensor_bytes_per_token"], 0)
        self.assertEqual(
            metadata["fail_closed_at"],
            "layer_1_input_rmsnorm_static_parameters",
        )
        names = [operation["name"] for operation in document["operations"]]
        self.assertEqual(
            document["tensors"]["layer0_gate1_output_i32_t0"]["addr"],
            vertical.GATE_RAW_L1 + (1344 // 16) * 64,
        )
        self.assertEqual(
            document["tensors"]["layer0_down1_output_i32_t0"]["addr"],
            vertical.DOWN_RAW_L1 + (416 // 16) * 64,
        )
        self.assertEqual(
            document["tensors"]["lm0_output_i32_t0"]["addr"],
            full_token.LM_HEAD_WINDOW_L1,
        )
        self.assertEqual(
            document["tensors"]["lm30_output_i32_t0"]["addr"],
            full_token.LM_HEAD_WINDOW_L1,
        )
        self.assertIn("full.layer0.ffn.residual.768", names)
        self.assertIn("full.layer23.ffn.residual.768", names)
        self.assertIn("full.final_norm.7", names)
        self.assertIn("full.argmax.c151712", names)
        self.assertFalse(any(name.endswith("activation_dma") for name in names))
        rearm = [
            operation
            for operation in document["operations"]
            if operation["opcode"] == "EVENT_REARM"
        ]
        self.assertTrue(rearm)
        self.assertTrue(
            any(
                operation.get("depends_on")
                for operation in document["operations"]
            )
        )
        self.assertTrue(
            any(
                not operation.get("flags", {}).get("ordered", False)
                for operation in document["operations"]
                if operation["engine"] != "control"
            )
        )
        projection_markers = [
            operation for operation in document["operations"]
            if operation["name"].startswith("full.layer0.composition.segment")
            and operation["name"].endswith(".marker")
        ]
        self.assertEqual(len(projection_markers), 15)
        self.assertTrue(
            all(
                not item.get("flags", {}).get("ordered", False)
                for item in projection_markers[3:]
            )
        )
        self.assertTrue(
            all(0 <= int(operation["signal_event"]) <= 254 for operation in rearm)
        )
        argmax = [
            operation
            for operation in document["operations"]
            if operation["opcode"] == "ARGMAX"
        ]
        self.assertEqual(len(argmax), 603)
        self.assertEqual(
            sum(
                operation["fields"]["complex"]["slice_role"] == "reduce0_final"
                for operation in argmax
            ),
            1,
        )
        compiled, image = npu_assembler.compile_document(document)
        self.assertEqual(len(compiled), len(document["operations"]))
        self.assertEqual(len(image), len(compiled) * 16)
        self.assertEqual(
            [operation["command_id"] for operation in document["operations"]],
            [index % 1024 for index in range(len(document["operations"]))],
        )

    def test_rejects_non_qwen_linear_order(self) -> None:
        composition, loaded = _fixture()
        composition["linears"][7]["name"] = "model.layers.2.self_attn.q_proj"
        with self.assertRaisesRegex(
            full_token.Qwen25StaticFullTokenError,
            "Linear order",
        ):
            full_token.build_structural_document(
                composition, loaded, _calibration()
            )

    def test_rejects_missing_static_attention_calibration(self) -> None:
        composition, loaded = _fixture()
        calibration = _calibration()
        calibration["attention"]["layers"].pop()
        with self.assertRaisesRegex(
            full_token.Qwen25StaticFullTokenError,
            "layer 23 is missing",
        ):
            full_token.build_structural_document(
                composition, loaded, calibration
            )


if __name__ == "__main__":
    unittest.main()
