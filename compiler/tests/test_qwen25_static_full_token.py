from __future__ import annotations

import struct
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

from compiler.traditional import npu_assembler
from compiler.tvm_backend import qwen25_awq_compositor as compositor
from compiler.tvm_backend import qwen25_static_full_token as full_token
from compiler.tvm_backend.quantization_contract import matrix_fixed_point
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


def _synthetic_mqr4_link(composition: dict, layer_count: int = 1) -> dict:
    fragments = []
    for layer in range(layer_count):
        for projection_offset, projection in enumerate(
            full_token.MQR4_LAYER0_PROJECTIONS
        ):
            index = layer * full_token.MQR4_LINEARS_PER_LAYER + projection_offset
            linear = composition["linears"][index]
            n = int(linear["n"])
            tiles = (n + 15) // 16
            mqr4_count = 2 * tiles + 1
            matrix_operations = [
                {
                    "name": f"{projection}_mqr4_{command}",
                    "engine": "matrix",
                    "opcode": (
                        "MQR4_GEMM"
                        if command in (0, tiles, tiles + 1)
                        else "MQR4_CONTINUE"
                    ),
                    "fields": {
                        "matrix": {
                            "phase": (
                                "accum" if command < tiles
                                else "reduce" if command == tiles
                                else "final"
                            )
                        }
                    },
                }
                for command in range(mqr4_count)
            ]
            operations = [
                {
                    "name": f"{projection}_dynamic",
                    "engine": "complex",
                    "opcode": "DYNAMIC_A8",
                    "fields": {},
                }
            ] + matrix_operations
            descriptor_count = 4
            fragments.append({
                "tensors": {},
                "operations": operations,
                "metadata": {
                    "linear_index": index,
                    "name": linear["name"],
                    "weight_window": 15,
                    "descriptor_count": descriptor_count,
                    "descriptor_bytes": descriptor_count * 256,
                    "mqr4_gemm_command_count": mqr4_count,
                    "mqr4_full_descriptor_command_count": 3,
                    "mqr4_continue_command_count": mqr4_count - 3,
                    "dynamic_a8_command_count": 1,
                },
            })
    return {
        "fragments": fragments,
        "layer_count": layer_count,
        "real_weight_profile_binding": layer_count == 1,
        "scratch_l1_ranges": {},
    }


def _synthetic_layer0_mqr4_link(composition: dict) -> dict:
    return _synthetic_mqr4_link(composition)


class Qwen25StaticFullTokenTests(unittest.TestCase):
    def test_int16_lm_head_argmax_preserves_compact_c_dtype(self) -> None:
        composition, loaded = _fixture()
        composition["linears"][-1]["output_dtype"] = "int16"
        document = full_token.build_structural_document(composition, loaded, _calibration())
        reductions = [op for op in document["operations"] if op["opcode"] == "ARGMAX"]
        self.assertEqual(len(reductions), 603)
        self.assertTrue(all(op["fields"]["common"]["src0"]["dtype"] == "int16"
                            for op in reductions))
        compiled, _ = npu_assembler.compile_document({
            "schema_version": document["schema_version"], "target": document["target"],
            "tensors": document["tensors"], "operations": [reductions[0]],
        })
        self.assertEqual((int.from_bytes(compiled[0].command, "little") >> 80) & 3, 3)

    def test_qk_rope_scales_reach_parameter_image_and_fixed_history(self) -> None:
        from unittest import mock
        from compiler.traditional import integer_requant

        composition, _loaded = _fixture()
        for linear in composition["linears"]:
            linear["output_scale"] = 0.01
        checkpoint_handle = mock.MagicMock()
        checkpoint_handle.__enter__.return_value.get_tensor.return_value = np.ones(
            vertical.QWEN25_HIDDEN, dtype=np.float32
        )
        plan = integer_requant.prepare_q15_rope_input_parameters(0.01, 0.01)
        qk_params = integer_requant.prepare_qrequant_parameters(
            plan.output_scale**2 / vertical.QWEN25_HEAD_DIM**0.5,
            0.01, 0, "int16"
        ).pack()
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp)
            (checkpoint / "config.json").write_text(
                '{"rms_norm_eps":1e-6,"rope_theta":1000000}'
            )
            with mock.patch.object(full_token, "safe_open", return_value=checkpoint_handle), \
                    mock.patch.object(full_token, "_calibration_scale", return_value=0.01):
                for position in (0, 127):
                    image, layouts, _final = full_token._build_static_parameter_image(
                        checkpoint, _calibration(), composition, logical_base=4096,
                        position=position, kv_capacity=32768,
                    )
                    for layout in layouts:
                        offset = layout["qk_requant"] - 4096
                        self.assertEqual(image[offset:offset+128], plan.requant.pack()*2)
                        offset = layout["attention"] - 4096
                        self.assertEqual(image[offset:offset+64], qk_params)
                        self.assertEqual(layout["query_post_rope_scale"], plan.output_scale)
                        self.assertEqual(layout["key_post_rope_scale"], plan.output_scale)
                        self.assertEqual(layout["rope_input_limit"], 23169)

        document = {"tensors": {}, "operations": [{"name": "full.layer0.q_rope.head0"}]}
        full_token._bind_qk_requant(document, 4096)
        self.assertEqual(document["operations"][-1]["name"], "full.layer0.q_rope.head0")
        conversions = [op for op in document["operations"] if op.get("opcode") == "REQUANTIZE"]
        self.assertEqual(len(conversions), 5)
        self.assertTrue(all(op["fields"]["common"]["src0"] == op["fields"]["common"]["dst"]
                            for op in conversions))

    def test_q15_coefficient_table_bound_covers_full_32k_context(self) -> None:
        # The one layer-wide KV scale covers every position, including tail
        # chunks. Do not silently assume the first-position identity table.
        maximum_gain = 0
        for position in range(32768):
            codes = struct.unpack("<64h", vertical._rope_coefficient_record(position, 1000000.0))
            maximum_gain = max(maximum_gain, max(abs(codes[i])+abs(codes[i+32]) for i in range(32)))
        self.assertLessEqual(maximum_gain, 46342)
        self.assertLessEqual(maximum_gain*23169, 1073725439)

    def test_shared_a8_consumer_overlaps_epilogue_but_guards_final_scratch(self) -> None:
        operations = [
            {
                "name": "k_proj_dma_state", "engine": "dma",
                "opcode": "COPY_1D", "depends_on": ["old_barrier"],
                "fields": {},
            },
            {
                "name": "k_proj_accum_0", "engine": "matrix",
                "opcode": "MQR4_GEMM",
                "fields": {"matrix": {"phase": "accum"}},
            },
            {
                "name": "k_proj_reduce_0", "engine": "matrix",
                "opcode": "MQR4_INLINE",
                "fields": {"matrix": {"phase": "reduce"}},
            },
            {
                "name": "k_proj_final_0", "engine": "matrix",
                "opcode": "MQR4_INLINE", "depends_on": ["k_proj_reduce_0"],
                "fields": {"matrix": {"phase": "final"}},
            },
        ]
        full_token._overlap_shared_a8_consumer(
            operations,
            previous_matrix_terminal="q_proj_final_last",
            same_bank_epilogue_terminal="q_proj_bias_epilogue_mac_batch_3",
            projection="layer0.k_proj",
        )
        self.assertEqual(
            operations[0]["depends_on"], ["q_proj_final_last"]
        )
        self.assertEqual(
            operations[-1]["depends_on"],
            ["k_proj_reduce_0", "q_proj_bias_epilogue_mac_batch_3"],
        )

    def test_shared_a8_final_rejects_a_third_event_wait(self) -> None:
        operations = [
            {"name": "state", "engine": "dma", "opcode": "COPY_1D"},
            {
                "name": "final", "engine": "matrix", "opcode": "MQR4_INLINE",
                "depends_on": ["reduce", "other"],
                "fields": {"matrix": {"phase": "final"}},
            },
        ]
        with self.assertRaisesRegex(
            full_token.Qwen25StaticFullTokenError,
            "two-event wait limit",
        ):
            full_token._overlap_shared_a8_consumer(
                operations,
                previous_matrix_terminal="matrix_done",
                same_bank_epilogue_terminal="old_epilogue_done",
                projection="layer0.k_proj",
            )

    def test_qkv_consumer_uses_ping_pong_final_and_scale_banks(self) -> None:
        from compiler.tvm_backend.awq_w4a8_lowering import (
            build_mqr4_v2_tiled_document,
        )
        from compiler.tvm_backend.mqr4_bias_epilogue import (
            add_mqr4_v2_batched_bias_epilogue,
        )
        from compiler.tvm_backend import qwen25_mqr4_v2_linear_graph as mqr4_graph

        dimensions = (
            (896, 896), (896, 128), (896, 128), (896, 896),
            (896, 4864), (896, 4864), (4864, 896),
        )
        fragments = []
        for offset, projection in enumerate(full_token.MQR4_LAYER0_PROJECTIONS):
            k, n = dimensions[offset]
            document = build_mqr4_v2_tiled_document(
                name=projection, k=k, n=n,
                source_ddr=0x10000, weight_ddr=0x20000,
                profile_ddr=0x30000, state_ddr=0x40000,
                output_ddr=0x50000, descriptor_ddr=0x60000 + offset * 0x1000,
                wide_spill_ddr=0x70000, shift_spill_ddr=0x80000,
                source_l1=mqr4_graph.L1_LAYOUT["source"],
                weight_l1=mqr4_graph.L1_LAYOUT["weight"],
                profile_l1=mqr4_graph.L1_LAYOUT["profile"],
                state_l1=mqr4_graph.L1_LAYOUT["state"],
                codes_l1=mqr4_graph.L1_LAYOUT["codes"],
                wide_l1=mqr4_graph.L1_LAYOUT["wide"],
                shifts_l1=mqr4_graph.L1_LAYOUT["shift"],
                summaries_l1=mqr4_graph.L1_LAYOUT["summary"],
                output_l1=mqr4_graph.L1_LAYOUT["output"],
                final_output_l1=(
                    (
                        full_token.MQR4_BATCH_FINAL_OUTPUT_L1,
                        full_token.MQR4_BATCH_FINAL_OUTPUT_ALT_L1,
                    )[offset % 2]
                ),
                output_scale_l1=(
                    (
                        mqr4_graph.L1_LAYOUT["output_scale"],
                        full_token.MQR4_OUTPUT_SCALE_ALT_L1,
                    )[offset % 2]
                ),
            )
            full_token._share_mqr4_dynamic_a8(
                document, name=projection, projection_offset=offset
            )
            if document.get("metadata", {}).get("dynamic_a8_role") == "consumer":
                ready_name = next(
                    operation["name"] for operation in document["operations"]
                    if operation["name"].endswith("_reuse_dynamic_ready")
                )
                first_matrix = next(
                    operation for operation in document["operations"]
                    if operation.get("engine") == "matrix"
                )
                first_matrix.setdefault("depends_on", []).append(ready_name)
            document["operations"] = [
                operation for operation in document["operations"]
                if operation["name"] != f"{projection}_dma_source"
            ]
            document["tensors"].pop("source_ddr_bytes", None)
            document["tensors"].pop("source_l1_bytes", None)
            document = add_mqr4_v2_batched_bias_epilogue(
                document, name=projection, n=n,
                bias_ddr=0x90000 + offset * 0x1000,
                ones_ddr=0xA0000,
                output_ddr=0xB0000 + offset * 0x1000,
                widened_l1=(
                    full_token.MQR4_BATCH_WIDENED_L1,
                    full_token.MQR4_BATCH_WIDENED_ALT_L1,
                )[offset % 2],
                fp32_output_l1=(
                    full_token.MQR4_BATCH_FP32_OUTPUT_L1,
                    full_token.MQR4_BATCH_FP32_OUTPUT_ALT_L1,
                )[offset % 2],
                ones_l1=full_token.MQR4_BATCH_ONES_L1,
                batch_columns=256,
            )
            document["metadata"].update({"weight_window": 0})
            fragments.append(document)

        operation_names = [
            "full.layer0.input_norm.0",
            "full.layer0.post_attention_norm.0",
            "full.layer0.attention.context_requant.head13.c48",
            "full.layer0.ffn.swiglu.4608",
        ]
        source_operations = [
            {"name": name, "engine": "complex", "opcode": "NOOP", "fields": {}}
            for name in operation_names
        ]
        with (
            mock.patch.object(full_token, "_batch_mqr4_weight_prefetch"),
            mock.patch.object(
                full_token, "_overlap_mqr4_down_weight_prefetch"
            ),
        ):
            _weight_windows, _kv_windows, _bindings, operations = (
                full_token._replace_layer_linears_with_mqr4(
                    {}, source_operations, fragments, layer=0
                )
            )
        prepartition_by_name = {
            operation["name"]: operation for operation in operations
        }
        self.assertNotIn(
            "full.layer0.mqr4.q_proj.q_proj_bias_epilogue_mac_batch_3",
            prepartition_by_name[
                "full.layer0.mqr4.k_proj.k_proj_final_0"
            ].get("depends_on", []),
        )
        self.assertNotIn(
            "full.layer0.mqr4.q_proj.q_proj_dma_output_batch_3",
            prepartition_by_name[
                "full.layer0.mqr4.k_proj.k_proj_bias_epilogue_widen_batch_0"
            ].get("depends_on", []),
        )
        self.assertIn(
            "full.layer0.mqr4.q_proj.q_proj_bias_epilogue_mac_batch_3",
            prepartition_by_name[
                "full.layer0.mqr4.k_proj.k_proj_bias_epilogue_load_ones"
            ].get("depends_on", []),
        )
        self.assertNotIn(
            "full.layer0.mqr4.q_proj.q_proj_dma_output_batch_3",
            prepartition_by_name[
                "full.layer0.mqr4.k_proj.k_proj_bias_epilogue_load_ones"
            ].get("depends_on", []),
        )
        self.assertIn(
            "full.layer0.mqr4.q_proj.q_proj_bias_epilogue_mac_batch_3",
            prepartition_by_name[
                "full.layer0.mqr4.v_proj.v_proj_final_0"
            ].get("depends_on", []),
        )
        full_token._partition_reusable_event_pools(
            operations, "test.layer0"
        )
        by_name = {operation["name"]: operation for operation in operations}
        q_matrix_terminal = next(
            operation["name"] for operation in reversed(operations)
            if operation["name"].startswith("full.layer0.mqr4.q_proj.")
            and operation.get("engine") == "matrix"
        )
        q_epilogue_terminal = (
            "full.layer0.mqr4.q_proj.q_proj_bias_epilogue_mac_batch_3"
        )
        q_epilogue_index = next(
            index for index, operation in enumerate(operations)
            if operation["name"] == q_epilogue_terminal
        )
        k_state_index = next(
            index for index, operation in enumerate(operations)
            if operation["name"] == "full.layer0.mqr4.k_proj.k_proj_dma_state"
        )
        k_accum_index = next(
            index for index, operation in enumerate(operations)
            if operation["name"] == "full.layer0.mqr4.k_proj.k_proj_accum_0"
        )
        k_final_index = next(
            index for index, operation in enumerate(operations)
            if operation["name"] == "full.layer0.mqr4.k_proj.k_proj_final_0"
        )
        barriers_before_k_accum = [
            operation["name"] for operation in operations[q_epilogue_index + 1:k_accum_index]
            if operation.get("opcode") == "EVENT_REARM_RANGE"
        ]
        barriers_before_k_final = [
            operation["name"] for operation in operations[k_accum_index + 1:k_final_index]
            if operation.get("opcode") == "EVENT_REARM_RANGE"
        ]
        self.assertGreater(k_state_index, q_epilogue_index)
        self.assertGreater(k_accum_index, k_state_index)
        self.assertFalse(barriers_before_k_accum)
        self.assertNotIn(
            q_epilogue_terminal,
            by_name["full.layer0.mqr4.k_proj.k_proj_final_0"].get("depends_on", []),
        )
        self.assertEqual(
            by_name["full.layer0.mqr4.k_proj.k_proj_dma_state"]["depends_on"],
            [q_matrix_terminal],
        )

    def test_layer_namespace_copies_q_panel_producer_before_attention_loop(self) -> None:
        template = {
            "tensors": {},
            "operations": [
                {
                    "name": "full.layer0.reusable_attention.q0.a_panel",
                    "engine": "dma",
                    "opcode": "SPLIT",
                    "fields": {"common": {
                        "src0": {"addr": vertical.Q_ROPE_L1,
                                 "space": "l1", "dtype": "int16"},
                        "dst": "full_attention_q_panel_head0_l1",
                    }},
                },
                {
                    "name": "full.layer0.reusable_attention.chunk0.loop_begin",
                    "engine": "control",
                    "opcode": "CONTEXT_LOOP_BEGIN",
                    "fields": {"control": {"body_commands": 1}},
                },
                {
                    "name": "full.layer0.reusable_attention.chunk0.qk.t0.q0.gemm",
                    "engine": "matrix",
                    "opcode": "DIRECT_GEMM",
                    "fields": {"common": {
                        "src0": "full_attention_q_panel_head0_l1",
                    }},
                },
            ],
        }
        _tensors, operations = full_token._namespace_layer_document(
            template, layer=3
        )
        names = [operation["name"] for operation in operations]
        self.assertIn(
            "full.layer3.reusable_attention.q0.a_panel", names
        )
        self.assertIn(
            "full.layer3.reusable_attention.chunk0.loop_begin", names
        )
        self.assertIn(
            "full.layer3.reusable_attention.chunk0.qk.t0.q0.gemm", names
        )
        q_panel_start = vertical.ATTENTION_Q_PANEL_BANKS_L1
        q_panel_end = q_panel_start + (
            vertical.QWEN25_QUERY_HEADS * vertical.ATTENTION_Q_PANEL_BYTES
        )
        mqr4_output_start = full_token.MQR4_BATCH_FINAL_OUTPUT_L1
        mqr4_output_end = (
            mqr4_output_start + full_token.MQR4_MAX_OUTPUT_COLUMNS * 2
        )
        self.assertEqual(q_panel_start, mqr4_output_start)
        self.assertLessEqual(q_panel_end, mqr4_output_end)

    def test_event_pool_keeps_context_patch_adjacent_to_ordered_target(self) -> None:
        operations = [
            {
                "name": "producer",
                "engine": "dma",
                "opcode": "COPY_1D",
                "fields": {},
            },
            {
                "name": "consumer",
                "engine": "matrix",
                "opcode": "DIRECT_GEMM",
                "depends_on": ["producer"],
                "fields": {},
            },
            {
                "name": "rope.patch",
                "engine": "control",
                "opcode": "CONTEXT_PATCH",
                "fields": {"control": {}},
            },
            {
                "name": "rope.dma",
                "engine": "dma",
                "opcode": "COPY_1D",
                "fields": {},
                "flags": {"ordered": True},
            },
        ]

        full_token._partition_reusable_event_pools(operations, "test")

        names = [str(item["name"]) for item in operations]
        patch_index = names.index("rope.patch")
        self.assertEqual(names[patch_index + 1], "rope.dma")
        self.assertEqual(
            names[patch_index - 1], "test.event_pool0.event_rearm_range"
        )

    def test_unordered_kv_prefetch_keeps_guard_patch_dma_atom(self) -> None:
        operations = [
            {
                "name": "kv.prefetch.guard",
                "engine": "control",
                "opcode": "CONTEXT_GUARD",
                "fields": {"control": {"skip_commands": 2}},
            },
            {
                "name": "kv.prefetch.patch",
                "engine": "control",
                "opcode": "CONTEXT_PATCH",
                "fields": {"control": {"target": "src0_aref"}},
            },
            {
                "name": "kv.prefetch.dma",
                "engine": "dma",
                "opcode": "COPY_1D",
                "fields": {},
                "flags": {"ordered": False},
            },
            {
                "name": "pv.current_chunk",
                "engine": "complex",
                "opcode": "ONLINE_SOFTMAX_PV",
                "fields": {},
                "flags": {"ordered": False},
            },
        ]

        full_token._partition_reusable_event_pools(operations, "test")

        names = [str(item["name"]) for item in operations]
        guard_index = names.index("kv.prefetch.guard")
        self.assertEqual(names[guard_index + 1 : guard_index + 3], [
            "kv.prefetch.patch", "kv.prefetch.dma",
        ])
        self.assertEqual(names[guard_index + 3], "pv.current_chunk")

    def test_shared_relocation_tracks_weight_and_kv_windows(self) -> None:
        tensors = {
            "weight": {
                "addr": 128,
                "space": "ddr",
                "base_select": "weight",
            },
            "profile": {
                "addr": 64,
                "space": "ddr",
                "base_select": "work",
            },
        }
        repack = {
            "segments": [{
                "source": {
                    "weight": {"offset": 128, "size_bytes": 64},
                    "parameter": {"offset": 64, "size_bytes": 64},
                },
                "weight": {
                    "byte_offset": 256,
                    "base_select": "weight",
                    "weight_window": 3,
                },
                "parameter": {
                    "byte_offset": 512,
                    "base_select": "kv",
                    "kv_window": 2,
                },
            }],
        }
        weight_windows, kv_windows = full_token._relocate_shared_tensors(
            tensors, repack
        )
        self.assertEqual(tensors["weight"]["addr"], 256)
        self.assertEqual(tensors["profile"]["addr"], 512)
        self.assertEqual(tensors["profile"]["base_select"], "kv")
        self.assertEqual(weight_windows, {"weight": 3})
        self.assertEqual(kv_windows, {"profile": 2})

    def test_copy_span_guard_rejects_byte_count_with_wide_dtype(self) -> None:
        tensors = {
            "source": {
                "addr": 0,
                "space": "ddr",
                "dtype": "int32",
                "region_bytes": 64,
            },
            "destination": {
                "addr": 0,
                "space": "l1",
                "dtype": "int32",
                "region_bytes": 64,
            },
        }
        operations = [{
            "name": "bad_raw_copy",
            "engine": "dma",
            "opcode": "COPY_1D",
            "fields": {
                "common": {"src0": "source", "dst": "destination"},
                "dma": {"shape": [64], "count": 64},
            },
        }]
        with self.assertRaisesRegex(
            full_token.Qwen25StaticFullTokenError,
            "count is in elements",
        ):
            full_token._validate_copy_1d_element_spans(tensors, operations)

    def test_mqr3_profile_recovery_preserves_composition_contract(self) -> None:
        words = []
        for segment in range(2):
            for group in range(2):
                zero_point = -3 + group
                word = (
                    (1 << 20)
                    | ((25 - 23) << 22)
                    | ((zero_point & 0xF) << 26)
                    | (3 << 30)
                )
                words.extend([word] * 16)
        payload = struct.pack(f"<{len(words)}I", *words)
        composition = {
            "segments": [
                {
                    "linear_index": 0,
                    "columns": [0, 16],
                    "matrix_requant": {"record_format": "MQR3"},
                    "parameter_image": {"offset": 0, "size_bytes": 128},
                },
                {
                    "linear_index": 0,
                    "columns": [16, 20],
                    "matrix_requant": {"record_format": "MQR3"},
                    "parameter_image": {"offset": 128, "size_bytes": 128},
                },
            ]
        }
        linear = {
            "name": "model.layers.0.synthetic",
            "n": 20,
            "group_count": 2,
            "activation_scale": 0.125,
            "output_scale": 0.25,
            "has_bias": False,
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "parameters.bin"
            path.write_bytes(payload)
            scales, zero_points, error = full_token._decode_composition_mqr3_profile(
                composition, 0, linear, path
            )
        # MQR3 ratio=(2^20 << 9)/2^25=16, hence sW=16*sY/sA=32.
        np.testing.assert_array_equal(scales, np.full((2, 20), 32.0))
        np.testing.assert_array_equal(
            zero_points,
            np.vstack((np.full(20, -3), np.full(20, -2))),
        )
        self.assertEqual(error, 0.0)

    def test_recovered_mqr3_scales_obey_compact_v3_fp32_precision(self) -> None:
        multiplier = 0x234567 << 9
        shift = 37
        word = (
            0x234567
            | ((shift - 23) << 22)
            | ((-2 & 0xF) << 26)
            | (3 << 30)
        )
        composition = {
            "segments": [{
                "linear_index": 0,
                "columns": [0, 1],
                "matrix_requant": {"record_format": "MQR3"},
                "parameter_image": {"offset": 0, "size_bytes": 64},
            }]
        }
        linear = {
            "name": "model.layers.0.synthetic",
            "n": 1,
            "group_count": 1,
            "activation_scale": 0.00857867207378149,
            "output_scale": 0.002576714940192909,
            "has_bias": False,
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "parameters.bin"
            path.write_bytes(struct.pack("<16I", word, *([0] * 15)))
            scales, _zero_points, _error = (
                full_token._decode_composition_mqr3_profile(
                    composition, 0, linear, path
                )
            )
        encoded, encoded_shift = matrix_fixed_point(float(scales[0, 0]))
        self.assertEqual(encoded & 0x7F, 0)
        self.assertNotEqual(encoded & (1 << 30), 0)
        self.assertEqual(encoded_shift, matrix_fixed_point(
            float(np.float32((multiplier / (1 << shift)) *
                             linear["output_scale"] / linear["activation_scale"]))
        )[1])

    def test_mqr4_static_scratch_is_aligned_disjoint_and_inside_l1(self) -> None:
        ranges = sorted((
            (full_token.MQR4_REQUANT_PARAMS_L1, 64),
            (full_token.MQR4_BATCH_FINAL_OUTPUT_L1,
             full_token.MQR4_MAX_OUTPUT_COLUMNS * 2),
            (full_token.MQR4_BATCH_WIDENED_L1,
             full_token.MQR4_MAX_OUTPUT_COLUMNS * 4),
            (full_token.MQR4_BATCH_FP32_OUTPUT_L1,
             full_token.MQR4_MAX_OUTPUT_COLUMNS * 4),
            (full_token.MQR4_BATCH_ONES_L1,
             full_token.MQR4_BATCH_ONES_BYTES),
        ))
        previous_end = 0
        for address, size in ranges:
            self.assertEqual(address % 64, 0)
            self.assertGreaterEqual(address, previous_end)
            self.assertLessEqual(address + size, full_token.L1_BYTES)
            self.assertTrue(address >= 0xF0200 or address + size <= 0xF0000)
            previous_end = address + size

    def test_mqr4_fragment_l1_audit_rejects_scratch_alias(self) -> None:
        scratch = {
            "requant": (full_token.MQR4_REQUANT_PARAMS_L1,
                         full_token.MQR4_REQUANT_PARAMS_L1 + 64),
            "final_output": (
                full_token.MQR4_BATCH_FINAL_OUTPUT_L1,
                full_token.MQR4_BATCH_FINAL_OUTPUT_L1
                + full_token.MQR4_MAX_OUTPUT_COLUMNS * 2),
            "output_widened": (
                full_token.MQR4_BATCH_WIDENED_L1,
                full_token.MQR4_BATCH_WIDENED_L1
                + full_token.MQR4_MAX_OUTPUT_COLUMNS * 4),
            "output_fp32": (
                full_token.MQR4_BATCH_FP32_OUTPUT_L1,
                full_token.MQR4_BATCH_FP32_OUTPUT_L1
                + full_token.MQR4_MAX_OUTPUT_COLUMNS * 4),
            "ones": (
                full_token.MQR4_BATCH_ONES_L1,
                full_token.MQR4_BATCH_ONES_L1
                + full_token.MQR4_BATCH_ONES_BYTES),
        }
        with self.assertRaisesRegex(
            full_token.Qwen25StaticFullTokenError, "overlaps requant scratch"
        ):
            full_token._validate_mqr4_fragment_l1(
                "q_proj",
                {
                    "core_tensor": {
                        "addr": full_token.MQR4_REQUANT_PARAMS_L1,
                        "space": "l1",
                        "dtype": "int32",
                        "region_bytes": 64,
                    }
                },
                scratch,
            )

    def test_mqr4_fragment_l1_audit_accepts_second_final_bank(self) -> None:
        scratch = {
            "requant": (
                full_token.MQR4_REQUANT_PARAMS_L1,
                full_token.MQR4_REQUANT_PARAMS_L1 + 64,
            ),
            "final_output": (
                full_token.MQR4_BATCH_FINAL_OUTPUT_L1,
                full_token.MQR4_BATCH_FINAL_OUTPUT_L1
                + full_token.MQR4_MAX_OUTPUT_COLUMNS * 2,
            ),
            "final_output_alt": (
                full_token.MQR4_BATCH_FINAL_OUTPUT_ALT_L1,
                full_token.MQR4_BATCH_FINAL_OUTPUT_ALT_L1
                + full_token.MQR4_MAX_OUTPUT_COLUMNS * 2,
            ),
            "output_scale_alt": (
                full_token.MQR4_OUTPUT_SCALE_ALT_L1,
                full_token.MQR4_OUTPUT_SCALE_ALT_L1 + 16,
            ),
            "output_widened": (
                full_token.MQR4_BATCH_WIDENED_L1,
                full_token.MQR4_BATCH_WIDENED_L1
                + full_token.MQR4_MAX_OUTPUT_COLUMNS * 4,
            ),
            "output_widened_alt": (
                full_token.MQR4_BATCH_WIDENED_ALT_L1,
                full_token.MQR4_BATCH_WIDENED_ALT_L1
                + full_token.MQR4_MAX_OUTPUT_COLUMNS * 4,
            ),
            "output_fp32": (
                full_token.MQR4_BATCH_FP32_OUTPUT_L1,
                full_token.MQR4_BATCH_FP32_OUTPUT_L1
                + full_token.MQR4_MAX_OUTPUT_COLUMNS * 4,
            ),
            "output_fp32_alt": (
                full_token.MQR4_BATCH_FP32_OUTPUT_ALT_L1,
                full_token.MQR4_BATCH_FP32_OUTPUT_ALT_L1
                + full_token.MQR4_MAX_OUTPUT_COLUMNS * 4,
            ),
            "ones": (
                full_token.MQR4_BATCH_ONES_L1,
                full_token.MQR4_BATCH_ONES_L1
                + full_token.MQR4_BATCH_ONES_BYTES,
            ),
            "shared_dynamic_state": (
                full_token.MQR4_SHARED_DYNAMIC_STATE_L1,
                full_token.MQR4_SHARED_DYNAMIC_STATE_L1 + 64,
            ),
        }
        end = full_token._validate_mqr4_fragment_l1(
            "k_proj",
            {
                "output_l1_0": {
                    "addr": full_token.MQR4_BATCH_FINAL_OUTPUT_ALT_L1,
                    "space": "l1",
                    "dtype": "int16",
                    "region_bytes": 2,
                },
                "q_proj_bias_epilogue_widened": {
                    "addr": full_token.MQR4_BATCH_WIDENED_L1,
                    "space": "l1",
                    "dtype": "int32",
                    "region_bytes": 4,
                },
                "k_proj_bias_epilogue_widened": {
                    "addr": full_token.MQR4_BATCH_WIDENED_ALT_L1,
                    "space": "l1",
                    "dtype": "int32",
                    "region_bytes": 4,
                },
                "q_proj_bias_epilogue_fp32_output": {
                    "addr": full_token.MQR4_BATCH_FP32_OUTPUT_L1,
                    "space": "l1",
                    "dtype": "fp32",
                    "region_bytes": 4,
                },
                "k_proj_bias_epilogue_fp32_output": {
                    "addr": full_token.MQR4_BATCH_FP32_OUTPUT_ALT_L1,
                    "space": "l1",
                    "dtype": "fp32",
                    "region_bytes": 4,
                },
            },
            scratch,
        )
        self.assertEqual(
            end, full_token.MQR4_BATCH_FP32_OUTPUT_L1 + 4
        )

    def test_layer0_seven_linear_mqr4_manifest_stays_fail_closed(self) -> None:
        composition, loaded = _fixture()
        static_layouts = [
            {"constants": layer * 0x10000,
             "ffn": layer * 0x10000 + 0x4000,
             "qk_requant": layer * 0x10000 + 0x3000}
            for layer in range(vertical.QWEN25_LAYERS)
        ]
        document = full_token.build_structural_document(
            composition,
            loaded,
            _calibration(),
            static_layouts=static_layouts,
            final_layout={"constants": 0x180000},
            mqr4_layer0_link=_synthetic_layer0_mqr4_link(composition),
        )
        metadata = document["metadata"]
        binding = metadata["main_graph_mqr4_v2"]
        self.assertTrue(binding["enabled"])
        self.assertEqual(binding["layer_count"], 1)
        self.assertEqual(binding["linear_count"], 7)
        self.assertEqual(binding["dynamic_a8_command_count"], 7)
        self.assertEqual(binding["mqr4_gemm_command_count"], 1591)
        self.assertEqual(binding["mqr4_full_descriptor_command_count"], 21)
        self.assertEqual(binding["mqr4_continue_command_count"], 1570)
        self.assertEqual(binding["descriptor_count"], 28)
        self.assertEqual(binding["descriptor_bytes"], 28 * 256)
        self.assertEqual(
            [item["name"].rsplit(".", 1)[-1] for item in binding["linears"]],
            list(full_token.MQR4_LAYER0_PROJECTIONS),
        )
        self.assertFalse(metadata["whole_token_executable"])
        self.assertFalse(binding["whole_token_capability"])
        self.assertEqual(
            metadata["fail_closed_at"],
            "layer_1_through_layer_23_mqr4_v2_binding",
        )
        self.assertEqual(
            metadata["unresolved_executable_bindings"],
            [
                "layer_1_through_layer_23_mqr4_v2_binding",
                "soc_external_descriptor_pointer_relocation",
                "full_24_layer_cmodel_numeric_validation",
            ],
        )
        names = [operation["name"] for operation in document["operations"]]
        self.assertFalse(any(
            name.startswith("full.layer0.composition.") for name in names
        ))
        self.assertEqual(
            [name for name in names if name.startswith("full.embedding.requant.")],
            [
                "full.embedding.requant.0",
                "full.embedding.requant.256",
                "full.embedding.requant.512",
                "full.embedding.requant.768",
            ],
        )
        first_q = next(
            index for index, name in enumerate(names)
            if name.startswith("full.layer0.mqr4.q_proj.")
        )
        self.assertLess(names.index("full.embedding.requant.768"), first_q)
        self.assertFalse(any(
            name.startswith("full.layer0.input_norm.")
            and name != "full.layer0.input_norm.parameters"
            for name in names
        ))
        self.assertFalse(any(
            name.startswith("full.layer0.post_attention_norm.")
            and name != "full.layer0.post_attention_norm.constants"
            for name in names
        ))
        for projection in full_token.MQR4_LAYER0_PROJECTIONS:
            self.assertTrue(any(
                name.startswith(f"full.layer0.mqr4.{projection}.")
                for name in names
            ))
        # Gate/up MQR4 epilogues produce raw composition-scale INT16 codes.
        # Keep the calibrated bridge before the INT8 SiLU/SwiGLU inputs while
        # dropping only the legacy compact-C tile packing.
        for projection in ("gate", "up"):
            self.assertIn(
                f"full.layer0.ffn.{projection}_requant.0", names
            )
            self.assertIn(
                f"full.layer0.ffn.{projection}_requant.4608", names
            )
            self.assertFalse(any(
                name.startswith(f"full.layer0.ffn.{projection}_pack.")
                for name in names
            ))

    def test_all_24_layers_bind_seven_mqr4_linears_and_fail_closed(self) -> None:
        composition, loaded = _fixture()
        static_layouts = [
            {"constants": layer * 0x10000,
             "ffn": layer * 0x10000 + 0x4000,
             "qk_requant": layer * 0x10000 + 0x3000}
            for layer in range(vertical.QWEN25_LAYERS)
        ]
        link = _synthetic_mqr4_link(composition, vertical.QWEN25_LAYERS)
        document = full_token.build_structural_document(
            composition,
            loaded,
            _calibration(),
            static_layouts=static_layouts,
            final_layout={"constants": 0x180000},
            mqr4_decoder_link=link,
        )
        metadata = document["metadata"]
        binding = metadata["main_graph_mqr4_v2"]
        self.assertEqual(binding["layer_count"], 24)
        self.assertEqual(binding["linear_count"], 168)
        self.assertEqual(binding["dynamic_a8_command_count"], 168)
        self.assertEqual(binding["mqr4_gemm_command_count"], 1591 * 24)
        self.assertEqual(binding["mqr4_full_descriptor_command_count"], 21 * 24)
        self.assertEqual(binding["mqr4_continue_command_count"], 1570 * 24)
        self.assertEqual(binding["descriptor_count"], 28 * 24)
        self.assertEqual(binding["descriptor_bytes"], 28 * 24 * 256)
        self.assertFalse(binding["real_weight_profile_binding"])
        self.assertFalse(binding["whole_token_capability"])
        self.assertFalse(metadata["weight_window_schedule_executable"])
        self.assertEqual(
            binding["descriptor_pointer_layout"],
            "unresolved_until_real_binding",
        )
        self.assertEqual(
            metadata["fail_closed_at"],
            "all_decoder_mqr4_real_weight_profile_binding",
        )
        self.assertEqual(
            metadata["unresolved_executable_bindings"],
            [
                "all_decoder_mqr4_real_weight_profile_binding",
                "mixed_decoder_lm_head_weight_image_binding",
                "soc_external_descriptor_pointer_relocation",
                "full_24_layer_cmodel_numeric_validation",
            ],
        )
        names = [operation["name"] for operation in document["operations"]]
        for layer in range(vertical.QWEN25_LAYERS):
            self.assertFalse(any(
                name.startswith(f"full.layer{layer}.composition.")
                for name in names
            ))
            for projection in full_token.MQR4_LAYER0_PROJECTIONS:
                self.assertTrue(any(
                name.startswith(f"full.layer{layer}.mqr4.{projection}.")
                for name in names
            ))
            if layer == 0:
                root = "full.layer0.mqr4.q_proj.q_proj"
                # Synthetic fragments name Matrix commands by ordinal and
                # intentionally omit FINAL/epilogue operation templates. The
                # dedicated scheduler unit test below supplies that graph.
                final16 = f"{root}_final_16"
                widen0 = f"{root}_bias_epilogue_widen_batch_0"
                if final16 in names and widen0 in names:
                    self.assertLess(names.index(widen0), names.index(final16))
                    self.assertLess(
                        names.index(f"{root}_dma_output_batch_0"),
                        names.index(f"{root}_final_16"),
                    )
                    by_name = {
                        operation["name"]: operation
                        for operation in document["operations"]
                    }
                    self.assertEqual(
                        by_name[final16].get("depends_on"),
                        [f"{root}_final_15"],
                    )
                    self.assertEqual(
                        by_name[widen0].get("depends_on"),
                        [f"{root}_final_15"],
                    )
            scope = f"full.layer{layer}"
            gate_terminal = max(
                index for index, name in enumerate(names)
                if name.startswith(f"{scope}.mqr4.gate_proj.")
            )
            up_first_accum = next(
                index for index, operation in enumerate(document["operations"])
                if operation["name"].startswith(f"{scope}.mqr4.up_proj.")
                and operation.get("engine") == "matrix"
                and operation.get("fields", {}).get("matrix", {}).get("phase")
                == "accum"
            )
            up_next_accum = next(
                index for index, operation in enumerate(document["operations"])
                if index > up_first_accum
                and operation["name"].startswith(f"{scope}.mqr4.up_proj.")
                and operation.get("engine") == "matrix"
                and operation.get("fields", {}).get("matrix", {}).get("phase")
                == "accum"
            )
            gate_requant = [
                operation for operation in document["operations"]
                if operation["name"].startswith(f"{scope}.ffn.gate_requant.")
            ]
            up_requant = [
                operation for operation in document["operations"]
                if operation["name"].startswith(f"{scope}.ffn.up_requant.")
            ]
            silu = [
                operation for operation in document["operations"]
                if operation["name"].startswith(f"{scope}.ffn.silu.")
            ]
            swiglu = [
                operation for operation in document["operations"]
                if operation["name"].startswith(f"{scope}.ffn.swiglu.")
            ]
            self.assertTrue(gate_requant)
            self.assertTrue(up_requant)
            self.assertTrue(silu)
            self.assertTrue(swiglu)
            self.assertLess(up_first_accum, names.index(gate_requant[0]["name"]))
            self.assertLess(names.index(silu[0]["name"]), up_next_accum)
            self.assertEqual(
                gate_requant[0].get("depends_on", []),
                [
                    names[gate_terminal],
                    f"{scope}.post_attention_norm.constants",
                ],
            )
            self.assertEqual(len(gate_requant), len(silu))
            self.assertEqual(len(up_requant), len(swiglu))
            for index, (gate_op, silu_op) in enumerate(
                zip(gate_requant, silu, strict=True)
            ):
                expected_gate_deps = (
                    [
                        names[gate_terminal],
                        f"{scope}.post_attention_norm.constants",
                    ]
                    if index == 0
                    else [gate_requant[index - 1]["name"]]
                )
                self.assertEqual(
                    gate_op.get("depends_on", []), expected_gate_deps
                )
                self.assertEqual(
                    silu_op.get("depends_on", []), [gate_op["name"]]
                )
            for index, (up_op, swiglu_op) in enumerate(
                zip(up_requant, swiglu, strict=True)
            ):
                expected_silu = f"{scope}.ffn.silu.{index * 256}"
                self.assertEqual(
                    swiglu_op.get("depends_on", []),
                    [up_op["name"], expected_silu],
                )

        link["real_weight_profile_binding"] = True
        real_bound = full_token.build_structural_document(
            composition,
            loaded,
            _calibration(),
            static_layouts=static_layouts,
            final_layout={"constants": 0x180000},
            mqr4_decoder_link=link,
        )
        self.assertEqual(
            real_bound["metadata"]["fail_closed_at"],
            "mixed_decoder_lm_head_weight_image_binding",
        )
        self.assertFalse(
            real_bound["metadata"]["main_graph_mqr4_v2"]["whole_token_capability"]
        )

        link["mixed_decoder_lm_head_weight_image_binding"] = True
        link["soc_descriptor_relocation_integrated"] = True
        link["parameter_window_count"] = 3
        physically_linked = full_token.build_structural_document(
            composition,
            loaded,
            _calibration(),
            static_layouts=static_layouts,
            final_layout={"constants": 0x180000},
            mqr4_decoder_link=link,
        )
        linked_metadata = physically_linked["metadata"]
        self.assertEqual(
            linked_metadata["fail_closed_at"],
            "full_24_layer_cmodel_numeric_validation",
        )
        self.assertEqual(
            linked_metadata["unresolved_executable_bindings"],
            ["full_24_layer_cmodel_numeric_validation"],
        )
        self.assertTrue(linked_metadata["weight_window_schedule_executable"])
        self.assertTrue(
            linked_metadata["kv_parameter_window_schedule_executable"]
        )
        self.assertEqual(
            linked_metadata["main_graph_mqr4_v2"]["parameter_window_count"], 3
        )

    def test_all_layer_link_rejects_noncontiguous_linear_indices(self) -> None:
        composition, loaded = _fixture()
        link = _synthetic_mqr4_link(composition, 2)
        link["fragments"][7]["metadata"]["linear_index"] = 8
        with self.assertRaisesRegex(
            full_token.Qwen25StaticFullTokenError,
            "binding/descriptor manifest is inconsistent",
        ):
            full_token.build_structural_document(
                composition,
                loaded,
                _calibration(),
                static_layouts=[
                    {"constants": layer * 0x10000,
                     "ffn": layer * 0x10000 + 0x4000,
                     "qk_requant": layer * 0x10000 + 0x3000}
                    for layer in range(vertical.QWEN25_LAYERS)
                ],
                final_layout={"constants": 0x180000},
                mqr4_decoder_link=link,
            )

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

    def test_mqr4_prefetch_reuses_weight_banks_after_last_accum(self) -> None:
        operations = [
            {
                "name": "prev.accum_0", "engine": "matrix",
                "opcode": "MQR4_GEMM",
                "fields": {"matrix": {"phase": "accum"}},
            },
            {
                "name": "prev.reduce_0", "engine": "matrix",
                "opcode": "MQR4_GEMM", "depends_on": ["prev.accum_0"],
                "fields": {"matrix": {"phase": "reduce"}},
            },
            {
                "name": "prev.final_0", "engine": "matrix",
                "opcode": "MQR4_GEMM", "depends_on": ["prev.reduce_0"],
                "fields": {"matrix": {"phase": "final"}},
            },
            {
                "name": "next.linear_dma_state", "engine": "dma",
                "opcode": "COPY_1D", "depends_on": ["prev.final_0"],
            },
            {
                "name": "next.linear_dma_weight_0", "engine": "dma",
                "opcode": "COPY_1D", "depends_on": ["next.linear_dma_state"],
            },
            {
                "name": "next.linear_dma_profile_resident", "engine": "dma",
                "opcode": "COPY_1D", "depends_on": ["next.linear_dma_weight_0"],
            },
            {
                "name": "next.accum_0", "engine": "matrix",
                "opcode": "MQR4_GEMM",
                "depends_on": ["next.linear_dma_profile_resident"],
                "fields": {"matrix": {"phase": "accum"}},
            },
            {
                "name": "next.linear_dma_weight_1", "engine": "dma",
                "opcode": "COPY_1D", "depends_on": ["next.accum_0"],
            },
        ]

        self.assertTrue(
            full_token._overlap_mqr4_linear_prefetch(
                operations,
                previous_prefix="prev.",
                next_prefix="next.",
            )
        )
        by_name = {operation["name"]: operation for operation in operations}
        self.assertEqual(
            by_name["next.linear_dma_weight_0"]["depends_on"],
            ["prev.accum_0"],
        )
        self.assertEqual(
            by_name["next.linear_dma_profile_resident"]["depends_on"],
            ["next.linear_dma_weight_0"],
        )
        self.assertEqual(
            by_name["next.linear_dma_weight_1"]["depends_on"],
            ["next.linear_dma_profile_resident"],
        )
        self.assertLess(
            operations.index(by_name["next.linear_dma_weight_1"]),
            operations.index(by_name["prev.reduce_0"]),
        )
        self.assertEqual(
            by_name["next.linear_dma_state"]["depends_on"], ["prev.final_0"]
        )

    def test_mqr4_batched_prefetch_moves_next_q_weights_before_reduce_final(self) -> None:
        operations = [
            {
                "name": "prev.down_accum_last", "engine": "matrix",
                "opcode": "MQR4_CONTINUE",
                "fields": {"matrix": {"phase": "accum"}},
            },
            {
                "name": "prev.down_reduce", "engine": "matrix",
                "opcode": "MQR4_GEMM",
                "depends_on": ["prev.down_accum_last"],
                "fields": {"matrix": {"phase": "reduce"}},
            },
            {
                "name": "prev.down_final", "engine": "matrix",
                "opcode": "MQR4_GEMM", "depends_on": ["prev.down_reduce"],
                "fields": {"matrix": {"phase": "final"}},
            },
            {
                "name": "next.q_proj.q_proj_dma_state", "engine": "dma",
                "opcode": "COPY_1D",
            },
            {
                "name": "next.q_proj.q_proj_dma_weight_batch_0", "engine": "dma",
                "opcode": "COPY_1D",
                "depends_on": ["next.q_proj.q_proj_dma_state"],
            },
            {
                "name": "next.q_proj.q_proj_dma_profile_resident", "engine": "dma",
                "opcode": "COPY_1D",
                "depends_on": ["next.q_proj.q_proj_dma_weight_batch_0"],
            },
            {
                "name": "next.q_proj.q_proj_accum_0", "engine": "matrix",
                "opcode": "MQR4_GEMM",
                "depends_on": ["next.q_proj.q_proj_dma_profile_resident"],
                "fields": {"matrix": {"phase": "accum"}},
            },
            {
                "name": "next.q_proj.q_proj_dma_weight_batch_1", "engine": "dma",
                "opcode": "COPY_1D",
                "depends_on": ["next.q_proj.q_proj_dma_profile_resident"],
            },
        ]

        self.assertTrue(
            full_token._overlap_mqr4_linear_prefetch(
                operations,
                previous_prefix="prev.",
                next_prefix="next.q_proj.",
            )
        )
        by_name = {operation["name"]: operation for operation in operations}
        self.assertEqual(
            by_name["next.q_proj.q_proj_dma_weight_batch_0"]["depends_on"],
            ["prev.down_accum_last"],
        )
        self.assertEqual(
            by_name["next.q_proj.q_proj_dma_profile_resident"]["depends_on"],
            ["next.q_proj.q_proj_dma_weight_batch_0"],
        )
        self.assertEqual(
            by_name["next.q_proj.q_proj_dma_weight_batch_1"]["depends_on"],
            ["next.q_proj.q_proj_dma_profile_resident"],
        )
        self.assertLess(
            operations.index(by_name["next.q_proj.q_proj_dma_weight_batch_1"]),
            operations.index(by_name["prev.down_reduce"]),
        )
        self.assertEqual(
            by_name["next.q_proj.q_proj_dma_state"].get("depends_on"), None
        )

    def test_down_state_dma_overlaps_explicit_swiglu_event_chain(self) -> None:
        layer = 3
        scope = f"full.layer{layer}"
        up_terminal = f"{scope}.mqr4.up_proj.up_proj_dma_output_batch_18"
        operations = [{
            "name": up_terminal,
            "engine": "dma",
            "opcode": "COPY_1D",
        }]
        chain_names: list[str] = []
        for start in range(0, 4864, 256):
            for suffix, opcode in (
                ("gate_requant", "REQUANTIZE"),
                ("up_requant", "REQUANTIZE"),
                ("silu", "ACT"),
                ("swiglu", "MUL_RESCALE"),
            ):
                name = f"{scope}.ffn.{suffix}.{start}"
                chain_names.append(name)
                operations.append({
                    "name": name,
                    "engine": "complex",
                    "opcode": opcode,
                    "flags": {"ordered": True},
                })
        state_name = f"{scope}.mqr4.down_proj.down_proj_dma_state"
        dynamic_name = f"{scope}.mqr4.down_proj.down_proj_dynamic_a8"
        operations.extend((
            {
                "name": state_name,
                "engine": "dma",
                "opcode": "COPY_1D",
                "depends_on": [up_terminal],
            },
            {
                "name": dynamic_name,
                "engine": "complex",
                "opcode": "DYNAMIC_A8",
                "depends_on": [state_name],
            },
        ))

        self.assertTrue(
            full_token._overlap_mqr4_down_state_with_swiglu(
                operations, layer
            )
        )
        by_name = {operation["name"]: operation for operation in operations}
        self.assertLess(
            operations.index(by_name[state_name]),
            operations.index(by_name[chain_names[0]]),
        )
        for index, name in enumerate(chain_names):
            self.assertNotIn("ordered", by_name[name].get("flags", {}))
            self.assertEqual(
                by_name[name]["depends_on"],
                [up_terminal if index == 0 else chain_names[index - 1]],
            )
        self.assertEqual(
            by_name[dynamic_name]["depends_on"],
            [state_name, chain_names[-1]],
        )

    def test_gate_requant_and_silu_overlap_up_matrix_accumulation(self) -> None:
        layer = 3
        scope = f"full.layer{layer}"
        gate_terminal = f"{scope}.mqr4.gate_proj.gate_proj_dma_output_batch_18"
        up_first = f"{scope}.mqr4.up_proj.up_accum_0"
        up_second = f"{scope}.mqr4.up_proj.up_accum_1"
        operations = [
            {"name": f"{scope}.ffn.parameters", "engine": "dma", "opcode": "COPY_1D"},
            {"name": gate_terminal, "engine": "dma", "opcode": "COPY_1D"},
            {
                "name": up_first,
                "engine": "matrix",
                "opcode": "MQR4_GEMM",
                "fields": {"matrix": {"phase": "accum"}},
            },
            {
                "name": up_second,
                "engine": "matrix",
                "opcode": "MQR4_CONTINUE",
                "fields": {"matrix": {"phase": "accum"}},
            },
        ]
        gate_names = []
        up_names = []
        silu_names = []
        swiglu_names = []
        for start in (0, 256):
            gate_name = f"{scope}.ffn.gate_requant.{start}"
            up_name = f"{scope}.ffn.up_requant.{start}"
            silu_name = f"{scope}.ffn.silu.{start}"
            swiglu_name = f"{scope}.ffn.swiglu.{start}"
            gate_names.append(gate_name)
            up_names.append(up_name)
            silu_names.append(silu_name)
            swiglu_names.append(swiglu_name)
            operations.extend((
                {
                    "name": gate_name,
                    "engine": "complex",
                    "opcode": "REQUANTIZE",
                    "flags": {"ordered": True},
                },
                {
                    "name": up_name,
                    "engine": "complex",
                    "opcode": "REQUANTIZE",
                    "flags": {"ordered": True},
                },
                {
                    "name": silu_name,
                    "engine": "complex",
                    "opcode": "ACT",
                    "flags": {"ordered": True},
                },
                {
                    "name": swiglu_name,
                    "engine": "complex",
                    "opcode": "MUL_RESCALE",
                    "flags": {"ordered": True},
                },
            ))

        self.assertTrue(
            full_token._overlap_mqr4_gate_glue_with_up(operations, layer=layer)
        )
        by_name = {operation["name"]: operation for operation in operations}
        self.assertLess(
            operations.index(by_name[up_first]),
            operations.index(by_name[gate_names[0]]),
        )
        self.assertLess(
            operations.index(by_name[up_first]),
            operations.index(by_name[up_second]),
        )
        self.assertEqual(
            by_name[gate_names[0]]["depends_on"],
            [gate_terminal, f"{scope}.ffn.parameters"],
        )
        self.assertEqual(
            by_name[gate_names[1]]["depends_on"], [gate_names[0]]
        )
        self.assertEqual(
            by_name[silu_names[0]]["depends_on"], [gate_names[0]]
        )
        self.assertEqual(
            by_name[silu_names[1]]["depends_on"], [gate_names[1]]
        )
        self.assertEqual(
            by_name[swiglu_names[0]]["depends_on"],
            [up_names[0], silu_names[0]],
        )
        self.assertEqual(
            by_name[swiglu_names[1]]["depends_on"],
            [up_names[1], silu_names[1]],
        )
        for name in (*gate_names, *silu_names):
            self.assertNotIn("ordered", by_name[name].get("flags", {}))
        self.assertEqual(
            [operation["name"] for operation in operations[
                operations.index(by_name[up_first]):
                operations.index(by_name[up_second])
            ]],
            [up_first, gate_names[0], silu_names[0]],
        )

    def test_down_weight_ring_prefetches_seven_panels_during_swiglu(self) -> None:
        layer = 3
        tensor_prefix = f"full.layer{layer}.mqr4.down_proj."
        down = f"{tensor_prefix}down_proj"
        release = f"full.layer{layer}.mqr4.up_proj.up_done"
        state = f"{down}_dma_state"
        dynamic = f"{down}_dynamic_a8"
        snapshot = f"{down}_snapshot_dynamic_state"
        marker = f"full.layer{layer}.ffn.gate_requant.0"
        tensors = {
            f"{tensor_prefix}profile_l1_resident_bytes": {
                "addr": full_token.MQR4_RESIDENT_PROFILE_L1,
                "space": "l1",
                "dtype": "int8",
                "region_bytes": 0x22200,
            },
        }
        for tile in range(56):
            for suffix, dtype in (
                (f"weight_l1_{tile}_bytes", "int8"),
                (f"weight_{tile}", "int4"),
            ):
                tensors[f"{tensor_prefix}{suffix}"] = {
                    "addr": full_token.MQR4_DOWN_WEIGHT_L1_RING[tile & 1],
                    "space": "l1",
                    "dtype": dtype,
                    "region_bytes": full_token.MQR4_DOWN_WEIGHT_PANEL_BYTES,
                }
        operations = [
            {"name": release, "engine": "dma", "opcode": "COPY_1D"},
            {
                "name": f"{down}_dma_weight_0", "engine": "dma",
                "opcode": "COPY_1D", "depends_on": [release],
            },
            {
                "name": f"{down}_dma_weight_1", "engine": "dma",
                "opcode": "COPY_1D", "depends_on": [release],
            },
            {
                "name": state, "engine": "dma", "opcode": "COPY_1D",
                "depends_on": [release],
            },
            {"name": marker, "engine": "complex", "opcode": "REQUANTIZE"},
            {"name": dynamic, "engine": "complex", "opcode": "DYNAMIC_A8"},
            {
                "name": snapshot, "engine": "dma", "opcode": "COPY_1D",
                "depends_on": [dynamic],
            },
        ]
        for tile in range(56):
            dma = f"{down}_dma_weight_{tile}"
            accum = f"{down}_accum_{tile}"
            if tile >= 2:
                operations.append({
                    "name": dma, "engine": "dma", "opcode": "COPY_1D",
                    "depends_on": [f"{down}_accum_{tile - 2}"],
                })
            dependencies = [dma]
            if tile:
                dependencies.insert(0, f"{down}_accum_{tile - 1}")
            operations.append({
                "name": accum, "engine": "matrix", "opcode": "MQR4_CONTINUE",
                "depends_on": dependencies,
            })

        self.assertTrue(full_token._overlap_mqr4_down_weight_prefetch(
            tensors, operations, layer
        ))
        names = [str(operation["name"]) for operation in operations]
        state_index = names.index(state)
        marker_index = names.index(marker)
        self.assertTrue(
            operations[names.index(snapshot)].get("flags", {}).get("ordered")
        )
        for tile, address in enumerate(full_token.MQR4_DOWN_WEIGHT_L1_RING):
            self.assertEqual(
                tensors[f"{tensor_prefix}weight_{tile}"]["addr"], address
            )
            if tile >= 2:
                dma_name = f"{down}_dma_weight_{tile}"
                self.assertGreater(names.index(dma_name), state_index)
                self.assertLess(names.index(dma_name), marker_index)
                self.assertEqual(
                    operations[names.index(dma_name)]["depends_on"], [release]
                )
                self.assertEqual(
                    operations[names.index(f"{down}_accum_{tile}")]["depends_on"],
                    [f"{down}_accum_{tile - 1}"],
                )
        ring = len(full_token.MQR4_DOWN_WEIGHT_L1_RING)
        for tile in range(ring, 56):
            dma_name = f"{down}_dma_weight_{tile}"
            self.assertEqual(
                operations[names.index(dma_name)]["depends_on"],
                [f"{down}_accum_{tile - ring}"],
            )
            self.assertEqual(
                tensors[f"{tensor_prefix}weight_{tile}"]["addr"],
                full_token.MQR4_DOWN_WEIGHT_L1_RING[tile % ring],
            )

    def test_ordinary_weight_batches_reduce_dma_tasks_and_prefetch(self) -> None:
        layer = 2
        projection = "q_proj"
        tensor_prefix = f"full.layer{layer}.mqr4.{projection}."
        root = f"{tensor_prefix}{projection}"
        tile_count = 18
        tensors = {
            f"{tensor_prefix}profile_l1_resident_bytes": {
                "addr": full_token.MQR4_RESIDENT_PROFILE_L1,
                "space": "l1",
                "dtype": "int8",
                "region_bytes": 0x26000,
            },
        }
        for tile in range(tile_count):
            tensors[f"{tensor_prefix}weight_ddr_{tile}_bytes"] = {
                "addr": tile * full_token.MQR4_WEIGHT_PANEL_BYTES,
                "space": "ddr",
                "base_select": "weight",
                "dtype": "int8",
                "region_bytes": full_token.MQR4_WEIGHT_PANEL_BYTES,
            }
            for suffix, dtype in (
                (f"weight_l1_{tile}_bytes", "int8"),
                (f"weight_{tile}", "int4"),
            ):
                tensors[f"{tensor_prefix}{suffix}"] = {
                    "addr": full_token.MQR4_WEIGHT_BATCH_L1_RING[
                        (tile // full_token.MQR4_WEIGHT_BATCH_PANELS)
                        % len(full_token.MQR4_WEIGHT_BATCH_L1_RING)
                    ],
                    "space": "l1",
                    "dtype": dtype,
                    "region_bytes": full_token.MQR4_WEIGHT_PANEL_BYTES,
                }

        profile = f"{root}_dma_profile_resident"
        operations = [
            {"name": f"{root}_dynamic_a8", "engine": "complex",
             "opcode": "DYNAMIC_A8"},
            {"name": f"{root}_dma_weight_0", "engine": "dma",
             "opcode": "COPY_1D", "depends_on": [f"{root}_dma_state"]},
            {"name": profile, "engine": "dma", "opcode": "COPY_1D",
             "depends_on": [f"{root}_dma_weight_0"]},
            {"name": f"{root}_accum_0", "engine": "matrix",
             "opcode": "MQR4_GEMM",
             "depends_on": [f"{root}_dynamic_a8", profile]},
            {"name": f"{root}_dma_weight_1", "engine": "dma",
             "opcode": "COPY_1D", "depends_on": [profile]},
            {"name": f"{root}_accum_1", "engine": "matrix",
             "opcode": "MQR4_CONTINUE",
             "depends_on": [f"{root}_accum_0", f"{root}_dma_weight_1"]},
        ]
        for tile in range(2, tile_count):
            operations.extend((
                {
                    "name": f"{root}_dma_weight_{tile}",
                    "engine": "dma", "opcode": "COPY_1D",
                    "depends_on": [f"{root}_accum_{tile - 2}"],
                },
                {
                    "name": f"{root}_accum_{tile}",
                    "engine": "matrix", "opcode": "MQR4_CONTINUE",
                    "depends_on": [
                        f"{root}_accum_{tile - 1}",
                        f"{root}_dma_weight_{tile}",
                    ],
                },
            ))

        weight_windows = {
            f"{tensor_prefix}weight_ddr_{tile}_bytes": 3
            for tile in range(tile_count)
        }
        self.assertTrue(full_token._batch_mqr4_weight_prefetch(
            tensors, operations, weight_windows,
            layer=layer, projection=projection,
        ))
        names = [str(operation["name"]) for operation in operations]
        batch_panels = full_token.MQR4_WEIGHT_BATCH_PANELS
        batch_count = (tile_count + batch_panels - 1) // batch_panels
        by_name = {str(operation["name"]): operation for operation in operations}
        batch_names = [f"{root}_dma_weight_batch_{batch}"
                       for batch in range(batch_count)]
        self.assertTrue(all(name in by_name for name in batch_names))
        self.assertFalse(any(f"{root}_dma_weight_{tile}" in by_name
                             for tile in range(tile_count)))
        self.assertEqual(
            by_name[batch_names[0]]["fields"]["dma"]["count"],
            batch_panels * full_token.MQR4_WEIGHT_PANEL_BYTES,
        )
        self.assertEqual(by_name[batch_names[1]]["depends_on"], [profile])
        self.assertEqual(
            by_name[f"{root}_accum_0"]["depends_on"],
            [f"{root}_dynamic_a8", profile],
        )
        self.assertEqual(by_name[profile]["depends_on"], [batch_names[0]])
        for batch in range(batch_count):
            self.assertEqual(
                weight_windows[f"{tensor_prefix}weight_ddr_batch_{batch}_bytes"],
                3,
            )
        for tile in range(tile_count):
            batch = tile // batch_panels
            local = tile % batch_panels
            self.assertEqual(
                tensors[f"{tensor_prefix}weight_{tile}"]["addr"],
                full_token.MQR4_WEIGHT_BATCH_L1_RING[
                    batch % len(full_token.MQR4_WEIGHT_BATCH_L1_RING)
                ] + local * full_token.MQR4_WEIGHT_PANEL_BYTES,
            )
            if tile:
                self.assertIn(
                    batch_names[batch],
                    by_name[f"{root}_accum_{tile}"]["depends_on"],
                )
        ring_slots = len(full_token.MQR4_WEIGHT_BATCH_L1_RING)
        for batch in range(2, min(ring_slots, batch_count)):
            self.assertEqual(
                by_name[batch_names[batch]]["depends_on"],
                [batch_names[batch - 1]],
            )
            self.assertEqual(
                names.index(batch_names[batch]),
                names.index(batch_names[batch - 1]) + 1,
            )
            # All first-use slots are filled before ACCUM tile 1.  This gives
            # the DMA engine enough lead time to hide their transfers behind
            # the first Matrix tiles.
            self.assertLess(
                names.index(batch_names[batch]),
                names.index(f"{root}_accum_1"),
            )
        for batch in range(ring_slots, batch_count):
            released_batch = batch - ring_slots
            last_consumer_tile = (
                (released_batch + 1) * batch_panels - 1
            )
            anchor = f"{root}_accum_{last_consumer_tile}"
            self.assertEqual(
                by_name[batch_names[batch]]["depends_on"], [anchor]
            )
            self.assertEqual(
                names.index(batch_names[batch]), names.index(anchor) + 1,
            )

    def test_cross_layer_q_four_batch_prefetch_uses_isolated_l1_tail(self) -> None:
        previous = "full.layer0.mqr4.down_proj.down_proj_accum_55"
        next_prefix = "full.layer1.mqr4.q_proj."
        root = f"{next_prefix}q_proj"
        batch_names = [f"{root}_dma_weight_batch_{batch}" for batch in range(4)]
        profile = f"{root}_dma_profile_resident"
        operations = [
            {"name": previous, "engine": "matrix", "opcode": "MQR4_CONTINUE",
             "fields": {"matrix": {"phase": "accum"}}},
            {"name": batch_names[0], "engine": "dma", "opcode": "COPY_1D"},
            {"name": profile, "engine": "dma", "opcode": "COPY_1D"},
            {"name": batch_names[1], "engine": "dma", "opcode": "COPY_1D"},
            {"name": "full.layer1.mqr4.q_proj.q_proj_accum_0",
             "engine": "matrix", "opcode": "MQR4_GEMM",
             "depends_on": ["full.layer1.mqr4.q_proj.q_proj_snapshot_dynamic_state"],
             "fields": {"matrix": {"phase": "accum"}}},
            {"name": batch_names[2], "engine": "dma", "opcode": "COPY_1D"},
            {"name": batch_names[3], "engine": "dma", "opcode": "COPY_1D"},
            {"name": "full.layer1.mqr4.q_proj.q_proj_accum_1",
             "engine": "matrix", "opcode": "MQR4_CONTINUE",
             "depends_on": ["full.layer1.mqr4.q_proj.q_proj_accum_0"]},
            {"name": "full.layer1.mqr4.q_proj.q_proj_accum_2",
             "engine": "matrix", "opcode": "MQR4_CONTINUE",
             "depends_on": ["full.layer1.mqr4.q_proj.q_proj_accum_1"]},
            {"name": "full.layer1.mqr4.q_proj.q_proj_accum_3",
             "engine": "matrix", "opcode": "MQR4_CONTINUE",
             "depends_on": ["full.layer1.mqr4.q_proj.q_proj_accum_2"]},
            {"name": "full.layer1.mqr4.q_proj.q_proj_accum_4",
             "engine": "matrix", "opcode": "MQR4_CONTINUE",
             "depends_on": ["full.layer1.mqr4.q_proj.q_proj_accum_3"]},
            {"name": "full.layer1.mqr4.q_proj.q_proj_accum_5",
             "engine": "matrix", "opcode": "MQR4_CONTINUE",
             "depends_on": ["full.layer1.mqr4.q_proj.q_proj_accum_4"]},
            {"name": "full.layer1.mqr4.q_proj.q_proj_accum_6",
             "engine": "matrix", "opcode": "MQR4_CONTINUE",
             "depends_on": ["full.layer1.mqr4.q_proj.q_proj_accum_5"]},
            {"name": "full.layer1.mqr4.q_proj.q_proj_accum_7",
             "engine": "matrix", "opcode": "MQR4_CONTINUE",
             "depends_on": ["full.layer1.mqr4.q_proj.q_proj_accum_6"]},
        ]
        tensors: dict[str, dict[str, int | str]] = {}
        for batch in (2, 3):
            tensors[f"{next_prefix}weight_l1_batch_{batch}_bytes"] = {
                "addr": full_token.MQR4_WEIGHT_BATCH_L1_RING[batch],
                "space": "l1", "dtype": "int8",
                "region_bytes": (full_token.MQR4_WEIGHT_BATCH_PANELS
                                 * full_token.MQR4_WEIGHT_PANEL_BYTES),
            }
            for local in range(full_token.MQR4_WEIGHT_BATCH_PANELS):
                tile = batch * full_token.MQR4_WEIGHT_BATCH_PANELS + local
                tensors[f"{next_prefix}weight_{tile}"] = {
                    "addr": full_token.MQR4_WEIGHT_BATCH_L1_RING[batch]
                            + local * full_token.MQR4_WEIGHT_PANEL_BYTES,
                    "space": "l1", "dtype": "int4",
                    "region_bytes": full_token.MQR4_WEIGHT_PANEL_BYTES,
                }

        self.assertTrue(full_token._overlap_mqr4_linear_prefetch(
            operations,
            previous_prefix="full.layer0.mqr4.down_proj.",
            next_prefix=next_prefix,
            tensors=tensors,
            prefetch_batches=4,
        ))
        by_name = {str(operation["name"]): operation for operation in operations}
        self.assertEqual(by_name[batch_names[0]]["depends_on"], [previous])
        self.assertEqual(by_name[profile]["depends_on"], [batch_names[0]])
        self.assertEqual(by_name[batch_names[1]]["depends_on"], [profile])
        self.assertEqual(by_name[batch_names[2]]["depends_on"], [batch_names[1]])
        self.assertEqual(by_name[batch_names[3]]["depends_on"], [batch_names[2]])
        self.assertEqual(
            by_name["full.layer1.mqr4.q_proj.q_proj_accum_0"]["depends_on"],
            ["full.layer1.mqr4.q_proj.q_proj_snapshot_dynamic_state", profile],
        )
        self.assertEqual(
            by_name["full.layer1.mqr4.q_proj.q_proj_accum_2"]["depends_on"],
            ["full.layer1.mqr4.q_proj.q_proj_accum_1", batch_names[1]],
        )
        self.assertEqual(
            by_name["full.layer1.mqr4.q_proj.q_proj_accum_4"]["depends_on"],
            ["full.layer1.mqr4.q_proj.q_proj_accum_3", batch_names[2]],
        )
        self.assertEqual(
            by_name["full.layer1.mqr4.q_proj.q_proj_accum_6"]["depends_on"],
            ["full.layer1.mqr4.q_proj.q_proj_accum_5", batch_names[3]],
        )
        names = [str(operation["name"]) for operation in operations]
        self.assertEqual(
            names[names.index(previous) + 1:names.index(previous) + 6],
            [batch_names[0], profile, batch_names[1], batch_names[2], batch_names[3]],
        )
        for batch, address in zip(
            (2, 3), full_token.MQR4_CROSS_LAYER_Q_PREFETCH_L1, strict=True
        ):
            self.assertEqual(
                tensors[f"{next_prefix}weight_l1_batch_{batch}_bytes"]["addr"],
                address,
            )
            for local in range(full_token.MQR4_WEIGHT_BATCH_PANELS):
                tile = batch * full_token.MQR4_WEIGHT_BATCH_PANELS + local
                expected = address + local * full_token.MQR4_WEIGHT_PANEL_BYTES
                self.assertEqual(
                    tensors[f"{next_prefix}weight_{tile}"]["addr"], expected
                )
        batch_bytes = (
            full_token.MQR4_WEIGHT_BATCH_PANELS
            * full_token.MQR4_WEIGHT_PANEL_BYTES
        )
        first_start, second_start = full_token.MQR4_CROSS_LAYER_Q_PREFETCH_L1
        self.assertGreaterEqual(second_start, first_start + batch_bytes)
        self.assertLessEqual(second_start + batch_bytes, full_token.L1_BYTES)

    def test_lm_head_prefetch_overlaps_argmax_with_next_first_panel(self) -> None:
        weight = "full.lm_head.segment1.lm_head_c16_32.wb0.weight_dma"
        profile = "full.lm_head.segment1.lm_head_c16_32.pb0.mqr1_dma"
        matrix = "full.lm_head.segment1.lm_head_c16_32.t1.direct_gemm"
        operations = [
            {
                "name": "full.lm_head.segment0.event_rearm_range",
                "engine": "control", "opcode": "EVENT_REARM_RANGE",
                "flags": {"ordered": True}, "signal_event": 7,
            },
            {
                "name": "full.argmax.c0", "engine": "complex",
                "opcode": "ARGMAX", "flags": {"ordered": True},
            },
            {
                "name": "full.argmax.c8", "engine": "complex",
                "opcode": "ARGMAX", "flags": {"ordered": True},
            },
            {
                "name": weight, "engine": "dma", "opcode": "COPY_1D",
                "signal_event": 0,
            },
            {
                "name": profile, "engine": "dma", "opcode": "COPY_1D",
                "depends_on": [weight], "signal_event": 1,
            },
            {
                "name": matrix, "engine": "matrix", "opcode": "DIRECT_GEMM",
                "depends_on": [profile], "signal_event": 2,
            },
            {
                "name": "full.lm_head.segment1.event_rearm_range",
                "engine": "control", "opcode": "EVENT_REARM_RANGE",
                "flags": {"ordered": True}, "signal_event": 2,
            },
        ]

        self.assertEqual(
            full_token._overlap_lm_head_segment_prefetch(operations, 2), 1
        )
        self.assertEqual(
            [operation["name"] for operation in operations[:5]],
            [
                "full.lm_head.segment0.event_rearm_range",
                weight,
                profile,
                "full.argmax.c0",
                "full.argmax.c8",
            ],
        )
        self.assertFalse(
            any(
                operation.get("flags", {}).get("ordered", False)
                for operation in operations[3:5]
            )
        )
        matrix_operation = next(
            operation for operation in operations if operation["name"] == matrix
        )
        self.assertFalse(
            matrix_operation.get("flags", {}).get("ordered", False)
        )
        self.assertEqual(
            matrix_operation["depends_on"], [profile, "full.argmax.c8"]
        )
        self.assertEqual(operations[0]["signal_event"], 7)
        self.assertEqual(operations[4]["signal_event"], 3)
        self.assertEqual(operations[-1]["signal_event"], 4)
        self.assertEqual(operations[3]["signal_event"], 4)
        self.assertEqual(operations[4]["depends_on"], ["full.argmax.c0"])

    def test_lm_head_input_does_not_overlap_awq_parameter_arena(self) -> None:
        input_start = full_token.LM_HEAD_ACTIVATION_L1
        input_stop = input_start + vertical.QWEN25_HIDDEN
        self.assertGreaterEqual(input_start, compositor.PARAM_L1_LIMIT)
        self.assertLessEqual(input_stop, full_token.L1_BYTES)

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
        for layer in range(vertical.QWEN25_LAYERS):
            layer_silu = [
                operation["fields"]["complex"]["function"]
                for operation in document["operations"]
                if operation["name"].startswith(
                    f"full.layer{layer}.ffn.silu."
                )
            ]
            self.assertEqual(
                layer_silu,
                ["silu"] + ["silu_stream"] * 18,
            )
        self.assertFalse(any(name.endswith("activation_dma") for name in names))
        rearm = [
            operation
            for operation in document["operations"]
            if operation["opcode"] == "EVENT_REARM_RANGE"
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

    def test_mqr4_final_norm_uses_fused_static_rms_a8(self) -> None:
        composition, loaded = _fixture()
        static_layouts = [
            {"constants": layer * 0x10000,
             "ffn": layer * 0x10000 + 0x4000,
             "qk_requant": layer * 0x10000 + 0x3000}
            for layer in range(vertical.QWEN25_LAYERS)
        ]
        link = _synthetic_mqr4_link(composition, vertical.QWEN25_LAYERS)
        link["parameter_physical_base"] = 0x01000000
        link["final_norm_descriptor_offset"] = 0x200000
        link["additional_external_descriptors"] = [
            {"offset": 0x200000, "bytes": 256}
        ]
        document = full_token.build_structural_document(
            composition, loaded, _calibration(),
            static_layouts=static_layouts,
            final_layout={"constants": 0x180000},
            mqr4_decoder_link=link,
        )
        final_norm = next(
            operation for operation in document["operations"]
            if operation["name"] == "full.final_norm.rms_a8"
        )
        self.assertEqual(final_norm["opcode"], "RMS_A8")
        self.assertEqual(
            final_norm["fields"]["complex"]["descriptor_addr"],
            0x01000000 + 0x200000,
        )
        names = [operation["name"] for operation in document["operations"]]
        self.assertFalse(any(name.startswith("full.final_norm.requant") for name in names))
        self.assertFalse(any(name.startswith("full.final_norm.") and name.rsplit(".", 1)[-1].isdigit() for name in names))
        compiled, _image = npu_assembler.compile_document({
            "schema_version": document["schema_version"],
            "target": document["target"],
            "tensors": document["tensors"],
            "operations": [final_norm],
        })
        self.assertEqual(len(compiled), 1)
        self.assertEqual(compiled[0].descriptor_addr, 0x01000000 + 0x200000)
        self.assertEqual(len(compiled[0].descriptor), 256)
        reusable_document = full_token.build_structural_document(
            composition, loaded, _calibration(),
            static_layouts=static_layouts,
            final_layout={"constants": 0x180000},
            mqr4_decoder_link=link,
            reusable_context=True,
            kv_capacity=32768,
            reusable_rope_table_offset=0x300000,
        )
        reusable_complex = [
            operation for operation in reusable_document["operations"]
            if operation.get("engine") == "complex"
        ]
        self.assertEqual(
            sum(operation["opcode"] == "RMS_A8" for operation in reusable_complex),
            1,
        )
        self.assertFalse(
            any(operation["opcode"] == "NORM" for operation in reusable_complex)
        )
        reusable_final_norm = next(
            operation for operation in reusable_complex
            if operation["name"] == "full.final_norm.rms_a8"
        )
        reusable_compiled, _reusable_image = npu_assembler.compile_document({
            "schema_version": reusable_document["schema_version"],
            "target": reusable_document["target"],
            "tensors": reusable_document["tensors"],
            "operations": [reusable_final_norm],
        })
        self.assertEqual(
            reusable_compiled[0].descriptor_addr,
            0x01000000 + 0x200000,
        )
        argmax = [
            operation
            for operation in document["operations"]
            if operation["opcode"] == "ARGMAX"
        ]
        self.assertEqual(len(argmax), 603)
        self.assertTrue(
            all(
                operation["fields"]["complex"].get("matrix_tiled_c", False)
                and 0 < int(operation["fields"]["complex"]["length"]) <= 256
                and int(operation["fields"]["complex"]["length"]) % 8 == 0
                for operation in argmax
            )
        )
        self.assertEqual(
            sum(
                operation["fields"]["complex"]["slice_role"] == "reduce0_final"
                for operation in argmax
            ),
            1,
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
