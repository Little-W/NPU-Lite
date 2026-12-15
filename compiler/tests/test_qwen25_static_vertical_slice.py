from __future__ import annotations

import struct
import unittest

import numpy as np

from compiler.traditional import npu_assembler
from compiler.tvm_backend.qwen25_static_vertical_slice import (
    ATTENTION_Q_PANEL_BANKS_L1,
    ATTENTION_Q_PANEL_BYTES,
    ATTENTION_CONTEXT_L1,
    ATTENTION_KV_HISTORY_L1,
    ATTENTION_PROBABILITY_PANEL_L1,
    KV_RECORD_BYTES,
    L1_BYTES,
    LAYER0_OUTPUT_L1,
    K_PROJ_OUTPUT_L1,
    NORM_PARAMETER_BYTES,
    O_PROJ_OUTPUT_L1,
    ONLINE_SCORES_BYTES,
    ONLINE_SCORES_L1,
    ONLINE_STATE_L1,
    ONLINE_VALUES_BYTES,
    ONLINE_VALUES_L1,
    POST_ATTENTION_RESIDUAL_L1,
    Q_PROJ_INPUT_L1,
    Q_PROJ_OUTPUT_L1,
    V_PROJ_OUTPUT_L1,
    QWEN25_HIDDEN,
    QWEN25_KV_HEADS,
    QWEN25_QUERY_HEADS,
    TOKEN_INDEX_L1,
    Qwen25VerticalSliceError,
    _layer0_kv_record_indices,
    _rope_coefficient_record,
    build_document,
    kv_history_dma_plan,
    online_softmax_pv_reference,
    tiled_attention_dma_lower_bound_cycles,
    tiled_attention_schedule,
    reusable_tiled_attention_schedule,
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


def _minimal_o_projection() -> dict:
    document = _minimal_q_projection()
    document["operations"][0]["name"] = "l0_o_proj_c0_896.activation_dma"
    document["operations"][1]["name"] = "o_projection.marker"
    document["operations"][1]["depends_on"] = [
        "l0_o_proj_c0_896.activation_dma"
    ]
    return document


def _minimal_ffn_projection(label: str, activation_dma: str | None) -> dict:
    document = _minimal_q_projection()
    document["operations"][1]["name"] = f"{label}.marker"
    if activation_dma is None:
        document["operations"] = [document["operations"][1]]
        document["operations"][0]["depends_on"] = []
    else:
        document["operations"][0]["name"] = activation_dma
        document["operations"][1]["depends_on"] = [activation_dma]
    return document


class Qwen25StaticVerticalSliceTests(unittest.TestCase):
    def test_full_token_gather_index_uses_reserved_l1_tail(self) -> None:
        documents = (
            _minimal_q_projection(),
            _minimal_kv_projection("k"),
            _minimal_kv_projection("v"),
            _minimal_o_projection(),
        )
        segments = [
            {"weight_image": {"offset": index * 4096},
             "parameter_image": {"offset": index * 1024}}
            for index in range(len(documents))
        ]
        document = build_document(
            *documents,
            projection_segments=segments,
            constants_parameter_bytes=4096,
            position=0,
            kv_capacity=1129,
        )

        self.assertEqual(
            document["tensors"]["full_token_index"]["addr"], TOKEN_INDEX_L1
        )
        self.assertEqual(TOKEN_INDEX_L1 % 16, 0)
        self.assertLessEqual(TOKEN_INDEX_L1 + 4, L1_BYTES)
        gather = next(
            operation for operation in document["operations"]
            if operation["name"] == "full.embedding.gather"
        )
        self.assertEqual(
            gather["fields"]["common"]["aux0"], "full_token_index"
        )

        index_start = TOKEN_INDEX_L1
        index_end = index_start + 4
        for name, tensor in document["tensors"].items():
            if name == "full_token_index" or tensor.get("space") != "l1":
                continue
            size = int(tensor.get("region_bytes", 0))
            if size <= 0:
                continue
            start = int(tensor["addr"])
            end = start + size
            self.assertTrue(
                index_end <= start or end <= index_start,
                f"input token index overlaps L1 tensor {name} "
                f"[{start:#x}, {end:#x})",
            )

    def test_layer_major_history_plan_keeps_one_mib_l1_and_tiles_long_context(self) -> None:
        token_bytes = 512
        self.assertEqual(
            kv_history_dma_plan(0, 1129, layer=0),
            (("resident", 0, token_bytes),),
        )
        self.assertEqual(
            kv_history_dma_plan(16, 1129, layer=3),
            (("resident", 3 * 1129 * token_bytes, 17 * token_bytes),),
        )
        long_plan = kv_history_dma_plan(1023, 1129, layer=23)
        self.assertEqual(len(long_plan), 8)
        self.assertEqual(long_plan[0], ("online", 23 * 1129 * token_bytes, 128 * token_bytes))
        self.assertEqual(
            long_plan[7], ("online", (23 * 1129 + 896) * token_bytes, 128 * token_bytes)
        )
        self.assertTrue(all(item[2] <= 128 * token_bytes for item in long_plan))
        wrapped = kv_history_dma_plan(1129, 1129, layer=0)
        self.assertEqual(wrapped[0], ("online", token_bytes, 128 * token_bytes))
        self.assertEqual(wrapped[-1], ("online", 0, token_bytes))

    def test_256k_hardware_context_streams_through_8bit_kv_windows(self) -> None:
        capacity = 262144
        token_bytes = 512
        plan = kv_history_dma_plan(capacity - 1, capacity, layer=23)
        self.assertEqual(len(plan), 2048)
        self.assertEqual(plan[0][1], 23 * capacity * token_bytes)
        self.assertEqual(plan[-1][1], (24 * capacity - 128) * token_bytes)
        self.assertEqual(sum(item[2] for item in plan), capacity * token_bytes)
        self.assertLess(plan[-1][1] + plan[-1][2], 1 << 32)
        with self.assertRaises(Qwen25VerticalSliceError):
            kv_history_dma_plan(0, capacity + 1, layer=0)

    def test_32k_context_uses_128_token_stream_chunks(self) -> None:
        plan = kv_history_dma_plan(32767, 32768, layer=23)
        self.assertEqual(len(plan), 256)
        self.assertEqual(plan[0], ("online", 23 * (1 << 24), 64 * 1024))
        self.assertEqual(plan[-1][1], 23 * (1 << 24) + (32768 - 128) * 512)
        self.assertTrue(all(item[2] == 64 * 1024 for item in plan))

    def test_tiled_attention_dependencies_and_dma_lower_bound(self) -> None:
        resident = tiled_attention_schedule(16, 1129, layer=3)
        resident_copies = [item for item in resident if item["opcode"] == "COPY_1D"]
        self.assertEqual(len(resident_copies), 1)
        update = next(item for item in resident if item["name"] == "online_softmax_pv_0")
        self.assertEqual(update["online_mode"], "init")
        self.assertEqual(resident[-1]["name"], "online_softmax_pv_final")
        self.assertEqual(resident[-1]["depends_on"], ["online_softmax_pv_0"])

        streamed = tiled_attention_schedule(1023, 1129, layer=23)
        copies = [item for item in streamed if item["opcode"] == "COPY_1D"]
        self.assertEqual(len(copies), 8)
        updates = [item for item in streamed if item["opcode"] == "ONLINE_SOFTMAX_PV"]
        self.assertEqual(len(updates), 9)
        self.assertEqual(updates[0]["online_mode"], "init")
        self.assertEqual(updates[1]["depends_on"], ["qk_gemm_1"])
        self.assertEqual(updates[-1]["online_mode"], "final")
        self.assertEqual(updates[-1]["depends_on"], ["online_softmax_pv_7"])
        self.assertEqual(tiled_attention_dma_lower_bound_cycles(1023, 1129, layer=23), 65536)

    def test_reusable_32k_attention_uses_one_fixed_loop_body(self) -> None:
        schedule = reusable_tiled_attention_schedule(32768, layer=23)
        begins = [item for item in schedule if item["opcode"] == "CONTEXT_LOOP_BEGIN"]
        ends = [item for item in schedule if item["opcode"] == "CONTEXT_LOOP_END"]
        length_patches = [
            item for item in schedule
            if item["opcode"] == "CONTEXT_PATCH"
            and item["target"] == "online_valid_length"
        ]
        online = [
            item for item in schedule
            if item["opcode"] == "ONLINE_SOFTMAX_PV"
            and item.get("online_mode") != "final"
        ]
        self.assertEqual(len(begins), 1)
        self.assertEqual(len(ends), 1)
        self.assertEqual(begins[0]["chunk_log2"], 7)
        self.assertEqual(
            sum(1 for item in schedule if item.get("source_aref_relocated")), 1
        )
        self.assertEqual(len(length_patches), 1)
        self.assertEqual(len(online), 1)
        self.assertEqual(length_patches[0]["position_bias"], 0)
        self.assertEqual(length_patches[0]["position_source"], "loop_chunk")
        with self.assertRaises(Qwen25VerticalSliceError):
            reusable_tiled_attention_schedule(1129, layer=0)

    def test_online_softmax_pv_matches_materialized_reference(self) -> None:
        rng = np.random.default_rng(20260912)
        scores = rng.normal(0.0, 2.0, size=17)
        values = rng.normal(0.0, 1.0, size=(17, 8))
        chunks = (slice(0, 5), slice(5, 16), slice(16, 17))
        actual = online_softmax_pv_reference(
            [scores[item] for item in chunks], [values[item] for item in chunks]
        )
        weights = np.exp(scores - scores.max())
        expected = weights @ values / weights.sum()
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-13)

    def test_online_softmax_pv_32k_chunk_contract(self) -> None:
        rng = np.random.default_rng(20260914)
        scores = rng.normal(0.0, 2.0, size=32768)
        values = rng.normal(0.0, 1.0, size=(32768, 64))
        score_chunks = [scores[start:start + 128] for start in range(0, 32768, 128)]
        value_chunks = [values[start:start + 128] for start in range(0, 32768, 128)]
        actual = online_softmax_pv_reference(score_chunks, value_chunks)
        weights = np.exp(scores - scores.max())
        expected = weights @ values / weights.sum()
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2e-12)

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

    def test_rope_pack_and_ring_scatter_are_position_specialized(self) -> None:
        documents = (
            _minimal_q_projection(),
            _minimal_kv_projection("k"),
            _minimal_kv_projection("v"),
        )
        segments = [
            {"weight_image": {"offset": 0}, "parameter_image": {"offset": 0}}
            for _ in documents
        ]
        document = build_document(
            *documents,
            projection_segments=segments,
            constants_parameter_bytes=1024,
            position=1025,
            kv_capacity=1024,
        )
        self.assertEqual(document["metadata"]["kv_write_slot"], 1)
        self.assertEqual(_layer0_kv_record_indices(1025, 1024), (2, 3))
        opcodes = [operation["opcode"] for operation in document["operations"]]
        self.assertEqual(opcodes.count("PACK"), 3)
        self.assertEqual(opcodes.count("ROPE"), 16)
        self.assertEqual(opcodes.count("SCATTER_ND"), 1)
        scatter = document["operations"][-1]
        self.assertEqual(scatter["fields"]["dma"], {"block_count": 2, "block_bytes": 256})
        self.assertEqual(scatter["fields"]["common"]["dst"], "full_kv_ring_ddr")
        compiled, image = npu_assembler.compile_document(document)
        self.assertEqual(len(image), len(compiled) * 16)

        position_zero = struct.unpack("<64h", _rope_coefficient_record(0, 1.0e6))
        self.assertEqual(position_zero[:32], (32767,) * 32)
        self.assertEqual(position_zero[32:], (0,) * 32)
        larger_ring = build_document(
            *documents,
            projection_segments=segments,
            constants_parameter_bytes=1024,
            position=0,
            kv_capacity=4096,
        )
        self.assertEqual(larger_ring["metadata"]["kv_capacity"], 4096)

    def test_reusable_ring_chunks_use_static_slots_and_online_tail_patches(self) -> None:
        documents = (
            _minimal_q_projection(),
            _minimal_kv_projection("k"),
            _minimal_kv_projection("v"),
            _minimal_o_projection(),
        )
        segments = [
            {"weight_image": {"offset": 0}, "parameter_image": {"offset": 0}}
            for _ in documents
        ]
        document = build_document(
            *documents,
            projection_segments=segments,
            constants_parameter_bytes=4096,
            position=0,
            kv_capacity=128,
            wide_residual=True,
            reusable_context=True,
            reusable_rope_table_offset=8192,
            reusable_attention_scales={"qk_score": 1.0, "value_raw": 1.0},
        )
        ring = [
            (name, tensor) for name, tensor in document["tensors"].items()
            if name == "full_kv_ring_ddr_loop_chunk"
        ]
        self.assertEqual(len(ring), 1)
        self.assertEqual(ring[0][1]["addr"], 0)
        source_patch = next(
            operation for operation in document["operations"]
            if operation["opcode"] == "CONTEXT_PATCH"
            and operation["fields"]["control"].get("position_source") == "loop_chunk"
            and operation["fields"]["control"]["target"] == "src0_aref"
        )
        self.assertEqual(source_patch["fields"]["control"]["stride_bytes"], 512)
        self.assertEqual(source_patch["fields"]["control"]["position_bias"], 128)
        operations = document["operations"]
        scatter_index = next(
            index for index, operation in enumerate(operations)
            if operation["name"] == "full.layer0.kv_ring_scatter"
        )
        self.assertGreater(scatter_index, 0)
        self.assertEqual(
            operations[scatter_index - 1]["opcode"], "CONTEXT_PATCH"
        )
        self.assertEqual(
            operations[scatter_index - 1]["fields"]["control"]["target"],
            "src0_aref",
        )
        rope_copy = next(
            operation for operation in operations
            if operation["name"] == "full.layer0.reusable_rope_coefficients"
        )
        self.assertEqual(
            rope_copy["fields"]["common"]["src0"], "full_rope_table_ddr"
        )
        self.assertEqual(
            rope_copy["fields"]["common"]["dst"], "full_rope_coeff_l1"
        )
        self.assertEqual(rope_copy["fields"]["dma"], {"shape": [64], "count": 64})
        self.assertTrue(any(
            operation["opcode"] == "CONTEXT_PATCH"
            and operation["fields"]["control"]["target"] == "online_valid_length"
            for operation in operations
        ))
        parameter_copy = next(
            operation for operation in operations
            if operation["name"] == "full.layer0.reusable_attention.parameters"
        )
        self.assertEqual(parameter_copy["opcode"], "COPY_1D")
        self.assertEqual(parameter_copy["fields"]["dma"]["count"], 192)
        self.assertEqual(
            parameter_copy["fields"]["common"]["dst"],
            "full_attention_parameter_bytes_l1",
        )
        self.assertFalse(any(
            ".attention.score_requant." in operation["name"]
            for operation in operations
        ))
        q_panel_ops = [
            operation for operation in operations
            if operation["name"].startswith(
                "full.layer0.reusable_attention.q"
            ) and operation["name"].endswith(".a_panel")
        ]
        full_tile_transposes = [
            operation for operation in operations
            if ".reusable_attention.chunk0.qk.t" in operation["name"]
            and operation["opcode"] == "TRANSPOSE_2D"
        ]
        self.assertEqual(len(full_tile_transposes), 8 * 2)
        self.assertTrue(all(
            operation["fields"]["common"]["dst"]
            in {"full_attention_k_panel_l1", "full_attention_k_panel_alt_l1"}
            for operation in full_tile_transposes
        ))
        strided_transposes = [
            operation for operation in full_tile_transposes
            if "src_stride_bytes" in operation["fields"]["dma"]
        ]
        self.assertTrue(strided_transposes)
        self.assertTrue(all(
            operation["fields"]["common"]["src0"]["addr"]
            >= ATTENTION_KV_HISTORY_L1
            and operation["fields"]["dma"]["src_stride_bytes"]
            == 2 * KV_RECORD_BYTES
            for operation in strided_transposes
        ))
        optimized_stage_names = {
            operation["name"][:-len(".transpose")] + ".stage"
            for operation in strided_transposes
        }
        self.assertFalse(any(
            operation["name"] in optimized_stage_names
            for operation in operations
        ))
        legacy_document = build_document(
            *documents,
            projection_segments=segments,
            constants_parameter_bytes=4096,
            position=0,
            kv_capacity=128,
            wide_residual=True,
            reusable_context=True,
            reusable_rope_table_offset=8192,
            reusable_attention_scales={"qk_score": 1.0, "value_raw": 1.0},
            fuse_strided_kv_transpose=False,
        )
        legacy_operations = legacy_document["operations"]
        legacy_full_tile_transposes = [
            operation for operation in legacy_operations
            if ".reusable_attention.chunk0.qk.t" in operation["name"]
            and operation["opcode"] == "TRANSPOSE_2D"
        ]
        self.assertEqual(len(legacy_full_tile_transposes), 8 * 2)
        self.assertTrue(all(
            "src_stride_bytes" not in operation["fields"]["dma"]
            for operation in legacy_full_tile_transposes
        ))
        self.assertTrue(all(
            operation["name"][:-len(".transpose")] + ".stage"
            in {item["name"] for item in legacy_operations}
            for operation in legacy_full_tile_transposes
        ))
        self.assertFalse(any(
            ".reusable_attention.chunk0.qk." in operation["name"]
            and operation["name"].endswith(".b_panel")
            for operation in operations
        ))
        qk_gemms = [
            operation for operation in operations
            if operation["opcode"] == "DIRECT_GEMM"
            and ".reusable_attention.chunk0.qk." in operation["name"]
        ]
        self.assertEqual(len(qk_gemms), 8 * QWEN25_QUERY_HEADS)
        self.assertEqual(len(q_panel_ops), QWEN25_QUERY_HEADS)
        loop_begin = next(
            index for index, operation in enumerate(operations)
            if operation["name"].endswith("reusable_attention.chunk0.loop_begin")
        )
        self.assertTrue(all(
            index < loop_begin
            for index, operation in enumerate(operations)
            if operation in q_panel_ops
        ))
        self.assertEqual(
            {operation["fields"]["common"]["dst"] for operation in q_panel_ops},
            {f"full_attention_q_panel_head{qhead}_l1"
             for qhead in range(QWEN25_QUERY_HEADS)},
        )
        q_panel_start = ATTENTION_Q_PANEL_BANKS_L1
        q_panel_end = q_panel_start + (
            QWEN25_QUERY_HEADS * ATTENTION_Q_PANEL_BYTES
        )
        online_score_end = ONLINE_SCORES_L1 + ONLINE_SCORES_BYTES
        online_value_end = ONLINE_VALUES_L1 + ONLINE_VALUES_BYTES
        self.assertGreaterEqual(q_panel_start, online_score_end)
        self.assertLessEqual(q_panel_end, ONLINE_STATE_L1)
        self.assertTrue(
            q_panel_end <= ONLINE_VALUES_L1 or q_panel_start >= online_value_end
        )
        for gemm in qk_gemms:
            qhead = int(gemm["name"].rsplit(".q", 1)[1].split(".", 1)[0])
            self.assertEqual(
                gemm["fields"]["common"]["src0"],
                f"full_attention_q_panel_head{qhead}_l1",
            )
        compiled, image = npu_assembler.compile_document(document)
        self.assertEqual(len(image), len(compiled) * 16)

        tail_document = build_document(
            *documents,
            projection_segments=segments,
            constants_parameter_bytes=4096,
            position=16,
            kv_capacity=128,
            wide_residual=True,
        )
        tail_operations = tail_document["operations"]
        dense_tail_transposes = [
            operation for operation in tail_operations
            if ".attention.qk.t0." in operation["name"]
            and operation["opcode"] == "TRANSPOSE_2D"
        ]
        partial_tail_transposes = [
            operation for operation in tail_operations
            if ".attention.qk.t1." in operation["name"]
            and operation["opcode"] == "TRANSPOSE_2D"
        ]
        self.assertEqual(len(dense_tail_transposes), QWEN25_KV_HEADS)
        self.assertTrue(all(
            operation["fields"]["common"]["dst"]
            == "full_attention_k_panel_l1"
            for operation in dense_tail_transposes
        ))
        self.assertEqual(len(partial_tail_transposes), QWEN25_KV_HEADS)
        self.assertTrue(all(
            operation["fields"]["common"]["dst"]
            == "full_attention_history_transpose_l1"
            for operation in partial_tail_transposes
        ))
        tail_b_panels = [
            operation for operation in tail_operations
            if ".attention.qk.t1." in operation["name"]
            and operation["name"].endswith(".b_panel")
        ]
        self.assertEqual(len(tail_b_panels), QWEN25_KV_HEADS)
        tail_compiled, tail_image = npu_assembler.compile_document(tail_document)
        self.assertEqual(len(tail_image), len(tail_compiled) * 16)

    def test_reusable_attention_chunk32_reduces_short_prefix_padding(self) -> None:
        documents = (
            _minimal_q_projection(),
            _minimal_kv_projection("k"),
            _minimal_kv_projection("v"),
            _minimal_o_projection(),
        )
        segments = [
            {"weight_image": {"offset": 0}, "parameter_image": {"offset": 0}}
            for _ in documents
        ]
        document = build_document(
            *documents,
            projection_segments=segments,
            constants_parameter_bytes=4096,
            position=0,
            kv_capacity=128,
            wide_residual=True,
            reusable_context=True,
            reusable_rope_table_offset=8192,
            reusable_attention_scales={"qk_score": 1.0, "value_raw": 1.0},
            reusable_attention_chunk_tokens=32,
        )
        operations = document["operations"]
        loop = next(
            item for item in operations if item["opcode"] == "CONTEXT_LOOP_BEGIN"
        )
        self.assertEqual(loop["fields"]["control"]["chunk_log2"], 5)
        history_copy = next(
            item for item in operations
            if item["name"].endswith(".kv_history.copy_initial")
        )
        self.assertEqual(history_copy["fields"]["dma"]["count"], 32 * 512)
        prefetch_index = next(
            index for index, item in enumerate(operations)
            if item["name"].endswith(".kv_history.prefetch_next")
        )
        prefetch_patch = operations[prefetch_index - 1]
        self.assertEqual(prefetch_patch["opcode"], "CONTEXT_PATCH")
        self.assertEqual(
            prefetch_patch["fields"]["control"],
            {"target": "src0_aref", "stride_bytes": 512,
             "wrap_log2": 7, "position_bias": 32,
             "position_source": "loop_chunk"},
        )
        prefetch_guard = operations[prefetch_index - 2]
        self.assertEqual(prefetch_guard["opcode"], "CONTEXT_GUARD")
        self.assertEqual(
            prefetch_guard["fields"]["control"],
            {"predicate": "valid_tokens_le", "compare_value": 32,
             "skip_commands": 2},
        )
        last_qk_index = max(
            index for index, item in enumerate(operations)
            if ".reusable_attention.chunk0.qk." in item["name"]
            and item["opcode"] == "REQUANTIZE"
        )
        first_pv_index = next(
            index for index, item in enumerate(operations)
            if item["opcode"] == "ONLINE_SOFTMAX_PV"
        )
        self.assertLess(last_qk_index, prefetch_index)
        self.assertLess(prefetch_index, first_pv_index)
        self.assertNotIn("ordered", operations[prefetch_index].get("flags", {}))
        self.assertNotIn("ordered", operations[first_pv_index].get("flags", {}))
        self.assertEqual(
            sum(item["opcode"] == "DIRECT_GEMM" for item in operations),
            2 * QWEN25_QUERY_HEADS,
        )
        online_update = next(
            item for item in operations if item["opcode"] == "ONLINE_SOFTMAX_PV"
        )
        self.assertEqual(
            online_update["fields"]["common"]["src0"]["row_stride_bytes"], 64
        )
        compiled, image = npu_assembler.compile_document(document)
        self.assertEqual(len(image), len(compiled) * 16)
        for invalid_chunk in (16, 24):
            with self.assertRaises(Qwen25VerticalSliceError):
                build_document(
                    *documents,
                    projection_segments=segments,
                    constants_parameter_bytes=4096,
                    position=0,
                    kv_capacity=128,
                    wide_residual=True,
                    reusable_context=True,
                    reusable_rope_table_offset=8192,
                    reusable_attention_scales={"qk_score": 1.0, "value_raw": 1.0},
                    reusable_attention_chunk_tokens=invalid_chunk,
                )

    def test_wide_residual_history_is_one_layer_major_dma_copy(self) -> None:
        documents = (
            _minimal_q_projection(),
            _minimal_kv_projection("k"),
            _minimal_kv_projection("v"),
            _minimal_o_projection(),
        )
        segments = [
            {"weight_image": {"offset": 0}, "parameter_image": {"offset": 0}}
            for _ in documents
        ]
        document = build_document(
            *documents,
            projection_segments=segments,
            constants_parameter_bytes=4096,
            position=1,
            kv_capacity=1129,
            kv_layer=3,
            wide_residual=True,
        )
        copies = [
            operation for operation in document["operations"]
            if operation["name"] == "full.layer0.attention.kv_history.copy"
        ]
        self.assertEqual(len(copies), 1)
        self.assertEqual(
            copies[0]["fields"]["common"]["src0"]["addr"],
            3 * 1129 * 2 * 256,
        )
        self.assertEqual(copies[0]["fields"]["dma"]["count"], 2 * 2 * 256)
        self.assertFalse(any(
            ".attention.kv_history." in operation["name"]
            and operation["opcode"] == "GATHER_ND"
            for operation in document["operations"]
        ))

    def test_position_zero_consumes_attention_with_o_proj_and_residual(self) -> None:
        documents = (
            _minimal_q_projection(),
            _minimal_kv_projection("k"),
            _minimal_kv_projection("v"),
            _minimal_o_projection(),
        )
        segments = [
            {"weight_image": {"offset": index * 4096},
             "parameter_image": {"offset": index * 1024}}
            for index in range(len(documents))
        ]
        document = build_document(
            *documents,
            projection_segments=segments,
            constants_parameter_bytes=4096,
            position=0,
            kv_capacity=1129,
        )
        names = [operation["name"] for operation in document["operations"]]
        self.assertNotIn("l0_o_proj_c0_896.activation_dma", names)
        self.assertIn("full.layer0.attention.o_proj_pack", names)
        self.assertIn("full.layer0.attention.residual.768", names)
        self.assertEqual(
            document["tensors"]["o_activation_l1"]["addr"],
            ATTENTION_CONTEXT_L1,
        )
        self.assertEqual(
            document["tensors"]["o_output_i32_t0"]["addr"],
            O_PROJ_OUTPUT_L1,
        )
        self.assertEqual(
            document["metadata"]["next_missing_operator"],
            "layer_0_post_attention_layernorm",
        )
        residual = document["operations"][-1]
        self.assertEqual(residual["opcode"], "ADD_RESCALE")
        self.assertEqual(
            residual["fields"]["common"]["dst"]["addr"],
            POST_ATTENTION_RESIDUAL_L1 + 768,
        )
        compiled, image = npu_assembler.compile_document(document)
        self.assertEqual(len(image), len(compiled) * 16)

    def test_gqa_history_is_one_layer_major_copy(self) -> None:
        documents = (
            _minimal_q_projection(),
            _minimal_kv_projection("k"),
            _minimal_kv_projection("v"),
            _minimal_o_projection(),
        )
        segments = [
            {"weight_image": {"offset": index * 4096},
             "parameter_image": {"offset": index * 1024}}
            for index in range(len(documents))
        ]
        document = build_document(
            *documents,
            projection_segments=segments,
            constants_parameter_bytes=4096,
            position=1,
            kv_capacity=1129,
        )
        operations = document["operations"]
        history_copies = [
            operation
            for operation in operations
            if operation["name"] == "full.layer0.attention.kv_history.copy"
        ]
        self.assertEqual(len(history_copies), 1)
        self.assertFalse(
            any(
                ".attention.qk." in operation["name"]
                and operation["opcode"] == "GATHER_ND"
                for operation in operations
            )
        )
        self.assertFalse(
            any(
                ".attention.pv." in operation["name"]
                and operation["opcode"] == "GATHER_ND"
                for operation in operations
            )
        )
        self.assertEqual(
            history_copies[0]["fields"]["common"]["dst"]["addr"],
            ATTENTION_KV_HISTORY_L1,
        )
        self.assertEqual(history_copies[0]["fields"]["dma"]["count"], 1024)

        self.assertEqual(
            document["tensors"]["full_attention_kv_history_l1"]["region_bytes"],
            1024,
        )
        probability_panels = {
            operation["name"]: operation["fields"]["common"]["dst"]["addr"]
            for operation in operations
            if ".attention.pv." in operation["name"]
            and operation["name"].endswith("_a_panel")
        }
        probability_consumers = {
            operation["name"]: operation["fields"]["common"]["src0"]["addr"]
            for operation in operations
            if ".attention.pv." in operation["name"]
            and operation["opcode"] == "DIRECT_GEMM"
        }
        self.assertEqual(len(probability_panels), 14)
        self.assertEqual(len(probability_consumers), 14 * 4)
        for query_head in range(14):
            expected = ATTENTION_PROBABILITY_PANEL_L1 + query_head * 128
            self.assertEqual(
                probability_panels[
                    f"full.layer0.attention.pv.t0.q{query_head}_a_panel"
                ],
                expected,
            )
            for column in range(0, 64, 16):
                self.assertEqual(
                    probability_consumers[
                        f"full.layer0.attention.pv.t0.head{query_head}.c{column}"
                    ],
                    expected,
                )
        compiled, image = npu_assembler.compile_document(document)
        self.assertEqual(len(image), len(compiled) * 16)

    def test_long_layer_history_uses_windowed_kv_tensor(self) -> None:
        documents = (
            _minimal_q_projection(),
            _minimal_kv_projection("k"),
            _minimal_kv_projection("v"),
            _minimal_o_projection(),
        )
        segments = [
            {"weight_image": {"offset": index * 4096},
             "parameter_image": {"offset": index * 1024}}
            for index in range(len(documents))
        ]
        document = build_document(
            *documents,
            projection_segments=segments,
            constants_parameter_bytes=4096,
            position=1,
            kv_capacity=32768,
            kv_layer=1,
        )
        history = next(
            operation for operation in document["operations"]
            if operation["name"] == "full.layer0.attention.kv_history.copy"
        )
        self.assertEqual(
            history["fields"]["common"]["src0"],
            "full_kv_ring_ddr_history",
        )
        ring = document["tensors"]["full_kv_ring_ddr_history"]
        self.assertEqual(ring["addr"], 0)
        self.assertEqual(ring["kv_layer_offset"], 32768 * 2 * KV_RECORD_BYTES)

    def test_position_zero_executes_complete_layer_zero_ffn(self) -> None:
        documents = (
            _minimal_q_projection(),
            _minimal_kv_projection("k"),
            _minimal_kv_projection("v"),
            _minimal_o_projection(),
        )
        ffn_documents = tuple(
            _minimal_ffn_projection(label, activation_dma)
            for label, activation_dma in (
                ("gate0", "l0_gate_proj_c0_1344.activation_dma"),
                ("gate1", None),
                ("gate2", None),
                ("gate3", None),
                ("up0", "l0_up_proj_c0_1344.activation_dma"),
                ("up1", None),
                ("up2", None),
                ("up3", None),
                ("down0", "l0_down_proj_c0_416.activation_dma"),
                ("down1", None),
                ("down2", None),
            )
        )
        column_starts = [
            0, 0, 0, 0,
            0, 1344, 2688, 4032,
            0, 1344, 2688, 4032,
            0, 416, 832,
        ]
        segments = [
            {
                "weight_image": {"offset": index * 4096},
                "parameter_image": {"offset": index * 1024},
                "columns": [column_starts[index], column_starts[index] + 16],
            }
            for index in range(len(documents) + len(ffn_documents))
        ]
        document = build_document(
            *documents,
            ffn_projections=ffn_documents,
            projection_segments=segments,
            constants_parameter_bytes=4096,
            ffn_parameter_offset=8192,
            position=0,
            kv_capacity=1129,
        )
        names = [operation["name"] for operation in document["operations"]]
        self.assertIn("full.layer0.post_attention_norm.7", names)
        self.assertIn("full.layer0.ffn.gate_requant.4608", names)
        self.assertIn("full.layer0.ffn.up_requant.4608", names)
        self.assertIn("full.layer0.ffn.silu.4608", names)
        self.assertIn("full.layer0.ffn.swiglu.4608", names)
        self.assertIn("full.layer0.ffn.down_pack", names)
        silu_functions = [
            operation["fields"]["complex"]["function"]
            for operation in document["operations"]
            if operation["name"].startswith("full.layer0.ffn.silu.")
        ]
        self.assertEqual(
            silu_functions,
            ["silu"] + ["silu_stream"] * 18,
        )
        self.assertEqual(
            document["tensors"]["full_layer0_ffn_params_l1"]["region_bytes"],
            640,
        )
        self.assertEqual(
            document["metadata"]["next_missing_operator"],
            "layer_1_input_rmsnorm",
        )
        self.assertEqual(
            document["metadata"]["coverage"][-7:],
            [
                "layer_0_post_attention_rmsnorm",
                "layer_0_mlp_gate_proj",
                "layer_0_mlp_up_proj",
                "layer_0_mlp_silu",
                "layer_0_mlp_swiglu",
                "layer_0_mlp_down_proj",
                "layer_0_output_residual",
            ],
        )
        residual = document["operations"][-1]
        self.assertEqual(residual["name"], "full.layer0.ffn.residual.768")
        self.assertEqual(residual["opcode"], "ADD_RESCALE")
        self.assertEqual(
            residual["fields"]["common"]["dst"]["addr"],
            LAYER0_OUTPUT_L1 + 768,
        )
        compiled, image = npu_assembler.compile_document(document)
        self.assertEqual(len(image), len(compiled) * 16)
        self.assertEqual(
            [operation["command_id"] for operation in document["operations"]],
            [index % 1024 for index in range(len(document["operations"]))],
        )


if __name__ == "__main__":
    unittest.main()
