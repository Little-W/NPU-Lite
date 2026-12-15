from __future__ import annotations

import unittest

from compiler.tvm_backend.qwen25_32k_context import (
    DEFAULT_CONTEXT_TOKENS,
    HARDWARE_CONTEXT_MAX_TOKENS,
    KV_CHUNK_BYTES,
    KV_CHUNK_TOKENS,
    KV_RECORD_BYTES,
    LAYERS,
    L1_BYTES_1M,
    L1_BYTES_2M,
    L1_HISTORY_BYTES,
    L1_HISTORY_PINGPONG_SLOTS_2M,
    ONLINE_STATE_BYTES,
    Qwen25ContextPlanError,
    context_summary,
    plan_context,
)


class Qwen2532KContextTests(unittest.TestCase):
    def test_full_32k_plan_is_layer_major_and_l1_bounded(self) -> None:
        plan = plan_context(DEFAULT_CONTEXT_TOKENS - 1, DEFAULT_CONTEXT_TOKENS, layer=23)
        self.assertEqual(plan.valid_tokens, DEFAULT_CONTEXT_TOKENS)
        self.assertEqual(plan.write_slot, DEFAULT_CONTEXT_TOKENS - 1)
        self.assertEqual(plan.retained_first, 0)
        self.assertEqual(plan.chunk_count, 256)
        self.assertEqual(plan.chunks[0].ddr_offset, 23 * (1 << 24))
        self.assertEqual(plan.chunks[-1].first_token, 32640)
        self.assertEqual(plan.chunks[-1].byte_count, KV_CHUNK_BYTES)
        self.assertEqual(plan.chunks[0].position_bias(DEFAULT_CONTEXT_TOKENS - 1),
                         -(DEFAULT_CONTEXT_TOKENS - 1))
        self.assertEqual(plan.chunks[-1].position_bias(DEFAULT_CONTEXT_TOKENS - 1),
                         -127)
        self.assertTrue(
            all(chunk.byte_count <= L1_HISTORY_BYTES for chunk in plan.chunks)
        )
        self.assertTrue(all(chunk.kv_window == 23 for chunk in plan.chunks))

    def test_ring_wrap_keeps_the_latest_32k_tokens(self) -> None:
        plan = plan_context(HARDWARE_CONTEXT_MAX_TOKENS - 1, DEFAULT_CONTEXT_TOKENS)
        self.assertEqual(plan.valid_tokens, DEFAULT_CONTEXT_TOKENS)
        self.assertEqual(plan.retained_first, HARDWARE_CONTEXT_MAX_TOKENS - DEFAULT_CONTEXT_TOKENS)
        self.assertEqual(plan.chunks[0].first_token, plan.retained_first)
        self.assertEqual(plan.chunks[-1].first_token, HARDWARE_CONTEXT_MAX_TOKENS - 128)
        self.assertEqual(plan.chunk_count, 256)

    def test_summary_matches_ddr_and_state_contract(self) -> None:
        summary = context_summary()
        self.assertEqual(summary["layer_count"], LAYERS)
        self.assertEqual(summary["kv_record_bytes"], KV_RECORD_BYTES)
        self.assertEqual(summary["layer_kv_bytes"], 1 << 24)
        self.assertEqual(summary["total_kv_bytes"], 384 * (1 << 20))
        self.assertEqual(summary["chunks_at_full_capacity"], 256)
        self.assertEqual(summary["online_state_bytes"], ONLINE_STATE_BYTES)

    def test_invalid_position_and_capacity_fail_closed(self) -> None:
        with self.assertRaises(Qwen25ContextPlanError):
            plan_context(HARDWARE_CONTEXT_MAX_TOKENS, DEFAULT_CONTEXT_TOKENS)
        with self.assertRaises(Qwen25ContextPlanError):
            plan_context(0, HARDWARE_CONTEXT_MAX_TOKENS + 1)

    def test_ring_wrap_splits_physical_chunks(self) -> None:
        plan = plan_context(33_000, DEFAULT_CONTEXT_TOKENS)
        self.assertGreater(plan.chunk_count, 256)
        for previous, current in zip(plan.chunks, plan.chunks[1:]):
            self.assertEqual(current.first_token, previous.first_token + previous.token_count)
            self.assertLessEqual(current.token_count, KV_CHUNK_TOKENS)
            self.assertLessEqual(current.byte_count, L1_HISTORY_BYTES)

    def test_chunk_bias_is_relative_to_runtime_position(self) -> None:
        plan = plan_context(33_000, DEFAULT_CONTEXT_TOKENS)
        self.assertEqual(plan.chunks[0].position_bias(33_000), -32_767)
        self.assertEqual(plan.chunks[-1].position_bias(33_000), -104)


    def test_2mib_l1_mode_enables_upper_half_kv_pingpong(self) -> None:
        plan = plan_context(
            511, DEFAULT_CONTEXT_TOKENS, l1_bytes=L1_BYTES_2M, double_buffer_kv=True
        )
        self.assertEqual(plan.chunk_count, 4)
        self.assertEqual(
            [c.l1_offset for c in plan.chunks],
            [
                L1_HISTORY_PINGPONG_SLOTS_2M[0],
                L1_HISTORY_PINGPONG_SLOTS_2M[1],
                L1_HISTORY_PINGPONG_SLOTS_2M[0],
                L1_HISTORY_PINGPONG_SLOTS_2M[1],
            ],
        )
        summary = context_summary(l1_bytes=L1_BYTES_2M)
        self.assertEqual(summary["l1_bytes"], L1_BYTES_2M)
        self.assertEqual(summary["l1_history_pingpong_slots"], 2)
        with self.assertRaises(Qwen25ContextPlanError):
            plan_context(511, DEFAULT_CONTEXT_TOKENS, l1_bytes=L1_BYTES_1M, double_buffer_kv=True)
        with self.assertRaises(Qwen25ContextPlanError):
            plan_context(511, DEFAULT_CONTEXT_TOKENS, l1_bytes=3 << 20)


if __name__ == "__main__":
    unittest.main()
