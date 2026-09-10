from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tvm_backend"))

import qwen25_full_session_validation as validation
import qwen25_multiturn_contract as contract


class Qwen25MultiturnContractTests(unittest.TestCase):
    def test_long_three_turn_gpu_oracle_and_position_plan(self) -> None:
        oracle = contract.load_contract(
            ROOT / "tests/data/qwen25_awq_oracle_three_turn_long.json",
            expected_turns=3,
        )
        self.assertEqual(
            [len(turn.expected_tokens) for turn in oracle.turns], [61, 83, 94]
        )
        self.assertEqual(oracle.expected_generated_tokens_total, 238)
        self.assertEqual(oracle.maximum_generated_tokens_total, 1024)
        self.assertTrue(oracle.require_whole_token_executable)
        self.assertFalse(oracle.strict_token_equality)
        self.assertEqual(
            oracle.token_policy,
            "strict_high_margin_with_approved_tie_branches",
        )
        self.assertEqual(oracle.approved_ties[0].candidate_tokens, {20412, 99461})
        self.assertEqual(len(contract.execution_plan(oracle)), 343)

        plan = validation.build_validation_plan(oracle)
        self.assertEqual(
            [turn["prefill_tokens"] for turn in plan["turns"]], [46, 33, 29]
        )
        self.assertEqual(
            [turn["decode_programs"] for turn in plan["turns"]], [60, 82, 93]
        )
        self.assertEqual(
            [(turn["first_position"], turn["last_position"]) for turn in plan["turns"]],
            [(0, 105), (106, 220), (221, 342)],
        )
        self.assertEqual(plan["official_reference_position_programs"], 343)
        self.assertEqual(plan["minimum_kv_capacity_tokens"], 1129)
        self.assertEqual(plan["reference_divergence"]["official_gpu_token"], 20412)

    def test_long_session_gate_rejects_partial_graph_and_small_kv(self) -> None:
        oracle = contract.load_contract(
            ROOT / "tests/data/qwen25_awq_oracle_three_turn_long.json",
            expected_turns=3,
        )
        plan = validation.build_validation_plan(oracle)
        with self.assertRaisesRegex(
            validation.Qwen25FullSessionValidationError, "Q25FUL1"
        ):
            validation.require_full_package(
                {
                    "format": "transformer_npu.qwen25_static_qkv_vertical_slice.v1",
                    "whole_token_executable": False,
                },
                plan,
            )

        package = {
            "format": validation.PACKAGE_FORMAT,
            "validation_scope": "complete numerical token graph; no activation replay",
            "staged_activation_replay": False,
            "generation_policy": dict(
                validation.OFFICIAL_SAMPLING_POLICY
            ),
            "runtime": {
                "persistent_session": True,
                "address_roots_configured_once": True,
                "cpu_tensor_math": False,
                "cpu_large_tensor_bytes_per_token": 0,
                "cpu_candidate_bytes_per_token": 160,
                "cpu_fixed_point_candidate_sampling": True,
                "sampling_overlap": "next_token_invariant_prefetch",
            },
            "bounded_position_range": {"first": 0, "last": 1128},
            "kv_ring": {"capacity_tokens": 1129},
        }
        validation.require_full_package(package, plan)
        package["kv_ring"]["capacity_tokens"] = 1128
        with self.assertRaisesRegex(
            validation.Qwen25FullSessionValidationError,
            "retain every prompt and generated token",
        ):
            validation.require_full_package(package, plan)

    def test_long_session_exact_trace_gate(self) -> None:
        oracle = contract.load_contract(
            ROOT / "tests/data/qwen25_awq_oracle_three_turn_long.json",
            expected_turns=3,
        )
        plan = validation.build_validation_plan(oracle)
        package = {
            "format": validation.PACKAGE_FORMAT,
            "validation_scope": "complete numerical token graph; no activation replay",
            "staged_activation_replay": False,
            "generation_policy": dict(
                validation.OFFICIAL_SAMPLING_POLICY
            ),
            "runtime": {
                "persistent_session": True,
                "address_roots_configured_once": True,
                "cpu_tensor_math": False,
                "cpu_large_tensor_bytes_per_token": 0,
                "cpu_candidate_bytes_per_token": 160,
                "cpu_fixed_point_candidate_sampling": True,
                "sampling_overlap": "next_token_invariant_prefetch",
            },
            "bounded_position_range": {"first": 0, "last": 1128},
            "kv_ring": {"capacity_tokens": 1129},
        }
        turns = []
        for expected, planned in zip(oracle.turns, plan["turns"], strict=True):
            turns.append(
                {
                    "turn": expected.index,
                    "prefill_tokens": planned["prefill_tokens"],
                    "generated_token_ids": list(expected.expected_tokens),
                    "decoded_text": f"第 {expected.index} 轮语义正确的中文回答",
                    "termination_reason": "stop_token",
                    "semantic_validation": {
                        "status": "pass",
                        "method": "human_and_rule",
                        "error_or_gibberish": False,
                        "abnormal_repetition": False,
                        "prompt_relevant": True,
                        "context_consistent": True,
                    },
                    "telemetry": {
                        "prefill_cycles": 1,
                        "decode_cycles": 1,
                        "kv_bytes_resident": 1,
                        "kv_read_bytes": 1,
                        "kv_write_bytes": 1,
                        "pe_issued_slots": 1,
                        "pe_occupied_slots": 1,
                        "tokens_per_second_by_context_length": [
                            {
                                "context_length": planned["kv_tokens_after_turn"],
                                "tokens_per_second": 1,
                            }
                        ],
                    },
                }
            )
        trace = {
            "format": validation.TRACE_FORMAT,
            "generation_cap_total": 1024,
            "session_reset_count": 0,
            "turns": turns,
            "first_divergence": None,
        }
        self.assertEqual(
            validation.validate_trace(trace, oracle, package)["status"],
            "QWEN25_FULL_THREE_TURN_EXACT_PASS",
        )
        self.assertEqual(
            validation.validate_trace(trace, oracle, package)["semantic_reviewed_turns"],
            3,
        )
        trace["turns"][2]["generated_token_ids"] = [
            *oracle.turns[2].expected_tokens[:4],
            99461,
            151645,
        ]
        trace["turns"][2]["termination_reason"] = "stop_token"
        trace["turns"][2]["semantic_validation"] = {
            "status": "pass",
            "method": "human_and_rule",
            "error_or_gibberish": False,
            "abnormal_repetition": False,
            "prompt_relevant": True,
            "context_consistent": True,
        }
        trace["full_trace_retained"] = True
        trace["first_divergence"] = {
            "turn": 3,
            "token_index": 4,
            "logits": {"20412": 18.6875, "99461": 18.6875},
            "tensor_checkpoints": [{"name": "layer_0.residual", "sha256": "x"}],
        }
        tie_result = validation.validate_trace(trace, oracle, package)
        self.assertEqual(
            tie_result["status"], "QWEN25_FULL_THREE_TURN_APPROVED_TIE_PASS"
        )
        self.assertEqual(tie_result["approved_tie_branch"]["actual_token"], 99461)

        trace["turns"][0].pop("decoded_text")
        with self.assertRaisesRegex(
            validation.Qwen25FullSessionValidationError, "decoded_text"
        ):
            validation.validate_trace(trace, oracle, package)

    def test_long_session_rejects_bad_semantic_review(self) -> None:
        oracle = contract.load_contract(
            ROOT / "tests/data/qwen25_awq_oracle_three_turn_long.json",
            expected_turns=3,
        )
        plan = validation.build_validation_plan(oracle)
        package = {
            "format": validation.PACKAGE_FORMAT,
            "validation_scope": "complete numerical token graph; no activation replay",
            "staged_activation_replay": False,
            "generation_policy": dict(validation.OFFICIAL_SAMPLING_POLICY),
            "runtime": {
                "persistent_session": True,
                "address_roots_configured_once": True,
                "cpu_tensor_math": False,
                "cpu_large_tensor_bytes_per_token": 0,
                "cpu_candidate_bytes_per_token": 160,
                "cpu_fixed_point_candidate_sampling": True,
                "sampling_overlap": "next_token_invariant_prefetch",
            },
            "bounded_position_range": {"first": 0, "last": 1128},
            "kv_ring": {"capacity_tokens": 1129},
        }
        turns = []
        for expected, planned in zip(oracle.turns, plan["turns"], strict=True):
            turns.append({
                "turn": expected.index,
                "prefill_tokens": planned["prefill_tokens"],
                "generated_token_ids": list(expected.expected_tokens),
                "decoded_text": "重复。重复。重复。",
                "termination_reason": "stop_token",
                "semantic_validation": {
                    "status": "fail",
                    "method": "human_and_rule",
                    "error_or_gibberish": False,
                    "abnormal_repetition": True,
                    "prompt_relevant": False,
                    "context_consistent": False,
                },
                "telemetry": {
                    "prefill_cycles": 1,
                    "decode_cycles": 1,
                    "kv_bytes_resident": 1,
                    "kv_read_bytes": 1,
                    "kv_write_bytes": 1,
                    "pe_issued_slots": 1,
                    "pe_occupied_slots": 1,
                    "tokens_per_second_by_context_length": [{
                        "context_length": planned["kv_tokens_after_turn"],
                        "tokens_per_second": 1,
                    }],
                },
            })
        trace = {
            "format": validation.TRACE_FORMAT,
            "generation_cap_total": 1024,
            "session_reset_count": 0,
            "turns": turns,
            "first_divergence": None,
        }
        with self.assertRaisesRegex(
            validation.Qwen25FullSessionValidationError, "failed semantic"
        ):
            validation.validate_trace(trace, oracle, package)

    def test_checked_in_three_and_four_turn_oracles(self) -> None:
        data = ROOT / "tests/data"
        three = contract.load_contract(
            data / "qwen25_awq_oracle_three_turn.json", expected_turns=3
        )
        four = contract.load_contract(
            data / "qwen25_awq_oracle_four_turn.json", expected_turns=4
        )
        self.assertEqual([len(turn.expected_tokens) for turn in three.turns], [8, 8, 8])
        self.assertEqual([len(turn.expected_tokens) for turn in four.turns], [16, 27, 2, 2])
        self.assertEqual(four.turns[0].expected_tokens[0], 108386)
        self.assertEqual(four.turns[-1].expected_tokens, (19, 151645))
        self.assertTrue(three.runnable_prompt_tokens)
        self.assertFalse(four.runnable_prompt_tokens)
        raw_three = json.loads(
            (data / "qwen25_awq_oracle_three_turn.json").read_text(encoding="utf-8")
        )
        self.assertEqual(raw_three["turns"][1]["prompt_delta_token_ids"][0], 87026)
        self.assertEqual(raw_three["turns"][2]["prompt_delta_token_ids"][0], 102064)
        plan = contract.execution_plan(three)
        self.assertEqual(len(plan), 81)
        self.assertEqual(sum(step.emit_uart for step in plan), 24)
        self.assertEqual([sum(step.turn == turn for step in plan) for turn in (1, 2, 3)],
                         [37, 23, 21])
        self.assertEqual(plan[29].expected_output, 108386)
        self.assertEqual(plan[37].input_token, 87026)
        self.assertFalse(plan[37].emit_uart)

    def test_cursor_rejects_wrong_token_and_session_order(self) -> None:
        oracle = contract.load_contract(
            ROOT / "tests/data/qwen25_awq_oracle_three_turn.json"
        )
        cursor = contract.OracleTokenCursor(oracle)
        cursor.begin_turn(1)
        with self.assertRaisesRegex(contract.Qwen25MultiturnContractError,
                                    "got 1, expected 108386"):
            cursor.accept(1)
        for token in oracle.turns[0].expected_tokens:
            cursor.accept(token)
        cursor.end_turn()
        with self.assertRaisesRegex(contract.Qwen25MultiturnContractError,
                                    "out of order"):
            cursor.begin_turn(3)

    def test_runnable_flag_requires_prompt_delta_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "contract.json"
            path.write_text(json.dumps({
                "format": contract.FORMAT,
                "model": "fixture",
                "vocabulary_size": 16,
                "history_policy": "append_prompt_and_generated_tokens_without_session_reset",
                "runnable_prompt_tokens": True,
                "turns": [{"turn": 1, "prompt": "x", "expected_token_ids": [2]}],
            }), encoding="utf-8")
            with self.assertRaisesRegex(contract.Qwen25MultiturnContractError,
                                        "runnable_prompt_tokens"):
                contract.load_contract(path)


if __name__ == "__main__":
    unittest.main()
