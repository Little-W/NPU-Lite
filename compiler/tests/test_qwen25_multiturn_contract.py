from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tvm_backend"))

import qwen25_multiturn_contract as contract


class Qwen25MultiturnContractTests(unittest.TestCase):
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
