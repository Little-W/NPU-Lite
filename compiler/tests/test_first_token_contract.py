from __future__ import annotations

import unittest

from compiler.tvm_backend.first_token_contract import (
    FirstTokenContractError,
    parse_observed_log,
    verify_first_token,
)


class FirstTokenContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.reference = {
            "format": "transformer_npu.first_token.v1",
            "prompt_utf8_hex": "e4bda0e5a5bd",
            "token_id": 108386,
            "token_utf8_hex": "e4bda0e5a5bd",
        }

    def test_exact_id_text_and_budget_pass(self) -> None:
        observed = parse_observed_log(
            "boot\nNPU_FIRST_TOKEN prompt_utf8_hex=e4bda0e5a5bd "
            "token_id=108386 token_utf8_hex=e4bda0e5a5bd cycles=49999999\n"
        )
        result = verify_first_token(self.reference, observed, max_cycles=50_000_000)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["token_text"], "你好")

    def test_wrong_token_id_is_rejected_even_if_text_exists(self) -> None:
        observed = parse_observed_log(
            "NPU_FIRST_TOKEN prompt_utf8_hex=e4bda0e5a5bd "
            "token_id=42 token_utf8_hex=e4bda0e5a5bd cycles=1"
        )
        with self.assertRaisesRegex(FirstTokenContractError, "token_id"):
            verify_first_token(self.reference, observed)

    def test_cycle_budget_and_duplicate_markers_are_rejected(self) -> None:
        line = (
            "NPU_FIRST_TOKEN prompt_utf8_hex=e4bda0e5a5bd token_id=108386 "
            "token_utf8_hex=e4bda0e5a5bd cycles=50000001"
        )
        with self.assertRaisesRegex(FirstTokenContractError, "exactly one"):
            parse_observed_log(line + "\n" + line)
        with self.assertRaisesRegex(FirstTokenContractError, "budget"):
            verify_first_token(
                self.reference, parse_observed_log(line), max_cycles=50_000_000
            )


if __name__ == "__main__":
    unittest.main()
