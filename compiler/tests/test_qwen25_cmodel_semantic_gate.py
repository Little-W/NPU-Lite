from __future__ import annotations

import unittest

from compiler.examples.qwen3_int8.qwen25_awq_cmodel_decode import (
    _semantic_validation,
)


class Qwen25CModelSemanticGateTests(unittest.TestCase):
    def test_accepts_synchronized_quantized_cpu_text(self) -> None:
        result = _semantic_validation(
            108386, "你好", 108386, "你好", 108386, "你好"
        )
        self.assertEqual(result["reference"], "synchronized_quantized_cpu")
        self.assertTrue(result["quant_token_match"])
        self.assertTrue(result["quant_text_match"])
        self.assertTrue(result["passed"])

    def test_rejects_semantically_wrong_decoded_text(self) -> None:
        result = _semantic_validation(
            108386, "错误", 108386, "你好", 108386, "你好"
        )
        self.assertFalse(result["quant_text_match"])
        self.assertFalse(result["passed"])

    def test_quantized_reference_does_not_require_python_token_identity(self) -> None:
        result = _semantic_validation(
            20412, "可接受措辞", 99461, "浮点措辞", 20412, "可接受措辞"
        )
        self.assertFalse(result["python_oracle_match"])
        self.assertTrue(result["passed"])

    def test_rejects_invalid_unicode_output(self) -> None:
        result = _semantic_validation(
            108386, "你\ufffd", 108386, "你好", 108386, None
        )
        self.assertTrue(result["has_replacement_character"])
        self.assertFalse(result["decoded_text_valid_unicode"])
        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
