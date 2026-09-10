from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from compiler.examples.qwen3_int8.qwen25_awq_cmodel_decode import (
    _CppMt19937_64,
    CModelDecodeError,
    _load_quant_cpu_reference,
    _logit_topk,
    _select_official_sample,
    _semantic_validation,
)
from compiler.examples.qwen3_int8.qwen25_quant_cpu_first_token import (
    QuantCPUReferenceError,
    _parse_first_token,
    _validate_package_composition,
)


class _Tokenizer:
    def decode(self, tokens: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "你好" if tokens == [108386] else "错误"


class Qwen25CModelSemanticGateTests(unittest.TestCase):
    def test_parses_quantized_cpu_first_token_trace(self) -> None:
        self.assertEqual(
            _parse_first_token("QWEN_CHAT_TOKEN_TRACE index=0 token_id=108386\n"),
            108386,
        )

    def test_rejects_missing_or_ambiguous_first_token_trace(self) -> None:
        with self.assertRaises(QuantCPUReferenceError):
            _parse_first_token("")
        with self.assertRaises(QuantCPUReferenceError):
            _parse_first_token(
                "QWEN_CHAT_TOKEN_TRACE index=0 token_id=1\n"
                "QWEN_CHAT_TOKEN_TRACE index=0 token_id=2\n"
            )

    def test_package_is_bound_to_same_composition(self) -> None:
        composition_sha256 = "cd" * 32
        header = bytearray(192)
        header[:8] = b"QNPUAOT\0"
        header[168:172] = (3).to_bytes(4, "little")
        header[172:192] = bytes.fromhex(composition_sha256)[:20]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npu"
            path.write_bytes(header)
            _validate_package_composition(path, composition_sha256)
            with self.assertRaisesRegex(
                QuantCPUReferenceError, "different generations"
            ):
                _validate_package_composition(path, "ef" * 32)

    def test_loads_prompt_matched_quantized_cpu_report(self) -> None:
        document = {
            "format": "transformer_npu.qwen25_quant_cpu_first_token.v2",
            "backend": "synchronized_quantized_cpu",
            "numeric_path": "compiler_npu_quantized_graph",
            "reference_role": "quantized_functional_oracle",
            "decode": "greedy",
            "prompt": "你好",
            "token_id": 108386,
            "token_text": "你好",
            "package": "/tmp/model.npu",
            "package_sha256": "ab" * 32,
            "composition_sha256": "cd" * 32,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            token, text, metadata = _load_quant_cpu_reference(
                path, "你好", _Tokenizer(), "cd" * 32
            )
        self.assertEqual(token, 108386)
        self.assertEqual(text, "你好")
        self.assertEqual(metadata["package_sha256"], "ab" * 32)

    def test_rejects_reference_for_another_prompt(self) -> None:
        document = {
            "format": "transformer_npu.qwen25_quant_cpu_first_token.v2",
            "backend": "synchronized_quantized_cpu",
            "numeric_path": "compiler_npu_quantized_graph",
            "reference_role": "quantized_functional_oracle",
            "decode": "greedy",
            "prompt": "别的输入",
            "token_id": 108386,
            "token_text": "你好",
            "composition_sha256": "cd" * 32,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(CModelDecodeError):
                _load_quant_cpu_reference(
                    path, "你好", _Tokenizer(), "cd" * 32
                )

    def test_rejects_reference_from_another_composition(self) -> None:
        document = {
            "format": "transformer_npu.qwen25_quant_cpu_first_token.v2",
            "backend": "synchronized_quantized_cpu",
            "numeric_path": "compiler_npu_quantized_graph",
            "reference_role": "quantized_functional_oracle",
            "decode": "greedy",
            "prompt": "你好",
            "token_id": 108386,
            "token_text": "你好",
            "composition_sha256": "cd" * 32,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(CModelDecodeError, "different generations"):
                _load_quant_cpu_reference(
                    path, "你好", _Tokenizer(), "ef" * 32
                )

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

    def test_official_cmodel_sampler_is_seeded_and_applies_repetition_penalty(self) -> None:
        import numpy as np

        logits = np.asarray([10.0, 9.0, 8.0, 7.0], dtype=np.float32)
        first = _select_official_sample(
            logits, [0], _CppMt19937_64(42), top_k=4
        )
        second = _select_official_sample(
            logits, [0], _CppMt19937_64(42), top_k=4
        )
        self.assertEqual(first, second)
        self.assertIn(first, (1, 2, 3))

    def test_official_cmodel_sampler_rejects_nonfinite_logits(self) -> None:
        import numpy as np

        with self.assertRaises(CModelDecodeError):
            _select_official_sample(
                np.asarray([0.0, np.nan], dtype=np.float32),
                [],
                _CppMt19937_64(42),
            )

    def test_cmodel_rng_matches_cpp_mt19937_64(self) -> None:
        rng = _CppMt19937_64(42)
        self.assertEqual(rng.next_u64(), 13930160852258120406)
        rng = _CppMt19937_64(42)
        self.assertAlmostEqual(rng.random(), 0.75515553295453897, places=16)

    def test_cmodel_logit_topk_uses_cpu_tie_order(self) -> None:
        import numpy as np

        result = _logit_topk(np.asarray([1.0, 3.0, 3.0, 2.0], dtype=np.float32), 3)
        self.assertEqual([item["token_id"] for item in result], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
