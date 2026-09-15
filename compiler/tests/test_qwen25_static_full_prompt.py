from __future__ import annotations

import unittest
import sys
import types
from pathlib import Path
from unittest import mock

from compiler.examples.qwen3_int8.qwen25_static_cmodel_chat import (
    Qwen25StaticCModelChatError,
    _cache_key,
    _generated_token,
    _stop_token_ids,
    _visible_response,
)
from compiler.tvm_backend.qwen25_static_full_prompt import (
    DYNAMIC_INPUT_TOKEN,
    Qwen25StaticFullPromptError,
    _conversation_tokens,
    position_input_schedule,
)


class Qwen25StaticFullPromptTests(unittest.TestCase):
    def test_chat_token_record_and_cache_key(self) -> None:
        self.assertEqual(
            _generated_token(
                "QWEN25_CMODEL_GENERATED_TOKEN index=0 token=108386 source=prompt"
            ),
            108386,
        )
        self.assertIsNone(_generated_token("QWEN25_PROMPT_POSITION position=0"))
        self.assertEqual(_cache_key("你好", 2), _cache_key("你好", 2))
        self.assertNotEqual(_cache_key("你好", 1), _cache_key("你好", 2))
        with self.assertRaises(Qwen25StaticCModelChatError):
            _generated_token(
                "QWEN25_CMODEL_GENERATED_TOKEN index=0 token=151936 source=prompt"
            )

    def test_decode_positions_consume_previous_argmax(self) -> None:
        self.assertEqual(
            position_input_schedule([151644, 872], 2, kv_capacity=4),
            [151644, 872, DYNAMIC_INPUT_TOKEN, DYNAMIC_INPUT_TOKEN],
        )

    def test_multiturn_template_and_visible_stop(self) -> None:
        class FakeTokenizer:
            eos_token_id = 9

            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                self.kwargs = kwargs
                return [1, 2, 3]

            def convert_tokens_to_ids(self, token):
                return 8 if token == "<|im_end|>" else -1

            def decode(self, tokens, **kwargs):
                return "".join(chr(64 + token) for token in tokens)

        tokenizer = FakeTokenizer()
        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = mock.Mock()
        transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
        with mock.patch.dict(sys.modules, {"transformers": transformers}):
            tokens = _conversation_tokens(
                Path("tokenizer"),
                "system",
                [
                    {"role": "user", "content": "第一轮"},
                    {"role": "assistant", "content": "回答"},
                    {"role": "user", "content": "第二轮"},
                ],
            )
        self.assertEqual(tokens, [1, 2, 3])
        self.assertEqual(
            [item["role"] for item in tokenizer.messages],
            ["system", "user", "assistant", "user"],
        )
        stop = _stop_token_ids(tokenizer)
        self.assertEqual(stop, {8, 9})
        self.assertEqual(_visible_response(tokenizer, [1, 2, 8, 3], stop), "AB")
        self.assertNotEqual(
            _cache_key("你好", 2),
            _cache_key([{"role": "user", "content": "你好"}], 2),
        )

        with self.assertRaises(Qwen25StaticFullPromptError):
            with mock.patch.dict(sys.modules, {"transformers": transformers}):
                _conversation_tokens(
                    Path("tokenizer"),
                    "system",
                    [{"role": "assistant", "content": "invalid"}],
                )

    def test_schedule_rejects_invalid_bounds(self) -> None:
        for prompt, decode, capacity in (
            ([], 0, 4),
            ([151936], 0, 4),
            ([1], -1, 4),
            ([1, 2, 3], 2, 4),
        ):
            with self.subTest(prompt=prompt, decode=decode, capacity=capacity):
                with self.assertRaises(Qwen25StaticFullPromptError):
                    position_input_schedule(prompt, decode, capacity)


if __name__ == "__main__":
    unittest.main()
