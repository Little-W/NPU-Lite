from __future__ import annotations

import unittest

from compiler.examples.qwen3_int8.qwen25_static_cmodel_chat import (
    Qwen25StaticCModelChatError,
    _cache_key,
    _generated_token,
)
from compiler.tvm_backend.qwen25_static_full_prompt import (
    DYNAMIC_INPUT_TOKEN,
    Qwen25StaticFullPromptError,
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
