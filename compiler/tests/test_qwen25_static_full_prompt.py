from __future__ import annotations

import unittest

from compiler.tvm_backend.qwen25_static_full_prompt import (
    DYNAMIC_INPUT_TOKEN,
    Qwen25StaticFullPromptError,
    position_input_schedule,
)


class Qwen25StaticFullPromptTests(unittest.TestCase):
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
