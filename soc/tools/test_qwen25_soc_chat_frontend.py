import unittest
import struct
import tempfile
from pathlib import Path

from soc.tools.qwen25_soc_chat_frontend import (
    ConversationState,
    SocChatError,
    parse_integer_fields,
    inspect_q25ful1,
    turn_generation_limit,
)


class _Tokenizer:
    def __init__(self, sequences):
        self.sequences = iter(sequences)

    def apply_chat_template(self, _messages, **_kwargs):
        return next(self.sequences)


class ConversationStateTest(unittest.TestCase):
    def test_next_turn_starts_at_unconsumed_terminal_token(self):
        tokenizer = _Tokenizer([[1, 2, 3], [1, 2, 3, 40, 41, 4, 5]])
        state = ConversationState("system")
        self.assertEqual(state.begin_turn(tokenizer, "first"), [1, 2, 3])
        state.finish_turn([40, 41], "answer")
        self.assertEqual(state.processed_ids, [1, 2, 3, 40])
        self.assertEqual(state.begin_turn(tokenizer, "second"), [41, 4, 5])

    def test_mismatched_persistent_prefix_fails_closed(self):
        tokenizer = _Tokenizer([[1, 2], [1, 9, 3]])
        state = ConversationState("system")
        state.begin_turn(tokenizer, "first")
        state.finish_turn([8, 9], "answer")
        with self.assertRaises(SocChatError):
            state.begin_turn(tokenizer, "second")

    def test_integer_telemetry_parser(self):
        self.assertEqual(
            parse_integer_fields(
                "SOC_QWEN25_CHAT_TURN_END turn=2 generated_tokens=7 wall_cycles=9"
            ),
            {"turn": 2, "generated_tokens": 7, "wall_cycles": 9},
        )

    def test_generation_is_capped_by_compiled_position_programs(self):
        self.assertEqual(turn_generation_limit(16, 4, 3, 20), 10)
        self.assertEqual(turn_generation_limit(16, 4, 12, 20), 1)
        self.assertEqual(turn_generation_limit(16, 4, 13, 20), 0)

    def test_package_preflight_rejects_one_position_numeric_image(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "single.bin"
            package.write_bytes(
                struct.pack("<8s4I", b"Q25FUL1\0", 1, 256, 64, 1)
            )
            with self.assertRaisesRegex(SocChatError, "multi-position"):
                inspect_q25ful1(package)

    def test_package_preflight_accepts_multi_position_image(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "chat.bin"
            package.write_bytes(
                struct.pack("<8s4I", b"Q25FUL1\0", 1, 256, 64, 32)
            )
            self.assertEqual(inspect_q25ful1(package), 32)


if __name__ == "__main__":
    unittest.main()
