import unittest
import struct
import tempfile
from pathlib import Path

from soc.tools.qwen25_soc_chat_frontend import (
    ConversationState,
    DEFAULT_CONTEXT_TOKENS,
    HARDWARE_CONTEXT_MAX_TOKENS,
    build_parser,
    SocChatError,
    parse_integer_fields,
    inspect_q25ful1,
    inspect_q25ful1_details,
    turn_generation_limit,
    validate_requested_context,
)


class _Tokenizer:
    def __init__(self, sequences):
        self.sequences = iter(sequences)

    def apply_chat_template(self, _messages, **_kwargs):
        return next(self.sequences)


class ConversationStateTest(unittest.TestCase):
    def test_context_contract_uses_32k_default_and_256k_hardware_limit(self):
        self.assertEqual(DEFAULT_CONTEXT_TOKENS, 32768)
        self.assertEqual(HARDWARE_CONTEXT_MAX_TOKENS, 262144)
        parser = build_parser()
        parsed = parser.parse_args(
            ["--simulator", "sim", "--package", "model", "--tokenizer", "tok"]
        )
        self.assertEqual(parsed.max_context_tokens, 32768)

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

    def test_package_preflight_reads_independent_32k_kv_capacity(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "chat-32k.bin"
            package.write_bytes(
                struct.pack("<8s6I", b"Q25FUL1\0", 1, 256, 64, 32, 0, 32768)
            )
            details = inspect_q25ful1_details(package)
            self.assertEqual(details["position_count"], 32)
            self.assertEqual(details["kv_capacity_tokens"], 32768)
            self.assertEqual(details["reusable_context"], 0)

    def test_package_preflight_rejects_more_than_256k_positions(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "too-large.bin"
            package.write_bytes(
                struct.pack("<8s4I", b"Q25FUL1\0", 1, 256, 64, 262145)
            )
            with self.assertRaisesRegex(SocChatError, "exceeds 262144"):
                inspect_q25ful1(package)

    def test_context_request_rejects_32k_on_position_specialized_image(self):
        with self.assertRaisesRegex(SocChatError, "position-specialized"):
            validate_requested_context(
                {"position_count": 1024, "kv_capacity_tokens": 32768,
                 "reusable_context": 0},
                32768,
            )


if __name__ == "__main__":
    unittest.main()
