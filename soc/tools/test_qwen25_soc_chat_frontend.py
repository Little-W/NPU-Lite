import unittest
import struct
import tempfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

from soc.tools.qwen25_soc_chat_frontend import (
    ConversationState,
    IncrementalDecoder,
    DEFAULT_CONTEXT_TOKENS,
    HARDWARE_CONTEXT_MAX_TOKENS,
    build_parser,
    SocChatError,
    parse_integer_fields,
    inspect_q25ful1,
    inspect_q25ful1_details,
    effective_context_capacity,
    build_turn_command,
    parse_chat_token_line,
    turn_generation_limit,
    validate_requested_context,
    format_turn_performance,
    _run_turn,
)


class IncrementalDecoderTest(unittest.TestCase):
    class ByteTokenizer:
        pieces = {1: b"\xe6", 2: b"\x82", 3: b"\xa8", 4: b"\xe5\xa5\xbd",
                  5: b"!", 6: b"", 7: b"\xef\xbf\xbd"}

        def decode(self, tokens, **_kwargs):
            return b"".join(self.pieces[token] for token in tokens).decode(
                "utf-8", errors="replace")

    def test_chinese_bytes_are_emitted_only_when_complete(self):
        decoder = IncrementalDecoder(self.ByteTokenizer())
        pieces = [decoder.push(token) for token in [1, 2, 3, 4, 5, 6]]
        self.assertEqual(pieces, ["", "", "您", "好", "!", ""])
        self.assertEqual(decoder.finish(), "")
        self.assertEqual(decoder.text, "您好!")

    def test_truncated_final_character_is_flushed_at_turn_end(self):
        decoder = IncrementalDecoder(self.ByteTokenizer())
        self.assertEqual(decoder.push(1), "")
        self.assertEqual(decoder.finish(), "\ufffd")
        self.assertEqual(decoder.text, "\ufffd")

    def test_literal_replacement_character_is_preserved(self):
        decoder = IncrementalDecoder(self.ByteTokenizer())
        self.assertEqual(decoder.push(7), "")
        self.assertEqual(decoder.push(5), "\ufffd!")
        self.assertEqual(decoder.finish(), "")

    def test_rewriting_an_emitted_prefix_still_fails(self):
        class RewritingTokenizer:
            def decode(self, tokens, **_kwargs):
                return "hello" if len(tokens) == 1 else "different"
        decoder = IncrementalDecoder(RewritingTokenizer())
        self.assertEqual(decoder.push(1), "hello")
        with self.assertRaises(SocChatError):
            decoder.push(2)

    def test_uart_turn_preserves_split_chinese_and_session_text(self):
        ids = [1, 2, 3, 4, 5, 6]
        lines = [f"SOC_QWEN25_CHAT_TOKEN index={i} token={token}\n"
                 for i, token in enumerate(ids)]
        lines.append("SOC_QWEN25_CHAT_TURN_END generated_tokens=6 "
                     "wall_cycles=200000000 retained_context=35\n")
        process = SimpleNamespace(stdin=StringIO(), stdout=StringIO("".join(lines)),
                                  poll=lambda: 0)
        screen, raw_log = StringIO(), StringIO()
        with redirect_stdout(screen):
            generated, answer, summary = _run_turn(
                process, raw_log, [42], 6, self.ByteTokenizer())
        self.assertEqual(generated, ids)
        self.assertEqual(answer, "您好!")
        self.assertIn("Qwen> 您好!\n", screen.getvalue())
        self.assertNotIn("\ufffd", screen.getvalue())
        self.assertEqual(summary["retained_context"], 35)
        self.assertEqual(process.stdin.getvalue(), "T 6 1 42\n")
        self.assertIn("SOC_QWEN25_CHAT_TURN_END", raw_log.getvalue())


    def test_real_uart_bytes_are_rendered_and_timed_including_prefill(self):
        ids = [1, 2, 3, 4, 5, 6]
        lines = []
        for i, token in enumerate(ids):
            piece = self.ByteTokenizer.pieces[token]
            elapsed = min(i + 1, 5) * 100
            lines.append(f"SOC_QWEN25_CHAT_TOKEN index={i} token={token} uart_text=1 "
                         f"text_bytes={len(piece)} text_hex={piece.hex()} text_elapsed_cycles={elapsed}\n")
        lines.append("SOC_QWEN25_CHAT_TURN_END generated_tokens=6 wall_cycles=900 retained_context=35\n")
        process = SimpleNamespace(stdin=StringIO(), stdout=StringIO("".join(lines)), poll=lambda: 0)
        with redirect_stdout(StringIO()) as screen:
            generated, answer, summary = _run_turn(process, StringIO(), [42], 6,
                self.ByteTokenizer(), require_uart_text=True)
        self.assertEqual(answer, "您好!")
        self.assertEqual(generated, ids)
        self.assertEqual(summary["uart_text_elapsed_cycles"], 500)
        self.assertEqual(summary["uart_text_tokens"], 5)
        self.assertEqual(summary["uart_first_text_cycles"], 300)
        self.assertIn("UART文字完成", screen.getvalue())
        corrupt = "".join(lines).replace("text_hex=e6 ", "text_hex=41 ")
        process.stdout = StringIO(corrupt)
        with redirect_stdout(StringIO()), self.assertRaises(SocChatError):
            _run_turn(process, StringIO(), [42], 6, self.ByteTokenizer(), require_uart_text=True)



class _Tokenizer:
    def __init__(self, sequences):
        self.sequences = iter(sequences)

    def apply_chat_template(self, _messages, **_kwargs):
        return next(self.sequences)


class _BatchTokenizer:
    def __init__(self, sequences):
        self.sequences = iter(sequences)

    def apply_chat_template(self, _messages, **_kwargs):
        return {"input_ids": next(self.sequences), "attention_mask": []}


class _NoJinjaTokenizer:
    def __init__(self):
        self.text = None

    def apply_chat_template(self, _messages, **_kwargs):
        raise ImportError("apply_chat_template requires jinja2 to be installed.")

    def encode(self, text, **_kwargs):
        self.text = text
        return [11, 22, 33]


class ConversationStateTest(unittest.TestCase):
    @staticmethod
    def _write_q25ful2(path: Path, *, include_online: bool = True) -> None:
        header = bytearray(256)
        flags = 1 << 1 | 1 << 2 | 1 << 3
        struct.pack_into(
            "<8s4I", header, 0, b"Q25FUL2\0", 2, 256, 256, 1
        )
        struct.pack_into("<I", header, 28, 32768)
        struct.pack_into("<I", header, 64, flags)
        descriptor = bytearray(256)
        struct.pack_into("<8s3I", descriptor, 0, b"Q25CTX2\0", 2, 256, 7)
        struct.pack_into("<I", descriptor, 52, 2 if include_online else 1)
        struct.pack_into("<Q", descriptor, 64, 512)
        struct.pack_into("<Q", descriptor, 72, 32 if include_online else 16)
        patch_low = 0x00C025A7 | (15 << 32) | (512 << 48)
        patch_high = (53 << 58) | (0x02 << 16)
        online_high = 49 << 58
        commands = struct.pack("<QQ", patch_low, patch_high)
        if include_online:
            commands += struct.pack("<QQ", 0, online_high)
        total = 512 + len(commands)
        struct.pack_into("<Q", header, 72, total)
        struct.pack_into("<Q", header, 80, 256)
        struct.pack_into("<Q", header, 88, 512)
        path.write_bytes(header + descriptor + commands)

    def test_context_contract_uses_32k_default_and_256k_hardware_limit(self):
        self.assertEqual(DEFAULT_CONTEXT_TOKENS, 32768)
        self.assertEqual(HARDWARE_CONTEXT_MAX_TOKENS, 262144)
        parser = build_parser()
        parsed = parser.parse_args(
            ["--simulator", "sim", "--package", "model", "--tokenizer", "tok"]
        )
        self.assertEqual(parsed.max_context_tokens, 32768)
        self.assertEqual(parsed.clock_mhz, 200.0)

    def test_turn_cycles_use_selected_target_clock(self):
        self.assertIn("1.000000 s @200 MHz, 10.000000 token/s",
                      format_turn_performance(200_000_000, 10, 1024, 200))
        self.assertIn("2.000000 s @100 MHz, 5.000000 token/s",
                      format_turn_performance(200_000_000, 10, 1024, 100))
        for clock in (0, -1, float("nan"), float("inf"), 1001):
            with self.assertRaises(SocChatError):
                format_turn_performance(0, 0, 0, clock)

    def test_next_turn_starts_at_unconsumed_terminal_token(self):
        tokenizer = _Tokenizer([[1, 2, 3], [1, 2, 3, 40, 41, 4, 5]])
        state = ConversationState("system")
        self.assertEqual(state.begin_turn(tokenizer, "first"), [1, 2, 3])
        state.finish_turn([40, 41], "answer")
        self.assertEqual(state.processed_ids, [1, 2, 3, 40])
        self.assertEqual(state.begin_turn(tokenizer, "second"), [41, 4, 5])

    def test_batch_encoding_chat_template_uses_input_ids(self):
        tokenizer = _BatchTokenizer([[1, 2, 3]])
        state = ConversationState("system")
        self.assertEqual(state.begin_turn(tokenizer, "first"), [1, 2, 3])

    def test_chatml_fallback_without_jinja(self):
        tokenizer = _NoJinjaTokenizer()
        state = ConversationState("system")
        self.assertEqual(state.begin_turn(tokenizer, "first"), [11, 22, 33])
        self.assertEqual(
            tokenizer.text,
            "<|im_start|>system\nsystem<|im_end|>\n"
            "<|im_start|>user\nfirst<|im_end|>\n"
            "<|im_start|>assistant\n",
        )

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

    def test_turn_wire_matches_firmware_field_order(self):
        self.assertEqual(build_turn_command([10, 11, 12], 7), "T 7 3 10 11 12")

    def test_mirrored_uart_token_line_is_deduplicated_by_index(self):
        line = (
            "SOC_QWEN25_CHAT_TOKEN turn=1 index=3 token=2500 "
            "context=48 program_cycles=12 overlapped_with_npu=1"
        )
        self.assertIsNone(parse_chat_token_line(line, 4))
        self.assertEqual(parse_chat_token_line(line, 3), 2500)

    def test_token_value_repetition_with_next_index_is_valid(self):
        line = "SOC_QWEN25_CHAT_TOKEN turn=1 index=4 token=2500 context=49"
        self.assertEqual(parse_chat_token_line(line, 4), 2500)

    def test_token_index_gap_fails_closed(self):
        with self.assertRaisesRegex(SocChatError, "out-of-order"):
            parse_chat_token_line(
                "SOC_QWEN25_CHAT_TOKEN turn=1 index=6 token=7 context=1", 4
            )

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

    def test_package_preflight_rejects_structural_only_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            package_dir = Path(directory)
            package = package_dir / "chat.bin"
            package.write_bytes(
                struct.pack("<8s4I", b"Q25FUL2\0", 2, 256, 256, 1)
                + bytes(232)
            )
            (package_dir / "manifest.json").write_text(
                '{"structural_compile_only": true, '
                '"whole_token_capability": false, '
                '"fail_closed_at": "full_24_layer_cmodel_numeric_validation"}',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                SocChatError, "structural-compile-only"
            ):
                inspect_q25ful1(package)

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

    def test_package_preflight_accepts_valid_q25ful2_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "chat-reusable.bin"
            self._write_q25ful2(package)
            details = inspect_q25ful1_details(package)
            self.assertEqual(details["reusable_context"], 1)
            self.assertEqual(details["reusable_command_graph"], 1)
            self.assertEqual(details["context_patch_count"], 1)
            self.assertEqual(details["online_softmax_pv_count"], 1)
            validate_requested_context(details, 32768)

    def test_package_preflight_accepts_loop_relative_q25ful2_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "chat-loop.bin"
            header = bytearray(256)
            struct.pack_into("<8s4I", header, 0, b"Q25FUL2\0", 2, 256, 256, 1)
            struct.pack_into("<I", header, 28, 32768)
            struct.pack_into("<I", header, 64, 1 << 1 | 1 << 2 | 1 << 3)
            descriptor = bytearray(256)
            struct.pack_into("<8s3I", descriptor, 0, b"Q25CTX2\0", 2, 256, 7)
            struct.pack_into("<I", descriptor, 52, 4)
            struct.pack_into("<Q", descriptor, 64, 512)
            struct.pack_into("<Q", descriptor, 72, 64)
            begin_low = 0x00C025B0 | (7 << 32) | (2 << 48)
            begin_high = (53 << 58) | (0x03 << 16)
            patch_low = 0x00C025A7 | ((0x80 | 15) << 32) | (512 << 48)
            patch_high = (53 << 58) | (0x02 << 16)
            online_high = 49 << 58
            end_low = 0x00C025B0
            end_high = (53 << 58) | (0x04 << 16)
            commands = struct.pack(
                "<QQQQQQQQ", begin_low, begin_high, patch_low, patch_high,
                1, online_high, end_low, end_high,
            )
            struct.pack_into("<Q", header, 72, 512 + len(commands))
            struct.pack_into("<Q", header, 80, 256)
            struct.pack_into("<Q", header, 88, 512)
            package.write_bytes(header + descriptor + commands)
            details = inspect_q25ful1_details(package)
            self.assertEqual(details["reusable_command_graph"], 1)
            self.assertEqual(details["context_patch_count"], 1)

    def test_reusable_capacity_ignores_single_ready_program_marker(self):
        details = {
            "position_count": 1,
            "kv_capacity_tokens": 32768,
            "reusable_context": 1,
        }
        self.assertEqual(effective_context_capacity(details, 32768, 1), 32768)

    def test_position_specialized_capacity_obeys_ready_program_marker(self):
        details = {
            "position_count": 1024,
            "kv_capacity_tokens": 32768,
            "reusable_context": 0,
        }
        self.assertEqual(effective_context_capacity(details, 32768, 1024), 1024)

    def test_package_preflight_rejects_q25ful2_without_online_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "chat-incomplete.bin"
            self._write_q25ful2(package, include_online=False)
            with self.assertRaisesRegex(SocChatError, "must contain CONTEXT_PATCH"):
                inspect_q25ful1_details(package)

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


    def test_package_preflight_validates_q25ful2_prefill_entry_extension(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "chat-prefill.bin"
            header = bytearray(256)
            struct.pack_into("<8s4I", header, 0, b"Q25FUL2\0", 2, 256, 256, 1)
            struct.pack_into("<I", header, 28, 32768)
            struct.pack_into("<I", header, 64, (1 << 1) | (1 << 2) | (1 << 3))
            descriptor = bytearray(256)
            struct.pack_into("<8s3I", descriptor, 0, b"Q25CTX2\0", 2, 256, 7)
            struct.pack_into("<I", descriptor, 52, 5)
            struct.pack_into("<Q", descriptor, 64, 512)
            struct.pack_into("<Q", descriptor, 72, 80)
            struct.pack_into("<8sII", descriptor, 136, b"NPUPRF1\0", 1, 3)
            patch_low = 0x00C025A7 | (15 << 32) | (512 << 48)
            patch_high = (53 << 58) | (0x02 << 16)
            online_low = 1
            online_high = (49 << 58) | (3 << 16)
            nop = struct.pack("<QQ", 0, 0)
            commands = (
                struct.pack("<QQ", patch_low, patch_high)
                + struct.pack("<QQ", online_low, online_high)
                + nop * 3
            )
            struct.pack_into("<QQQ", header, 72, 256 + 256 + len(commands), 256, 512)
            package.write_bytes(bytes(header + descriptor) + commands)
            details = inspect_q25ful1_details(package)
            self.assertEqual(details["prefill_command_count"], 3)
            self.assertEqual(details["prefill_lm_head_skip_supported"], 1)

            # Reject out-of-range prefill_command_count fail-closed.
            bad_desc = bytearray(descriptor)
            struct.pack_into("<8sII", bad_desc, 136, b"NPUPRF1\0", 1, 5)
            bad_pkg = Path(directory) / "chat-prefill-bad.bin"
            bad_pkg.write_bytes(bytes(header + bad_desc) + commands)
            with self.assertRaises(SocChatError):
                inspect_q25ful1_details(bad_pkg)

if __name__ == "__main__":
    unittest.main()
