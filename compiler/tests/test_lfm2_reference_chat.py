from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "lfm2_350m"
for candidate in (ROOT / "tvm_backend", EXAMPLES):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import lfm2_cmodel_chat as chatml


if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("PyTorch is required")

FRONTEND = EXAMPLES / "lfm2_reference_chat.py"
SPEC = importlib.util.spec_from_file_location("lfm2_reference_chat", FRONTEND)
assert SPEC is not None and SPEC.loader is not None
reference_chat = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = reference_chat
SPEC.loader.exec_module(reference_chat)


class _Tokenizer:
    def __init__(self) -> None:
        self.encoded: list[str] = []
        self.mapping = {
            "<|im_start|>": [10],
            "<|im_end|>": [11],
            "user\n": [12],
            "assistant\n": [13],
            "system\n": [14],
            "你好": [15],
            "再见": [16],
            "\n": [17],
        }

    def encode(self, text: str, *, add_special_tokens: bool) -> object:
        if add_special_tokens:
            raise AssertionError("reference chat must own every ChatML control token")
        self.encoded.append(text)
        return SimpleNamespace(ids=self.mapping.get(text, [100 + len(text)]))

    @staticmethod
    def decode(ids: list[int], *, skip_special_tokens: bool) -> str:
        if not skip_special_tokens:
            raise AssertionError("reference output must skip control tokens")
        table = {41: "你", 42: "好", 43: "！", 44: "再"}
        return "".join(table.get(value, "") for value in ids)


def _tokenizer() -> chatml.LFM2Tokenizer:
    return chatml.LFM2Tokenizer(
        tokenizer=_Tokenizer(),
        bos_token_id=1,
        eos_token_ids=frozenset({2}),
        im_start_token_id=10,
        im_end_token_id=11,
        vocabulary_size=1000,
        token_bytes=tuple(
            b"\xe4\xbd" if index == 41
            else b"\xa0" if index == 42
            else b"\xef\xbc\x81" if index == 43
            else b"\xe5\x86\x8d" if index == 44
            else b""
            for index in range(1000)
        ),
    )


class _Reference:
    def __init__(self, outputs: list[int]) -> None:
        self.model = SimpleNamespace(metadata={"lfm2.vocab_size": 1000})
        self.outputs = list(outputs)
        self.calls: list[tuple[tuple[int, ...], int]] = []

    def predict_next_token(
        self, token_ids: list[int], *, vocabulary_chunk: int
    ) -> int:
        self.calls.append((tuple(token_ids), vocabulary_chunk))
        if not self.outputs:
            raise AssertionError("reference test ran out of outputs")
        return self.outputs.pop(0)


class _FailingReference(_Reference):
    def predict_next_token(
        self, token_ids: list[int], *, vocabulary_chunk: int
    ) -> int:
        self.calls.append((tuple(token_ids), vocabulary_chunk))
        if len(self.calls) == 2:
            raise reference_chat.lfm2_reference_calibrate.LFM2CalibrationError("boom")
        return 41


class LFM2ReferenceChatTests(unittest.TestCase):
    def _chat(
        self,
        outputs: list[int],
        *,
        maximum_new_tokens: int = 2,
        maximum_context_tokens: int = 32,
        system_prompt: str | None = None,
    ) -> tuple[reference_chat.LFM2ReferenceChat, _Reference]:
        reference = _Reference(outputs)
        return (
            reference_chat.LFM2ReferenceChat(
                _tokenizer(),
                reference,
                maximum_new_tokens=maximum_new_tokens,
                maximum_context_tokens=maximum_context_tokens,
                vocabulary_chunk=32,
                system_prompt=system_prompt,
            ),
            reference,
        )

    def test_turn_uses_native_next_token_for_partial_assistant_prefix(self) -> None:
        terminal, reference = self._chat([41, 42])
        pieces: list[str] = []
        rendered, result = terminal.ask("你好", pieces.append)
        prompt = chatml.build_chat_prompt(
            terminal.tokenizer, [chatml.ChatMessage(role="user", text="你好")]
        )
        self.assertEqual(rendered, "你")
        self.assertEqual(pieces, ["你"])
        self.assertEqual(result.raw_token_ids, (41, 42))
        self.assertEqual(result.assistant_token_ids, (41, 42))
        self.assertEqual(result.next_token_id, 41)
        self.assertFalse(result.stopped)
        self.assertEqual(reference.calls[0], (tuple(prompt), 32))
        self.assertEqual(reference.calls[1], (tuple([*prompt, 41]), 32))
        self.assertEqual(
            [message.role for message in terminal.messages], ["user", "assistant"]
        )
        self.assertEqual(terminal.messages[-1].token_ids, (41, 42))

    def test_following_turn_renders_prior_assistant_raw_ids_as_chatml_content(self) -> None:
        terminal, reference = self._chat([41, 42, 43, 44])
        terminal.ask("你好")
        terminal.ask("再见")
        expected = chatml.build_chat_prompt(
            terminal.tokenizer,
            [
                chatml.ChatMessage(role="user", text="你好"),
                chatml.ChatMessage(role="assistant", token_ids=(41, 42)),
                chatml.ChatMessage(role="user", text="再见"),
            ],
        )
        self.assertEqual(reference.calls[2][0], tuple(expected))
        self.assertIn(41, reference.calls[2][0])
        self.assertIn(42, reference.calls[2][0])

    def test_terminal_marker_is_reported_but_not_added_to_assistant_history(self) -> None:
        terminal, reference = self._chat([43, 2], maximum_new_tokens=4)
        rendered, result = terminal.ask("你好")
        self.assertEqual(rendered, "！")
        self.assertEqual(result.raw_token_ids, (43, 2))
        self.assertEqual(result.assistant_token_ids, (43,))
        self.assertEqual(result.next_token_id, 43)
        self.assertTrue(result.stopped)
        self.assertEqual(len(reference.calls), 2)
        self.assertEqual(terminal.messages[-1].token_ids, (43,))

    def test_failure_does_not_commit_a_partial_assistant_turn(self) -> None:
        reference = _FailingReference([41])
        terminal = reference_chat.LFM2ReferenceChat(
            _tokenizer(),
            reference,
            maximum_new_tokens=2,
            maximum_context_tokens=32,
            vocabulary_chunk=32,
        )
        with self.assertRaisesRegex(
            reference_chat.LFM2ReferenceChatError, "native GGUF execution failed"
        ):
            terminal.ask("你好")
        self.assertEqual(terminal.messages, [])

    def test_clear_keeps_only_the_configured_system_prompt(self) -> None:
        terminal, _reference = self._chat(
            [41, 42], maximum_new_tokens=1, system_prompt="系统"
        )
        terminal.ask("你好")
        terminal.clear()
        self.assertEqual(len(terminal.messages), 1)
        self.assertEqual(terminal.messages[0].role, "system")
        self.assertEqual(terminal.messages[0].text, "系统")

    def test_context_reserves_all_requested_generated_tokens(self) -> None:
        terminal, _reference = self._chat(
            [41, 42], maximum_new_tokens=2, maximum_context_tokens=8
        )
        with self.assertRaisesRegex(
            reference_chat.LFM2ReferenceChatError, "bounded reference context"
        ):
            terminal.ask("你好")

    def test_constructor_rejects_an_incompatible_reference_contract(self) -> None:
        reference = _Reference([41])
        reference.model.metadata["lfm2.vocab_size"] = 999
        with self.assertRaisesRegex(
            reference_chat.LFM2ReferenceChatError, "vocabulary differs"
        ):
            reference_chat.LFM2ReferenceChat(
                _tokenizer(),
                reference,
                maximum_new_tokens=1,
                maximum_context_tokens=8,
            )

    def test_omitted_context_uses_the_gguf_architecture_limit(self) -> None:
        # A long generation must retain room for its prompt.  In particular,
        # --max-new-tokens 1024 must not inherit the old 1024-token UI cap and
        # reduce every prompt to a one-token budget.
        self.assertEqual(
            reference_chat._resolve_maximum_context_tokens(None, 128000), 128000
        )
        self.assertEqual(
            reference_chat._resolve_maximum_context_tokens(4096, 128000), 4096
        )

    def test_context_resolver_rejects_invalid_or_oversized_values(self) -> None:
        with self.assertRaisesRegex(
            reference_chat.LFM2ReferenceChatError, "exceeds GGUF limit"
        ):
            reference_chat._resolve_maximum_context_tokens(128001, 128000)
        with self.assertRaisesRegex(
            reference_chat.LFM2ReferenceChatError, "metadata is malformed"
        ):
            reference_chat._resolve_maximum_context_tokens(None, 0)


if __name__ == "__main__":
    unittest.main()
