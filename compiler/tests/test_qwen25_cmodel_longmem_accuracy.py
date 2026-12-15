"""Automated unit & integration tests for CModel long-memory multi-turn accuracy
and multi-turn runtime/frontend bug fixes.
"""

from __future__ import annotations

import subprocess
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from compiler.examples.qwen3_int8.qwen25_static_cmodel_session_chat import (
    SessionStep,
    _run_turn,
)
from soc.tools.qwen25_soc_chat_frontend import ConversationState, SocChatError

REPO_ROOT = Path(__file__).resolve().parents[2]
CMODEL_TEST_SRC = REPO_ROOT / "compiler" / "tests" / "qwen25_cmodel_longmem_accuracy_test.cpp"
CMODEL_LIB_DIR = REPO_ROOT / ".work" / "qwen2_5_0_5b_int4"
CMODEL_TEST_BIN = CMODEL_LIB_DIR / "qwen25_cmodel_longmem_accuracy_test"


class _NonInvertibleBpeTokenizer:
    """Simulates a real BPE tokenizer where decode(ids) -> encode(text) merges
    split tokens differently across an assistant turn boundary.
    """

    IM_START = 151644
    IM_END = 151645

    def convert_tokens_to_ids(self, token: str) -> int:
        if token == "<|im_end|>":
            return self.IM_END
        if token == "<|im_start|>":
            return self.IM_START
        return -1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        out: list[int] = []
        i = 0
        while i < len(text):
            if text.startswith("<|im_start|>", i):
                out.append(self.IM_START)
                i += len("<|im_start|>")
            elif text.startswith("<|im_end|>", i):
                out.append(self.IM_END)
                i += len("<|im_end|>")
            elif text.startswith("你好", i):
                # Re-encoding merges "你好" into a single token 900, whereas
                # generation emitted split tokens [901, 902]!
                out.append(900)
                i += 2
            else:
                out.append(ord(text[i]))
                i += 1
        return out

    def apply_chat_template(
        self, messages: list[dict[str, str]], tokenize: bool = True, add_generation_prompt: bool = True, **_kwargs: object
    ) -> list[int]:
        del tokenize
        parts: list[str] = []
        for msg in messages:
            parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return self.encode("".join(parts), add_special_tokens=False)


class _WhitespacePreservingSession:
    def __init__(self, outputs: list[int]) -> None:
        self._outputs = list(outputs)
        self._cursor = 0
        self.input_history: list[int] = []
        self.capacity = 1024

    def host_token(self, token: int) -> SessionStep:
        self.input_history.append(token)
        if self._cursor < len(self._outputs):
            out = self._outputs[self._cursor]
            self._cursor += 1
        else:
            out = 151645
        return SessionStep(source="host", position=len(self.input_history) - 1, input_token=token, output_token=out, cycles=0)

    def feedback_token(self) -> SessionStep:
        prev = self._outputs[self._cursor - 1]
        return self.host_token(prev)


class _SimpleDecodeTokenizer:
    eos_token_id = 151645

    def __init__(self) -> None:
        self._vocab = {10: " ", 11: "星河", 12: "\n", 151645: "<|im_end|>"}

    def convert_tokens_to_ids(self, token: str) -> int:
        return 151645 if token == "<|im_end|>" else -1

    def decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        parts = []
        for tok in tokens:
            if skip_special_tokens and tok == 151645:
                continue
            parts.append(self._vocab.get(tok, f"<{tok}>"))
        return "".join(parts)

    def apply_chat_template(
        self, messages: list[dict[str, str]], tokenize: bool = True, add_generation_prompt: bool = True, **_kwargs: object
    ) -> list[int]:
        del tokenize
        out = [100]
        for m in messages:
            for ch in m["content"]:
                out.append(ord(ch))
            out.append(151645)
        if add_generation_prompt:
            out.append(200)
        return out


class MultiTurnRuntimeFixesTest(unittest.TestCase):
    def test_soc_frontend_survives_non_invertible_bpe_across_turns(self) -> None:
        """Bug B regression: real BPE decode()->re-encode() mismatch on an
        assistant turn must not abort the persistent SoC KV session.
        """
        tok = _NonInvertibleBpeTokenizer()
        state = ConversationState(system_prompt="sys")

        delta1 = state.begin_turn(tok, "hi")
        self.assertTrue(len(delta1) > 0)
        # Model emits split tokens [901, 902, IM_END] which decode to "你好",
        # while re-encoding "你好" produces [900] != [901, 902].
        state.finish_turn([901, 902, tok.IM_END], "你好")

        delta2 = state.begin_turn(tok, "next")
        # Must start with unconsumed IM_END, followed by exact ChatML user turn.
        self.assertEqual(delta2[0], tok.IM_END)
        expected_suffix = tok.encode(
            "\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n",
            add_special_tokens=False,
        )
        self.assertEqual(delta2[1:], expected_suffix)

        # Turn 2 truncated at max_new_tokens (no IM_END emitted) must close with <|im_end|>\n
        state.finish_turn([901, 902], "你好")
        delta3 = state.begin_turn(tok, "recall")
        self.assertEqual(delta3[0], 902)
        expected_suffix_trunc = tok.encode(
            "<|im_end|>\n<|im_start|>user\nrecall<|im_end|>\n<|im_start|>assistant\n",
            add_special_tokens=False,
        )
        self.assertEqual(delta3[1:], expected_suffix_trunc)

    def test_soc_frontend_still_fails_closed_if_processed_ids_corrupted(self) -> None:
        tok = _NonInvertibleBpeTokenizer()
        state = ConversationState(system_prompt="sys")
        state.begin_turn(tok, "hi")
        state.finish_turn([901, 902, tok.IM_END], "你好")
        # Externally corrupt processed_ids -> must still fail closed!
        state.processed_ids[0] ^= 1
        with self.assertRaises(SocChatError):
            state.begin_turn(tok, "next")

    def test_session_chat_preserves_assistant_whitespace(self) -> None:
        """Bug C regression: _run_turn must not .strip() assistant text."""
        tok = _SimpleDecodeTokenizer()
        # Prompt length for [sys, user="a"] is 1 + 1 + 1 + 1 = 4 tokens, so
        # the 4th host_token emits outputs[3] = 10 (" "), then feedback emits 11, 12, 151645.
        session = _WhitespacePreservingSession([0, 0, 0, 0, 0, 10, 11, 12, 151645])
        with redirect_stdout(StringIO()):
            reply, generated = _run_turn(
                session, tok, "s", [{"role": "user", "content": "a"}], 8, {151645}
            )
        self.assertEqual(reply, " 星河\n")
        self.assertEqual(generated, [10, 11, 12, 151645])

    def test_qwen3_chat_runtime_flushes_truncated_utf8_without_abort(self) -> None:
        """Bug A source contract check: incomplete UTF-8 only fails when
        stopped_on_terminal is true; length-truncated turns flush U+FFFD.
        """
        runtime_cpp = (
            REPO_ROOT / "compiler" / "examples" / "qwen3_int8" / "qwen3_chat_runtime.cpp"
        ).read_text(encoding="utf-8")
        self.assertIn("bool stopped_on_terminal = false;", runtime_cpp)
        self.assertIn("if (stopped_on_terminal) {", runtime_cpp)
        self.assertIn('on_token("\\xEF\\xBF\\xBD");', runtime_cpp)


class RealCModelLongMemoryAccuracyTest(unittest.TestCase):
    def test_real_cmodel_longmem_multiturn_suite(self) -> None:
        if not (CMODEL_LIB_DIR / "libqwen25_cmodel.so").exists():
            subprocess.run(
                ["make", "qwen25-exact-static-quant-test"],
                cwd=REPO_ROOT,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-fopenmp",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                f"-I{REPO_ROOT / 'driver' / 'include'}",
                f"-I{REPO_ROOT / 'cmodel' / 'include'}",
                f"-I{REPO_ROOT / 'cmodel' / 'src'}",
                f"-I{REPO_ROOT / 'compiler' / 'examples' / 'qwen3_int8'}",
                str(CMODEL_TEST_SRC),
                f"-L{CMODEL_LIB_DIR}",
                "-lqwen25_cmodel",
                "-Wl,-rpath,$ORIGIN",
                "-lm",
                "-o",
                str(CMODEL_TEST_BIN),
            ],
            cwd=REPO_ROOT,
            check=True,
        )
        proc = subprocess.run(
            [str(CMODEL_TEST_BIN), "--fast"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("[PASS] 32K KV Ring & Q25FUL2 Patch", proc.stdout)
        self.assertIn("[PASS] Sampling rep_pen=1.1 Ablation", proc.stdout)
        self.assertIn("[PASS] Incremental 3-Turn ChatML KV Persistence == Full Concat", proc.stdout)
        self.assertIn("[PASS] Real CModel Long-Memory Multi-Turn Accuracy Suite Complete!", proc.stdout)


if __name__ == "__main__":
    unittest.main()
