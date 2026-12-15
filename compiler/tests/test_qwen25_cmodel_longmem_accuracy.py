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

    def test_qwen3_chat_runtime_scopes_repetition_penalty_and_exempts_specials(self) -> None:
        """Production C++ runtime must scope repetition_penalty to recent generated
        tokens and exempt special/control tokens (never global cached_tokens_).
        """
        runtime_cpp = (
            REPO_ROOT / "compiler" / "examples" / "qwen3_int8" / "qwen3_chat_runtime.cpp"
        ).read_text(encoding="utf-8")
        runtime_hpp = (
            REPO_ROOT / "compiler" / "examples" / "qwen3_int8" / "qwen3_chat_runtime.hpp"
        ).read_text(encoding="utf-8")
        self.assertIn("repetition_penalty_window", runtime_hpp)
        self.assertIn("apply_repetition_penalty(", runtime_hpp)
        self.assertIn("sampler_.select(logits, generated, options_, is_special_token)", runtime_cpp)
        self.assertNotIn("sampler_.select(logits, cached_tokens_, options_)", runtime_cpp)

    def test_python_worker_repetition_penalty_preserves_turn1_and_eos_while_breaking_loops(self) -> None:
        """chat_python_worker must not penalize Turn-1 prompt entities or <|im_end|>,
        must respect repetition_penalty_window, and must suppress recent repetition loops.
        """
        import numpy as np
        from compiler.examples.qwen3_int8.chat_python_worker import (
            CudaConversationEngine,
            parse_args,
        )

        class _SamplingFakeTorch:
            long = np.int64

            @staticmethod
            def tensor(value: object, **_kwargs: object) -> np.ndarray:
                return np.asarray(value, dtype=np.int64)

            @staticmethod
            def where(cond: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
                return np.where(cond, a, b)

            @staticmethod
            def topk(values: np.ndarray, k: int, dim: int = -1) -> tuple[object, object]:
                del dim
                row = np.asarray(values[0], dtype=np.float32)
                order = np.argsort(-row, kind="stable")[:k]
                top_vals = row[order][None, :]
                top_ids = order[None, :]

                class _TensorWrapper:
                    def __init__(self, arr: np.ndarray) -> None:
                        self._arr = arr

                    def detach(self) -> "_TensorWrapper":
                        return self

                    def float(self) -> "_TensorWrapper":
                        return self

                    def cpu(self) -> "_TensorWrapper":
                        return self

                    def tolist(self) -> list:
                        return self._arr.tolist()

                    def __getitem__(self, idx: object) -> "_TensorWrapper":
                        return _TensorWrapper(self._arr[idx])

                return _TensorWrapper(top_vals), _TensorWrapper(top_ids)

            @staticmethod
            def softmax(values: object, dim: int = -1) -> object:
                del dim
                arr = values._arr
                shifted = arr - np.max(arr, axis=-1, keepdims=True)
                exps = np.exp(shifted)
                probs = exps / np.sum(exps, axis=-1, keepdims=True)
                return type(values)(probs)

        class _LogitsArray(np.ndarray):
            def clone(self) -> "_LogitsArray":
                return self.copy().view(_LogitsArray)

        class _SpecialTokenizer:
            eos_token_id = 151645
            all_special_ids = [151644, 151645]

            @staticmethod
            def convert_tokens_to_ids(tok: str) -> int:
                return {"<|im_start|>": 151644, "<|im_end|>": 151645}.get(tok, -1)

        parsed = parse_args(["--repetition-penalty", "1.1", "--repetition-penalty-window", "32"])
        self.assertEqual(parsed.repetition_penalty_window, 32)

        engine = CudaConversationEngine(
            _SpecialTokenizer(),
            model=None,
            torch_module=_SamplingFakeTorch(),
            device="cpu",
            max_new_tokens=16,
            max_context_tokens=128,
            enable_thinking=False,
            system_prompt=None,
            stop_tokens=(151645,),
            do_sample=True,
            temperature=0.01,
            top_k=4,
            top_p=1.0,
            repetition_penalty=1.1,
            repetition_penalty_window=3,
            seed=42,
        )
        # Vocabulary of 64 tokens + map special EOS at index 10 via all_special_ids
        engine.special_tokens.add(10)

        # Case 1: Empty current-turn generated history -> Turn-1 memory entity (tok 20)
        # is NOT penalized and stays above unseen refusal (tok 40).
        base = np.full((1, 64), 2.0, dtype=np.float32).view(_LogitsArray)
        base[0, 20] = 10.2  # Turn-1 memory entity
        base[0, 10] = 9.8   # Special / EOS token
        base[0, 40] = 9.5   # Unseen refusal token
        self.assertEqual(engine._select_token(base, []), 20)

        # Case 2: Special token (10) in history must NOT be penalized even if passed.
        eos_logits = np.full((1, 64), 2.0, dtype=np.float32).view(_LogitsArray)
        eos_logits[0, 10] = 9.8  # Special / EOS
        eos_logits[0, 40] = 9.5  # Refusal
        self.assertEqual(engine._select_token(eos_logits, [10]), 10)

        # Case 3: Recent repetition loop (tok 30 inside window=3) IS penalized below
        # healthy next token (tok 31), while older token (tok 25 outside window=3) is not.
        loop_logits = np.full((1, 64), 2.0, dtype=np.float32).view(_LogitsArray)
        loop_logits[0, 30] = 9.9  # recent loop token -> 9.9 / 1.1 = 9.0
        loop_logits[0, 31] = 9.4  # fresh non-loop token
        self.assertEqual(engine._select_token(loop_logits, [25, 26, 30, 27]), 31)

        old_logits = np.full((1, 64), 2.0, dtype=np.float32).view(_LogitsArray)
        old_logits[0, 25] = 9.9  # outside window=3 -> unpenalized
        old_logits[0, 31] = 9.4
        self.assertEqual(engine._select_token(old_logits, [25, 26, 27, 28]), 25)



    def test_soc_rep_guard_header_unit_behavior(self) -> None:
        """SoC bare-metal qwen25_rep_guard.h must be a no-op when disabled,
        exempt special tokens, detect single-token and multi-token loops within
        the recent window, and reset cleanly across turns.
        """
        import tempfile

        c_src = r"""
#include <assert.h>
#include <stdint.h>
#include "qwen25_rep_guard.h"

int main(void) {
    qwen25_rep_guard_t g;
    /* 1. Disabled by default (window=0): exact greedy compatibility */
    qwen25_rep_guard_init(&g, 0u, 3u);
    for (uint32_t i = 0; i < 20u; ++i) {
        assert(qwen25_rep_guard_observe(&g, 42u) == 0u);
    }

    /* 2. Enabled (window=32, max_repeat=3): special tokens exempt */
    qwen25_rep_guard_init(&g, 32u, 3u);
    for (uint32_t i = 0; i < 10u; ++i) {
        assert(qwen25_rep_guard_observe(&g, 151645u) == 0u);
        assert(qwen25_rep_guard_observe(&g, 151644u) == 0u);
    }
    assert(g.count == 0u);

    /* 3. Single-token repeat requires >= 4 consecutive occurrences */
    assert(qwen25_rep_guard_observe(&g, 77u) == 0u);
    assert(qwen25_rep_guard_observe(&g, 77u) == 0u);
    assert(qwen25_rep_guard_observe(&g, 77u) == 0u);
    assert(qwen25_rep_guard_observe(&g, 77u) == 1u);

    /* 4. Turn reset clears history */
    qwen25_rep_guard_reset_turn(&g);
    assert(g.count == 0u);

    /* 5. Multi-token cycle (period=3) detected on 3rd consecutive copy */
    uint32_t phrase[3] = {101u, 202u, 303u};
    for (uint32_t r = 0; r < 3u; ++r) {
        for (uint32_t k = 0; k < 3u; ++k) {
            uint32_t p = qwen25_rep_guard_observe(&g, phrase[k]);
            if (r == 2u && k == 2u) {
                assert(p == 3u);
            } else {
                assert(p == 0u);
            }
        }
    }
    return 0;
}
"""
        soc_app_dir = REPO_ROOT / "soc" / "sw" / "apps" / "qwen25_static_full"
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = Path(tmpdir) / "test_rep_guard.c"
            bin_path = Path(tmpdir) / "test_rep_guard"
            src_path.write_text(c_src, encoding="utf-8")
            subprocess.run(
                [
                    "cc",
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpedantic",
                    f"-I{soc_app_dir}",
                    str(src_path),
                    "-o",
                    str(bin_path),
                ],
                check=True,
            )
            subprocess.run([str(bin_path)], check=True)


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
