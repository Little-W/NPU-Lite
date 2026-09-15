from __future__ import annotations

import io
import json
import tempfile
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from compiler.examples.qwen3_int8.chat_python_worker import (
    ChatProtocolError,
    CudaConversationEngine,
    QwenInt8Error,
    generation_stop_tokens,
    parse_args,
    read_frame,
    requested_teacher_force_ids,
    write_frame,
)


class _FakeTokenizer:
    eos_token_id = 9

    def apply_chat_template(self, *_args: object, **_kwargs: object) -> list[int]:
        return [5, 6]

    @staticmethod
    def decode(token_ids: list[int], **_kwargs: object) -> str:
        return "".join({1: "你", 2: "好"}[item] for item in token_ids)


class _SplitUtf8FakeTokenizer(_FakeTokenizer):
    @staticmethod
    def decode(token_ids: list[int], **_kwargs: object) -> str:
        return {
            (1,): "\ufffd",
            (1, 2): "数",
        }[tuple(token_ids)]


class _FakeTorch:
    long = np.int64

    @staticmethod
    def tensor(value: object, **_kwargs: object) -> np.ndarray:
        return np.asarray(value, dtype=np.int64)

    @staticmethod
    def inference_mode() -> nullcontext[None]:
        return nullcontext()

    @staticmethod
    def argmax(values: np.ndarray, dim: int) -> np.ndarray:
        return np.argmax(values, axis=dim)


class _FakeModel:
    def __init__(self) -> None:
        self.calls: list[tuple[list[list[int]], object]] = []

    def __call__(
        self,
        *,
        input_ids: np.ndarray,
        past_key_values: object = None,
        **_kwargs: object,
    ) -> object:
        self.calls.append((input_ids.tolist(), past_key_values))
        selected = (1, 2, 9)[len(self.calls) - 1]
        logits = np.zeros((1, 1, 10), dtype=np.float32)
        logits[0, 0, selected] = 1.0
        return types.SimpleNamespace(
            logits=logits,
            past_key_values=f"cache-{len(self.calls)}",
        )


class Qwen3ChatPythonWorkerTests(unittest.TestCase):
    def test_thinking_generation_limit_can_exceed_128_tokens(self) -> None:
        options = parse_args(["--max-new-tokens", "512"])
        self.assertEqual(options.max_new_tokens, 512)

    def test_official_sampling_controls_are_parsed(self) -> None:
        options = parse_args([
            "--do-sample", "--temperature", "0.7", "--top-p", "0.8",
            "--top-k", "20", "--repetition-penalty", "1.1", "--seed", "42",
        ])
        self.assertTrue(options.do_sample)
        self.assertEqual(options.temperature, 0.7)
        self.assertEqual(options.top_p, 0.8)
        self.assertEqual(options.top_k, 20)
        self.assertEqual(options.repetition_penalty, 1.1)
        self.assertEqual(options.seed, 42)

    def test_python_reference_device_is_explicit(self) -> None:
        self.assertEqual(parse_args([]).device, "cuda")
        self.assertEqual(parse_args(["--device", "cpu"]).device, "cpu")
        with self.assertRaises(SystemExit):
            parse_args(["--device", "host"])

    def test_teacher_force_ids_are_strict_and_bounded(self) -> None:
        with patch.dict(
            "os.environ", {"QWEN_CHAT_TEACHER_FORCE_IDS": "108386,151645"}
        ):
            self.assertEqual(requested_teacher_force_ids(), (108386, 151645))
        for invalid in ("1,", "-1", "1,,2", "4294967296"):
            with self.subTest(invalid=invalid), patch.dict(
                "os.environ", {"QWEN_CHAT_TEACHER_FORCE_IDS": invalid}
            ):
                with self.assertRaisesRegex(QwenInt8Error, "teacher|TEACHER"):
                    requested_teacher_force_ids()

    def test_teacher_force_follows_fixed_token_path(self) -> None:
        model = _FakeModel()
        with patch.dict("os.environ", {"QWEN_CHAT_TEACHER_FORCE_IDS": "2,1,9"}):
            engine = CudaConversationEngine(
                _FakeTokenizer(),
                model,
                _FakeTorch(),
                "cuda:0",
                max_new_tokens=4,
                max_context_tokens=16,
                enable_thinking=False,
                system_prompt=None,
            )
        self.assertEqual(engine.ask("你好"), "好你")
        self.assertEqual(model.calls[0], ([[5, 6]], None))
        self.assertEqual(model.calls[1], ([[2]], "cache-1"))
        self.assertEqual(model.calls[2], ([[1]], "cache-2"))

    def test_utf8_frame_round_trip(self) -> None:
        stream = io.BytesIO()
        write_frame(stream, "CHAT", "你好，NPU")
        stream.seek(0)
        self.assertEqual(read_frame(stream), ("CHAT", "你好，NPU".encode()))
        self.assertIsNone(read_frame(stream))

    def test_truncated_frame_is_rejected(self) -> None:
        with self.assertRaisesRegex(ChatProtocolError, "unexpected end"):
            read_frame(io.BytesIO(b"CHAT 4\nab"))

    def test_all_generation_eos_tokens_are_loaded(self) -> None:
        tokenizer = types.SimpleNamespace(eos_token_id=151645)
        with tempfile.TemporaryDirectory() as temporary:
            model_dir = Path(temporary)
            (model_dir / "generation_config.json").write_text(
                json.dumps({"eos_token_id": [151645, 151643]}),
                encoding="utf-8",
            )
            self.assertEqual(
                generation_stop_tokens(model_dir, tokenizer),
                (151643, 151645),
            )

    def test_cuda_engine_streams_tokens_and_reuses_kv_cache(self) -> None:
        model = _FakeModel()
        engine = CudaConversationEngine(
            _FakeTokenizer(),
            model,
            _FakeTorch(),
            "cuda:0",
            max_new_tokens=4,
            max_context_tokens=16,
            enable_thinking=False,
            system_prompt=None,
        )
        streamed: list[str] = []
        self.assertEqual(engine.ask("你好", streamed.append), "你好")
        self.assertEqual(streamed, ["你", "好"])
        self.assertEqual(model.calls[0], ([[5, 6]], None))
        self.assertEqual(model.calls[1], ([[1]], "cache-1"))
        self.assertEqual(model.calls[2], ([[2]], "cache-2"))

    def test_streaming_buffers_incomplete_utf8_token(self) -> None:
        engine = CudaConversationEngine(
            _SplitUtf8FakeTokenizer(),
            _FakeModel(),
            _FakeTorch(),
            "cuda:0",
            max_new_tokens=4,
            max_context_tokens=16,
            enable_thinking=False,
            system_prompt=None,
        )
        streamed: list[str] = []
        self.assertEqual(engine.ask("你好", streamed.append), "数")
        self.assertEqual(streamed, ["数"])


if __name__ == "__main__":
    unittest.main()
