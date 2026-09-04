from __future__ import annotations

import io
import json
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from compiler.examples.qwen3_int8.chat_python_worker import (
    ChatProtocolError,
    Qwen3GenerationSession,
    generation_stop_tokens,
    read_frame,
    write_frame,
)


class _TinyRunner:
    def __init__(self) -> None:
        self.config = types.SimpleNamespace(
            hidden_size=4,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=2,
            rms_norm_eps=1.0e-6,
            rope_theta=1000.0,
        )
        self.embeddings = np.asarray(
            [
                [0.2, -0.1, 0.3, 0.4],
                [0.5, 0.7, -0.2, 0.1],
                [-0.4, 0.6, 0.8, -0.3],
            ],
            dtype=np.float32,
        )
        self.matrices = {
            "model.layers.0.self_attn.q_proj.weight": np.asarray(
                [
                    [0.3, 0.1, -0.2, 0.4],
                    [-0.1, 0.5, 0.2, 0.3],
                    [0.4, -0.3, 0.6, 0.1],
                    [0.2, 0.7, -0.4, 0.5],
                ],
                dtype=np.float32,
            ),
            "model.layers.0.self_attn.k_proj.weight": np.asarray(
                [[0.2, 0.6, -0.1, 0.3], [0.5, -0.4, 0.2, 0.1]],
                dtype=np.float32,
            ),
            "model.layers.0.self_attn.v_proj.weight": np.asarray(
                [[0.7, -0.2, 0.4, 0.1], [-0.3, 0.5, 0.2, 0.6]],
                dtype=np.float32,
            ),
            "model.layers.0.self_attn.o_proj.weight": np.asarray(
                [
                    [0.2, 0.1, 0.3, -0.2],
                    [0.4, -0.3, 0.2, 0.5],
                    [-0.1, 0.6, 0.4, 0.2],
                    [0.5, 0.2, -0.3, 0.1],
                ],
                dtype=np.float32,
            ),
        }

    def _embedding(self, token_ids: list[int]) -> np.ndarray:
        return self.embeddings[np.asarray(token_ids)]

    def _linear(self, values: np.ndarray, name: str) -> np.ndarray:
        return values @ self.matrices[name].T

    @staticmethod
    def _weight(name: str) -> np.ndarray:
        if name.endswith(("q_norm.weight", "k_norm.weight")):
            return np.ones(2, dtype=np.float32)
        return np.ones(4, dtype=np.float32)

    @staticmethod
    def _feed_forward(values: np.ndarray, _layer: int) -> np.ndarray:
        return np.tanh(values) * np.float32(0.25)

    @staticmethod
    def _logits(values: np.ndarray) -> np.ndarray:
        projection = np.asarray(
            [
                [0.2, 0.3, -0.1, 0.5],
                [-0.4, 0.6, 0.2, 0.1],
                [0.7, -0.2, 0.4, 0.3],
            ],
            dtype=np.float32,
        )
        return values[-1:] @ projection.T


class Qwen3ChatPythonWorkerTests(unittest.TestCase):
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

    def test_incremental_kv_matches_full_causal_prefill(self) -> None:
        runner = _TinyRunner()
        full = Qwen3GenerationSession(runner).forward([0, 1])
        incremental_session = Qwen3GenerationSession(runner)
        incremental_session.forward([0])
        incremental = incremental_session.forward([1])
        np.testing.assert_allclose(incremental, full, rtol=1.0e-5, atol=1.0e-6)
        self.assertEqual(incremental_session.position, 2)
        self.assertEqual(incremental_session.key_cache[0].shape, (1, 2, 2))


if __name__ == "__main__":
    unittest.main()
