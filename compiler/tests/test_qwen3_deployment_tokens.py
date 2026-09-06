from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler" / "traditional"))

from compiler.examples.qwen3_int8.export_deployment import (
    QwenInt8Error,
    deployment_generation_token_ids,
)


class Qwen3DeploymentTokenTests(unittest.TestCase):
    def test_im_end_is_always_the_primary_generation_stop(self) -> None:
        vocab = [b"plain", b"<|im_start|>", b"<|im_end|>", b"<|endoftext|>"]
        stop_ids, im_start, im_end = deployment_generation_token_ids(
            vocab, {1, 2, 3}, [3]
        )
        self.assertEqual(stop_ids, (2, 3))
        self.assertEqual(im_start, 1)
        self.assertEqual(im_end, 2)

    def test_chat_boundaries_must_be_unique_special_tokens(self) -> None:
        vocab = [b"<|im_start|>", b"<|im_end|>"]
        with self.assertRaisesRegex(QwenInt8Error, "special <\\|im_end\\|>"):
            deployment_generation_token_ids(vocab, {0}, [1])

    def test_generation_stop_must_be_inside_vocabulary(self) -> None:
        vocab = [b"<|im_start|>", b"<|im_end|>"]
        with self.assertRaisesRegex(QwenInt8Error, "outside model vocabulary"):
            deployment_generation_token_ids(vocab, {0, 1}, [9])


if __name__ == "__main__":
    unittest.main()
