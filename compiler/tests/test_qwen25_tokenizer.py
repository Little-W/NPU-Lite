from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from compiler.tvm_backend.qwen25_tokenizer import (
    QWEN25_TOKENIZER_REPOSITORY,
    Qwen25TokenizerError,
    TOKENIZER_ALLOW_PATTERNS,
    TOKENIZER_IGNORE_PATTERNS,
    download_qwen25_tokenizer,
    resolve_qwen25_tokenizer,
)


class Qwen25TokenizerTests(unittest.TestCase):
    @staticmethod
    def _write_tokenizer(directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for filename in (
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ):
            (directory / filename).write_text("{}", encoding="utf-8")

    def test_local_tokenizer_only_directory_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "tokenizer"
            self._write_tokenizer(directory)
            self.assertEqual(
                resolve_qwen25_tokenizer(directory, local_files_only=True),
                directory.resolve(),
            )

    def test_incomplete_or_non_official_source_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "tokenizer"
            directory.mkdir()
            with self.assertRaisesRegex(Qwen25TokenizerError, "incomplete"):
                resolve_qwen25_tokenizer(directory, local_files_only=True)
        with self.assertRaisesRegex(Qwen25TokenizerError, "must be"):
            resolve_qwen25_tokenizer("other/qwen-tokenizer", local_files_only=True)

    def test_local_dense_checkpoint_cannot_be_used_as_a_tokenizer(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "tokenizer"
            self._write_tokenizer(directory)
            (directory / "model.safetensors").write_bytes(b"not a tokenizer")
            with self.assertRaisesRegex(Qwen25TokenizerError, "prohibited model data"):
                resolve_qwen25_tokenizer(directory, local_files_only=True)

    def test_remote_resolver_and_download_exclude_model_weights(self) -> None:
        calls: list[dict[str, object]] = []
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = root / "cache"
            target = root / "tokenizer-only"

            def snapshot_download(**kwargs: object) -> str:
                calls.append(dict(kwargs))
                path = Path(str(kwargs.get("local_dir", cache)))
                self._write_tokenizer(path)
                return str(path)

            fake_hub = SimpleNamespace(snapshot_download=snapshot_download)
            with patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
                self.assertEqual(
                    resolve_qwen25_tokenizer(
                        QWEN25_TOKENIZER_REPOSITORY, local_files_only=False
                    ),
                    cache.resolve(),
                )
                self.assertEqual(download_qwen25_tokenizer(target), target.resolve())

        self.assertEqual(len(calls), 2)
        for arguments in calls:
            self.assertEqual(arguments["repo_id"], QWEN25_TOKENIZER_REPOSITORY)
            self.assertEqual(arguments["allow_patterns"], TOKENIZER_ALLOW_PATTERNS)
            self.assertEqual(arguments["ignore_patterns"], TOKENIZER_IGNORE_PATTERNS)
            self.assertNotIn("model.safetensors", arguments["allow_patterns"])
            self.assertIn("*.safetensors", arguments["ignore_patterns"])
            self.assertFalse(arguments["local_files_only"])
        self.assertNotIn("local_dir", calls[0])
        self.assertEqual(calls[1]["local_dir"], str(target))


if __name__ == "__main__":
    unittest.main()
