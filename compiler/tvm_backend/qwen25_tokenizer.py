#!/usr/bin/env python3
"""Resolve Qwen2.5 tokenizer assets without fetching model weights.

Qwen2.5 runtime inputs are an AWQ checkpoint and a separately retained BPE
tokenizer.  A tokenizer repository is intentionally not a model resolver:
the allowed Hugging Face files exclude every tensor-bearing format so a stale
dense checkpoint cannot be restored as a side effect of packaging or chat
setup.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path


QWEN25_TOKENIZER_REPOSITORY = "Qwen/Qwen2.5-0.5B-Instruct"
TOKENIZER_ALLOW_PATTERNS = (
    "added_tokens.json",
    "chat_template.jinja",
    "generation_config.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
)
TOKENIZER_IGNORE_PATTERNS = (
    "*.bin",
    "*.gguf",
    "*.onnx",
    "*.pt",
    "*.pth",
    "*.safetensors",
)
_REQUIRED_TOKENIZER_FILES = (
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


class Qwen25TokenizerError(ValueError):
    """A tokenizer-only source is incomplete or unsafe."""


def _validate_tokenizer_directory(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_dir():
        raise Qwen25TokenizerError(f"tokenizer directory is missing: {resolved}")
    missing = [
        filename for filename in _REQUIRED_TOKENIZER_FILES
        if not (resolved / filename).is_file()
    ]
    if missing:
        raise Qwen25TokenizerError(
            "tokenizer-only directory is incomplete; missing " + ", ".join(missing)
        )
    forbidden = sorted(
        candidate
        for pattern in TOKENIZER_IGNORE_PATTERNS
        for candidate in resolved.rglob(pattern)
        if candidate.is_file()
    )
    if forbidden:
        rendered = ", ".join(str(candidate.relative_to(resolved)) for candidate in forbidden)
        raise Qwen25TokenizerError(
            "tokenizer-only directory contains prohibited model data: " + rendered
        )
    return resolved


def _require_official_tokenizer_repository(source: str) -> None:
    if source != QWEN25_TOKENIZER_REPOSITORY:
        raise Qwen25TokenizerError(
            "Qwen2.5 tokenizer download repository must be "
            f"{QWEN25_TOKENIZER_REPOSITORY!r}"
        )


def _snapshot_download(*, source: str, local_files_only: bool, local_dir: Path | None) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise Qwen25TokenizerError("huggingface_hub is required for tokenizer download") from error
    arguments: dict[str, object] = {
        "repo_id": source,
        "allow_patterns": TOKENIZER_ALLOW_PATTERNS,
        "ignore_patterns": TOKENIZER_IGNORE_PATTERNS,
        "local_files_only": local_files_only,
    }
    if local_dir is not None:
        arguments["local_dir"] = str(local_dir)
    try:
        return Path(snapshot_download(**arguments)).resolve()
    except Exception as error:
        raise Qwen25TokenizerError(
            f"cannot resolve tokenizer repository {source!r}: {error}"
        ) from error


def resolve_qwen25_tokenizer(
    source: str | Path,
    *,
    local_files_only: bool,
) -> Path:
    """Return local tokenizer assets without accepting a model download path."""

    raw = str(source)
    local = Path(raw).expanduser()
    if local.is_dir():
        return _validate_tokenizer_directory(local)
    _require_official_tokenizer_repository(raw)
    snapshot = _snapshot_download(
        source=raw,
        local_files_only=local_files_only,
        local_dir=None,
    )
    return _validate_tokenizer_directory(snapshot)


def download_qwen25_tokenizer(destination: str | Path) -> Path:
    """Fetch only tokenizer assets into ``destination``; weights are ignored."""

    target = Path(destination).expanduser()
    snapshot = _snapshot_download(
        source=QWEN25_TOKENIZER_REPOSITORY,
        local_files_only=False,
        local_dir=target,
    )
    if target.is_dir():
        return _validate_tokenizer_directory(target)
    return _validate_tokenizer_directory(snapshot)


def _parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download-to",
        type=Path,
        help="write tokenizer-only files to this directory",
    )
    parser.add_argument(
        "--source",
        default=QWEN25_TOKENIZER_REPOSITORY,
        help="local tokenizer directory or the official tokenizer repository",
    )
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    try:
        if arguments.download_to is not None:
            if arguments.source != QWEN25_TOKENIZER_REPOSITORY:
                raise Qwen25TokenizerError(
                    "--download-to only supports the official Qwen2.5 tokenizer repository"
                )
            resolved = download_qwen25_tokenizer(arguments.download_to)
        else:
            resolved = resolve_qwen25_tokenizer(
                arguments.source,
                local_files_only=arguments.local_files_only,
            )
    except Qwen25TokenizerError as error:
        print(f"qwen25_tokenizer: {error}")
        return 2
    print(f"QWEN25_TOKENIZER_PASS path={resolved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "QWEN25_TOKENIZER_REPOSITORY",
    "Qwen25TokenizerError",
    "TOKENIZER_ALLOW_PATTERNS",
    "TOKENIZER_IGNORE_PATTERNS",
    "download_qwen25_tokenizer",
    "resolve_qwen25_tokenizer",
]
