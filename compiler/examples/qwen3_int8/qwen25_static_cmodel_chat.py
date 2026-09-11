#!/usr/bin/env python3
"""Run one Qwen2.5 prompt through the compiler-produced static CModel graph."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from transformers import AutoTokenizer

from compiler.tvm_backend import qwen25_static_full_prompt


class Qwen25StaticCModelChatError(RuntimeError):
    """The static graph could not produce a complete bounded response."""


def _cache_key(prompt: str, maximum_new_tokens: int) -> str:
    payload = json.dumps(
        {"prompt": prompt, "maximum_new_tokens": maximum_new_tokens},
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _generated_token(line: str) -> int | None:
    prefix = "QWEN25_CMODEL_GENERATED_TOKEN "
    if not line.startswith(prefix):
        return None
    fields = dict(
        item.split("=", 1) for item in line[len(prefix) :].split() if "=" in item
    )
    try:
        token = int(fields["token"])
    except (KeyError, ValueError) as error:
        raise Qwen25StaticCModelChatError(
            "CModel emitted a malformed generated-token record"
        ) from error
    if not 0 <= token < qwen25_static_full_prompt.full_token.vertical.QWEN25_VOCAB:
        raise Qwen25StaticCModelChatError("CModel emitted a token outside the vocabulary")
    return token


def _run(
    runner: Path,
    artifact: Path,
    tokenizer: object,
    maximum_new_tokens: int,
    *,
    verbose: bool,
) -> list[int]:
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    command = [
        str(runner),
        str(artifact / "full-prompt.cmd128.bin"),
        str(artifact / "full-prompt.embedding.i8.bin"),
        str(artifact / "weight-window-repack/shared_weight_constants.bin"),
        str(artifact / "full-prompt.parameters-kv.bin"),
        str(artifact / "full-prompt.records.bin"),
        str(manifest["kv_ring_file_offset"]),
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    tokens: list[int] = []
    saw_pass = False
    print("Qwen> ", end="", flush=True)
    for raw_line in process.stdout:
        line = raw_line.rstrip("\n")
        token = _generated_token(line)
        if token is not None:
            if len(tokens) < maximum_new_tokens:
                tokens.append(token)
                text = tokenizer.decode([token], skip_special_tokens=False)
                print(text, end="", flush=True)
            continue
        if line.startswith("QWEN25_STATIC_PROMPT_CMODEL_PASS "):
            saw_pass = True
        elif verbose and line:
            print(f"\n[{line}]", flush=True)
    return_code = process.wait()
    print(flush=True)
    if return_code != 0:
        raise Qwen25StaticCModelChatError(
            f"static CModel runner exited with status {return_code}"
        )
    if not saw_pass or len(tokens) != maximum_new_tokens:
        raise Qwen25StaticCModelChatError(
            f"static CModel produced {len(tokens)} of {maximum_new_tokens} requested tokens"
        )
    return tokens


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--composition", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--prompt", default="你好")
    parser.add_argument("--max-new-tokens", type=int, default=2)
    parser.add_argument("--max-context-tokens", type=int, default=32)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    if not args.prompt.strip():
        parser.error("--prompt must not be empty")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    prompt_tokens = qwen25_static_full_prompt._prompt_tokens(
        args.tokenizer,
        qwen25_static_full_prompt.DEFAULT_SYSTEM_PROMPT,
        args.prompt,
    )
    required_positions = len(prompt_tokens) + args.max_new_tokens - 1
    if required_positions > args.max_context_tokens:
        parser.error(
            f"prompt plus response needs {required_positions} positions, exceeding "
            f"--max-context-tokens={args.max_context_tokens}"
        )
    artifact = args.work_root / _cache_key(args.prompt, args.max_new_tokens)
    qwen25_static_full_prompt.produce(
        args.checkpoint,
        args.tokenizer,
        args.composition,
        args.calibration,
        artifact,
        prompt=args.prompt,
        decode_positions=args.max_new_tokens - 1,
    )
    print(
        "Qwen2.5-0.5B-Instruct 静态量化 CModel 对话已启动"
        f"（prompt_tokens={len(prompt_tokens)}，max_new_tokens={args.max_new_tokens}）。"
    )
    _run(
        args.runner,
        artifact,
        tokenizer,
        args.max_new_tokens,
        verbose=args.verbose,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
