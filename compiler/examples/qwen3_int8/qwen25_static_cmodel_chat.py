#!/usr/bin/env python3
"""Interactive Qwen2.5 terminal backed by compiler-produced static CModel graphs."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Mapping, Sequence

from compiler.tvm_backend import qwen25_static_full_prompt


class Qwen25StaticCModelChatError(RuntimeError):
    """The static graph could not produce a complete bounded response."""


def _cache_key(
    conversation: str | Sequence[Mapping[str, str]], maximum_new_tokens: int
) -> str:
    payload = json.dumps(
        {"conversation": conversation, "maximum_new_tokens": maximum_new_tokens},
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
    stop_token_ids: set[int],
    verbose: bool,
) -> list[int]:
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    artifacts = manifest.get("artifacts", {})
    if not isinstance(artifacts, Mapping):
        raise Qwen25StaticCModelChatError("static CModel manifest has no artifacts")

    def artifact_path(name: str) -> Path:
        record = artifacts.get(name)
        if not isinstance(record, Mapping) or not isinstance(record.get("file"), str):
            raise Qwen25StaticCModelChatError(
                f"static CModel manifest has no {name} artifact"
            )
        return artifact / str(record["file"])

    command = [
        str(runner),
        str(artifact_path("commands")),
        str(artifact_path("embedding")),
        str(artifact_path("weights")),
        str(artifact_path("parameters_kv")),
        str(artifact_path("records")),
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
    visible = True
    print("Qwen> ", end="", flush=True)
    for raw_line in process.stdout:
        line = raw_line.rstrip("\n")
        token = _generated_token(line)
        if token is not None:
            if len(tokens) < maximum_new_tokens:
                tokens.append(token)
                if token in stop_token_ids:
                    visible = False
                elif visible:
                    text = tokenizer.decode([token], skip_special_tokens=True)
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


def _visible_response(
    tokenizer: object, tokens: Sequence[int], stop_token_ids: set[int]
) -> str:
    visible: list[int] = []
    for token in tokens:
        if token in stop_token_ids:
            break
        visible.append(int(token))
    return str(tokenizer.decode(visible, skip_special_tokens=True)).strip()


def _stop_token_ids(tokenizer: object) -> set[int]:
    result: set[int] = set()
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int) and eos >= 0:
        result.add(eos)
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        token = convert("<|im_end|>")
        if isinstance(token, int) and token >= 0:
            result.add(token)
    return result


def _run_turn(
    args: argparse.Namespace,
    tokenizer: object,
    messages: Sequence[Mapping[str, str]],
) -> str:
    prompt_tokens = qwen25_static_full_prompt._conversation_tokens(
        args.tokenizer, args.system_prompt, messages
    )
    required_positions = len(prompt_tokens) + args.max_new_tokens - 1
    if required_positions > args.max_context_tokens:
        raise Qwen25StaticCModelChatError(
            f"当前对话需要 {required_positions} 个位置，超过 "
            f"--max-context-tokens={args.max_context_tokens}；请使用 /clear 清空历史"
        )
    artifact = args.work_root / _cache_key(messages, args.max_new_tokens)
    qwen25_static_full_prompt.produce(
        args.checkpoint,
        args.tokenizer,
        args.composition,
        args.calibration,
        artifact,
        messages=messages,
        system_prompt=args.system_prompt,
        decode_positions=args.max_new_tokens - 1,
    )
    tokens = _run(
        args.runner,
        artifact,
        tokenizer,
        args.max_new_tokens,
        stop_token_ids=_stop_token_ids(tokenizer),
        verbose=args.verbose,
    )
    return _visible_response(tokenizer, tokens, _stop_token_ids(tokenizer))


def main(argv: Sequence[str] | None = None) -> int:
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--composition", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--prompt")
    parser.add_argument(
        "--system-prompt", default=qwen25_static_full_prompt.DEFAULT_SYSTEM_PROMPT
    )
    parser.add_argument("--max-new-tokens", type=int, default=2)
    parser.add_argument("--max-context-tokens", type=int, default=32)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    if args.prompt is not None and not args.prompt.strip():
        parser.error("--prompt must not be empty")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    if args.prompt is not None:
        _run_turn(
            args, tokenizer, [{"role": "user", "content": args.prompt}]
        )
        return 0

    print(
        "Qwen2.5-0.5B-Instruct 静态量化 CModel 对话终端已就绪。\n"
        "输入 /help 查看命令。"
    )
    messages: list[dict[str, str]] = []
    while True:
        try:
            prompt = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt:
            continue
        if prompt == "/exit":
            break
        if prompt == "/clear":
            messages.clear()
            print("对话历史已清除。")
            continue
        if prompt == "/help":
            print("/clear 清除聊天历史\n/exit 退出")
            continue
        candidate = [*messages, {"role": "user", "content": prompt}]
        try:
            response = _run_turn(args, tokenizer, candidate)
        except (Qwen25StaticCModelChatError,
                qwen25_static_full_prompt.Qwen25StaticFullPromptError) as error:
            print(f"Qwen2.5 CModel 错误: {error}")
            continue
        messages = [
            *candidate, {"role": "assistant", "content": response}
        ]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
