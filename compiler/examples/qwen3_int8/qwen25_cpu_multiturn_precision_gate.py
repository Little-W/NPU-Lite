#!/usr/bin/env python3
"""Run a deterministic three-turn Qwen2.5 CPU precision gate.

The prompts exercise one fact across the persistent KV cache.  The gate is
shared by the AWQ floating oracle and the compiler/NPU quantized CPU oracle so
the latter cannot be accepted from a first-token or single-turn result alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Sequence


FORMAT = "transformer_npu.qwen25_cpu_multiturn_precision.v1"
PROMPTS = (
    "请记住数字314159，并只回答“已记住”。",
    "刚才的数字是什么？只回答数字。",
    "请把名称Qwen和第二轮回答的数字原样写在同一句，格式为“Qwen 数字”。",
)
_TRACE = re.compile(r"^QWEN_CHAT_TOKEN_TRACE index=([0-9]+) token_id=([0-9]+)$", re.MULTILINE)


class PrecisionGateError(RuntimeError):
    """The reference process or one semantic check failed."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split_turns(stderr: str) -> list[list[int]]:
    turns: list[list[int]] = []
    expected_index = 0
    for raw_index, raw_token in _TRACE.findall(stderr):
        index = int(raw_index)
        token = int(raw_token)
        if index == 0:
            turns.append([])
            expected_index = 0
        if not turns or index != expected_index:
            raise PrecisionGateError(
                f"token trace is discontinuous: expected index {expected_index}, got {index}"
            )
        turns[-1].append(token)
        expected_index += 1
    if len(turns) != len(PROMPTS):
        raise PrecisionGateError(
            f"expected {len(PROMPTS)} traced turns, observed {len(turns)}"
        )
    return turns


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chat", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument(
        "--reference-kind", choices=("float", "quantized"), required=True
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timeout-seconds", type=float, default=600.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    for label, path in (("chat", args.chat), ("package", args.package)):
        if not path.is_file():
            raise PrecisionGateError(f"{label} is missing: {path}")
    if not args.tokenizer.is_dir():
        raise PrecisionGateError(f"tokenizer is missing: {args.tokenizer}")

    require = (
        "--require-awq-float-reference"
        if args.reference_kind == "float"
        else "--require-awq"
    )
    command = [
        str(args.chat),
        "--package", str(args.package),
        "--backend", "cpu",
        "--model-label", f"Qwen2.5-{args.reference_kind}-precision-gate",
        require,
        "--do-sample",
        "--temperature", "0.7",
        "--top-p", "0.8",
        "--top-k", "20",
        "--repetition-penalty", "1.1",
        "--seed", "42",
        "--max-new-tokens", "32",
        "--max-context-tokens", "1024",
    ]
    environment = dict(os.environ)
    environment["QWEN_CHAT_TOKEN_TRACE"] = "1"
    start = time.monotonic()
    completed = subprocess.run(
        command,
        input="\n".join((*PROMPTS, "/exit", "")),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=environment,
        timeout=args.timeout_seconds,
        check=False,
    )
    wall_seconds = time.monotonic() - start
    if completed.returncode != 0:
        raise PrecisionGateError(
            f"CPU reference exited with {completed.returncode}:\n{completed.stderr[-4000:]}"
        )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    traced = _split_turns(completed.stderr)
    terminal_ids = {151643, 151645}
    terminated = [bool(tokens) and tokens[-1] in terminal_ids for tokens in traced]
    decoded = [
        tokenizer.decode(tokens, skip_special_tokens=True).strip()
        for tokens in traced
    ]
    checks = {
        "turn1_acknowledges_memory": "已记住" in decoded[0],
        "turn2_recalls_exact_fact": "314159" in decoded[1],
        "turn3_preserves_name_and_fact": (
            "qwen" in decoded[2].lower() and "314159" in decoded[2]
        ),
        "all_turns_stop": all(terminated),
    }
    report = {
        "format": FORMAT,
        "reference_kind": args.reference_kind,
        "package": str(args.package.resolve()),
        "package_sha256": _sha256(args.package),
        "sampling": {
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "repetition_penalty": 1.1,
            "seed": 42,
        },
        "wall_seconds": wall_seconds,
        "checks": checks,
        "passed": all(checks.values()),
        "turns": [
            {
                "prompt": prompt,
                "decoded_text": text,
                "generated_token_ids": tokens,
                "terminated": stop,
            }
            for prompt, text, tokens, stop in zip(
                PROMPTS, decoded, traced, terminated, strict=True
            )
        ],
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=args.output.parent, delete=False
        ) as stream:
            stream.write(rendered)
            temporary = Path(stream.name)
        temporary.replace(args.output)
    print(rendered, end="")
    if not report["passed"]:
        failed = ", ".join(name for name, passed in checks.items() if not passed)
        raise PrecisionGateError(f"multi-turn precision checks failed: {failed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
