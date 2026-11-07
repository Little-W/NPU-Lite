#!/usr/bin/env python3
"""Require identical real CPU/CModel checkpoints, logits and sampled tokens.

Both backends execute independent Matrix implementations. No forced tokens,
prefix KV or truncated prompt are allowed. Compare every FP32 checkpoint
hash, not only the rendered first token. Run before long chat acceptance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def conversation_input(prompt: str, source: Path | None) -> tuple[str, int]:
    """Keep real persistent turns; reject controls that reset or hide history."""
    if source is None:
        if not prompt.strip() or "\n" in prompt or "\r" in prompt or prompt.startswith("/"):
            raise ValueError("prompt must be one nonempty user turn")
        return prompt + "\n/exit\n", 1
    if source.stat().st_size > 1024 * 1024:
        raise ValueError("conversation input exceeds 1 MiB")
    turns = []
    exited = False
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if exited:
            raise ValueError("conversation has input after /exit")
        if line == "/exit":
            exited = True
        elif line.startswith("/"):
            raise ValueError("persistent parity forbids chat control commands")
        else:
            turns.append(line)
    if not turns:
        raise ValueError("conversation must contain at least one user turn")
    return "\n".join(turns) + "\n/exit\n", len(turns)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chat", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--prompt", default="你好")
    inputs.add_argument("--conversation-file", type=Path)
    parser.add_argument("--max-context-tokens", type=int, default=32768)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    if not args.chat.is_file() or not args.package.is_file():
        parser.error("chat executable and package must exist")
    if args.max_new_tokens < 1 or args.threads < 1:
        parser.error("token and thread counts must be positive")
    if not 1 <= args.max_context_tokens <= 32768:
        parser.error("context capacity must be in 1..32768")
    try:
        conversation, turn_count = conversation_input(args.prompt, args.conversation_file)
    except (OSError, UnicodeError, ValueError) as error:
        parser.error(str(error))
    environment = dict(os.environ, OMP_NUM_THREADS=str(args.threads),
                       OMP_DYNAMIC="FALSE", QWEN_CPU_DIAGNOSTIC_HASH="1",
                       QWEN_CHAT_TOKEN_METRIC="1", QWEN_CHAT_LOGITS_TOPK="32")
    for key in ("QWEN_CHAT_TEACHER_FORCE_IDS", "QWEN_NPU_QUANT_PROMPT_PREFIX_TOKENS", "QWEN_ALLOW_LEGACY_NUMERICS"):
        if environment.get(key):
            parser.error(f"unset {key}; parity must use real prompt and sampling")
    for key in tuple(environment):
        if key.endswith("_DUMP") or key == "QWEN_CPU_DIAGNOSTIC_DIR":
            environment.pop(key)
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    input_path = directory / "prompt.input.txt"
    input_path.write_text(conversation, encoding="utf-8")
    processes = {}
    commands = {}
    start = time.monotonic()
    for backend in ("cpu", "cmodel"):
        command = [str(args.chat.resolve()), "--package", str(args.package.resolve()),
                   "--backend", backend, "--model-label", "Qwen2.5-0.5B-Instruct",
                   "--require-awq", "--max-context-tokens", str(args.max_context_tokens),
                   "--max-new-tokens", str(args.max_new_tokens),
                   "--do-sample", "--temperature", "0.7", "--top-p", "0.8",
                   "--top-k", "20", "--repetition-penalty", "1.1", "--seed", "42"]
        commands[backend] = command
        with input_path.open("rb") as source, \
                (directory / f"{backend}.stdout").open("wb") as output, \
                (directory / f"{backend}.stderr").open("wb") as error:
            processes[backend] = subprocess.Popen(
                command, stdin=source, stdout=output, stderr=error, env=environment)
    exits = {name: process.wait() for name, process in processes.items()}
    logs = {name: (directory / f"{name}.stderr").read_text(errors="replace").splitlines()
            for name in processes}
    comparisons = {}
    for prefix in ("QWEN_CPU_DIAGNOSTIC_HASH ", "QWEN_CHAT_LOGITS_TOPK ",
                   "QWEN_CHAT_TOKEN_METRIC "):
        records = {}
        for name, lines in logs.items():
            records[name] = [line.split(" wall_seconds=", 1)[0] for line in lines
                             if line.startswith(prefix)]
        left, right = records["cpu"], records["cmodel"]
        mismatch = [(i, a, b) for i, (a, b) in enumerate(zip(left, right)) if a != b]
        comparisons[prefix.strip()] = dict(
            cpu_records=len(left), cmodel_records=len(right),
            exact=bool(left) and left == right, first_mismatches=mismatch[:8])
    passed = all(code == 0 for code in exits.values()) and all(
        item["exact"] for item in comparisons.values())
    hardware_blocks = all("RTL Complex descriptor numerics" in
        (directory / f"{name}.stdout").read_text(errors="replace") for name in processes)
    passed = passed and hardware_blocks
    report = dict(format="transformer_npu.qwen25_backend_parity.v1", passed=passed,
                  numerical_consistency_passed=passed,
                  semantic_acceptance="not_evaluated",
                  input=str(input_path), input_sha256=sha256(input_path),
                  requested_turns=turn_count,
                  maximum_context_tokens=args.max_context_tokens,
                  maximum_new_tokens_per_turn=args.max_new_tokens,
                  shared_hardware_complex_reference=hardware_blocks,
                  rtl_execution_in_this_check=False,
                  package=str(args.package.resolve()), package_sha256=sha256(args.package),
                  executable_sha256=sha256(args.chat), commands=commands,
                  exit_codes=exits, host_wall_seconds=time.monotonic() - start,
                  comparisons=comparisons)
    library = args.chat.resolve().parent / "libqwen25_cmodel.so"
    if library.is_file():
        report["cmodel_library_sha256"] = sha256(library)
    (directory / "parity.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(passed=passed, comparisons=comparisons), ensure_ascii=False), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
