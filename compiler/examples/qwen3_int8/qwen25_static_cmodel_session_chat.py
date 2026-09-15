#!/usr/bin/env python3
"""Resident-process Qwen2.5 CModel chat frontend.

This frontend never regenerates a prompt artifact between turns.  It keeps one
``qwen25_static_prompt_cmodel_runner --session`` child alive and sends scalar
token requests through its stdin.  The child retains the NPU model, absolute
position, DDR-backed KV ring and L1 state; Python only tokenizes ChatML input
and renders returned IDs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from compiler.examples.qwen3_int8.run import chat_template_token_ids
from compiler.tvm_backend.qwen25_static_full_prompt import DEFAULT_SYSTEM_PROMPT


STEP_PREFIX = "QWEN25_CMODEL_SESSION_STEP "
READY_PREFIX = "QWEN25_CMODEL_SESSION_READY "


class Qwen25CModelSessionError(RuntimeError):
    """The resident CModel process or its token history is invalid."""


@dataclass(frozen=True)
class SessionStep:
    position: int
    source: str
    input_token: int
    output_token: int
    cycles: int


def _fields(line: str, prefix: str) -> dict[str, str]:
    if not line.startswith(prefix):
        raise Qwen25CModelSessionError(f"unexpected CModel record: {line}")
    return {
        key: value
        for item in line[len(prefix) :].split()
        if "=" in item
        for key, value in (item.split("=", 1),)
    }


def _parse_step(line: str) -> SessionStep:
    fields = _fields(line, STEP_PREFIX)
    try:
        step = SessionStep(
            position=int(fields["position"]),
            source=fields["source"],
            input_token=int(fields["input"]),
            output_token=int(fields["output"]),
            cycles=int(fields["cycles"]),
        )
    except (KeyError, ValueError) as error:
        raise Qwen25CModelSessionError("malformed CModel session step") from error
    if step.position < 0 or step.input_token < 0 or step.output_token < 0:
        raise Qwen25CModelSessionError("negative CModel session field")
    if step.source not in {"host", "feedback"}:
        raise Qwen25CModelSessionError("unknown CModel session source")
    return step


class ResidentCModelSession:
    """One pipe-connected CModel process with monotonic input history."""

    def __init__(self, runner: Path, artifact: Path, *, verbose: bool) -> None:
        manifest_path = artifact / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise Qwen25CModelSessionError(
                f"cannot read CModel session manifest: {manifest_path}"
            ) from error
        try:
            self.capacity = int(manifest["position_count"])
            kv_offset = int(manifest["kv_ring_file_offset"])
            artifacts = manifest["artifacts"]
        except (KeyError, TypeError, ValueError) as error:
            raise Qwen25CModelSessionError("invalid CModel session manifest") from error
        if self.capacity <= 0 or kv_offset < 0:
            raise Qwen25CModelSessionError("invalid session position capacity")

        def artifact_path(name: str) -> Path:
            try:
                record = artifacts[name]
                filename = record["file"]
            except (KeyError, TypeError) as error:
                raise Qwen25CModelSessionError(
                    f"CModel session manifest has no {name} artifact"
                ) from error
            if not isinstance(filename, str):
                raise Qwen25CModelSessionError(
                    f"CModel session {name} artifact path is invalid"
                )
            return artifact / filename

        command = [
            str(runner),
            str(artifact_path("commands")),
            str(artifact_path("embedding")),
            str(artifact_path("weights")),
            str(artifact_path("parameters_kv")),
            str(artifact_path("records")),
            str(kv_offset),
            "--session",
        ]
        self._verbose = verbose
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        if self._process.stdin is None or self._process.stdout is None:
            self.close()
            raise Qwen25CModelSessionError("cannot create CModel session pipes")
        ready = self._process.stdout.readline().rstrip("\n")
        fields = _fields(ready, READY_PREFIX)
        if int(fields.get("positions", "0")) != self.capacity:
            self.close()
            raise Qwen25CModelSessionError("CModel session capacity mismatch")
        self.input_history: list[int] = []
        self.pending_output: int | None = None

    def _request(self, request: str, source: str, input_token: int | None) -> SessionStep:
        if self._process.stdin is None or self._process.stdout is None:
            raise Qwen25CModelSessionError("CModel session is closed")
        self._process.stdin.write(request + "\n")
        self._process.stdin.flush()
        while True:
            line = self._process.stdout.readline()
            if not line:
                raise Qwen25CModelSessionError(
                    f"CModel session ended while processing {request!r}"
                )
            line = line.rstrip("\n")
            if line.startswith(STEP_PREFIX):
                step = _parse_step(line)
                if step.source != source or (input_token is not None and
                                              step.input_token != input_token):
                    raise Qwen25CModelSessionError("CModel session request/response mismatch")
                if step.position != len(self.input_history):
                    raise Qwen25CModelSessionError("CModel absolute position regressed")
                if step.output_token >= 151936:
                    raise Qwen25CModelSessionError("CModel output lies outside Qwen vocabulary")
                self.input_history.append(step.input_token)
                self.pending_output = step.output_token
                return step
            if self._verbose and line:
                print(f"[CModel] {line}", file=sys.stderr, flush=True)

    def host_token(self, token: int) -> SessionStep:
        if not 0 <= token < 151936:
            raise Qwen25CModelSessionError("host token lies outside Qwen vocabulary")
        return self._request(f"HOST_TOKEN {token}", "host", token)

    def feedback_token(self) -> SessionStep:
        if self.pending_output is None:
            raise Qwen25CModelSessionError("feedback requested before an output token")
        return self._request("FEEDBACK_TOKEN", "feedback", self.pending_output)

    def close(self) -> None:
        process = getattr(self, "_process", None)
        if process is None or process.poll() is not None:
            return
        if process.stdin is not None:
            try:
                process.stdin.write("QUIT\n")
                process.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=10)


def _conversation_token_ids(tokenizer: object, system_prompt: str,
                            messages: Sequence[Mapping[str, str]]) -> list[int]:
    normalized: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    normalized.extend({"role": str(item["role"]), "content": str(item["content"])}
                      for item in messages)
    return chat_template_token_ids(tokenizer, normalized, enable_thinking=False)


def _stop_token_ids(tokenizer: object) -> set[int]:
    result: set[int] = set()
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int) and eos >= 0:
        result.add(eos)
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        value = convert("<|im_end|>")
        if isinstance(value, int) and value >= 0:
            result.add(value)
    return result


def _run_turn(session: ResidentCModelSession, tokenizer: object,
              system_prompt: str, messages: Sequence[Mapping[str, str]],
              maximum_new_tokens: int, stop_tokens: set[int]) -> tuple[str, list[int]]:
    prompt = _conversation_token_ids(tokenizer, system_prompt, messages)
    prefix = session.input_history
    if prompt[: len(prefix)] != prefix:
        raise Qwen25CModelSessionError(
            "ChatML token history is not append-only; use /clear to start a new session"
        )
    suffix = prompt[len(prefix) :]
    if not suffix:
        raise Qwen25CModelSessionError("new turn has no host token suffix")
    if len(prompt) + maximum_new_tokens - 1 > session.capacity:
        raise Qwen25CModelSessionError(
            f"session needs {len(prompt) + maximum_new_tokens - 1} positions, "
            f"artifact provides {session.capacity}"
        )
    step: SessionStep | None = None
    for token in suffix:
        step = session.host_token(token)
    assert step is not None
    generated = [step.output_token]
    print("Qwen> " + str(tokenizer.decode(generated, skip_special_tokens=True)),
          end="", flush=True)
    while len(generated) < maximum_new_tokens and generated[-1] not in stop_tokens:
        step = session.feedback_token()
        generated.append(step.output_token)
        print(str(tokenizer.decode([step.output_token], skip_special_tokens=True)),
              end="", flush=True)
    print(flush=True)
    visible = [token for token in generated if token not in stop_tokens]
    return str(tokenizer.decode(visible, skip_special_tokens=True)).strip(), generated


def _messages_from_turn_file(path: Path) -> list[str]:
    document = json.loads(path.read_text(encoding="utf-8"))
    turns = document.get("turns") if isinstance(document, Mapping) else None
    if not isinstance(turns, list):
        raise Qwen25CModelSessionError("turn file must contain a turns list")
    prompts = [item.get("prompt") for item in turns if isinstance(item, Mapping)]
    if len(prompts) != 3 or any(not isinstance(prompt, str) or not prompt.strip()
                                for prompt in prompts):
        raise Qwen25CModelSessionError("turn file must contain exactly three prompts")
    return [str(prompt) for prompt in prompts]


def main(argv: Sequence[str] | None = None) -> int:
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prompt")
    parser.add_argument("--three-turn-file", type=Path)
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=1)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.prompt is not None and args.three_turn_file is not None:
        parser.error("--prompt and --three-turn-file are mutually exclusive")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    session = ResidentCModelSession(args.runner, args.artifact, verbose=args.verbose)
    messages: list[dict[str, str]] = []
    try:
        prompts = (_messages_from_turn_file(args.three_turn_file)
                   if args.three_turn_file is not None else [])
        if args.prompt is not None:
            prompts = [args.prompt]
        if prompts:
            for prompt in prompts:
                messages.append({"role": "user", "content": prompt})
                response, _tokens = _run_turn(
                    session, tokenizer, args.system_prompt, messages,
                    args.max_new_tokens, _stop_token_ids(tokenizer)
                )
                messages.append({"role": "assistant", "content": response})
            return 0
        print("Qwen2.5 常驻 CModel 对话终端已就绪。输入 /help 查看命令。")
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
            if prompt == "/help":
                print("/exit 退出；/clear 需要重新启动以清空 NPU KV 会话")
                continue
            if prompt == "/clear":
                raise Qwen25CModelSessionError("resident session cannot clear KV; restart it")
            messages.append({"role": "user", "content": prompt})
            response, _tokens = _run_turn(
                session, tokenizer, args.system_prompt, messages,
                args.max_new_tokens, _stop_token_ids(tokenizer)
            )
            messages.append({"role": "assistant", "content": response})
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Qwen25CModelSessionError as error:
        print(f"Qwen2.5 CModel session error: {error}", file=sys.stderr)
        raise SystemExit(1)
