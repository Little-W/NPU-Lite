"""Persistent Qwen3 chat worker used by the C++ terminal frontend."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

try:
    from .run import (
        CModelInt8Linear,
        NumpyInt8Linear,
        Qwen3Config,
        Qwen3Runner,
        QwenCheckpoint,
        QwenInt8Error,
        apply_rope,
        chat_template_token_ids,
        resolve_model,
        rms_norm,
        softmax,
    )
except ImportError:
    from run import (  # type: ignore[no-redef]
        CModelInt8Linear,
        NumpyInt8Linear,
        Qwen3Config,
        Qwen3Runner,
        QwenCheckpoint,
        QwenInt8Error,
        apply_rope,
        chat_template_token_ids,
        resolve_model,
        rms_norm,
        softmax,
    )


MAX_FRAME_BYTES = 16 * 1024 * 1024


class ChatProtocolError(QwenInt8Error):
    """The terminal frontend sent an invalid framed request."""


def _read_exact(stream: BinaryIO, byte_count: int) -> bytes:
    chunks = []
    remaining = byte_count
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise ChatProtocolError("unexpected end of input in frame payload")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_frame(stream: BinaryIO) -> tuple[str, bytes] | None:
    """Read one ``TYPE byte_count`` frame with an exact UTF-8 payload."""

    header = stream.readline()
    if not header:
        return None
    if len(header) > 128 or not header.endswith(b"\n"):
        raise ChatProtocolError("invalid frame header")
    try:
        frame_type, encoded_length = header[:-1].decode("ascii").split(" ", 1)
        byte_count = int(encoded_length, 10)
    except (UnicodeDecodeError, ValueError) as error:
        raise ChatProtocolError("invalid frame header") from error
    if (
        not frame_type.isalpha()
        or not frame_type.isupper()
        or byte_count < 0
        or byte_count > MAX_FRAME_BYTES
    ):
        raise ChatProtocolError("invalid frame type or payload length")
    payload = _read_exact(stream, byte_count)
    if _read_exact(stream, 1) != b"\n":
        raise ChatProtocolError("frame payload has no trailing newline")
    return frame_type, payload


def write_frame(stream: BinaryIO, frame_type: str, payload: str = "") -> None:
    """Write and flush one protocol frame."""

    encoded = payload.encode("utf-8")
    if len(encoded) > MAX_FRAME_BYTES:
        raise ChatProtocolError("frame payload is too large")
    stream.write(f"{frame_type} {len(encoded)}\n".encode("ascii"))
    stream.write(encoded)
    stream.write(b"\n")
    stream.flush()


def generation_stop_tokens(model_dir: Path, tokenizer: Any) -> tuple[int, ...]:
    """Collect every EOS identifier declared by tokenizer and model config."""

    declared = tokenizer.eos_token_id
    values = list(declared) if isinstance(declared, (tuple, list)) else [declared]
    config_path = model_dir / "generation_config.json"
    try:
        document = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        document = {}
    except (OSError, json.JSONDecodeError) as error:
        raise QwenInt8Error(f"cannot read {config_path}: {error}") from error
    configured = document.get("eos_token_id", [])
    values.extend(configured if isinstance(configured, (tuple, list)) else [configured])
    result = {
        int(item)
        for item in values
        if isinstance(item, int) and not isinstance(item, bool) and item >= 0
    }
    if not result:
        raise QwenInt8Error("tokenizer and generation config define no EOS token")
    return tuple(sorted(result))


class Qwen3GenerationSession:
    """Run one prefill followed by incremental tokens with per-layer KV state."""

    def __init__(self, runner: Qwen3Runner) -> None:
        self.runner = runner
        self.key_cache: list[np.ndarray | None] = [
            None for _ in range(runner.config.num_hidden_layers)
        ]
        self.value_cache: list[np.ndarray | None] = [
            None for _ in range(runner.config.num_hidden_layers)
        ]
        self.position = 0

    def _attention(self, values: np.ndarray, layer: int) -> np.ndarray:
        runner = self.runner
        config = runner.config
        prefix = f"model.layers.{layer}.self_attn"
        query = runner._linear(values, f"{prefix}.q_proj.weight")
        key = runner._linear(values, f"{prefix}.k_proj.weight")
        value = runner._linear(values, f"{prefix}.v_proj.weight")
        token_count = values.shape[0]
        query = query.reshape(token_count, config.num_attention_heads, config.head_dim)
        key = key.reshape(token_count, config.num_key_value_heads, config.head_dim)
        value = value.reshape(token_count, config.num_key_value_heads, config.head_dim)
        query = np.transpose(query, (1, 0, 2))
        key = np.transpose(key, (1, 0, 2))
        value = np.transpose(value, (1, 0, 2))
        query = rms_norm(
            query,
            runner._weight(f"{prefix}.q_norm.weight"),
            config.rms_norm_eps,
        )
        key = rms_norm(
            key,
            runner._weight(f"{prefix}.k_norm.weight"),
            config.rms_norm_eps,
        )
        positions = np.arange(
            self.position, self.position + token_count, dtype=np.int32
        )
        query = apply_rope(query, positions, config.rope_theta)
        key = apply_rope(key, positions, config.rope_theta)

        previous_key = self.key_cache[layer]
        previous_value = self.value_cache[layer]
        if previous_key is not None and previous_value is not None:
            complete_key = np.concatenate((previous_key, key), axis=1)
            complete_value = np.concatenate((previous_value, value), axis=1)
        else:
            complete_key = key
            complete_value = value
        self.key_cache[layer] = complete_key
        self.value_cache[layer] = complete_value

        repeats = config.num_attention_heads // config.num_key_value_heads
        repeated_key = np.repeat(complete_key, repeats, axis=0)
        repeated_value = np.repeat(complete_value, repeats, axis=0)
        scores = query @ np.transpose(repeated_key, (0, 2, 1))
        scores *= 1.0 / math.sqrt(config.head_dim)
        key_positions = np.arange(complete_key.shape[1], dtype=np.int32)
        query_positions = positions[:, None]
        causal = key_positions[None, :] > query_positions
        scores = np.where(causal[None, :, :], -np.inf, scores)
        context = softmax(scores) @ repeated_value
        context = np.transpose(context, (1, 0, 2)).reshape(token_count, -1)
        return runner._linear(context, f"{prefix}.o_proj.weight")

    def forward(self, token_ids: Sequence[int]) -> np.ndarray:
        if not token_ids:
            raise QwenInt8Error("generation step requires at least one token")
        runner = self.runner
        values = runner._embedding(token_ids)
        token_count = len(token_ids)
        for layer in range(runner.config.num_hidden_layers):
            prefix = f"model.layers.{layer}"
            residual = values
            normalized = rms_norm(
                values,
                runner._weight(f"{prefix}.input_layernorm.weight"),
                runner.config.rms_norm_eps,
            )
            values = residual + self._attention(normalized, layer)
            residual = values
            normalized = rms_norm(
                values,
                runner._weight(f"{prefix}.post_attention_layernorm.weight"),
                runner.config.rms_norm_eps,
            )
            values = residual + runner._feed_forward(normalized, layer)
        values = rms_norm(
            values,
            runner._weight("model.norm.weight"),
            runner.config.rms_norm_eps,
        )
        self.position += token_count
        return runner._logits(values)


class ConversationEngine:
    """Maintain chat messages and generate deterministic assistant replies."""

    def __init__(
        self,
        tokenizer: Any,
        runner: Qwen3Runner,
        *,
        max_new_tokens: int,
        max_context_tokens: int,
        enable_thinking: bool,
        system_prompt: str | None,
        stop_tokens: Sequence[int] = (),
    ) -> None:
        self.tokenizer = tokenizer
        self.runner = runner
        self.max_new_tokens = max_new_tokens
        self.max_context_tokens = max_context_tokens
        self.enable_thinking = enable_thinking
        self.system_prompt = system_prompt
        self.stop_tokens = set(stop_tokens) | {
            int(item)
            for item in (
                tokenizer.eos_token_id
                if isinstance(tokenizer.eos_token_id, (tuple, list))
                else [tokenizer.eos_token_id]
            )
            if item is not None
        }
        self.reset()

    def reset(self) -> None:
        self.messages: list[dict[str, str]] = []
        if self.system_prompt:
            self.messages.append({"role": "system", "content": self.system_prompt})

    def _tokenize(self) -> list[int]:
        return chat_template_token_ids(
            self.tokenizer,
            self.messages,
            enable_thinking=self.enable_thinking,
        )

    def _trimmed_prompt(self) -> list[int]:
        while True:
            encoded = self._tokenize()
            if len(encoded) <= self.max_context_tokens:
                return encoded
            first_turn = (
                1 if self.messages and self.messages[0]["role"] == "system" else 0
            )
            completed_entries = len(self.messages) - first_turn - 1
            if completed_entries < 2:
                raise QwenInt8Error(
                    f"current prompt uses {len(encoded)} tokens, exceeding "
                    f"the {self.max_context_tokens}-token context limit"
                )
            del self.messages[first_turn : first_turn + 2]

    def ask(
        self,
        text: str,
        on_token: Callable[[str], None] | None = None,
    ) -> str:
        if not text.strip():
            raise QwenInt8Error("chat input must not be empty")
        self.messages.append({"role": "user", "content": text})
        try:
            prompt_ids = self._trimmed_prompt()
            session = Qwen3GenerationSession(self.runner)
            logits = session.forward(prompt_ids)
            generated: list[int] = []
            rendered = ""
            for token_index in range(self.max_new_tokens):
                token_id = int(np.argmax(logits))
                if token_id in self.stop_tokens:
                    break
                generated.append(token_id)
                rendered = self.tokenizer.decode(
                    generated,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                if on_token is not None:
                    on_token(rendered)
                if token_index + 1 < self.max_new_tokens:
                    logits = session.forward([token_id])
            self.messages.append({"role": "assistant", "content": rendered})
            return rendered
        except Exception:
            if self.messages and self.messages[-1]["role"] == "user":
                self.messages.pop()
            raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--backend", choices=("numpy", "cmodel"), default="numpy")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--max-context-tokens", type=int, default=64)
    parser.add_argument("--vocab-chunk", type=int, default=4096)
    parser.add_argument("--quant-group-size", type=int, default=32)
    parser.add_argument("--system-prompt")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--verify-matmul", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.max_new_tokens <= 128:
        parser.error("--max-new-tokens must be in 1..128")
    if not 1 <= args.max_context_tokens <= 4096:
        parser.error("--max-context-tokens must be in 1..4096")
    return args


def run_worker(args: argparse.Namespace) -> int:
    protocol_input = sys.stdin.buffer
    protocol_output = sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):
        model_dir = resolve_model(args.model, local_only=args.local_files_only)
        config = Qwen3Config.load(model_dir)
        try:
            from transformers import AutoTokenizer
        except ImportError as error:
            raise QwenInt8Error("transformers is required for terminal chat") from error
        tokenizer = AutoTokenizer.from_pretrained(
            model_dir,
            local_files_only=True,
        )
        checkpoint = QwenCheckpoint(model_dir)
        backend: Any
        if args.backend == "numpy":
            backend = NumpyInt8Linear(group_size=args.quant_group_size)
        else:
            backend = CModelInt8Linear(
                group_size=args.quant_group_size,
                verify=args.verify_matmul,
            )
        runner = Qwen3Runner(
            checkpoint,
            config,
            backend,
            vocab_chunk=args.vocab_chunk,
        )
        engine = ConversationEngine(
            tokenizer,
            runner,
            max_new_tokens=args.max_new_tokens,
            max_context_tokens=args.max_context_tokens,
            enable_thinking=args.enable_thinking,
            system_prompt=args.system_prompt,
            stop_tokens=generation_stop_tokens(model_dir, tokenizer),
        )

    ready = json.dumps(
        {
            "backend": args.backend,
            "max_context_tokens": args.max_context_tokens,
            "max_new_tokens": args.max_new_tokens,
            "model": "Qwen3-0.6B",
        },
        sort_keys=True,
    )
    write_frame(protocol_output, "READY", ready)
    try:
        while True:
            frame = read_frame(protocol_input)
            if frame is None:
                break
            frame_type, payload = frame
            if frame_type == "QUIT":
                write_frame(protocol_output, "BYE")
                break
            if frame_type == "CLEAR":
                engine.reset()
                write_frame(protocol_output, "CLEARED")
                continue
            if frame_type != "CHAT":
                write_frame(protocol_output, "ERROR", f"unknown request {frame_type}")
                continue
            try:
                text = payload.decode("utf-8")
                with contextlib.redirect_stdout(sys.stderr):
                    response = engine.ask(
                        text,
                        lambda current: write_frame(protocol_output, "TOKEN", current),
                    )
                write_frame(protocol_output, "DONE", response)
            # This process boundary must return backend and library failures to
            # the terminal instead of corrupting the framed stdout stream.
            except Exception as error:  # noqa: BLE001
                write_frame(protocol_output, "ERROR", str(error))
    finally:
        close = getattr(backend, "close", None)
        if close is not None:
            close()
        checkpoint.close()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run_worker(args)
    # Initialization can fail in optional tokenizer, TVM or CModel libraries.
    # Convert every ordinary exception into one protocol error frame.
    except Exception as error:  # noqa: BLE001
        try:
            write_frame(sys.stdout.buffer, "ERROR", str(error))
        except (BrokenPipeError, ChatProtocolError):
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
