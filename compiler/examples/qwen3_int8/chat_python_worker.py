"""Persistent Qwen3 chat worker used by the C++ terminal frontend."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

try:
    from .run import (
        QwenInt8Error,
        chat_template_token_ids,
        resolve_model,
    )
except ImportError:
    from run import (  # type: ignore[no-redef]
        QwenInt8Error,
        chat_template_token_ids,
        resolve_model,
    )


MAX_FRAME_BYTES = 16 * 1024 * 1024
MAX_TEACHER_FORCE_TOKENS = 4096


def requested_logit_topk() -> int:
    """Return the optional bounded top-k diagnostic width."""

    setting = os.environ.get("QWEN_CHAT_LOGITS_TOPK")
    if setting is None or setting == "" or setting == "0":
        return 0
    try:
        value = int(setting, 10)
    except ValueError as error:
        raise QwenInt8Error(
            "QWEN_CHAT_LOGITS_TOPK must be an integer in 1..32"
        ) from error
    if not 1 <= value <= 32:
        raise QwenInt8Error("QWEN_CHAT_LOGITS_TOPK must be an integer in 1..32")
    return value


def requested_teacher_force_ids() -> tuple[int, ...]:
    """Return an optional fixed token path for cross-backend logit probes."""

    setting = os.environ.get("QWEN_CHAT_TEACHER_FORCE_IDS")
    if setting is None or setting == "":
        return ()
    fields = setting.split(",")
    if not 1 <= len(fields) <= MAX_TEACHER_FORCE_TOKENS:
        raise QwenInt8Error(
            "QWEN_CHAT_TEACHER_FORCE_IDS must contain 1..4096 token IDs"
        )
    result: list[int] = []
    for field in fields:
        if not field.isascii() or not field.isdecimal():
            raise QwenInt8Error(
                "QWEN_CHAT_TEACHER_FORCE_IDS must be comma-separated unsigned integers"
            )
        value = int(field, 10)
        if value > 0xFFFFFFFF:
            raise QwenInt8Error("teacher-forced token ID exceeds uint32")
        result.append(value)
    return tuple(result)


def trace_logit_topk(torch_module: Any, logits: Any, index: int, position: int) -> None:
    """Write top-k token IDs and logits without changing generation."""

    count = min(requested_logit_topk(), int(logits.shape[-1]))
    if count == 0:
        return
    values, tokens = torch_module.topk(logits, k=count, dim=-1)
    values_list = values[0].detach().to(dtype=torch_module.float32).cpu().tolist()
    token_list = tokens[0].detach().cpu().tolist()
    fields = [
        "QWEN_PYTHON_LOGITS_TOPK",
        f"index={index}",
        f"position={position}",
        f"count={count}",
    ]
    for rank, (token, value) in enumerate(zip(token_list, values_list)):
        fields.extend(
            (f"rank{rank}_id={int(token)}", f"rank{rank}_logit={value:.9g}")
        )
    print(" ".join(fields), file=sys.stderr, flush=True)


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


class CudaConversationEngine:
    """Maintain chat messages and run greedy generation on a resident CUDA model."""

    def __init__(
        self,
        tokenizer: Any,
        model: Any,
        torch_module: Any,
        device: Any,
        *,
        max_new_tokens: int,
        max_context_tokens: int,
        enable_thinking: bool,
        system_prompt: str | None,
        stop_tokens: Sequence[int] = (),
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        repetition_penalty_window: int = 64,
        seed: int = 42,
    ) -> None:
        self.tokenizer = tokenizer
        self.model = model
        self.torch = torch_module
        self.device = device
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
        self.do_sample = do_sample
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.repetition_penalty_window = repetition_penalty_window
        self.special_tokens: set[int] = set(self.stop_tokens)
        for attr in ("all_special_ids",):
            raw_ids = getattr(tokenizer, attr, None)
            if isinstance(raw_ids, (list, tuple, set, frozenset)):
                for item in raw_ids:
                    if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
                        self.special_tokens.add(int(item))
        for attr in ("bos_token_id", "pad_token_id", "unk_token_id"):
            val = getattr(tokenizer, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                self.special_tokens.add(int(val))
        convert_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
        if callable(convert_fn):
            for tok_str in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"):
                try:
                    tid = convert_fn(tok_str)
                except Exception:  # noqa: BLE001
                    tid = None
                if isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0:
                    self.special_tokens.add(int(tid))
        self.seed = seed
        self.random = random.Random(seed)
        self.teacher_force_ids = requested_teacher_force_ids()
        self.reset()

    def reset(self) -> None:
        self.messages: list[dict[str, str]] = []
        if self.system_prompt:
            self.messages.append({"role": "system", "content": self.system_prompt})
        self.random.seed(self.seed)

    def _select_token(self, logits: Any, history: Sequence[int]) -> int:
        if not self.do_sample:
            return int(self.torch.argmax(logits, dim=-1).item())
        adjusted = logits.clone()
        if self.repetition_penalty != 1.0 and history:
            window = self.repetition_penalty_window
            scoped = history[-window:] if window > 0 else history
            vocab_size = int(adjusted.shape[-1])
            unique = sorted({
                int(token)
                for token in scoped
                if 0 <= int(token) < vocab_size
                and int(token) not in self.special_tokens
            })
            if unique:
                indices = self.torch.tensor(unique, dtype=self.torch.long, device=self.device)
                scores = adjusted[0, indices]
                adjusted[0, indices] = self.torch.where(
                    scores < 0,
                    scores * self.repetition_penalty,
                    scores / self.repetition_penalty,
                )
        adjusted = adjusted / self.temperature
        candidate_count = int(adjusted.shape[-1])
        if self.top_k > 0:
            candidate_count = min(candidate_count, self.top_k)
        values, token_ids = self.torch.topk(adjusted, k=candidate_count, dim=-1)
        probabilities = self.torch.softmax(values, dim=-1)[0].detach().float().cpu().tolist()
        candidates = token_ids[0].detach().cpu().tolist()
        kept_probabilities: list[float] = []
        kept_candidates: list[int] = []
        cumulative = 0.0
        for probability, token in zip(probabilities, candidates):
            kept_probabilities.append(float(probability))
            kept_candidates.append(int(token))
            cumulative += float(probability)
            if cumulative >= self.top_p:
                break
        total = sum(kept_probabilities)
        if not math.isfinite(total) or total <= 0.0:
            raise QwenInt8Error("sampling probabilities are invalid")
        sample = self.random.random() * total
        cumulative = 0.0
        for probability, token in zip(kept_probabilities, kept_candidates):
            cumulative += probability
            if sample < cumulative:
                return token
        return kept_candidates[-1]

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
            input_ids = self.torch.tensor(
                [prompt_ids], dtype=self.torch.long, device=self.device
            )
            generated: list[int] = []
            rendered = ""
            emitted = ""
            with self.torch.inference_mode():
                outputs = self.model(
                    input_ids=input_ids,
                    use_cache=True,
                    return_dict=True,
                )
                cache = outputs.past_key_values
                logits = outputs.logits[:, -1, :]
                generation_limit = (
                    min(self.max_new_tokens, len(self.teacher_force_ids))
                    if self.teacher_force_ids
                    else self.max_new_tokens
                )
                for token_index in range(generation_limit):
                    trace_logit_topk(
                        self.torch,
                        logits,
                        token_index,
                        len(prompt_ids) + token_index,
                    )
                    token_id = (
                        self.teacher_force_ids[token_index]
                        if self.teacher_force_ids
                        else self._select_token(logits, generated)
                    )
                    if token_id >= int(logits.shape[-1]):
                        raise QwenInt8Error(
                            f"teacher-forced token ID {token_id} exceeds vocabulary"
                        )
                    if os.environ.get("QWEN_CHAT_TOKEN_TRACE") is not None:
                        print(
                            "QWEN_PYTHON_TOKEN_TRACE "
                            f"index={token_index} token_id={token_id}",
                            file=sys.stderr,
                            flush=True,
                        )
                    if token_id in self.stop_tokens:
                        break
                    generated.append(token_id)
                    updated = self.tokenizer.decode(
                        generated,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                    if on_token is not None:
                        if not updated.startswith(emitted):
                            raise QwenInt8Error(
                                "incremental tokenizer output changed its emitted prefix"
                            )
                        # Byte-level BPE can temporarily decode an incomplete
                        # multi-byte UTF-8 token as U+FFFD, then replace it once
                        # the following token completes the character.  Never
                        # commit that unstable suffix to UART/stdout.  Complete
                        # text still streams on the first token that makes it
                        # valid UTF-8.
                        replacement = updated.find("\ufffd", len(emitted))
                        committable = (
                            updated if replacement < 0 else updated[:replacement]
                        )
                        piece = committable[len(emitted):]
                        if piece:
                            on_token(piece)
                            emitted = committable
                    rendered = updated
                    if token_index + 1 < generation_limit:
                        next_token = self.torch.tensor(
                            [[token_id]], dtype=self.torch.long, device=self.device
                        )
                        outputs = self.model(
                            input_ids=next_token,
                            past_key_values=cache,
                            use_cache=True,
                            return_dict=True,
                        )
                        cache = outputs.past_key_values
                        logits = outputs.logits[:, -1, :]
            if on_token is not None:
                if not rendered.startswith(emitted):
                    raise QwenInt8Error(
                        "final tokenizer output changed its emitted prefix"
                    )
                piece = rendered[len(emitted):]
                if piece:
                    on_token(piece)
            self.messages.append({"role": "assistant", "content": rendered})
            return rendered
        except Exception:
            if self.messages and self.messages[-1]["role"] == "user":
                self.messages.pop()
            raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--tokenizer")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--max-context-tokens", type=int, default=64)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--greedy", dest="do_sample", action="store_false")
    parser.set_defaults(do_sample=False)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--repetition-penalty-window", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--system-prompt")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--require-awq", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.max_new_tokens <= 4096:
        parser.error("--max-new-tokens must be in 1..4096")
    if not 1 <= args.max_context_tokens <= 4096:
        parser.error("--max-context-tokens must be in 1..4096")
    if not math.isfinite(args.temperature) or args.temperature <= 0.0:
        parser.error("--temperature must be greater than zero")
    if not 0 <= args.top_k <= 4096:
        parser.error("--top-k must be in 0..4096")
    if not math.isfinite(args.top_p) or not 0.0 < args.top_p <= 1.0:
        parser.error("--top-p must be in (0, 1]")
    if (not math.isfinite(args.repetition_penalty)
            or args.repetition_penalty < 1.0):
        parser.error("--repetition-penalty must be at least 1")
    if args.repetition_penalty_window < 0:
        parser.error("--repetition-penalty-window must be non-negative")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    return args


def load_awq_model(
    model_dir: Path,
    torch_module: Any,
    device: Any,
    *,
    dtype: Any | None = None,
) -> Any:
    """Materialize the official affine AWQ weights for the Python oracle."""

    from safetensors import safe_open
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from compiler.tvm_backend.awq_w4a8_lowering import unpack_awq_gemm

    config_path = model_dir / "config.json"
    document = json.loads(config_path.read_text(encoding="utf-8"))
    quantization = document.pop("quantization_config", None)
    if (
        not isinstance(quantization, dict)
        or quantization.get("quant_method") != "awq"
        or quantization.get("bits") != 4
        or not quantization.get("zero_point", False)
    ):
        raise QwenInt8Error("Qwen2.5 Python oracle requires affine INT4 AWQ")
    group_size = int(quantization.get("group_size", 0))
    if group_size <= 0:
        raise QwenInt8Error("AWQ group_size must be positive")
    target_dtype = torch_module.float16 if dtype is None else dtype
    model = Qwen2ForCausalLM(Qwen2Config.from_dict(document)).to(
        device=device, dtype=target_dtype
    )
    tensor_path = model_dir / "model.safetensors"
    with safe_open(tensor_path, framework="pt", device="cpu") as handle:
        names = frozenset(handle.keys())
        with torch_module.no_grad():
            for name, parameter in model.named_parameters():
                prefix = name[:-7] if name.endswith(".weight") else ""
                if prefix + ".qweight" in names:
                    weights = unpack_awq_gemm(
                        handle.get_tensor(prefix + ".qweight").numpy(),
                        handle.get_tensor(prefix + ".qzeros").numpy(),
                        handle.get_tensor(prefix + ".scales").numpy(),
                        group_size=group_size,
                    )
                    groups = np.arange(weights.k, dtype=np.int64) // group_size
                    dense = (
                        weights.codes.astype(np.float32)
                        - weights.zero_points[groups].astype(np.float32)
                    ) * weights.scales[groups].astype(np.float32)
                    value = torch_module.from_numpy(dense.T)
                elif name in names:
                    value = handle.get_tensor(name)
                else:
                    raise QwenInt8Error(f"AWQ checkpoint tensor {name!r} is missing")
                parameter.copy_(value.to(dtype=parameter.dtype, device=device))
    return model.eval()


def run_worker(args: argparse.Namespace) -> int:
    protocol_input = sys.stdin.buffer
    protocol_output = sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):
        model_dir = resolve_model(args.model, local_only=args.local_files_only)
        tokenizer_dir = resolve_model(
            args.tokenizer or args.model, local_only=args.local_files_only
        )
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from transformers.utils import logging as transformers_logging
        except ImportError as error:
            raise QwenInt8Error(
                "PyTorch and Transformers are required for Python terminal chat"
            ) from error
        if args.device == "cuda" and not torch.cuda.is_available():
            raise QwenInt8Error("the Qwen GPU reference backend requires a CUDA GPU")
        transformers_logging.disable_progress_bar()
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_dir,
            local_files_only=True,
        )
        device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
        config_document = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        is_awq = isinstance(config_document.get("quantization_config"), dict) and \
            config_document["quantization_config"].get("quant_method") == "awq"
        if args.require_awq and not is_awq:
            raise QwenInt8Error("dense Qwen fallback is disabled; an AWQ checkpoint is required")
        if is_awq:
            model_dtype = torch.float16 if args.device == "cuda" else torch.float32
            model = load_awq_model(model_dir, torch, device, dtype=model_dtype)
        else:
            model_dtype = (
                (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
                if args.device == "cuda" else torch.float32
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_dir,
                dtype=model_dtype,
                local_files_only=True,
            ).to(device)
            model.eval()
        engine = CudaConversationEngine(
            tokenizer,
            model,
            torch,
            device,
            max_new_tokens=args.max_new_tokens,
            max_context_tokens=args.max_context_tokens,
            enable_thinking=args.enable_thinking,
            system_prompt=args.system_prompt,
            stop_tokens=generation_stop_tokens(model_dir, tokenizer),
            do_sample=args.do_sample,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            repetition_penalty_window=args.repetition_penalty_window,
            seed=args.seed,
        )

    ready = json.dumps(
        {
            "backend": args.device,
            "device": str(device),
            "dtype": str(model_dtype),
            "max_context_tokens": args.max_context_tokens,
            "max_new_tokens": args.max_new_tokens,
            "model": str(model_dir),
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
        del engine
        del model
        torch.cuda.empty_cache()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run_worker(args)
    # Initialization can fail in tokenizer, PyTorch or CUDA libraries.
    # Convert every ordinary exception into one protocol error frame.
    except Exception as error:  # noqa: BLE001
        try:
            write_frame(sys.stdout.buffer, "ERROR", str(error))
        except (BrokenPipeError, ChatProtocolError):
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
