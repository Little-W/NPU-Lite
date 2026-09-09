#!/usr/bin/env python3
"""Interactive LFM2.5 CModel chat frontend.

This program deliberately owns only terminal I/O, the GGUF ByteLevel-BPE chat
template, and token-to-text decoding.  Every model token is evaluated by the
separate persistent CModel session runner.  In particular, it does not load
weights into NumPy/PyTorch, calculate logits, or emulate any NPU operation.

The runner protocol is intentionally a small process ABI so that the Python
front end can remain independent of the CModel implementation:

    lfm2_static_decode_session_cmodel_runner \\
      <state-init.cmd128> <embedding.bin> <weights.bin> <kv.bin> \\
      <comma-separated-prompt-token-ids> <next-token-l1-address> \\
      <vocabulary-size> <position0.cmd128> [<position1.cmd128> ...]

It emits one line per executed position:

    LFM2 static decode session CModel STEP: position=N source=prompt|feedback
    input=X output=Y cycles=Z

and ends with ``LFM2 static decode session CModel PASS``.  A prompt with P
tokens and M position programs yields M-P+1 generated IDs: the output of the
last prompt step is the first generated ID, and every feedback step yields
one subsequent ID.  The frontend preserves generated token IDs in history so
that a later turn never re-tokenizes an assistant response across a BPE
boundary.
"""

from __future__ import annotations

import argparse
import codecs
import dataclasses
import json
import re
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any


STEP_PREFIX = "LFM2 static decode session CModel STEP:"
PASS_PREFIX = "LFM2 static decode session CModel PASS"
DEFAULT_MAX_NEW_TOKENS = 1
MAX_NEW_TOKENS = 4096


class LFM2CModelChatError(RuntimeError):
    """The terminal, artifact contract, or CModel session is invalid."""


@dataclasses.dataclass(frozen=True)
class LFM2Tokenizer:
    """The host-only text portion of one GGUF LFM2 deployment."""

    tokenizer: Any
    bos_token_id: int
    eos_token_ids: frozenset[int]
    im_start_token_id: int
    im_end_token_id: int
    vocabulary_size: int
    token_bytes: tuple[bytes, ...] = ()


@dataclasses.dataclass(frozen=True)
class ChatMessage:
    """One prompt entry; generated assistant content retains raw IDs."""

    role: str
    text: str | None = None
    token_ids: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if (self.text is None) == (self.token_ids is None):
            raise ValueError("a chat message needs exactly one content representation")
        if not self.role:
            raise ValueError("chat role must not be empty")


@dataclasses.dataclass(frozen=True)
class RunnerStep:
    """One token program completion reported by the CModel runner."""

    position: int
    source: str
    input_token: int
    output_token: int
    cycles: int


@dataclasses.dataclass(frozen=True)
class RunnerPass:
    """The completion accounting record emitted by the CModel session runner."""

    prompt_tokens: int
    generated_tokens: int
    programs: int
    available_programs: int
    stopped: bool
    cycles: int


@dataclasses.dataclass(frozen=True)
class RunnerResult:
    """Generated token IDs and the complete validated runner trace."""

    generated_token_ids: tuple[int, ...]
    steps: tuple[RunnerStep, ...]
    diagnostic_lines: tuple[str, ...]
    pass_line: str
    pass_record: RunnerPass
    total_cycles: int
    host_wall_seconds: float
    stopped: bool


@dataclasses.dataclass(frozen=True)
class RunnerConfig:
    """Immutable CModel data-plane inputs shared by all terminal turns."""

    executable: Path
    state_init: Path
    embedding: Path
    weights: Path
    kv: Path
    next_token_l1_address: int
    vocabulary_size: int
    position_programs: tuple[Path, ...]
    stop_token_ids: tuple[int, ...] = ()


@dataclasses.dataclass(frozen=True)
class PositionPackage:
    """One compiler-produced contiguous static-position CModel package."""

    manifest: Path
    state_init: Path
    embedding: Path
    weights: Path
    kv: Path
    input_token_l1_address: int
    output_token_l1_address: int
    position_programs: tuple[Path, ...]


class TokenTextStream:
    """Decode the model's ByteLevel output without revising printed text.

    Individual BPE tokens may contain an incomplete UTF-8 code point.  The
    target UART path writes the raw bytes in token order, so this host terminal
    uses the same order and an incremental decoder rather than repeatedly
    decoding the whole generated ID list.
    """

    def __init__(self, tokenizer: LFM2Tokenizer) -> None:
        self._tokenizer = tokenizer
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def feed(self, token_id: int) -> str:
        if token_id < 0 or token_id >= self._tokenizer.vocabulary_size:
            raise LFM2CModelChatError("stream token lies outside the vocabulary")
        if self._tokenizer.token_bytes:
            if len(self._tokenizer.token_bytes) != self._tokenizer.vocabulary_size:
                raise LFM2CModelChatError(
                    "LFM tokenizer byte table does not match its vocabulary size"
                )
            return self._decoder.decode(self._tokenizer.token_bytes[token_id], final=False)
        # Unit-test and third-party tokenizer fallback.  Production LFM uses
        # the raw byte table emitted below.
        return str(
            self._tokenizer.tokenizer.decode([token_id], skip_special_tokens=True)
        )

    def finish(self) -> str:
        return self._decoder.decode(b"", final=True)


def _require_nonnegative_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise LFM2CModelChatError(f"{name} must be a non-negative integer")
    return value


def _token_ids(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer.encode(text, add_special_tokens=False)
    values = getattr(encoded, "ids", None)
    if not isinstance(values, list) or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in values
    ):
        raise LFM2CModelChatError("tokenizer returned an invalid token ID sequence")
    return [int(value) for value in values]


def _single_token_id(tokenizer: Any, text: str) -> int:
    values = _token_ids(tokenizer, text)
    if len(values) != 1:
        raise LFM2CModelChatError(
            f"LFM tokenizer marker {text!r} must map to exactly one token"
        )
    return values[0]


def _byte_decoder() -> dict[str, int]:
    values = list(range(ord("!"), ord("~") + 1))
    values += list(range(ord("¡"), ord("¬") + 1))
    values += list(range(ord("®"), ord("ÿ") + 1))
    encoded = list(values)
    extra = 0
    for value in range(256):
        if value not in values:
            values.append(value)
            encoded.append(256 + extra)
            extra += 1
    return {chr(codepoint): value for value, codepoint in zip(values, encoded)}


def _token_output_bytes(tokens: list[str], token_types: list[Any]) -> tuple[bytes, ...]:
    """Match ``build_tokenizer_image()`` for host terminal output."""

    decoder = _byte_decoder()
    pieces: list[bytes] = []
    for encoded, token_type in zip(tokens, token_types, strict=True):
        if isinstance(token_type, bool) or not isinstance(token_type, int):
            raise LFM2CModelChatError("GGUF tokenizer token type must be an integer")
        if token_type == 3:
            pieces.append(b"")
            continue
        try:
            pieces.append(bytes(decoder[character] for character in encoded))
        except KeyError:
            # User-defined tokens are not necessarily ByteLevel encoded.
            pieces.append(encoded.encode("utf-8"))
    return tuple(pieces)


def load_lfm2_tokenizer(model_path: str | Path) -> LFM2Tokenizer:
    """Load the native GGUF BPE tokenizer without loading inference weights.

    The construction matches ``lfm2_reference_calibrate._build_tokenizer``.
    It is intentionally local to the terminal because the generated target
    tokenizer image is a token-to-UTF-8 decoder only; prompt encoding belongs
    to this development-host CModel frontend.
    """

    try:
        from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    except ImportError as error:
        raise LFM2CModelChatError(
            "lfm2_cmodel_chat requires the Python 'tokenizers' package"
        ) from error

    try:
        import lfm2_gguf
    except ImportError as error:
        raise LFM2CModelChatError(
            "cannot import lfm2_gguf; add compiler/traditional to PYTHONPATH"
        ) from error

    source = Path(model_path)
    try:
        model = lfm2_gguf.read_gguf(source)
    except Exception as error:  # The parser provides model-specific details.
        raise LFM2CModelChatError(f"cannot read LFM2 GGUF {source}: {error}") from error
    if model.metadata.get("general.architecture") != "lfm2":
        raise LFM2CModelChatError("GGUF architecture must be lfm2")

    tokens = model.metadata.get("tokenizer.ggml.tokens")
    merges_raw = model.metadata.get("tokenizer.ggml.merges")
    token_types = model.metadata.get("tokenizer.ggml.token_type")
    if (
        not isinstance(tokens, list)
        or not all(isinstance(token, str) for token in tokens)
        or not isinstance(merges_raw, list)
        or not isinstance(token_types, list)
        or len(token_types) != len(tokens)
    ):
        raise LFM2CModelChatError("GGUF does not contain a valid LFM2 BPE tokenizer")
    vocabulary = {token: index for index, token in enumerate(tokens)}
    if len(vocabulary) != len(tokens):
        raise LFM2CModelChatError("GGUF tokenizer contains duplicate tokens")
    merges: list[tuple[str, str]] = []
    for index, item in enumerate(merges_raw):
        fields = str(item).split(" ")
        if len(fields) != 2:
            raise LFM2CModelChatError(
                f"GGUF tokenizer merge {index} does not contain two symbols"
            )
        merges.append((fields[0], fields[1]))

    tokenizer = Tokenizer(models.BPE(vocab=vocabulary, merges=merges))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=True
    )
    tokenizer.decoder = decoders.ByteLevel()
    special_tokens = []
    for token, token_type in zip(tokens, token_types, strict=True):
        if token_type == 3:
            special_tokens.append(
                AddedToken(
                    token,
                    single_word=False,
                    lstrip=False,
                    rstrip=False,
                    normalized=False,
                    special=True,
                )
            )
    tokenizer.add_special_tokens(special_tokens)

    raw_bos = model.metadata.get("tokenizer.ggml.bos_token_id", 1)
    raw_eos = model.metadata.get("tokenizer.ggml.eos_token_id")
    bos_token_id = _require_nonnegative_integer(raw_bos, "GGUF BOS token ID")
    eos_token_id = _require_nonnegative_integer(raw_eos, "GGUF EOS token ID")
    if bos_token_id >= len(tokens) or eos_token_id >= len(tokens):
        raise LFM2CModelChatError("GGUF BOS/EOS token lies outside the vocabulary")
    return LFM2Tokenizer(
        tokenizer=tokenizer,
        bos_token_id=bos_token_id,
        eos_token_ids=frozenset({eos_token_id}),
        im_start_token_id=_single_token_id(tokenizer, "<|im_start|>"),
        im_end_token_id=_single_token_id(tokenizer, "<|im_end|>"),
        vocabulary_size=len(tokens),
        token_bytes=_token_output_bytes(tokens, token_types),
    )


def build_chat_prompt(
    tokenizer: LFM2Tokenizer, messages: Sequence[ChatMessage]
) -> list[int]:
    """Render LFM's ChatML prompt and retain assistant token boundaries."""

    result = [tokenizer.bos_token_id]
    for message in messages:
        result.append(tokenizer.im_start_token_id)
        result.extend(_token_ids(tokenizer.tokenizer, message.role + "\n"))
        if message.token_ids is not None:
            result.extend(message.token_ids)
        else:
            assert message.text is not None
            result.extend(_token_ids(tokenizer.tokenizer, message.text))
        result.append(tokenizer.im_end_token_id)
        result.extend(_token_ids(tokenizer.tokenizer, "\n"))
    result.append(tokenizer.im_start_token_id)
    result.extend(_token_ids(tokenizer.tokenizer, "assistant\n"))
    if any(token < 0 or token >= tokenizer.vocabulary_size for token in result):
        raise LFM2CModelChatError("chat prompt contains a token outside the vocabulary")
    return result


def trim_chat_history(
    tokenizer: LFM2Tokenizer,
    messages: list[ChatMessage],
    maximum_context_tokens: int,
) -> tuple[list[ChatMessage], list[int]]:
    """Drop only completed user/assistant pairs until the bounded bank fits."""

    if maximum_context_tokens < 1:
        raise LFM2CModelChatError("maximum context token count must be positive")
    candidate = list(messages)
    while True:
        prompt = build_chat_prompt(tokenizer, candidate)
        if len(prompt) <= maximum_context_tokens:
            return candidate, prompt
        first_turn = 1 if candidate and candidate[0].role == "system" else 0
        if len(candidate) < first_turn + 3:
            raise LFM2CModelChatError(
                f"current prompt uses {len(prompt)} tokens, exceeding the "
                f"{maximum_context_tokens}-token bounded CModel context"
            )
        first_message = candidate[first_turn]
        second_message = candidate[first_turn + 1]
        if first_message.role != "user" or second_message.role != "assistant":
            raise LFM2CModelChatError("chat history does not contain complete turns")
        del candidate[first_turn : first_turn + 2]


def _parse_step(line: str) -> RunnerStep | None:
    """Parse the stable CModel session line while allowing extra diagnostics."""

    if not line.startswith(STEP_PREFIX):
        return None
    fields = {
        key: value
        for key, value in re.findall(r"([A-Za-z_]+)=([^\s]+)", line)
    }
    required = ("position", "source", "input", "output", "cycles")
    missing = [name for name in required if name not in fields]
    if missing:
        raise LFM2CModelChatError(
            "CModel session STEP lacks " + ", ".join(missing)
        )
    try:
        position = int(fields["position"], 0)
        input_token = int(fields["input"], 0)
        output_token = int(fields["output"], 0)
        cycles = int(fields["cycles"], 0)
    except ValueError as error:
        raise LFM2CModelChatError("CModel session STEP has a malformed integer") from error
    source = fields["source"]
    if (
        source not in {"prompt", "feedback"}
        or position < 0
        or input_token < 0
        or output_token < 0
        or cycles < 0
    ):
        raise LFM2CModelChatError("CModel session STEP has invalid fields")
    return RunnerStep(position, source, input_token, output_token, cycles)


def _parse_pass(line: str) -> RunnerPass | None:
    """Parse the runner's terminal accounting record.

    The frontend uses every count rather than treating ``PASS`` as a bare
    success string.  A stale runner, a truncated trace, or an incompatible
    wrapper must not be able to turn a partial execution into a chat reply.
    """

    if not line.startswith(PASS_PREFIX):
        return None
    pairs = re.findall(r"([A-Za-z_]+)=([^\s]+)", line)
    fields: dict[str, str] = {}
    for name, value in pairs:
        if name in fields:
            raise LFM2CModelChatError(
                f"CModel session PASS repeats the {name} field"
            )
        fields[name] = value
    required = (
        "prompt_tokens",
        "generated_tokens",
        "programs",
        "available_programs",
        "stopped",
        "cycles",
    )
    missing = [name for name in required if name not in fields]
    if missing:
        raise LFM2CModelChatError(
            "CModel session PASS lacks " + ", ".join(missing)
        )
    values: dict[str, int] = {}
    for name in required:
        try:
            value = int(fields[name], 0)
        except ValueError as error:
            raise LFM2CModelChatError(
                f"CModel session PASS has a malformed {name}"
            ) from error
        if value < 0:
            raise LFM2CModelChatError(f"CModel session PASS has a negative {name}")
        values[name] = value
    if values["stopped"] not in (0, 1):
        raise LFM2CModelChatError("CModel session PASS has an invalid stopped value")
    return RunnerPass(
        prompt_tokens=values["prompt_tokens"],
        generated_tokens=values["generated_tokens"],
        programs=values["programs"],
        available_programs=values["available_programs"],
        stopped=bool(values["stopped"]),
        cycles=values["cycles"],
    )


def required_position_programs(prompt_tokens: int, maximum_new_tokens: int) -> int:
    """Return P+K-1: the final prompt step yields the first new token."""

    if prompt_tokens < 1:
        raise LFM2CModelChatError("CModel prompt must contain at least one token")
    if not 1 <= maximum_new_tokens <= MAX_NEW_TOKENS:
        raise LFM2CModelChatError(
            f"maximum new tokens must be in 1..{MAX_NEW_TOKENS}"
        )
    return prompt_tokens + maximum_new_tokens - 1


class CModelSessionRunner:
    """Invoke and validate one bounded persistent CModel session process."""

    def __init__(self, config: RunnerConfig) -> None:
        self.config = config
        if config.vocabulary_size < 1:
            raise LFM2CModelChatError("CModel vocabulary size must be positive")
        if config.next_token_l1_address < 0:
            raise LFM2CModelChatError("next-token L1 address must be non-negative")
        if not config.position_programs:
            raise LFM2CModelChatError("at least one position program is required")
        if len(config.stop_token_ids) > 16:
            raise LFM2CModelChatError(
                "the CModel session runner accepts at most 16 stop tokens"
            )
        if any(
            isinstance(token, bool)
            or not isinstance(token, int)
            or token < 0
            or token >= config.vocabulary_size
            for token in config.stop_token_ids
        ):
            raise LFM2CModelChatError("stop token lies outside the runner vocabulary")
        if len(set(config.stop_token_ids)) != len(config.stop_token_ids):
            raise LFM2CModelChatError("stop token IDs must be distinct")

    def command_for(
        self, prompt_token_ids: Sequence[int], maximum_new_tokens: int
    ) -> list[str]:
        needed = required_position_programs(len(prompt_token_ids), maximum_new_tokens)
        if needed > len(self.config.position_programs):
            raise LFM2CModelChatError(
                f"prompt plus {maximum_new_tokens} generated tokens needs {needed} "
                f"position programs, but only {len(self.config.position_programs)} were supplied"
            )
        if any(
            isinstance(token, bool)
            or not isinstance(token, int)
            or token < 0
            or token >= self.config.vocabulary_size
            for token in prompt_token_ids
        ):
            raise LFM2CModelChatError("prompt contains a token outside the runner vocabulary")
        return [
            str(self.config.executable),
            str(self.config.state_init),
            str(self.config.embedding),
            str(self.config.weights),
            str(self.config.kv),
            ",".join(str(token) for token in prompt_token_ids),
            str(self.config.next_token_l1_address),
            str(self.config.vocabulary_size),
            *(str(path) for path in self.config.position_programs[:needed]),
            *(
                item
                for token in self.config.stop_token_ids
                for item in ("--stop-token", str(token))
            ),
        ]

    def run(
        self,
        prompt_token_ids: Sequence[int],
        maximum_new_tokens: int,
        on_token_id: Callable[[int], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> RunnerResult:
        command = self.command_for(prompt_token_ids, maximum_new_tokens)
        prompt_count = len(prompt_token_ids)
        wall_started = time.monotonic()
        try:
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
        except OSError as error:
            raise LFM2CModelChatError(
                f"cannot start CModel session runner {self.config.executable}: {error}"
            ) from error
        assert process.stdout is not None
        steps: list[RunnerStep] = []
        generated: list[int] = []
        diagnostics: list[str] = []
        pass_line = ""
        pass_record: RunnerPass | None = None
        try:
            for raw_line in process.stdout:
                line = raw_line.rstrip("\n")
                if pass_record is not None:
                    if line:
                        raise LFM2CModelChatError(
                            "CModel session emitted output after PASS"
                        )
                    continue
                step = _parse_step(line)
                if step is None:
                    parsed_pass = _parse_pass(line)
                    if parsed_pass is not None:
                        pass_line = line
                        pass_record = parsed_pass
                    elif line:
                        diagnostics.append(line)
                        if on_status is not None:
                            on_status(line)
                    continue
                expected_position = len(steps)
                expected_source = "prompt" if expected_position < prompt_count else "feedback"
                if step.position != expected_position or step.source != expected_source:
                    raise LFM2CModelChatError(
                        "CModel session STEP order differs from the position-program ABI"
                    )
                if (
                    step.source == "prompt"
                    and step.input_token != prompt_token_ids[step.position]
                ):
                    raise LFM2CModelChatError("CModel session changed a prompt token")
                if (
                    step.source == "feedback"
                    and step.input_token != steps[-1].output_token
                ):
                    raise LFM2CModelChatError(
                        "CModel session feedback input does not match the prior output"
                    )
                if step.output_token >= self.config.vocabulary_size:
                    raise LFM2CModelChatError("CModel session emitted a token outside the vocabulary")
                steps.append(step)
                if step.position >= prompt_count - 1 and len(generated) < maximum_new_tokens:
                    generated.append(step.output_token)
                    if on_token_id is not None:
                        on_token_id(step.output_token)
        except BaseException:
            if process.poll() is None:
                process.kill()
            process.wait()
            raise
        finally:
            process.stdout.close()
        return_code = process.wait()
        expected_steps = required_position_programs(prompt_count, maximum_new_tokens)
        if return_code != 0:
            detail = "\n".join(diagnostics[-8:])
            raise LFM2CModelChatError(
                f"CModel session runner exited with status {return_code}"
                + (f": {detail}" if detail else "")
            )
        if not pass_line:
            raise LFM2CModelChatError("CModel session runner exited without PASS")
        assert pass_record is not None
        if len(steps) < prompt_count or len(steps) > expected_steps:
            raise LFM2CModelChatError(
                f"CModel session completed {len(steps)} positions, expected "
                f"between {prompt_count} and {expected_steps}"
            )
        if len(steps) < expected_steps and (
            not self.config.stop_token_ids
            or not steps
            or steps[-1].output_token not in self.config.stop_token_ids
        ):
            raise LFM2CModelChatError(
                "CModel session stopped before the requested token count without "
                "a configured terminal token"
            )
        if not generated:
            raise LFM2CModelChatError("CModel session did not return a generated token")
        expected_generated = len(steps) - prompt_count + 1
        expected_counts = {
            "prompt_tokens": prompt_count,
            "generated_tokens": expected_generated,
            "programs": len(steps),
            "available_programs": expected_steps,
        }
        actual_counts = {
            "prompt_tokens": pass_record.prompt_tokens,
            "generated_tokens": pass_record.generated_tokens,
            "programs": pass_record.programs,
            "available_programs": pass_record.available_programs,
        }
        for name, expected in expected_counts.items():
            if actual_counts[name] != expected:
                raise LFM2CModelChatError(
                    f"CModel session PASS {name}={actual_counts[name]}, expected {expected}"
                )
        final_token_is_terminal = (
            bool(self.config.stop_token_ids)
            and steps[-1].output_token in self.config.stop_token_ids
        )
        if pass_record.stopped != final_token_is_terminal:
            raise LFM2CModelChatError(
                "CModel session PASS stopped flag disagrees with the final output token"
            )
        if not pass_record.stopped and len(steps) != expected_steps:
            raise LFM2CModelChatError(
                "CModel session PASS did not stop but executed too few position programs"
            )
        return RunnerResult(
            generated_token_ids=tuple(generated),
            steps=tuple(steps),
            diagnostic_lines=tuple(diagnostics),
            pass_line=pass_line,
            pass_record=pass_record,
            total_cycles=pass_record.cycles,
            host_wall_seconds=time.monotonic() - wall_started,
            stopped=pass_record.stopped,
        )


class LFM2CModelChat:
    """Bounded ChatML state backed by a fresh full CModel session per turn.

    The current runner CLI resets the CModel only at process creation.  One
    terminal turn therefore submits the complete retained prefix as one real
    session, retaining KV/ShortConv state *within* that prompt and generation.
    The Python front end retains raw assistant IDs and rebuilds the bounded
    prefix for a later turn until the runner grows a persistent request
    protocol.  No model computation is performed in the rebuild.
    """

    def __init__(
        self,
        tokenizer: LFM2Tokenizer,
        runner: CModelSessionRunner,
        maximum_new_tokens: int,
        maximum_context_tokens: int,
        system_prompt: str | None = None,
    ) -> None:
        if tokenizer.vocabulary_size != runner.config.vocabulary_size:
            raise LFM2CModelChatError(
                "GGUF tokenizer vocabulary differs from the CModel runner vocabulary"
            )
        self.tokenizer = tokenizer
        self.runner = runner
        self.maximum_new_tokens = maximum_new_tokens
        self.maximum_context_tokens = maximum_context_tokens
        self.system_prompt = system_prompt
        self.messages: list[ChatMessage] = []
        self.clear()

    def clear(self) -> None:
        self.messages = []
        if self.system_prompt:
            self.messages.append(ChatMessage(role="system", text=self.system_prompt))

    def ask(
        self,
        text: str,
        on_text: Callable[[str], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> tuple[str, RunnerResult]:
        if not text.strip():
            raise LFM2CModelChatError("chat input must not be empty")
        original_messages = list(self.messages)
        candidate = [*self.messages, ChatMessage(role="user", text=text)]
        try:
            candidate, prompt = trim_chat_history(
                self.tokenizer, candidate, self.maximum_context_tokens
            )
        except LFM2CModelChatError as error:
            if "bounded CModel context" not in str(error):
                raise
            full_prompt_tokens = len(build_chat_prompt(self.tokenizer, candidate))
            required = required_position_programs(
                full_prompt_tokens, self.maximum_new_tokens
            )
            raise LFM2CModelChatError(
                f"{error}; the current position package has only "
                f"{len(self.runner.config.position_programs)} programs, but this "
                f"turn needs positions 0..{required - 1}. Export a longer contiguous "
                "position package or use a shorter prompt."
            ) from error
        rendered = ""
        generated: list[int] = []
        text_stream = TokenTextStream(self.tokenizer)

        def emit(token_id: int) -> None:
            nonlocal rendered
            if token_id in self.tokenizer.eos_token_ids:
                return
            generated.append(token_id)
            piece = text_stream.feed(token_id)
            rendered += piece
            if piece and on_text is not None:
                on_text(piece)

        try:
            result = self.runner.run(
                prompt, self.maximum_new_tokens, emit, on_status=on_status
            )
        except BaseException:
            self.messages = original_messages
            raise
        tail = text_stream.finish()
        rendered += tail
        if tail and on_text is not None:
            on_text(tail)
        self.messages = [
            *candidate,
            ChatMessage(role="assistant", token_ids=tuple(generated)),
        ]
        return rendered, result


def _manifest_integer(value: Any, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise LFM2CModelChatError(
            f"position package field {field} must be an integer >= {minimum}"
        )
    return value


def _manifest_mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise LFM2CModelChatError(f"position package field {field} must be an object")
    return value


def _manifest_file(manifest: Path, record: Any, field: str) -> Path:
    entry = _manifest_mapping(record, field)
    value = entry.get("file")
    if not isinstance(value, str) or not value:
        raise LFM2CModelChatError(f"position package field {field}.file is missing")
    candidate = Path(value)
    result = candidate if candidate.is_absolute() else manifest.parent / candidate
    if not result.is_file():
        raise LFM2CModelChatError(
            f"position package artifact {field} is not a regular file: {result}"
        )
    return result


def load_position_package(path: Path) -> PositionPackage:
    """Load only a compiler package that starts at static position zero.

    A one-position probe, such as the historical T16 package, is useful for
    RTL and CModel bring-up but cannot evaluate a ChatML prompt.  The terminal
    therefore accepts only ``lfm2_static_decode_position_package_v1`` with
    variants ``0, 1, ... N`` and matching valid-token counts.
    """

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise LFM2CModelChatError(
            f"cannot read LFM static position package {path}: {error}"
        ) from error
    document = _manifest_mapping(raw, "root")
    if document.get("format") != "lfm2_static_decode_position_package_v1":
        raise LFM2CModelChatError(
            "chat requires an lfm2_static_decode_position_package_v1 manifest"
        )
    bounded = _manifest_mapping(
        document.get("bounded_position_range"), "bounded_position_range"
    )
    first = _manifest_integer(bounded.get("first"), "bounded_position_range.first")
    last = _manifest_integer(bounded.get("last"), "bounded_position_range.last")
    count = _manifest_integer(
        bounded.get("count"), "bounded_position_range.count", minimum=1
    )
    if first != 0 or last + 1 != count:
        raise LFM2CModelChatError(
            "chat requires a contiguous static position package beginning at position 0"
        )
    variants = document.get("variants")
    if not isinstance(variants, list) or len(variants) != count:
        raise LFM2CModelChatError(
            "position package variants do not match its declared bounded range"
        )

    runtime = _manifest_mapping(document.get("runtime"), "runtime")
    weight_window_contract = _manifest_mapping(
        runtime.get("weight_window_session_contract"),
        "runtime.weight_window_session_contract",
    )
    initial_weight_window = _manifest_integer(
        weight_window_contract.get("initial_weight_window"),
        "runtime.weight_window_session_contract.initial_weight_window",
    )
    required_final_weight_window = _manifest_integer(
        weight_window_contract.get("required_effective_final_weight_window"),
        "runtime.weight_window_session_contract.required_effective_final_weight_window",
    )
    selector_resets_window = weight_window_contract.get(
        "selector_resets_weight_window_between_tokens"
    )
    if (
        initial_weight_window != 0
        or required_final_weight_window != 0
        or selector_resets_window is not False
    ):
        raise LFM2CModelChatError(
            "position package must require each persistent-session variant to "
            "start and end at weight window 0 without selector resets"
        )

    programs: list[Path] = []
    for expected_position, raw_variant in enumerate(variants):
        variant = _manifest_mapping(raw_variant, f"variants[{expected_position}]")
        position = _manifest_integer(
            variant.get("position"), f"variants[{expected_position}].position"
        )
        valid_tokens = _manifest_integer(
            variant.get("valid_tokens"), f"variants[{expected_position}].valid_tokens", 1
        )
        if position != expected_position or valid_tokens != expected_position + 1:
            raise LFM2CModelChatError(
                "position package must provide ordered variants 0..N with "
                "valid_tokens equal to position + 1"
            )
        if "effective_final_weight_window" not in variant:
            raise LFM2CModelChatError(
                f"position package variants[{expected_position}] is missing "
                "effective_final_weight_window"
            )
        effective_final_weight_window = _manifest_integer(
            variant.get("effective_final_weight_window"),
            f"variants[{expected_position}].effective_final_weight_window",
        )
        if effective_final_weight_window != required_final_weight_window:
            raise LFM2CModelChatError(
                f"position package variants[{expected_position}] must restore "
                "effective_final_weight_window to 0"
            )
        source = variant.get("source_file")
        if not isinstance(source, str) or not source:
            raise LFM2CModelChatError(
                f"position package variants[{expected_position}].source_file is missing"
            )
        candidate = Path(source)
        program = candidate if candidate.is_absolute() else path.parent / candidate
        if not program.is_file():
            raise LFM2CModelChatError(
                f"position package program {expected_position} is not a regular file: {program}"
            )
        programs.append(program)

    input_l1 = _manifest_integer(
        runtime.get("input_token_l1_address"), "runtime.input_token_l1_address"
    )
    output_l1 = _manifest_integer(
        runtime.get("output_token_l1_address"), "runtime.output_token_l1_address"
    )
    if input_l1 != 0:
        raise LFM2CModelChatError(
            "this CModel session runner currently requires input_token_l1_address=0"
        )
    if output_l1 % 4:
        raise LFM2CModelChatError(
            "position package output_token_l1_address must be 4-byte aligned"
        )
    artifacts = _manifest_mapping(document.get("shared_artifacts"), "shared_artifacts")
    return PositionPackage(
        manifest=path,
        state_init=_manifest_file(path, artifacts.get("state_init"), "shared_artifacts.state_init"),
        embedding=_manifest_file(path, artifacts.get("embedding"), "shared_artifacts.embedding"),
        weights=_manifest_file(path, artifacts.get("weight"), "shared_artifacts.weight"),
        kv=_manifest_file(path, artifacts.get("kv_rope"), "shared_artifacts.kv_rope"),
        input_token_l1_address=input_l1,
        output_token_l1_address=output_l1,
        position_programs=tuple(programs),
    )


def _path_argument(value: str) -> Path:
    path = Path(value)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"not a regular file: {path}")
    return path


def _positive_int(value: str) -> int:
    try:
        parsed = int(value, 0)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not an integer: {value}") from error
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _nonnegative_int(value: str) -> int:
    try:
        parsed = int(value, 0)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not an integer: {value}") from error
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=_path_argument, required=True, help="LFM2 GGUF")
    parser.add_argument("--runner", type=_path_argument, required=True, help="CModel session runner")
    parser.add_argument(
        "--position-manifest",
        type=_path_argument,
        required=True,
        help="compiler-generated contiguous static-position package manifest",
    )
    parser.add_argument("--max-new-tokens", type=_positive_int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--max-context-tokens", type=_positive_int)
    parser.add_argument("--system-prompt")
    parser.add_argument(
        "--stop-token",
        type=_nonnegative_int,
        action="append",
        help="additional terminal token ID; the GGUF EOS token is always included",
    )
    parser.add_argument("--prompt", help="run one user turn and exit")
    args = parser.parse_args(argv)
    if args.max_new_tokens > MAX_NEW_TOKENS:
        parser.error(f"--max-new-tokens must be in 1..{MAX_NEW_TOKENS}")
    return args


def _make_runner(args: argparse.Namespace, tokenizer: LFM2Tokenizer) -> CModelSessionRunner:
    package = load_position_package(args.position_manifest)
    stop_token_ids = tuple(
        sorted({*tokenizer.eos_token_ids, *(args.stop_token or [])})
    )
    config = RunnerConfig(
        executable=args.runner,
        state_init=package.state_init,
        embedding=package.embedding,
        weights=package.weights,
        kv=package.kv,
        next_token_l1_address=package.output_token_l1_address,
        vocabulary_size=tokenizer.vocabulary_size,
        position_programs=package.position_programs,
        stop_token_ids=stop_token_ids,
    )
    return CModelSessionRunner(config)


def _print_help() -> None:
    print("输入任意文字开始 LFM2 CModel 对话。")
    print("  /clear  清除聊天历史")
    print("  /help   显示此帮助")
    print("  /exit   退出")


def run_terminal(args: argparse.Namespace) -> int:
    tokenizer = load_lfm2_tokenizer(args.model)
    runner = _make_runner(args, tokenizer)
    maximum_context = args.max_context_tokens
    if maximum_context is None:
        maximum_context = len(runner.config.position_programs) - args.max_new_tokens + 1
    if maximum_context < 1:
        raise LFM2CModelChatError(
            "position-program bank is shorter than the requested generation length"
        )
    chat = LFM2CModelChat(
        tokenizer,
        runner,
        args.max_new_tokens,
        maximum_context,
        args.system_prompt,
    )

    def ask_once(text: str) -> None:
        print("LFM2> ", end="", flush=True)
        reply, result = chat.ask(
            text,
            lambda piece: print(piece, end="", flush=True),
            lambda line: print(f"\n[CModel] {line}", flush=True),
        )
        if not reply:
            print("(空响应)", end="")
        print()
        timing = ""
        if result.total_cycles is not None:
            timing = (
                f" cycles={result.total_cycles}"
                f" target_100mhz_s={result.total_cycles / 100_000_000:.6f}"
            )
        print(
            "[CModel] raw_ids="
            + ",".join(str(token) for token in result.generated_token_ids)
            + f" positions={len(result.steps)}{timing}"
            + f" host_wall_s={result.host_wall_seconds:.6f}"
            + (" stopped_by_terminal=1" if result.stopped else "")
        )

    if args.prompt is not None:
        ask_once(args.prompt)
        return 0

    print("LFM2.5 CModel 对话终端已就绪（GGUF BPE + CModel session）。")
    _print_help()
    while True:
        try:
            text = input("你> ")
        except EOFError:
            print()
            return 0
        if text in {"/exit", "/quit"}:
            return 0
        if text == "/help":
            _print_help()
            continue
        if text == "/clear":
            chat.clear()
            print("聊天历史已清除。")
            continue
        if not text:
            continue
        try:
            ask_once(text)
        except LFM2CModelChatError as error:
            print(f"LFM2 CModel 错误: {error}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return run_terminal(parse_args(argv))
    except LFM2CModelChatError as error:
        print(f"lfm2_cmodel_chat: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
