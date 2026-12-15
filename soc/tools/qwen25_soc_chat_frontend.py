#!/usr/bin/env python3
"""Interactive terminal for the Qwen2.5 full-model RV64 SoC simulation.

Text tokenization and token decoding stay on the simulation host.  The token
IDs themselves cross the simulated UART and are consumed by the bare-metal
RV64 program, so the model execution, KV state, NPU driver and interrupt path
remain inside one persistent SoC simulation.
"""

from __future__ import annotations

import argparse
import codecs
import json
import math
import os
import re
import struct
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence, TextIO


READY_PREFIX = "SOC_QWEN25_CHAT_READY "
TOKEN_PREFIX = "SOC_QWEN25_CHAT_TOKEN "
TURN_END_PREFIX = "SOC_QWEN25_CHAT_TURN_END "
ERROR_PREFIXES = (
    "SOC_QWEN25_CHAT_FAIL",
    "VERILATOR_SOC_QWEN25_CHAT_FAIL",
    "VERILATOR_SOC_QWEN25_CHAT_TIMEOUT",
    "VERILATOR_SOC_QWEN25_CHAT_SETUP_FAIL",
    "VERILATOR_SOC_QWEN25_CHAT_PROTOCOL_FAIL",
)
TOKEN_RE = re.compile(r"(?:^| )token=(\d+)(?: |$)")
TOKEN_INDEX_RE = re.compile(r"(?:^| )index=(\d+)(?: |$)")
INTEGER_FIELD_RE = re.compile(r"\b([a-z_]+)=(\d+)\b")
Q25FUL1_MAGIC = b"Q25FUL1\0"
Q25FUL2_MAGIC = b"Q25FUL2\0"
Q25FUL1_FLAG_POSITION_SPECIALIZED = 1 << 0
Q25FUL1_FLAG_KV_RING = 1 << 1
Q25FUL1_FLAG_REUSABLE_CONTEXT = 1 << 2
Q25FUL1_FLAG_ONLINE_SOFTMAX_PV = 1 << 3
Q25FUL2_DESCRIPTOR_MAGIC = b"Q25CTX2\0"
Q25FUL2_DESCRIPTOR_BYTES = 256
Q25FUL2_PREFILL_ENTRY_MAGIC = b"NPUPRF1\0"
Q25FUL2_PREFILL_ENTRY_OFFSET = 136
Q25FUL2_DESCRIPTOR_CONTEXT_PATCHED = 1 << 0
Q25FUL2_DESCRIPTOR_KV_RING = 1 << 1
Q25FUL2_DESCRIPTOR_ONLINE = 1 << 2
Q25FUL2_CONTEXT_META_FIELD = 53
Q25FUL2_ONLINE_SOFTMAX_PV_FIELD = 49
Q25FUL2_INT16_DTYPE_CODE = 3
Q25FUL2_CONTEXT_PATCH_MAGIC = 0x00C025A7
Q25FUL2_CONTEXT_LOOP_MAGIC = 0x00C025B0
HARDWARE_CONTEXT_MAX_TOKENS = 262_144
DEFAULT_CONTEXT_TOKENS = 32_768


class SocChatError(RuntimeError):
    """The host/frontend UART contract or SoC simulation failed."""


def parse_integer_fields(line: str) -> dict[str, int]:
    return {name: int(value) for name, value in INTEGER_FIELD_RE.findall(line)}


def turn_generation_limit(
    capacity: int, processed_tokens: int, prompt_delta_tokens: int, requested: int
) -> int:
    available_programs = capacity - processed_tokens
    if prompt_delta_tokens <= 0 or prompt_delta_tokens > available_programs:
        return 0
    # The final prompt-position program produces the first response token.
    return min(requested, available_programs - prompt_delta_tokens + 1)


def build_turn_command(delta: Sequence[int], max_new_tokens: int) -> str:
    """Encode one host command using the simulator parser's field order.

    The simulator accepts ``maximum_new_tokens`` then ``input_count`` and
    rewrites that header to the firmware UART order (input count first).
    Keeping this serializer separate makes the two sides of the bridge
    explicit and prevents the limits from being accidentally swapped.
    """

    if not delta:
        raise SocChatError("cannot send an empty UART token delta")
    if max_new_tokens <= 0:
        raise SocChatError("maximum new token count must be positive")
    wire = " ".join(str(int(token)) for token in delta)
    return f"T {max_new_tokens} {len(delta)} {wire}"


def parse_chat_token_line(line: str, expected_index: int) -> int | None:
    """Parse one UART token record and ignore a mirrored duplicate.

    The SoC UART path can mirror a completed telemetry line.  Token values may
    legitimately repeat, so deduplicating by token value is incorrect.  The
    firmware's monotonically increasing ``index`` is the stable identity of a
    generated token and lets the host discard only a repeated record.
    """
    token_match = TOKEN_RE.search(line)
    index_match = TOKEN_INDEX_RE.search(line)
    if token_match is None or index_match is None:
        raise SocChatError(f"invalid token record: {line}")
    index = int(index_match.group(1))
    if index < expected_index:
        return None
    if index != expected_index:
        raise SocChatError(
            f"out-of-order token record index={index} expected={expected_index}"
        )
    return int(token_match.group(1))


def inspect_q25ful1_details(path: Path) -> dict[str, int]:
    manifest_path = path.with_name("manifest.json")
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise SocChatError(
                f"cannot read package manifest {manifest_path}: {error}"
            ) from error
        if manifest.get("structural_compile_only") is True:
            stage = manifest.get("fail_closed_at", "unknown")
            raise SocChatError(
                "package is structural-compile-only and cannot run SoC chat "
                f"(fail_closed_at={stage})"
            )
        if manifest.get("whole_token_capability") is False:
            stage = manifest.get("fail_closed_at", "unknown")
            raise SocChatError(
                "package does not advertise whole-token capability and cannot "
                f"run SoC chat (fail_closed_at={stage})"
            )
    raw = path.read_bytes()
    header = raw[:256]
    if len(header) < 24:
        raise SocChatError(f"Q25FUL1 header is truncated: {path}")
    magic, version, header_bytes, record_bytes, position_count = struct.unpack(
        "<8s4I", header[:24]
    )
    reusable = magic == Q25FUL2_MAGIC
    if (
        magic not in (Q25FUL1_MAGIC, Q25FUL2_MAGIC)
        or version != (2 if reusable else 1)
        or header_bytes != 256
        or record_bytes != (256 if reusable else 64)
    ):
        raise SocChatError(f"package is not Q25FUL1 version 1: {path}")
    if position_count < 2 and not reusable:
        raise SocChatError(
            f"package contains only {position_count} position program; "
            "a ChatML prompt requires a multi-position Q25FUL1 package"
        )
    if position_count > HARDWARE_CONTEXT_MAX_TOKENS:
        raise SocChatError(
            f"package position count exceeds {HARDWARE_CONTEXT_MAX_TOKENS}"
        )
    kv_capacity = struct.unpack_from("<I", header, 28)[0] if len(header) >= 32 else position_count
    if not 1 <= kv_capacity <= HARDWARE_CONTEXT_MAX_TOKENS:
        raise SocChatError(
            f"package KV capacity exceeds {HARDWARE_CONTEXT_MAX_TOKENS}"
        )
    details = {
        "position_count": position_count,
        "kv_capacity_tokens": kv_capacity,
        "flags": struct.unpack_from("<I", header, 64)[0] if len(header) >= 68 else 0,
        "reusable_context": int(
            len(header) >= 68
            and bool(struct.unpack_from("<I", header, 64)[0] & Q25FUL1_FLAG_REUSABLE_CONTEXT)
        ),
        "format_version": version,
    }
    if not reusable:
        return details

    flags = details["flags"]
    if flags & (
        Q25FUL1_FLAG_REUSABLE_CONTEXT
        | Q25FUL1_FLAG_KV_RING
        | Q25FUL1_FLAG_ONLINE_SOFTMAX_PV
    ) != (
        Q25FUL1_FLAG_REUSABLE_CONTEXT
        | Q25FUL1_FLAG_KV_RING
        | Q25FUL1_FLAG_ONLINE_SOFTMAX_PV
    ):
        raise SocChatError(
            "Q25FUL2 package flags do not advertise reusable KV and online attention"
        )
    if len(raw) < 256:
        raise SocChatError("Q25FUL2 package header is truncated")
    total_bytes = struct.unpack_from("<Q", header, 72)[0]
    descriptor_offset = struct.unpack_from("<Q", header, 80)[0]
    command_offset = struct.unpack_from("<Q", header, 88)[0]
    if (
        total_bytes != len(raw)
        or descriptor_offset + Q25FUL2_DESCRIPTOR_BYTES > total_bytes
        or command_offset > total_bytes
    ):
        raise SocChatError("Q25FUL2 descriptor or command range is outside the package")
    descriptor = raw[descriptor_offset:descriptor_offset + Q25FUL2_DESCRIPTOR_BYTES]
    if len(descriptor) != Q25FUL2_DESCRIPTOR_BYTES:
        raise SocChatError("Q25FUL2 descriptor is truncated")
    dmagic, dversion, dbytes, dflags = struct.unpack_from("<8s3I", descriptor, 0)
    command_count = struct.unpack_from("<I", descriptor, 52)[0]
    descriptor_command_offset = struct.unpack_from("<Q", descriptor, 64)[0]
    descriptor_command_bytes = struct.unpack_from("<Q", descriptor, 72)[0]
    if (
        dmagic != Q25FUL2_DESCRIPTOR_MAGIC
        or dversion != 2
        or dbytes != Q25FUL2_DESCRIPTOR_BYTES
        or dflags & (
            Q25FUL2_DESCRIPTOR_CONTEXT_PATCHED
            | Q25FUL2_DESCRIPTOR_KV_RING
            | Q25FUL2_DESCRIPTOR_ONLINE
        ) != (
            Q25FUL2_DESCRIPTOR_CONTEXT_PATCHED
            | Q25FUL2_DESCRIPTOR_KV_RING
            | Q25FUL2_DESCRIPTOR_ONLINE
        )
        or command_count == 0
        or descriptor_command_offset != command_offset
        or descriptor_command_bytes != command_count * 16
        or descriptor_command_offset + descriptor_command_bytes > total_bytes
    ):
        raise SocChatError("Q25FUL2 descriptor does not describe a reusable command graph")
    patch_count = 0
    online_count = 0
    loop_end_index: int | None = None
    command_count_int = int(descriptor_command_bytes // 16)
    for command_index in range(command_count_int):
        offset = int(descriptor_command_offset) + command_index * 16
        low, high = struct.unpack_from("<QQ", raw, offset)
        field = (high >> 58) & 0x3F
        if field == Q25FUL2_ONLINE_SOFTMAX_PV_FIELD:
            online_count += 1
        elif field == Q25FUL2_CONTEXT_META_FIELD:
            marker = (high >> 16) & 0xFF
            if marker == 0x01:
                if (
                    ((low >> 48) & 0xFFFF) == 0
                    or ((low >> 32) & 0xFFFF) != 0
                    or (high & 0x3FFF) != 0
                    or ((high >> 24) & 0xFFFFFF) != 0
                ):
                    raise SocChatError("Q25FUL2 command graph has malformed CONTEXT_GUARD")
            elif marker == 0x02:
                encoded_wrap_log2 = (low >> 32) & 0xFF
                if (
                    low & 0xFFFFFF != Q25FUL2_CONTEXT_PATCH_MAGIC
                    or (low >> 24) & 0xFF
                    or (high >> 24) & 0xFFFFFF
                    or (high & 0x3) > 2
                    or (encoded_wrap_log2 & 0x7F) > 18
                    or (encoded_wrap_log2 & 0x80 and loop_end_index is None)
                    or ((low >> 48) == 0 and (high & 0x3) != 2)
                ):
                    raise SocChatError("Q25FUL2 command graph has malformed CONTEXT_PATCH")
                if (high & 0x3) == 2:
                    if command_index + 1 >= command_count_int:
                        raise SocChatError(
                            "Q25FUL2 online length patch has no successor command"
                        )
                    next_low, next_high = struct.unpack_from("<QQ", raw, offset + 16)
                    if (
                        ((next_high >> 58) & 0x3F) != Q25FUL2_ONLINE_SOFTMAX_PV_FIELD
                        or ((next_high >> 16) & 0x3) != Q25FUL2_INT16_DTYPE_CODE
                        or (next_low & 0x1) == 0
                    ):
                        raise SocChatError(
                            "Q25FUL2 online length patch must precede INT16 ONLINE_SOFTMAX_PV"
                        )
                patch_count += 1
            elif marker == 0x03:
                body_commands = (low >> 48) & 0xFFFF
                chunk_log2 = (low >> 32) & 0xFF
                if (
                    loop_end_index is not None
                    or low & 0xFFFFFF != Q25FUL2_CONTEXT_LOOP_MAGIC
                    or body_commands == 0
                    or not 1 <= chunk_log2 <= 18
                    or (low >> 24) & 0xFF
                    or high & 0xFFFF
                    or (high >> 24) & 0xFFFFFF
                    or command_index + body_commands + 1 >= command_count_int
                ):
                    raise SocChatError("Q25FUL2 command graph has malformed CONTEXT_LOOP_BEGIN")
                loop_end_index = command_index + body_commands + 1
            elif marker == 0x04:
                if (
                    loop_end_index != command_index
                    or low & 0xFFFFFF != Q25FUL2_CONTEXT_LOOP_MAGIC
                    or low >> 24
                    or high & 0xFFFF
                    or (high >> 24) & 0xFFFFFF
                ):
                    raise SocChatError("Q25FUL2 command graph has malformed CONTEXT_LOOP_END")
                loop_end_index = None
            else:
                raise SocChatError("Q25FUL2 command graph has unknown context metadata")
    if loop_end_index is not None:
        raise SocChatError("Q25FUL2 command graph has unterminated CONTEXT_LOOP_BEGIN")
    if patch_count == 0 or online_count == 0:
        raise SocChatError(
            "Q25FUL2 command graph must contain CONTEXT_PATCH and ONLINE_SOFTMAX_PV"
        )
    prefill_ext = descriptor[Q25FUL2_PREFILL_ENTRY_OFFSET:Q25FUL2_PREFILL_ENTRY_OFFSET + 32]
    prefill_command_count = 0
    if any(prefill_ext):
        pmagic, pversion, prefill_command_count = struct.unpack_from("<8sII", prefill_ext, 0)
        if (
            pmagic != Q25FUL2_PREFILL_ENTRY_MAGIC
            or pversion != 1
            or any(prefill_ext[16:])
            or not (3 <= prefill_command_count < command_count_int)
        ):
            raise SocChatError("Q25FUL2 descriptor has malformed prefill entry extension")
    details["reusable_command_graph"] = 1
    details["context_patch_count"] = patch_count
    details["online_softmax_pv_count"] = online_count
    details["prefill_command_count"] = prefill_command_count
    details["prefill_lm_head_skip_supported"] = int(prefill_command_count > 0)
    return details


def inspect_q25ful1(path: Path) -> int:
    return inspect_q25ful1_details(path)["position_count"]


def validate_requested_context(package_details: dict[str, int], requested: int) -> None:
    """Reject requests that exceed the executable graph advertised by Q25FUL1."""

    package_positions = package_details["position_count"]
    if package_details.get("reusable_context", 0) != 0:
        if requested > package_details["kv_capacity_tokens"]:
            raise SocChatError(
                f"requested context {requested} exceeds package KV capacity "
                f"{package_details['kv_capacity_tokens']}"
            )
        return
    if requested <= package_positions:
        return
    if package_details.get("reusable_context", 0) == 0:
        raise SocChatError(
            "Q25FUL1 is position-specialized and contains only "
            f"{package_positions} executable positions; requested {requested}. "
            "A reusable context graph and runtime descriptor patching are "
            "required for 32K sessions."
        )
    raise SocChatError(
        "Q25FUL1 advertises reusable context, but this Q25FUL1 runtime does "
        "not implement the reusable command graph"
    )


def effective_context_capacity(
    package_details: dict[str, int], requested: int, ready_position_count: int
) -> int:
    """Return the context capacity usable by the interactive session.

    Q25FUL1 reports the number of position-specialized programs in its ready
    line.  Q25FUL2 deliberately reports one reusable program even though its
    KV ring covers the advertised capacity; treating that marker as a token
    limit would make every reusable 32K package unusable from the terminal.
    """

    package_capacity = package_details["kv_capacity_tokens"]
    if package_details.get("reusable_context", 0) != 0:
        return min(requested, package_capacity)
    return min(
        requested,
        package_details["position_count"],
        package_capacity,
        ready_position_count,
    )


@dataclass
class ConversationState:
    """Track precisely which token IDs already have KV entries in the SoC."""

    system_prompt: str
    messages: list[dict[str, str]] = field(default_factory=list)
    processed_ids: list[int] = field(default_factory=list)
    pending_user: str | None = None
    pending_delta: list[int] = field(default_factory=list)
    exact_history_ids: list[int] = field(default_factory=list)

    def clear(self) -> None:
        self.messages.clear()
        self.processed_ids.clear()
        self.pending_user = None
        self.pending_delta.clear()
        self.exact_history_ids.clear()

    def begin_turn(self, tokenizer: Any, user_text: str) -> list[int]:
        if self.pending_user is not None:
            raise SocChatError("previous turn has not completed")
        candidate = list(self.messages)
        candidate.append({"role": "user", "content": user_text})
        templated = []
        if self.system_prompt:
            templated.append({"role": "system", "content": self.system_prompt})
        templated.extend(candidate)
        try:
            encoded = tokenizer.apply_chat_template(
                templated, tokenize=True, add_generation_prompt=True
            )
        except ImportError as error:
            # Transformers keeps the Qwen template in a Jinja dependency.  The
            # SoC front-end only needs the no-tools ChatML subset, so retain a
            # deterministic fallback for minimal deployment environments where
            # installing jinja2 is undesirable.  Keep the exact separators and
            # generation prompt used by tokenizer_config.json.
            if "jinja" not in str(error).lower():
                raise
            chatml = []
            if not templated or templated[0].get("role") != "system":
                chatml.append(
                    "<|im_start|>system\n"
                    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
                    "<|im_end|>\n"
                )
            for message in templated:
                role = message["role"]
                if role not in ("system", "user", "assistant"):
                    raise SocChatError(f"unsupported ChatML role: {role}")
                chatml.append(
                    f"<|im_start|>{role}\n{message['content']}<|im_end|>\n"
                )
            chatml.append("<|im_start|>assistant\n")
            encoded = tokenizer.encode("".join(chatml), add_special_tokens=False)
        # Recent Transformers returns a BatchEncoding by default, while older
        # versions return the raw token-id list.  The UART protocol needs the
        # input_ids vector in either case; iterating BatchEncoding itself
        # yields the string key ``input_ids`` and used to crash the terminal
        # before the first command was sent.
        if hasattr(encoded, "get") and encoded.get("input_ids") is not None:
            full_ids = list(encoded["input_ids"])
        else:
            full_ids = list(encoded)
        if full_ids and isinstance(full_ids[0], (list, tuple)):
            if len(full_ids) != 1:
                raise SocChatError("chat template returned batched input_ids")
            full_ids = list(full_ids[0])
        if full_ids[: len(self.processed_ids)] == self.processed_ids:
            delta = [int(token) for token in full_ids[len(self.processed_ids) :]]
        else:
            # Real BPE tokenizers are not strictly invertible across
            # decode()->re-encode() boundaries (e.g., split Chinese UTF-8 or
            # whitespace merges). When the persistent KV prefix matches our
            # recorded exact token history, build the append-only ChatML delta
            # directly from the unconsumed last generated token.
            encode_fn = getattr(tokenizer, "encode", None)
            convert_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
            im_end_id = convert_fn("<|im_end|>") if callable(convert_fn) else None
            if (
                callable(encode_fn)
                and isinstance(im_end_id, int)
                and im_end_id >= 0
                and len(self.exact_history_ids) == len(self.processed_ids) + 1
                and self.exact_history_ids[:-1] == self.processed_ids
            ):
                last_token = int(self.exact_history_ids[-1])
                closing = "\n" if last_token == im_end_id else "<|im_end|>\n"
                suffix_text = (
                    f"{closing}<|im_start|>user\n{user_text}<|im_end|>\n"
                    "<|im_start|>assistant\n"
                )
                suffix_ids = [
                    int(token)
                    for token in encode_fn(suffix_text, add_special_tokens=False)
                ]
                delta = [last_token, *suffix_ids]
            else:
                raise SocChatError(
                    "tokenized history no longer matches the persistent SoC KV prefix; "
                    "use /clear before continuing"
                )
        if not delta:
            raise SocChatError("chat template produced an empty UART token delta")
        self.pending_user = user_text
        self.pending_delta = delta
        return delta

    def finish_turn(self, generated_ids: Sequence[int], assistant_text: str) -> None:
        if self.pending_user is None or not generated_ids:
            raise SocChatError("cannot commit an incomplete SoC turn")
        # The last generated token is visible to the user but has not yet been
        # presented as an input to the next position program.  It therefore
        # remains at the head of the following turn's UART delta.
        self.processed_ids.extend(self.pending_delta)
        self.processed_ids.extend(int(token) for token in generated_ids[:-1])
        if self.exact_history_ids:
            # pending_delta[0] repeats exact_history_ids[-1] (the unconsumed
            # final token from the previous turn).
            self.exact_history_ids.extend(int(token) for token in self.pending_delta[1:])
        else:
            self.exact_history_ids.extend(int(token) for token in self.pending_delta)
        self.exact_history_ids.extend(int(token) for token in generated_ids)
        self.messages.append({"role": "user", "content": self.pending_user})
        self.messages.append({"role": "assistant", "content": assistant_text})
        self.pending_user = None
        self.pending_delta.clear()


class IncrementalDecoder:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.tokens: list[int] = []
        self.text = ""

    def push(self, token: int) -> str:
        self.tokens.append(token)
        decoded = self.tokenizer.decode(
            self.tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        # Byte-level token 的末尾可能只是一个中文字符的前几个 UTF-8 字节。
        # tokenizer 暂以 U+FFFD 表示它；完整字节到达前不能把它发往终端，
        # 否则下次正确解码会改写已经显示的前缀，也会污染后续会话文本。
        return self._emit(decoded.rstrip("\ufffd"))

    def finish(self) -> str:
        """Flush a genuinely incomplete final character only at turn end."""

        return self._emit(self.tokenizer.decode(
            self.tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ))

    def _emit(self, decoded: str) -> str:
        if decoded.startswith(self.text):
            suffix = decoded[len(self.text) :]
        else:
            raise SocChatError(
                "incremental tokenizer output changed text already sent to UART terminal"
            )
        self.text = decoded
        return suffix


def _next_line(process: subprocess.Popen[str], log: TextIO) -> str:
    assert process.stdout is not None
    line = process.stdout.readline()
    if line:
        log.write(line)
        log.flush()
        return line.rstrip("\n")
    status = process.poll()
    path = getattr(process, "uart_stderr_path", None)
    raise SocChatError(
        "SoC simulator closed its UART stream"
        + ("" if status is None else f" (exit={status})")
        + (f"; simulator diagnostics: {path}" if path is not None else "")
    )


def _wait_ready(process: subprocess.Popen[str], log: TextIO) -> dict[str, int]:
    while True:
        line = _next_line(process, log)
        if line.startswith(READY_PREFIX):
            return parse_integer_fields(line)
        if line.startswith(ERROR_PREFIXES):
            raise SocChatError(line)


def _send(process: subprocess.Popen[str], payload: str) -> None:
    if process.stdin is None:
        raise SocChatError("SoC simulator UART input pipe is unavailable")
    process.stdin.write(payload + "\n")
    process.stdin.flush()


def _run_turn(
    process: subprocess.Popen[str],
    log: TextIO,
    delta: Sequence[int],
    max_new_tokens: int,
    tokenizer: Any,
    clock_mhz: float = 200.0,
    require_uart_text: bool = False,
) -> tuple[list[int], str, dict[str, int]]:
    _send(process, build_turn_command(delta, max_new_tokens))
    decoder = IncrementalDecoder(tokenizer)
    generated: list[int] = []
    byte_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    uart_mode: bool | None = None
    uart_text = ""
    uart_tokens = 0
    uart_elapsed = 0
    uart_first_elapsed = 0
    uart_first_tokens = 0
    uart_complete_tokens = 0
    uart_visible_elapsed = 0
    summary: dict[str, int] | None = None
    print("Qwen> ", end="", flush=True)
    while summary is None:
        line = _next_line(process, log)
        if line.startswith(TOKEN_PREFIX):
            token = parse_chat_token_line(line, len(generated))
            if token is None:
                continue
            generated.append(token)
            expected_piece = decoder.push(token)
            fields = parse_integer_fields(line)
            is_uart = fields.get("uart_text", 0) == 1
            if (require_uart_text and not is_uart) or (uart_mode is not None and uart_mode != is_uart):
                raise SocChatError("UART text source changed or required CPU text is missing")
            uart_mode = is_uart
            if is_uart:
                encoded = re.search(r"\btext_hex=([0-9a-f]*)(?: |$)", line)
                if encoded is None:
                    raise SocChatError("UART text payload is missing")
                try:
                    raw = bytes.fromhex(encoded.group(1))
                except ValueError as error:
                    raise SocChatError("invalid UART text bytes") from error
                elapsed = fields.get("text_elapsed_cycles", -1)
                if fields.get("text_bytes") != len(raw) or elapsed < uart_elapsed or (raw and not elapsed):
                    raise SocChatError("invalid UART byte count or completion time")
                if raw:
                    uart_tokens += 1
                uart_elapsed = elapsed
                piece = byte_decoder.decode(raw, final=False)
                if piece:
                    if uart_first_elapsed == 0:
                        uart_first_elapsed = elapsed
                        uart_first_tokens = uart_tokens
                    uart_complete_tokens = uart_tokens
                    uart_visible_elapsed = elapsed
                uart_text += piece
            else:
                piece = expected_piece
            if piece:
                print(piece, end="", flush=True)
        elif line.startswith(TURN_END_PREFIX):
            summary = parse_integer_fields(line)
        elif line.startswith(ERROR_PREFIXES):
            raise SocChatError(line)
    if uart_mode and summary.get("generated_tokens") != len(generated):
        raise SocChatError("UART text frames do not cover the complete generated turn")
    tail = decoder.finish()
    if uart_mode:
        if byte_decoder.getstate()[0] and summary.get("stopped_on_eos"):
            raise SocChatError("SoC response ended on EOS with incomplete UTF-8 bytes")
        tail = byte_decoder.decode(b"", final=True)
        uart_text += tail
        if uart_text != decoder.text:
            raise SocChatError("CPU UART text differs from tokenizer reference")
    if tail:
        print(tail, end="", flush=True)
    print()
    wall_cycles = summary.get("wall_cycles", 0)
    token_count = summary.get("generated_tokens", len(generated))
    if uart_mode:
        print("[UART文字完成，包含prefill] " + format_turn_performance(
            uart_visible_elapsed, uart_complete_tokens, summary.get("retained_context", 0), clock_mhz))
        if uart_complete_tokens > uart_first_tokens and uart_visible_elapsed > uart_first_elapsed:
            rate = ((uart_complete_tokens - uart_first_tokens) * clock_mhz * 1_000_000 /
                    (uart_visible_elapsed - uart_first_elapsed))
            print(f"[UART decode] {rate:.6f} token/s")
        summary.update(uart_text=1, uart_text_tokens=uart_complete_tokens,
                       uart_text_elapsed_cycles=uart_visible_elapsed,
                       uart_first_text_cycles=uart_first_elapsed)
    else:
        print(format_turn_performance(wall_cycles, token_count,
                                    summary.get("retained_context", 0), clock_mhz))
    return generated, uart_text if uart_mode else decoder.text, summary


def format_turn_performance(cycles: int, tokens: int, context: int,
                            clock_mhz: float) -> str:
    if not math.isfinite(clock_mhz) or not 0 < clock_mhz <= 1000:
        raise SocChatError("--clock-mhz must be finite and in (0,1000]")
    clock_hz = clock_mhz * 1_000_000.0
    rate = tokens * clock_hz / cycles if cycles else 0.0
    return (f"[SoC] {cycles} cycles, {cycles / clock_hz:.6f} s "
            f"@{clock_mhz:g} MHz, {rate:.6f} token/s, context={context}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-uart-text", action="store_true",
                        help="reject legacy token-ID-only UART diagnostic mode")
    parser.add_argument("--simulator", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--max-context-tokens", type=int, default=DEFAULT_CONTEXT_TOKENS
    )
    parser.add_argument(
        "--system-prompt",
        default="You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
    )
    parser.add_argument(
        "--log", type=Path, default=Path(".work/logs/qwen25_soc_chat_interactive.log")
    )
    parser.add_argument("--max-cycles", type=int, default=1_000_000_000_000)
    parser.add_argument("--progress-cycles", type=int, default=10_000_000)
    parser.add_argument("--clock-mhz", type=float, default=200.0,
                        help="cycle-to-time conversion; does not prove FPGA timing closure")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    format_turn_performance(0, 0, 0, args.clock_mhz)
    if not 1 <= args.max_new_tokens <= 4096:
        raise SocChatError("--max-new-tokens must be in 1..4096")
    if not 1 <= args.max_context_tokens <= HARDWARE_CONTEXT_MAX_TOKENS:
        raise SocChatError(
            "--max-context-tokens must be in "
            f"1..{HARDWARE_CONTEXT_MAX_TOKENS}"
        )
    for path, label in (
        (args.simulator, "simulator"),
        (args.package, "package"),
        (args.tokenizer, "tokenizer"),
    ):
        if not path.exists():
            raise SocChatError(f"{label} is missing: {path}")
    package_details = inspect_q25ful1_details(args.package)
    package_positions = package_details["position_count"]
    validate_requested_context(package_details, args.max_context_tokens)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    state = ConversationState(args.system_prompt)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        {
            "NPU_SOC_QWEN25_INTERACTIVE_PACKAGE": str(args.package.resolve()),
            "NPU_SOC_MAX_CYCLES": str(args.max_cycles),
            "NPU_SOC_PROGRESS_CYCLES": str(args.progress_cycles),
        }
    )
    # RTL TX FIFO debug echo is not wire output and may contain partial UTF-8.
    # Keep it binary and separate; only the timed RX decoder drives the UI.
    stderr_path = args.log.with_suffix(args.log.suffix + ".stderr")
    with args.log.open("w", encoding="utf-8", buffering=1) as log, stderr_path.open("wb") as diagnostics:
        process = subprocess.Popen(
            [str(args.simulator.resolve())],
            cwd=Path(__file__).resolve().parents[2],
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=diagnostics,
            text=True,
            bufsize=1,
        )
        process.uart_stderr_path = stderr_path
        try:
            ready = _wait_ready(process, log)
            if args.require_uart_text and ready.get("uart_text") != 1:
                raise SocChatError("package/firmware lacks CPU UART text output")
            capacity = effective_context_capacity(
                package_details,
                args.max_context_tokens,
                ready.get("position_count", args.max_context_tokens),
            )
            print(
                "Qwen2.5-0.5B-Instruct INT4 SoC 仿真对话终端已就绪"
                "（DDR 时序模型、UART 输入输出、持久 KV 会话）。"
            )
            print(
                "上下文上限: 请求={}，KV容量={}，位置程序={}，当前可执行={} token。".format(
                    args.max_context_tokens,
                    package_details["kv_capacity_tokens"],
                    package_positions,
                    capacity,
                )
            )
            print("输入 /help 查看命令。")
            while True:
                user_text = input("你> ").strip()
                # 后台用文件喂入时没有终端回显；stdout 仍需保留每轮实际问题，便于核验语义。
                if not sys.stdin.isatty():
                    print(user_text, flush=True)
                if not user_text:
                    continue
                if user_text == "/exit":
                    _send(process, "X")
                    break
                if user_text == "/help":
                    print("/clear  清除聊天历史\n/help   显示终端命令\n/exit   退出")
                    continue
                if user_text == "/clear":
                    _send(process, "C")
                    _wait_ready(process, log)
                    state.clear()
                    print("聊天历史和 SoC KV 会话已清除。")
                    continue
                delta = state.begin_turn(tokenizer, user_text)
                turn_max_new_tokens = turn_generation_limit(
                    capacity,
                    len(state.processed_ids),
                    len(delta),
                    args.max_new_tokens,
                )
                if turn_max_new_tokens == 0:
                    state.pending_user = None
                    state.pending_delta.clear()
                    print(f"上下文将超过 SoC position/KV 容量 {capacity}，请使用 /clear。")
                    continue
                generated, answer, _summary = _run_turn(
                    process, log, delta, turn_max_new_tokens, tokenizer, args.clock_mhz,
                    args.require_uart_text,
                )
                state.finish_turn(generated, answer)
                _wait_ready(process, log)
        finally:
            if process.poll() is None:
                try:
                    _send(process, "X")
                    process.wait(timeout=2)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    process.terminate()
                    process.wait(timeout=2)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        print()
        raise SystemExit(130)
    except SocChatError as error:
        print(f"qwen25_soc_chat: {error}", file=sys.stderr)
        raise SystemExit(1)
