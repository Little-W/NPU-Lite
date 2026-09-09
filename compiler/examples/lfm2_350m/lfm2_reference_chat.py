#!/usr/bin/env python3
"""Interactive native-GGUF float32 reference chat for LFM2.5-350M.

The terminal deliberately delegates all tokenizer and ChatML construction to
``lfm2_cmodel_chat``.  Its model-side operation is different: every greedy
token is calculated by ``LFM2Reference.predict_next_token()`` directly from
the checkpoint's native Q4_0/Q6_K tensors.  It neither starts the CModel nor
interprets generated NPU commands.

The reference recomputes the retained causal prefix for each generated token.
That keeps the implementation simple and makes it useful as a numerical
diagnostic for the compiler/CModel path, but makes host timing unsuitable as
an NPU performance result.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any


_HERE = Path(__file__).resolve().parent
_TVM_BACKEND = _HERE.parent.parent / "tvm_backend"
if str(_TVM_BACKEND) not in sys.path:
    sys.path.insert(0, str(_TVM_BACKEND))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import lfm2_reference_calibrate
import lfm2_cmodel_chat as chatml


DEFAULT_MAX_NEW_TOKENS = 8
DEFAULT_VOCABULARY_CHUNK = 2048


class LFM2ReferenceChatError(RuntimeError):
    """The reference terminal or its bounded ChatML request is invalid."""


@dataclasses.dataclass(frozen=True)
class ReferenceTurnResult:
    """One fully native-GGUF greedy decoding turn.

    ``raw_token_ids`` includes a terminal marker when the model generated one;
    ``assistant_token_ids`` excludes it because ChatML owns that delimiter when
    the next user turn is rendered.
    """

    prompt_token_ids: tuple[int, ...]
    raw_token_ids: tuple[int, ...]
    assistant_token_ids: tuple[int, ...]
    next_token_id: int
    host_wall_seconds: float
    stopped: bool


class LFM2ReferenceChat:
    """Bounded multi-turn ChatML state backed by native GGUF execution."""

    def __init__(
        self,
        tokenizer: chatml.LFM2Tokenizer,
        reference: Any,
        *,
        maximum_new_tokens: int,
        maximum_context_tokens: int,
        vocabulary_chunk: int = DEFAULT_VOCABULARY_CHUNK,
        system_prompt: str | None = None,
    ) -> None:
        if maximum_new_tokens < 1:
            raise LFM2ReferenceChatError("maximum new token count must be positive")
        if maximum_context_tokens < maximum_new_tokens:
            raise LFM2ReferenceChatError(
                "maximum context token count must cover the requested generation"
            )
        if vocabulary_chunk < 16:
            raise LFM2ReferenceChatError("vocabulary chunk must be at least 16")
        metadata = getattr(getattr(reference, "model", None), "metadata", {})
        reference_vocab = metadata.get("lfm2.vocab_size")
        if (
            isinstance(reference_vocab, bool)
            or not isinstance(reference_vocab, int)
            or reference_vocab != tokenizer.vocabulary_size
        ):
            raise LFM2ReferenceChatError(
                "GGUF tokenizer vocabulary differs from the native reference model"
            )
        if not callable(getattr(reference, "predict_next_token", None)):
            raise LFM2ReferenceChatError(
                "native reference does not provide predict_next_token()"
            )
        self.tokenizer = tokenizer
        self.reference = reference
        self.maximum_new_tokens = maximum_new_tokens
        self.maximum_context_tokens = maximum_context_tokens
        self.vocabulary_chunk = vocabulary_chunk
        self.system_prompt = system_prompt
        self.messages: list[chatml.ChatMessage] = []
        self.clear()

    def clear(self) -> None:
        """Discard completed turns and retain only the configured system turn."""

        self.messages = []
        if self.system_prompt:
            self.messages.append(
                chatml.ChatMessage(role="system", text=self.system_prompt)
            )

    def _trim_for_generation(
        self, candidate: list[chatml.ChatMessage]
    ) -> tuple[list[chatml.ChatMessage], list[int]]:
        """Reserve room for all requested token predictions before executing."""

        prompt_budget = self.maximum_context_tokens - self.maximum_new_tokens + 1
        try:
            return chatml.trim_chat_history(
                self.tokenizer, candidate, prompt_budget
            )
        except chatml.LFM2CModelChatError as error:
            raise LFM2ReferenceChatError(
                str(error).replace("bounded CModel context", "bounded reference context")
            ) from error

    def _next_token(self, token_ids: Sequence[int]) -> int:
        try:
            token = self.reference.predict_next_token(
                token_ids, vocabulary_chunk=self.vocabulary_chunk
            )
        except lfm2_reference_calibrate.LFM2CalibrationError as error:
            raise LFM2ReferenceChatError(f"native GGUF execution failed: {error}") from error
        if isinstance(token, bool) or not isinstance(token, int):
            raise LFM2ReferenceChatError("native reference returned a non-integer token")
        if token < 0 or token >= self.tokenizer.vocabulary_size:
            raise LFM2ReferenceChatError(
                "native reference returned a token outside the GGUF vocabulary"
            )
        return token

    def ask(
        self,
        text: str,
        on_text: Callable[[str], None] | None = None,
    ) -> tuple[str, ReferenceTurnResult]:
        """Run one greedy ChatML turn and commit it only after full completion."""

        if not isinstance(text, str) or not text.strip():
            raise LFM2ReferenceChatError("chat input must not be empty")
        candidate = [*self.messages, chatml.ChatMessage(role="user", text=text)]
        candidate, prompt = self._trim_for_generation(candidate)
        raw_tokens: list[int] = []
        assistant_tokens: list[int] = []
        rendered = ""
        stream = chatml.TokenTextStream(self.tokenizer)
        stopped = False
        started = time.monotonic()
        try:
            for _index in range(self.maximum_new_tokens):
                input_ids = [*prompt, *assistant_tokens]
                token = self._next_token(input_ids)
                raw_tokens.append(token)
                if token in self.tokenizer.eos_token_ids or token == self.tokenizer.im_end_token_id:
                    stopped = True
                    break
                assistant_tokens.append(token)
                piece = stream.feed(token)
                rendered += piece
                if piece and on_text is not None:
                    on_text(piece)
        except BaseException:
            # ``self.messages`` remains unchanged, so an interrupted reference
            # run cannot leave partial assistant tokens in a later ChatML turn.
            raise
        tail = stream.finish()
        rendered += tail
        if tail and on_text is not None:
            on_text(tail)
        if not raw_tokens:
            raise LFM2ReferenceChatError("native reference did not generate a token")
        result = ReferenceTurnResult(
            prompt_token_ids=tuple(prompt),
            raw_token_ids=tuple(raw_tokens),
            assistant_token_ids=tuple(assistant_tokens),
            next_token_id=raw_tokens[0],
            host_wall_seconds=time.monotonic() - started,
            stopped=stopped,
        )
        self.messages = [
            *candidate,
            chatml.ChatMessage(role="assistant", token_ids=tuple(assistant_tokens)),
        ]
        return rendered, result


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


def _resolve_maximum_context_tokens(
    requested_context_tokens: int | None, model_context_tokens: object
) -> int:
    """Resolve the chat budget without silently shrinking a GGUF context.

    The GGUF context declaration is the architecture limit.  A development
    frontend may request a smaller retained history explicitly, but an omitted
    command-line option must not turn a long generation request into a
    one-token prompt budget merely because an arbitrary UI default was small.
    """

    if isinstance(model_context_tokens, bool) or not isinstance(
        model_context_tokens, int
    ) or model_context_tokens < 1:
        raise LFM2ReferenceChatError(
            "GGUF LFM2 context length metadata is malformed"
        )
    if requested_context_tokens is None:
        return model_context_tokens
    if requested_context_tokens > model_context_tokens:
        raise LFM2ReferenceChatError(
            f"requested {requested_context_tokens} context tokens exceeds GGUF limit "
            f"{model_context_tokens}"
        )
    return requested_context_tokens


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=_path_argument, help="LFM2 GGUF")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="native PyTorch reference device (default: cpu)",
    )
    parser.add_argument(
        "--max-new-tokens", type=_positive_int, default=DEFAULT_MAX_NEW_TOKENS
    )
    parser.add_argument(
        "--max-context-tokens",
        type=_positive_int,
        default=None,
        help=(
            "bounded retained ChatML token count including generated prefix "
            "(default: GGUF-declared LFM2 context limit)"
        ),
    )
    parser.add_argument(
        "--vocabulary-chunk",
        type=_positive_int,
        default=DEFAULT_VOCABULARY_CHUNK,
        help="native Q6_K LM-head rows decoded per reduction chunk",
    )
    parser.add_argument("--system-prompt")
    parser.add_argument("--prompt", help="run one user turn and exit")
    return parser.parse_args(argv)


def _print_help() -> None:
    print("输入任意文字开始 LFM2.5 原生 GGUF reference 对话。")
    print("  /clear  清除聊天历史")
    print("  /help   显示此帮助")
    print("  /exit   退出")


def _make_chat(args: argparse.Namespace) -> LFM2ReferenceChat:
    tokenizer = chatml.load_lfm2_tokenizer(args.model)
    try:
        reference = lfm2_reference_calibrate.LFM2Reference(
            args.model, device=args.device
        )
    except lfm2_reference_calibrate.LFM2CalibrationError as error:
        raise LFM2ReferenceChatError(
            f"cannot initialize native GGUF reference: {error}"
        ) from error
    maximum_context_tokens = _resolve_maximum_context_tokens(
        args.max_context_tokens,
        reference.model.metadata.get("lfm2.context_length"),
    )
    return LFM2ReferenceChat(
        tokenizer,
        reference,
        maximum_new_tokens=args.max_new_tokens,
        maximum_context_tokens=maximum_context_tokens,
        vocabulary_chunk=args.vocabulary_chunk,
        system_prompt=args.system_prompt,
    )


def _print_turn_summary(result: ReferenceTurnResult) -> None:
    raw_ids = ",".join(str(token) for token in result.raw_token_ids)
    print(
        "[Reference] raw_ids="
        + raw_ids
        + f" next_token={result.next_token_id}"
        + f" prompt_tokens={len(result.prompt_token_ids)}"
        + f" generated_tokens={len(result.raw_token_ids)}"
        + f" host_wall_s={result.host_wall_seconds:.6f}"
        + (" stopped_by_terminal=1" if result.stopped else "")
    )


def run_terminal(args: argparse.Namespace) -> int:
    chat = _make_chat(args)

    def ask_once(text: str) -> None:
        print("LFM2> ", end="", flush=True)
        reply, result = chat.ask(text, lambda piece: print(piece, end="", flush=True))
        if not reply:
            print("(空响应)", end="")
        print()
        _print_turn_summary(result)

    if args.prompt is not None:
        ask_once(args.prompt)
        return 0

    print(
        "LFM2.5 原生 GGUF reference 对话终端已就绪 "
        f"(device={args.device}，逐 token 重算完整保留前缀)。"
    )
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
        except (LFM2ReferenceChatError, chatml.LFM2CModelChatError) as error:
            print(f"LFM2 reference 错误: {error}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return run_terminal(parse_args(argv))
    except (LFM2ReferenceChatError, chatml.LFM2CModelChatError) as error:
        print(f"lfm2_reference_chat: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
