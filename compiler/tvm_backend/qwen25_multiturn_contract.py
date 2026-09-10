#!/usr/bin/env python3
"""Validate exact greedy-token contracts for persistent Qwen2.5 sessions."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


FORMAT = "transformer_npu.qwen25_multiturn_oracle_tokens.v1"


class Qwen25MultiturnContractError(ValueError):
    """A token trace cannot serve as an exact multi-turn oracle."""


def _mapping(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise Qwen25MultiturnContractError(f"{location} must be an object")
    return value


def _array(value: Any, location: str) -> list[Any]:
    if not isinstance(value, list):
        raise Qwen25MultiturnContractError(f"{location} must be an array")
    return value


def _integer(value: Any, location: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise Qwen25MultiturnContractError(f"{location} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class OracleTurn:
    index: int
    prompt: str | None
    expected_tokens: tuple[int, ...]


@dataclass(frozen=True)
class OracleContract:
    path: Path
    model: str
    vocabulary_size: int
    history_policy: str
    turns: tuple[OracleTurn, ...]
    runnable_prompt_tokens: bool


@dataclass(frozen=True)
class TokenStep:
    """One NPU token-image launch in an exact persistent-session replay."""

    turn: int
    input_token: int
    emit_uart: bool
    expected_output: int | None


def execution_plan(contract: OracleContract) -> tuple[TokenStep, ...]:
    """Lower a runnable oracle into scalar inputs and UART checkpoints.

    An autoregressive image emits the first assistant token while consuming
    the final prompt token.  Every later assistant token consumes its preceding
    assistant token.  The final token of a turn is therefore consumed as the
    first token of the next turn's delta, which is why the contract validator
    requires that token at the front of every later delta.
    """

    if not contract.runnable_prompt_tokens:
        raise Qwen25MultiturnContractError("oracle lacks runnable prompt token deltas")
    raw = _mapping(json.loads(contract.path.read_text(encoding="utf-8")), str(contract.path))
    steps: list[TokenStep] = []
    for turn, raw_turn in zip(contract.turns, _array(raw.get("turns"), "turns"), strict=True):
        prompt = tuple(_array(_mapping(raw_turn, "turn").get("prompt_delta_token_ids"),
                              "prompt_delta_token_ids"))
        for token in prompt[:-1]:
            steps.append(TokenStep(turn.index, int(token), False, None))
        steps.append(TokenStep(turn.index, int(prompt[-1]), True, turn.expected_tokens[0]))
        for input_token, output_token in zip(
            turn.expected_tokens[:-1], turn.expected_tokens[1:], strict=True
        ):
            steps.append(TokenStep(turn.index, input_token, True, output_token))
    return tuple(steps)


def load_contract(path: Path, *, expected_turns: int | None = None) -> OracleContract:
    path = path.resolve()
    try:
        raw = _mapping(json.loads(path.read_text(encoding="utf-8")), str(path))
    except (OSError, json.JSONDecodeError) as error:
        raise Qwen25MultiturnContractError(f"cannot read {path}: {error}") from error
    if raw.get("format") != FORMAT:
        raise Qwen25MultiturnContractError("unsupported Qwen2.5 oracle contract format")
    vocabulary = _integer(raw.get("vocabulary_size"), "vocabulary_size", minimum=1)
    history_policy = raw.get("history_policy")
    if history_policy != "append_prompt_and_generated_tokens_without_session_reset":
        raise Qwen25MultiturnContractError("contract must preserve one append-only session")
    raw_turns = _array(raw.get("turns"), "turns")
    if expected_turns is not None and len(raw_turns) != expected_turns:
        raise Qwen25MultiturnContractError(
            f"contract has {len(raw_turns)} turns, expected {expected_turns}"
        )
    turns: list[OracleTurn] = []
    runnable = True
    previous_final_token: int | None = None
    for position, value in enumerate(raw_turns, 1):
        turn = _mapping(value, f"turns[{position - 1}]")
        if _integer(turn.get("turn"), f"turns[{position - 1}].turn", minimum=1) != position:
            raise Qwen25MultiturnContractError("turn numbers must be consecutive and one-based")
        prompt = turn.get("prompt")
        if prompt is not None and not isinstance(prompt, str):
            raise Qwen25MultiturnContractError("prompt must be text or null")
        expected = _array(turn.get("expected_token_ids"), "expected_token_ids")
        if not expected:
            raise Qwen25MultiturnContractError("every turn needs at least one expected token")
        tokens = tuple(
            _integer(token, "expected token") for token in expected
        )
        if any(token >= vocabulary for token in tokens):
            raise Qwen25MultiturnContractError("expected token lies outside vocabulary")
        prompt_tokens = turn.get("prompt_delta_token_ids")
        if prompt_tokens is None:
            runnable = False
        else:
            encoded = _array(prompt_tokens, "prompt_delta_token_ids")
            if not encoded or any(
                _integer(token, "prompt token") >= vocabulary for token in encoded
            ):
                raise Qwen25MultiturnContractError("invalid prompt delta token sequence")
            if previous_final_token is not None and encoded[0] != previous_final_token:
                raise Qwen25MultiturnContractError(
                    "a later prompt delta must first ingest the prior turn's final output token"
                )
        turns.append(OracleTurn(position, prompt, tokens))
        previous_final_token = tokens[-1]
    declared_runnable = raw.get("runnable_prompt_tokens")
    if not isinstance(declared_runnable, bool) or declared_runnable != runnable:
        raise Qwen25MultiturnContractError(
            "runnable_prompt_tokens must exactly describe prompt_delta_token_ids availability"
        )
    return OracleContract(
        path=path,
        model=str(raw.get("model")),
        vocabulary_size=vocabulary,
        history_policy=history_policy,
        turns=tuple(turns),
        runnable_prompt_tokens=runnable,
    )


class OracleTokenCursor:
    """Compare UART token IDs without permitting a session reset between turns."""

    def __init__(self, contract: OracleContract) -> None:
        self.contract = contract
        self.turn = 0
        self.token = 0
        self.completed_tokens = 0

    def begin_turn(self, turn: int) -> None:
        if self.token != 0 or turn != self.turn + 1 or turn > len(self.contract.turns):
            raise Qwen25MultiturnContractError("turn began out of order or before prior completion")
        self.turn = turn

    def accept(self, token: int) -> None:
        if self.turn == 0:
            raise Qwen25MultiturnContractError("token arrived before the first turn")
        expected = self.contract.turns[self.turn - 1].expected_tokens
        if self.token >= len(expected):
            raise Qwen25MultiturnContractError("turn emitted more tokens than the oracle")
        if token != expected[self.token]:
            raise Qwen25MultiturnContractError(
                f"turn {self.turn} token {self.token}: got {token}, expected {expected[self.token]}"
            )
        self.token += 1
        self.completed_tokens += 1

    def end_turn(self) -> None:
        if self.turn == 0:
            raise Qwen25MultiturnContractError("no turn is active")
        expected = self.contract.turns[self.turn - 1].expected_tokens
        if self.token != len(expected):
            raise Qwen25MultiturnContractError(
                f"turn {self.turn} ended after {self.token}/{len(expected)} tokens"
            )
        self.token = 0

    def finish(self) -> None:
        if self.token != 0 or self.turn != len(self.contract.turns):
            raise Qwen25MultiturnContractError("oracle session is incomplete")


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("contract", type=Path)
    parser.add_argument("--turns", type=int)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    contract = load_contract(args.contract, expected_turns=args.turns)
    required_programs = (
        len(execution_plan(contract)) if contract.runnable_prompt_tokens else None
    )
    print(json.dumps({
        "contract": str(contract.path),
        "turns": len(contract.turns),
        "expected_tokens": sum(len(turn.expected_tokens) for turn in contract.turns),
        "runnable_prompt_tokens": contract.runnable_prompt_tokens,
        "required_position_programs": required_programs,
        "history_policy": contract.history_policy,
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
