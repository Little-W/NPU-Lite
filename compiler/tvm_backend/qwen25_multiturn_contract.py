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
LONG_SESSION_REQUIRED_TELEMETRY = frozenset(
    {
        "per_turn_prefill_cycles",
        "per_turn_decode_cycles",
        "tokens_per_second_by_context_length",
        "kv_bytes_resident",
        "kv_read_bytes",
        "kv_write_bytes",
        "pe_issued_slots",
        "pe_occupied_slots",
        "first_divergence_token",
        "first_divergence_logits",
        "first_divergence_tensor_checkpoints",
    }
)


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
class ApprovedTie:
    turn: int
    token_index: int
    candidate_tokens: frozenset[int]
    official_gpu_token: int


@dataclass(frozen=True)
class OracleContract:
    path: Path
    model: str
    vocabulary_size: int
    history_policy: str
    turns: tuple[OracleTurn, ...]
    runnable_prompt_tokens: bool
    maximum_generated_tokens_total: int | None
    expected_generated_tokens_total: int
    stop_token_ids: frozenset[int]
    require_whole_token_executable: bool
    strict_token_equality: bool
    token_policy: str
    approved_ties: tuple[ApprovedTie, ...]
    required_telemetry: frozenset[str]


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
    expected_total = sum(len(turn.expected_tokens) for turn in turns)
    generation = raw.get("generation")
    maximum_total: int | None = None
    stop_tokens: frozenset[int] = frozenset()
    if generation is not None:
        generation = _mapping(generation, "generation")
        maximum_total = _integer(
            generation.get("maximum_generated_tokens_total"),
            "generation.maximum_generated_tokens_total",
            minimum=1,
        )
        if maximum_total > 1024 or expected_total > maximum_total:
            raise Qwen25MultiturnContractError(
                "generated-token total must fit the <=1024 session cap"
            )
        if _integer(
            generation.get("expected_generated_tokens_total"),
            "generation.expected_generated_tokens_total",
        ) != expected_total:
            raise Qwen25MultiturnContractError(
                "generation expected total does not match turn tokens"
            )
        stop_tokens = frozenset(
            _integer(value, "generation.stop_token_ids")
            for value in _array(
                generation.get("stop_token_ids"), "generation.stop_token_ids"
            )
        )
        if not stop_tokens or any(
            turn.expected_tokens[-1] not in stop_tokens for turn in turns
        ):
            raise Qwen25MultiturnContractError(
                "every complete turn must end in a declared stop token"
            )
    validation = raw.get("validation")
    require_full = False
    strict_tokens = False
    token_policy = "exact_tokens"
    approved_ties: list[ApprovedTie] = []
    telemetry: frozenset[str] = frozenset()
    if validation is not None:
        validation = _mapping(validation, "validation")
        require_full = validation.get("require_q25ful1_whole_token_executable") is True
        strict_tokens = validation.get("strict_token_equality") is True
        token_policy = str(validation.get("token_policy", "exact_tokens"))
        if not require_full or token_policy not in (
            "exact_tokens",
            "strict_high_margin_with_approved_tie_branches",
        ):
            raise Qwen25MultiturnContractError(
                "long-session validation must require Q25FUL1 and a supported token policy"
            )
        if token_policy == "exact_tokens" and not strict_tokens:
            raise Qwen25MultiturnContractError("exact token policy must be strict")
        if token_policy != "exact_tokens" and strict_tokens:
            raise Qwen25MultiturnContractError(
                "approved tie branches cannot claim strict token equality"
            )
        if (
            _integer(validation.get("session_resets_allowed"), "session_resets_allowed")
            != 0
        ):
            raise Qwen25MultiturnContractError("long-session validation forbids session reset")
        telemetry = frozenset(
            str(value)
            for value in _array(
                validation.get("required_telemetry"), "validation.required_telemetry"
            )
        )
        missing_telemetry = LONG_SESSION_REQUIRED_TELEMETRY - telemetry
        if missing_telemetry:
            raise Qwen25MultiturnContractError(
                "long-session contract lacks telemetry: "
                + ", ".join(sorted(missing_telemetry))
            )
        for index, value in enumerate(
            _array(validation.get("approved_ties", []), "validation.approved_ties")
        ):
            tie = _mapping(value, f"validation.approved_ties[{index}]")
            turn_index = _integer(tie.get("turn"), "approved_tie.turn", minimum=1)
            token_index = _integer(tie.get("token_index"), "approved_tie.token_index")
            if turn_index > len(turns) or token_index >= len(
                turns[turn_index - 1].expected_tokens
            ):
                raise Qwen25MultiturnContractError("approved tie lies outside oracle")
            candidates = frozenset(
                _integer(token, "approved_tie.candidate_token_ids")
                for token in _array(
                    tie.get("candidate_token_ids"), "approved_tie.candidate_token_ids"
                )
            )
            official = _integer(
                tie.get("official_gpu_token"), "approved_tie.official_gpu_token"
            )
            if (
                len(candidates) < 2
                or official != turns[turn_index - 1].expected_tokens[token_index]
                or official not in candidates
            ):
                raise Qwen25MultiturnContractError(
                    "approved tie must include the official oracle and another candidate"
                )
            approved_ties.append(
                ApprovedTie(turn_index, token_index, candidates, official)
            )
        if token_policy != "exact_tokens" and not approved_ties:
            raise Qwen25MultiturnContractError(
                "approved-tie token policy requires at least one tie"
            )
    divergence = raw.get("reference_divergence")
    if divergence is not None:
        divergence = _mapping(divergence, "reference_divergence")
        turn_index = _integer(
            divergence.get("turn"), "reference_divergence.turn", minimum=1
        )
        token_index = _integer(
            divergence.get("token_index"), "reference_divergence.token_index"
        )
        if (
            turn_index > len(turns)
            or token_index >= len(turns[turn_index - 1].expected_tokens)
        ):
            raise Qwen25MultiturnContractError("reference divergence location is outside oracle")
        if (
            _integer(divergence.get("official_gpu_token"), "official_gpu_token")
            != turns[turn_index - 1].expected_tokens[token_index]
        ):
            raise Qwen25MultiturnContractError("reference divergence GPU token is not the oracle")
        if (
            _integer(divergence.get("cpu_token"), "cpu_token")
            == turns[turn_index - 1].expected_tokens[token_index]
        ):
            raise Qwen25MultiturnContractError("reference divergence CPU token does not diverge")

    return OracleContract(
        path=path,
        model=str(raw.get("model")),
        vocabulary_size=vocabulary,
        history_policy=history_policy,
        turns=tuple(turns),
        runnable_prompt_tokens=runnable,
        maximum_generated_tokens_total=maximum_total,
        expected_generated_tokens_total=expected_total,
        stop_token_ids=stop_tokens,
        require_whole_token_executable=require_full,
        strict_token_equality=strict_tokens,
        token_policy=token_policy,
        approved_ties=tuple(approved_ties),
        required_telemetry=telemetry,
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
        "maximum_generated_tokens_total": contract.maximum_generated_tokens_total,
        "runnable_prompt_tokens": contract.runnable_prompt_tokens,
        "required_position_programs": required_programs,
        "history_policy": contract.history_policy,
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
