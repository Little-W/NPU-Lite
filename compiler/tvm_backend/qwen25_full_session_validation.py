#!/usr/bin/env python3
"""Fail-closed three-turn validation plan for a future Q25FUL1 package."""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))


from compiler.tvm_backend.qwen25_multiturn_contract import (
    LONG_SESSION_REQUIRED_TELEMETRY,
    OracleContract,
    execution_plan,
    load_contract,
)
from compiler.tvm_backend.qwen25_static_full_package import (
    FORMAT as PACKAGE_FORMAT,
    OFFICIAL_SAMPLING_POLICY,
)


TRACE_FORMAT = "transformer_npu.qwen25_full_session_validation_trace.v1"


class Qwen25FullSessionValidationError(ValueError):
    """A package or trace cannot satisfy the strict long-session gate."""


def _mapping(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise Qwen25FullSessionValidationError(f"{location} must be an object")
    return value


def _integer(value: Any, location: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise Qwen25FullSessionValidationError(
            f"{location} must be an integer >= {minimum}"
        )
    return value


def _require_semantic_turn(
    measured: Mapping[str, Any], stop_token_ids: frozenset[int]
) -> str:
    """Require reviewable decoded text for every CModel conversation turn."""

    text = measured.get("decoded_text")
    if not isinstance(text, str) or not text.strip():
        raise Qwen25FullSessionValidationError(
            "each turn must retain nonempty decoded_text for semantic review"
        )
    try:
        text.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise Qwen25FullSessionValidationError(
            "turn decoded_text is not valid UTF-8"
        ) from error
    if "\ufffd" in text or any(
        unicodedata.category(character) == "Cc" and character not in "\t\n\r"
        for character in text
    ):
        raise Qwen25FullSessionValidationError(
            "turn decoded_text contains replacement or forbidden control characters"
        )
    tokens = measured.get("generated_token_ids")
    if (
        measured.get("termination_reason") != "stop_token"
        or not isinstance(tokens, list)
        or not tokens
        or tokens[-1] not in stop_token_ids
    ):
        raise Qwen25FullSessionValidationError(
            "each semantic turn must terminate normally at a stop token"
        )
    semantic = _mapping(measured.get("semantic_validation"), "turn.semantic_validation")
    if (
        semantic.get("status") != "pass"
        or semantic.get("method") not in ("human", "rule", "human_and_rule")
        or semantic.get("error_or_gibberish") is not False
        or semantic.get("abnormal_repetition") is not False
        or semantic.get("prompt_relevant") is not True
        or semantic.get("context_consistent") is not True
    ):
        raise Qwen25FullSessionValidationError(
            "turn failed semantic, relevance, context, repetition, or gibberish review"
        )
    reviewed_text = semantic.get("decoded_text")
    if reviewed_text is not None and reviewed_text != text:
        raise Qwen25FullSessionValidationError(
            "semantic review text does not match the retained decoded_text"
        )
    return text


def build_validation_plan(contract: OracleContract) -> dict[str, Any]:
    if (
        len(contract.turns) != 3
        or not contract.runnable_prompt_tokens
        or contract.maximum_generated_tokens_total is None
        or contract.maximum_generated_tokens_total > 1024
        or not contract.require_whole_token_executable
        or contract.token_policy
        not in ("exact_tokens", "strict_high_margin_with_approved_tie_branches")
        or not LONG_SESSION_REQUIRED_TELEMETRY.issubset(contract.required_telemetry)
    ):
        raise Qwen25FullSessionValidationError(
            "oracle is not the strict three-turn <=1024-token Q25FUL1 contract"
        )
    raw = json.loads(contract.path.read_text(encoding="utf-8"))
    cursor = 0
    turns = []
    for turn, raw_turn in zip(contract.turns, raw["turns"], strict=True):
        prefill = len(raw_turn["prompt_delta_token_ids"])
        decode = len(turn.expected_tokens) - 1
        programs = prefill + decode
        turns.append(
            {
                "turn": turn.index,
                "prompt": turn.prompt,
                "prefill_tokens": prefill,
                "decode_programs": decode,
                "expected_generated_tokens": len(turn.expected_tokens),
                "first_position": cursor,
                "last_position": cursor + programs - 1,
                "kv_tokens_after_turn": cursor + programs,
            }
        )
        cursor += programs
    prompt_tokens = sum(len(turn["prompt_delta_token_ids"]) for turn in raw["turns"])
    retained_capacity = (
        prompt_tokens
        + contract.maximum_generated_tokens_total
        - len(contract.turns)
    )
    return {
        "oracle": str(contract.path),
        "turns": turns,
        "official_reference_position_programs": cursor,
        "required_position_programs": retained_capacity,
        "expected_generated_tokens_total": contract.expected_generated_tokens_total,
        "maximum_generated_tokens_total": contract.maximum_generated_tokens_total,
        "minimum_kv_capacity_tokens": retained_capacity,
        "strict_token_equality": contract.strict_token_equality,
        "token_policy": contract.token_policy,
        "approved_ties": [
            {
                "turn": tie.turn,
                "token_index": tie.token_index,
                "candidate_token_ids": sorted(tie.candidate_tokens),
                "official_gpu_token": tie.official_gpu_token,
            }
            for tie in contract.approved_ties
        ],
        "session_resets_allowed": 0,
        "required_telemetry": sorted(contract.required_telemetry),
        "reference_divergence": raw.get("reference_divergence"),
    }


def require_full_package(manifest: Mapping[str, Any], plan: Mapping[str, Any]) -> None:
    if manifest.get("format") != PACKAGE_FORMAT:
        raise Qwen25FullSessionValidationError(
            "validation requires a Q25FUL1 package manifest; partial vertical slices are rejected"
        )
    if manifest.get("validation_scope") != "complete numerical token graph; no activation replay":
        raise Qwen25FullSessionValidationError("package is not a complete numerical token graph")
    if manifest.get("staged_activation_replay") is not False:
        raise Qwen25FullSessionValidationError("package uses staged activation replay")
    if manifest.get("generation_policy") != OFFICIAL_SAMPLING_POLICY:
        raise Qwen25FullSessionValidationError(
            "package does not implement the official sampling policy"
        )
    runtime = _mapping(manifest.get("runtime"), "runtime")
    if (
        runtime.get("persistent_session") is not True
        or runtime.get("address_roots_configured_once") is not True
        or runtime.get("cpu_tensor_math") is not False
        or _integer(
            runtime.get("cpu_large_tensor_bytes_per_token"),
            "cpu_large_tensor_bytes_per_token",
        )
        != 0
        or _integer(
            runtime.get("cpu_candidate_bytes_per_token"),
            "cpu_candidate_bytes_per_token",
        )
        != 160
        or runtime.get("cpu_fixed_point_candidate_sampling") is not True
        or runtime.get("sampling_overlap") != "next_token_invariant_prefetch"
    ):
        raise Qwen25FullSessionValidationError("package runtime violates persistent scalar-only ABI")
    bounded = _mapping(manifest.get("bounded_position_range"), "bounded_position_range")
    required = _integer(plan.get("required_position_programs"), "required_position_programs", 1)
    if _integer(bounded.get("first"), "bounded_position_range.first") != 0 or _integer(
        bounded.get("last"), "bounded_position_range.last"
    ) < required - 1:
        raise Qwen25FullSessionValidationError("package lacks required contiguous position programs")
    kv = _mapping(manifest.get("kv_ring"), "kv_ring")
    if _integer(kv.get("capacity_tokens"), "kv_ring.capacity_tokens", 1) < _integer(
        plan.get("minimum_kv_capacity_tokens"), "minimum_kv_capacity_tokens", 1
    ):
        raise Qwen25FullSessionValidationError(
            "KV capacity cannot retain every prompt and generated token"
        )


def validate_trace(
    trace: Mapping[str, Any], contract: OracleContract, package: Mapping[str, Any]
) -> dict[str, Any]:
    plan = build_validation_plan(contract)
    require_full_package(package, plan)
    if trace.get("format") != TRACE_FORMAT:
        raise Qwen25FullSessionValidationError("unsupported session trace format")
    if _integer(trace.get("generation_cap_total"), "generation_cap_total", 1) != 1024:
        raise Qwen25FullSessionValidationError("trace must enforce the 1024-token total cap")
    if _integer(trace.get("session_reset_count"), "session_reset_count") != 0:
        raise Qwen25FullSessionValidationError("trace reset the persistent session")
    trace_turns = trace.get("turns")
    if not isinstance(trace_turns, list) or len(trace_turns) != 3:
        raise Qwen25FullSessionValidationError("trace must contain three turns")
    observed_generated_total = 0
    approved_branch: dict[str, int] | None = None
    decoded_turns: list[str] = []
    for expected_turn, measured, planned in zip(
        contract.turns, trace_turns, plan["turns"], strict=True
    ):
        measured = _mapping(measured, "turn")
        if _integer(measured.get("turn"), "turn.turn", 1) != expected_turn.index:
            raise Qwen25FullSessionValidationError("trace turns are out of order")
        tokens = measured.get("generated_token_ids")
        if not isinstance(tokens, list):
            raise Qwen25FullSessionValidationError("generated_token_ids must be an array")
        actual = tuple(_integer(token, "generated token") for token in tokens)
        observed_generated_total += len(actual)
        decoded_turns.append(_require_semantic_turn(measured, contract.stop_token_ids))
        if actual != expected_turn.expected_tokens:
            mismatch = next(
                (
                    index
                    for index, (left, right) in enumerate(
                        zip(actual, expected_turn.expected_tokens)
                    )
                    if left != right
                ),
                min(len(actual), len(expected_turn.expected_tokens)),
            )
            diagnostics = _mapping(trace.get("first_divergence"), "first_divergence")
            if (
                _integer(diagnostics.get("turn"), "first_divergence.turn", 1)
                != expected_turn.index
                or _integer(diagnostics.get("token_index"), "first_divergence.token_index")
                != mismatch
                or not isinstance(diagnostics.get("logits"), Mapping)
                or not isinstance(diagnostics.get("tensor_checkpoints"), list)
                or not diagnostics["tensor_checkpoints"]
            ):
                raise Qwen25FullSessionValidationError(
                    "token mismatch lacks logits/tensor first-divergence diagnostics"
                )
            approved = next(
                (
                    tie
                    for tie in contract.approved_ties
                    if tie.turn == expected_turn.index
                    and tie.token_index == mismatch
                    and mismatch < len(actual)
                    and actual[mismatch] in tie.candidate_tokens
                ),
                None,
            )
            if approved is None:
                raise Qwen25FullSessionValidationError(
                    f"turn {expected_turn.index} token {mismatch} differs at a high-margin position"
                )
            if trace.get("full_trace_retained") is not True:
                raise Qwen25FullSessionValidationError(
                    "approved tie branch must retain its complete trace"
                )
            approved_branch = {
                "turn": expected_turn.index,
                "token_index": mismatch,
                "official_gpu_token": approved.official_gpu_token,
                "actual_token": actual[mismatch],
            }
        telemetry = _mapping(measured.get("telemetry"), "turn.telemetry")
        for name in (
            "prefill_cycles",
            "decode_cycles",
            "kv_bytes_resident",
            "kv_read_bytes",
            "kv_write_bytes",
            "pe_issued_slots",
            "pe_occupied_slots",
        ):
            _integer(telemetry.get(name), f"turn.telemetry.{name}")
        samples = telemetry.get("tokens_per_second_by_context_length")
        if not isinstance(samples, list) or not samples:
            raise Qwen25FullSessionValidationError("context-length throughput samples are missing")
        if (
            _integer(measured.get("prefill_tokens"), "turn.prefill_tokens")
            != planned["prefill_tokens"]
        ):
            raise Qwen25FullSessionValidationError("trace prefill count does not match oracle")
    maximum = _integer(
        contract.maximum_generated_tokens_total,
        "maximum_generated_tokens_total",
        1,
    )
    if observed_generated_total > maximum:
        raise Qwen25FullSessionValidationError(
            "trace exceeds the total generated-token cap"
        )
    if approved_branch is None and trace.get("first_divergence") is not None:
        raise Qwen25FullSessionValidationError("exact trace must report no first divergence")
    return {
        "status": (
            "QWEN25_FULL_THREE_TURN_APPROVED_TIE_PASS"
            if approved_branch is not None
            else "QWEN25_FULL_THREE_TURN_EXACT_PASS"
        ),
        "generated_tokens": observed_generated_total,
        "position_programs": plan["official_reference_position_programs"],
        "turns": len(contract.turns),
        "decoded_turns": decoded_turns,
        "semantic_reviewed_turns": len(decoded_turns),
        "approved_tie_branch": approved_branch,
    }


def _read_json(path: Path) -> Mapping[str, Any]:
    return _mapping(json.loads(path.read_text(encoding="utf-8")), str(path))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--package-manifest", type=Path)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args(argv)
    contract = load_contract(args.oracle, expected_turns=3)
    plan = build_validation_plan(contract)
    if args.package_manifest is not None:
        package = _read_json(args.package_manifest)
        require_full_package(package, plan)
        if args.trace is not None:
            plan["trace_result"] = validate_trace(_read_json(args.trace), contract, package)
    elif args.trace is not None:
        raise Qwen25FullSessionValidationError("--trace requires --package-manifest")
    print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
