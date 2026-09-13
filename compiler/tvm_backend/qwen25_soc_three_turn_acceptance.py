#!/usr/bin/env python3
"""Fail-closed preparation for the final Qwen2.5 three-turn SoC run."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    from . import qwen25_static_full_package as full_package
    from .qwen25_multiturn_contract import (
        OracleContract,
        execution_plan,
        load_contract,
    )
except ImportError:
    import qwen25_static_full_package as full_package  # type: ignore[no-redef]
    from qwen25_multiturn_contract import (  # type: ignore[no-redef]
        OracleContract,
        execution_plan,
        load_contract,
    )


FORMAT = "transformer_npu.qwen25_soc_three_turn_acceptance.v1"
ORACLE_MODEL = "Qwen2.5-0.5B-Instruct-AWQ"
TRACE = re.compile(r"QWEN_PYTHON_TOKEN_TRACE index=(\d+) token_id=(\d+)")


class Qwen25SocAcceptanceError(ValueError):
    """The run cannot be proven to be the final full-token acceptance."""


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


def _oracle_token_text(
    contract: OracleContract, raw: Mapping[str, Any], tokenizer: Path
) -> dict[int, bytes]:
    tokenizer_path = tokenizer / "tokenizer.json" if tokenizer.is_dir() else tokenizer
    try:
        document = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise Qwen25SocAcceptanceError("cannot read tokenizer vocabulary") from error
    model = document.get("model")
    if not isinstance(model, Mapping) or not isinstance(model.get("vocab"), Mapping):
        raise Qwen25SocAcceptanceError("tokenizer is not a BPE vocabulary")
    decoder = _byte_decoder()
    pieces: dict[int, bytes] = {}
    try:
        for encoded, raw_id in model["vocab"].items():
            token_id = int(raw_id)
            pieces[token_id] = bytes(decoder[character] for character in str(encoded))
    except (KeyError, ValueError) as error:
        raise Qwen25SocAcceptanceError("tokenizer vocabulary cannot be byte-decoded") from error
    special_ids: set[int] = set()
    for record in document.get("added_tokens", []):
        if not isinstance(record, Mapping):
            raise Qwen25SocAcceptanceError("invalid tokenizer added-token record")
        token_id = int(record["id"])
        if bool(record.get("special")):
            special_ids.add(token_id)
            pieces[token_id] = b""
        else:
            pieces[token_id] = str(record.get("content", "")).encode("utf-8")
    required = {
        token
        for turn in contract.turns
        for token in turn.expected_tokens
    }
    validation = raw.get("validation")
    if isinstance(validation, Mapping):
        for record in validation.get("approved_ties", []):
            if isinstance(record, Mapping):
                required.update(int(value) for value in record["candidate_token_ids"])
    missing = sorted(required - pieces.keys())
    if missing:
        raise Qwen25SocAcceptanceError(
            "tokenizer lacks oracle token ids: " + ", ".join(map(str, missing))
        )
    stop_ids = set(contract.stop_token_ids)
    if any(pieces[token_id] for token_id in required & (special_ids | stop_ids)):
        raise Qwen25SocAcceptanceError("special/stop tokens must not emit visible text")
    return {token_id: pieces[token_id] for token_id in sorted(required)}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_package_digest(path: Path) -> bytes:
    digest = hashlib.sha256()
    digest_offset = full_package.HEADER.size - 32
    cursor = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            stop = cursor + len(block)
            overlap_first = max(cursor, digest_offset)
            overlap_stop = min(stop, digest_offset + 32)
            if overlap_first < overlap_stop:
                mutable = bytearray(block)
                mutable[overlap_first - cursor:overlap_stop - cursor] = bytes(
                    overlap_stop - overlap_first
                )
                block = bytes(mutable)
            digest.update(block)
            cursor = stop
    return digest.digest()


def _load_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise Qwen25SocAcceptanceError(f"cannot read {path}: {error}") from error
    if not isinstance(value, Mapping):
        raise Qwen25SocAcceptanceError(f"{path} must contain an object")
    return value


def _oracle_trace(path: Path) -> tuple[tuple[int, ...], ...]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise Qwen25SocAcceptanceError(f"cannot read oracle source {path}: {error}") from error
    turns: list[list[int]] = []
    expected_index = 0
    for line in lines:
        match = TRACE.search(line)
        if match is None:
            continue
        index, token = (int(value) for value in match.groups())
        if index == 0:
            turns.append([])
            expected_index = 0
        if not turns or index != expected_index:
            raise Qwen25SocAcceptanceError("oracle source token indices are not consecutive")
        turns[-1].append(token)
        expected_index += 1
    if not turns:
        raise Qwen25SocAcceptanceError("oracle source has no token trace")
    return tuple(tuple(turn) for turn in turns)


def _validate_oracle_source(contract: OracleContract, source_path: Path) -> None:
    source = _load_json(contract.path).get("source")
    if not isinstance(source, Mapping) or source.get("kind") != "official_awq_python_gpu_persistent_session":
        raise Qwen25SocAcceptanceError("oracle source must be the official AWQ Python GPU persistent-session log")
    expected_sha = source.get("sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise Qwen25SocAcceptanceError("oracle source SHA-256 is missing")
    actual_sha = _sha256_file(source_path)
    if actual_sha != expected_sha:
        raise Qwen25SocAcceptanceError(
            f"oracle source SHA-256 mismatch: {actual_sha} != {expected_sha}"
        )
    source_tokens = _oracle_trace(source_path)
    contract_tokens = tuple(turn.expected_tokens for turn in contract.turns)
    if source_tokens != contract_tokens:
        raise Qwen25SocAcceptanceError("checked oracle tokens differ from the GPU source trace")


def validate_acceptance(
    package_path: Path,
    manifest_path: Path,
    oracle_path: Path,
    oracle_source_path: Path,
) -> dict[str, Any]:
    """Validate every immutable input before launching RTL simulation."""

    contract = load_contract(oracle_path, expected_turns=3)
    if contract.model != ORACLE_MODEL or not contract.runnable_prompt_tokens:
        raise Qwen25SocAcceptanceError("oracle must be runnable Qwen2.5 AWQ three-turn data")
    _validate_oracle_source(contract, oracle_source_path)
    plan = execution_plan(contract)
    expected_tokens = sum(len(turn.expected_tokens) for turn in contract.turns)
    if contract.maximum_generated_tokens_total is None:
        raise Qwen25SocAcceptanceError("oracle lacks the bounded session token limit")
    maximum_programs = sum(
        len(turn.get("prompt_delta_token_ids", []))
        for turn in _load_json(oracle_path)["turns"]
    ) + contract.maximum_generated_tokens_total - len(contract.turns)
    if expected_tokens > 1024:
        raise Qwen25SocAcceptanceError("three-turn generated token total exceeds 1024")

    package_path = package_path.resolve()
    try:
        with package_path.open("rb") as stream:
            encoded_header = stream.read(full_package.HEADER_BYTES)
    except OSError as error:
        raise Qwen25SocAcceptanceError(f"cannot read package {package_path}: {error}") from error
    if len(encoded_header) < full_package.HEADER.size:
        raise Qwen25SocAcceptanceError("package header is truncated")
    if encoded_header[:8] == b"Q25STG1\0":
        raise Qwen25SocAcceptanceError("Q25STG1 activation-replay package is forbidden")
    header = full_package.HEADER.unpack_from(encoded_header)
    if header[0] != full_package.MAGIC:
        raise Qwen25SocAcceptanceError("package magic is not Q25FUL1")
    if (header[1], header[2], header[3]) != (
        full_package.VERSION,
        full_package.HEADER_BYTES,
        full_package.POSITION_RECORD_BYTES,
    ):
        raise Qwen25SocAcceptanceError("Q25FUL1 version or record ABI mismatch")
    position_count, first_position, kv_capacity = header[4], header[5], header[6]
    total_bytes = header[17]
    table_offset, commands_offset = header[18], header[19]
    section_offsets = header[20:25]
    if first_position != 0 or position_count < maximum_programs:
        raise Qwen25SocAcceptanceError(
            f"Q25FUL1 has {position_count} positions; tie-safe three-turn cap requires "
            f"{maximum_programs}"
        )
    if kv_capacity < maximum_programs:
        raise Qwen25SocAcceptanceError(
            f"KV capacity {kv_capacity} cannot retain the tie-safe "
            f"{maximum_programs}-token context"
        )
    if total_bytes != package_path.stat().st_size:
        raise Qwen25SocAcceptanceError("Q25FUL1 total_bytes differs from file size")
    table_bytes = position_count * full_package.POSITION_RECORD_BYTES
    if (table_offset != full_package.HEADER_BYTES or
            table_offset + table_bytes > commands_offset or
            list(section_offsets) != sorted(section_offsets) or
            commands_offset > section_offsets[0] or section_offsets[-1] >= total_bytes):
        raise Qwen25SocAcceptanceError("Q25FUL1 section layout is invalid")
    expected_kv_bytes = kv_capacity * header[12]
    if total_bytes - section_offsets[-1] != expected_kv_bytes:
        raise Qwen25SocAcceptanceError("Q25FUL1 KV section size is inconsistent")
    if header[25] != _canonical_package_digest(package_path):
        raise Qwen25SocAcceptanceError("Q25FUL1 embedded package digest is invalid")
    with package_path.open("rb") as stream:
        stream.seek(table_offset)
        encoded_records = stream.read(table_bytes)
    if len(encoded_records) != table_bytes:
        raise Qwen25SocAcceptanceError("Q25FUL1 position table is truncated")
    for index in range(len(plan)):
        record = full_package.POSITION_RECORD.unpack_from(
            encoded_records, index * full_package.POSITION_RECORD_BYTES
        )
        command_stop = record[2] + record[3] * 16
        if (record[0] != index or record[1] != index + 1 or record[3] == 0 or
                record[4] != index % kv_capacity or record[5] == 0 or
                record[2] < commands_offset or command_stop > section_offsets[0]):
            raise Qwen25SocAcceptanceError(
                f"Q25FUL1 position record {index} is invalid"
            )

    manifest = _load_json(manifest_path)
    if manifest.get("format") != full_package.FORMAT:
        raise Qwen25SocAcceptanceError("manifest is not a Q25FUL1 manifest")
    if manifest.get("staged_activation_replay") is not False:
        raise Qwen25SocAcceptanceError("manifest permits staged activation replay")
    if manifest.get("validation_scope") != "complete numerical token graph; no activation replay":
        raise Qwen25SocAcceptanceError("manifest does not attest the complete numerical graph")
    if manifest.get("generation_policy") != full_package.OFFICIAL_SAMPLING_POLICY:
        raise Qwen25SocAcceptanceError(
            "manifest does not implement the official sampling policy"
        )
    runtime = manifest.get("runtime")
    if (
        not isinstance(runtime, Mapping)
        or any(
            runtime.get(key) is not value
            for key, value in (
                ("persistent_session", True),
                ("address_roots_configured_once", True),
                ("cpu_tensor_math", False),
                ("uart_token_after_each_completed_program", True),
                ("cpu_fixed_point_candidate_sampling", True),
            )
        )
        or runtime.get("cpu_large_tensor_bytes_per_token") != 0
        or runtime.get("cpu_candidate_bytes_per_token") != 160
        or runtime.get("sampling_overlap") != "next_token_invariant_prefetch"
    ):
        raise Qwen25SocAcceptanceError("manifest runtime violates the persistent NPU-only contract")
    if manifest.get("package_sha256") != _sha256_file(package_path):
        raise Qwen25SocAcceptanceError("manifest package SHA-256 mismatch")
    positions = manifest.get("positions")
    if not isinstance(positions, list) or len(positions) != position_count:
        raise Qwen25SocAcceptanceError("manifest position table length mismatch")
    for index, row in enumerate(positions[:len(plan)]):
        if not isinstance(row, Mapping) or row.get("position") != index:
            raise Qwen25SocAcceptanceError("manifest positions are not contiguous from zero")

    return {
        "format": FORMAT,
        "package": str(package_path),
        "package_sha256": manifest["package_sha256"],
        "package_magic": "Q25FUL1",
        "oracle": str(oracle_path.resolve()),
        "oracle_source_sha256": _load_json(contract.path)["source"]["sha256"],
        "turns": 3,
        "prompt_tokens": [
            len(json.loads(oracle_path.read_text(encoding="utf-8"))["turns"][index]
                ["prompt_delta_token_ids"])
            for index in range(3)
        ],
        "generated_tokens": [len(turn.expected_tokens) for turn in contract.turns],
        "generated_token_limit_total": contract.maximum_generated_tokens_total,
        "expected_generated_tokens_total": expected_tokens,
        "required_position_programs": len(plan),
        "tie_safe_position_programs": maximum_programs,
        "package_position_programs": position_count,
        "kv_capacity_tokens": kv_capacity,
        "fail_closed": True,
    }


def emit_c_header(
    contract: OracleContract, output_path: Path, tokenizer: Path | None = None
) -> None:
    raw = _load_json(contract.path)
    turns = raw["turns"]
    assert isinstance(turns, list)
    validation = raw.get("validation")
    approved = validation.get("approved_ties", []) if isinstance(validation, Mapping) else []
    tie_by_turn = {
        int(value["turn"]): value
        for value in approved
        if isinstance(value, Mapping)
    }
    token_text = _oracle_token_text(contract, raw, tokenizer) if tokenizer else {}
    text_blob = bytearray()
    text_records: list[tuple[int, int, int]] = []
    for token_id, piece in token_text.items():
        text_records.append((token_id, len(text_blob), len(piece)))
        text_blob.extend(piece)
    lines = [
        "#ifndef QWEN25_THREE_TURN_ORACLE_H",
        "#define QWEN25_THREE_TURN_ORACLE_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define QWEN25_ORACLE_TURN_COUNT UINT32_C({len(turns)})",
        f"#define QWEN25_ORACLE_GENERATED_LIMIT UINT32_C({contract.maximum_generated_tokens_total})",
        f"#define QWEN25_ORACLE_REQUIRED_POSITIONS UINT32_C({len(execution_plan(contract))})",
        f"#define QWEN25_ORACLE_TIE_SAFE_POSITIONS UINT32_C({sum(len(turn['prompt_delta_token_ids']) for turn in turns) + contract.maximum_generated_tokens_total - len(turns)})",
        f"#define QWEN25_ORACLE_TEXT_RECORD_COUNT UINT32_C({len(text_records)})",
        "",
        "typedef struct {",
        "    uint32_t token_id;",
        "    uint32_t byte_offset;",
        "    uint32_t byte_count;",
        "} qwen25_oracle_text_record_t;",
        "",
        "typedef struct {",
        "    const uint32_t *prompt_tokens;",
        "    uint32_t prompt_token_count;",
        "    const uint32_t *expected_tokens;",
        "    uint32_t expected_token_count;",
        "    const uint32_t *tie_allowed_tokens;",
        "    uint32_t tie_allowed_token_count;",
        "    const uint32_t *eos_tokens;",
        "    uint32_t eos_token_count;",
        "    uint32_t tie_generated_index;",
        "} qwen25_oracle_turn_t;",
        "",
    ]
    rendered_blob = ", ".join(f"0x{value:02x}" for value in text_blob) or "0x00"
    lines.extend([
        "static const uint8_t qwen25_oracle_text_bytes[] = {",
        f"    {rendered_blob}",
        "};",
        "",
        "static const qwen25_oracle_text_record_t qwen25_oracle_text_records[] = {",
    ])
    lines.extend(
        f"    {{UINT32_C({token}), UINT32_C({offset}), UINT32_C({count})}},"
        for token, offset, count in text_records
    )
    if not text_records:
        lines.append("    {UINT32_C(0), UINT32_C(0), UINT32_C(0)},")
    lines.extend(["};", ""])
    for index, turn in enumerate(turns, 1):
        assert isinstance(turn, Mapping)
        for name, key in (("prompt", "prompt_delta_token_ids"),
                          ("expected", "expected_token_ids")):
            values = turn[key]
            assert isinstance(values, list)
            rendered = ", ".join(f"UINT32_C({int(value)})" for value in values)
            lines.extend([
                f"static const uint32_t qwen25_turn_{index}_{name}[] = {{",
                f"    {rendered}",
                "};",
                "",
            ])
        tie = tie_by_turn.get(index)
        if isinstance(tie, Mapping):
            for name, values in (
                ("tie_allowed", tie["candidate_token_ids"]),
                ("eos", sorted(contract.stop_token_ids)),
            ):
                assert isinstance(values, list)
                rendered = ", ".join(f"UINT32_C({int(value)})" for value in values)
                lines.extend([
                    f"static const uint32_t qwen25_turn_{index}_{name}[] = {{",
                    f"    {rendered}",
                    "};",
                    "",
                ])
    lines.append("static const qwen25_oracle_turn_t qwen25_oracle_turns[] = {")
    for index, turn in enumerate(turns, 1):
        assert isinstance(turn, Mapping)
        tie = tie_by_turn.get(index)
        if isinstance(tie, Mapping):
            tie_fields = (
                f"qwen25_turn_{index}_tie_allowed, UINT32_C({len(tie['candidate_token_ids'])}), "
                f"qwen25_turn_{index}_eos, UINT32_C({len(contract.stop_token_ids)}), "
                f"UINT32_C({tie['token_index']})"
            )
        else:
            tie_fields = "(const uint32_t *)0, UINT32_C(0), (const uint32_t *)0, UINT32_C(0), UINT32_MAX"
        lines.append(
            f"    {{qwen25_turn_{index}_prompt, UINT32_C({len(turn['prompt_delta_token_ids'])}), "
            f"qwen25_turn_{index}_expected, UINT32_C({len(turn['expected_token_ids'])}), "
            f"{tie_fields}}},"
        )
    lines.extend(["};", "", "#endif", ""])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--emit-c-header", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--package", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--oracle-source-log", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    contract = load_contract(args.oracle, expected_turns=3)
    if args.emit_c_header is not None:
        emit_c_header(contract, args.emit_c_header, args.tokenizer)
    preflight = (args.package, args.manifest, args.oracle_source_log)
    if any(value is not None for value in preflight):
        if any(value is None for value in preflight):
            raise Qwen25SocAcceptanceError(
                "--package, --manifest and --oracle-source-log are required together"
            )
        result = validate_acceptance(
            args.package, args.manifest, args.oracle, args.oracle_source_log
        )
    else:
        result = {
            "format": FORMAT,
            "header_only": True,
            "required_position_programs": len(execution_plan(contract)),
            "tie_safe_position_programs": sum(
                len(turn.get("prompt_delta_token_ids", []))
                for turn in _load_json(contract.path)["turns"]
            ) + contract.maximum_generated_tokens_total - len(contract.turns),
            "expected_generated_tokens_total": sum(
                len(turn.expected_tokens) for turn in contract.turns
            ),
        }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
