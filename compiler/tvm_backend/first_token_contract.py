#!/usr/bin/env python3
"""Verify a CModel or SoC first-token marker against a reference oracle."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


REFERENCE_FORMAT = "transformer_npu.first_token.v1"
MARKER = "NPU_FIRST_TOKEN"
_MARKER_RE = re.compile(
    rf"^{MARKER} prompt_utf8_hex=([0-9a-f]+) token_id=([0-9]+) "
    r"token_utf8_hex=([0-9a-f]*) cycles=([0-9]+)$"
)


class FirstTokenContractError(ValueError):
    """The oracle or observed first-token result violates the contract."""


def load_reference(path: str | Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise FirstTokenContractError(f"cannot read first-token oracle: {error}") from error
    if not isinstance(value, Mapping) or value.get("format") != REFERENCE_FORMAT:
        raise FirstTokenContractError("invalid first-token oracle format")
    for field in ("prompt_utf8_hex", "token_utf8_hex"):
        encoded = value.get(field)
        if not isinstance(encoded, str) or re.fullmatch(r"[0-9a-f]*", encoded) is None:
            raise FirstTokenContractError(f"oracle {field} must be lowercase hexadecimal")
    token_id = value.get("token_id")
    if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
        raise FirstTokenContractError("oracle token_id must be a nonnegative integer")
    return dict(value)


def parse_observed_log(text: str) -> dict[str, Any]:
    matches = [match for line in text.splitlines() if (match := _MARKER_RE.fullmatch(line))]
    if len(matches) != 1:
        raise FirstTokenContractError(
            f"expected exactly one {MARKER} marker, observed {len(matches)}"
        )
    match = matches[0]
    return {
        "prompt_utf8_hex": match.group(1),
        "token_id": int(match.group(2)),
        "token_utf8_hex": match.group(3),
        "cycles": int(match.group(4)),
    }


def verify_first_token(
    reference: Mapping[str, Any],
    observed: Mapping[str, Any],
    *,
    max_cycles: int | None = None,
) -> dict[str, Any]:
    for field in ("prompt_utf8_hex", "token_id", "token_utf8_hex"):
        if observed.get(field) != reference.get(field):
            raise FirstTokenContractError(
                f"first-token mismatch for {field}: expected {reference.get(field)!r}, "
                f"observed {observed.get(field)!r}"
            )
    cycles = observed.get("cycles")
    if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles < 0:
        raise FirstTokenContractError("observed cycles must be a nonnegative integer")
    if max_cycles is not None and cycles > max_cycles:
        raise FirstTokenContractError(
            f"first-token cycle budget exceeded: {cycles} > {max_cycles}"
        )
    return {
        "cycles": cycles,
        "prompt": bytes.fromhex(str(reference["prompt_utf8_hex"])).decode("utf-8"),
        "status": "pass",
        "token_id": int(reference["token_id"]),
        "token_text": bytes.fromhex(str(reference["token_utf8_hex"])).decode("utf-8"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--max-cycles", type=int)
    args = parser.parse_args(argv)
    if args.max_cycles is not None and args.max_cycles < 0:
        parser.error("--max-cycles must be nonnegative")
    reference = load_reference(args.reference)
    try:
        log_text = args.log.read_text(encoding="utf-8")
    except OSError as error:
        raise SystemExit(f"cannot read NPU log: {error}") from error
    try:
        result = verify_first_token(
            reference, parse_observed_log(log_text), max_cycles=args.max_cycles
        )
    except FirstTokenContractError as error:
        raise SystemExit(f"first_token_contract: {error}") from error
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
