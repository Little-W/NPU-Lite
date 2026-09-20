"""Promote a reusable Q25FUL2 artifact after multi-position CModel proof.

The 32K exporter deliberately emits a fail-closed manifest.  This tool is the
only path that clears that gate: it requires a contiguous prompt execution,
autoregressive token feedback, the expected deterministic generated prefix,
and unchanged package/command hashes.  A position-zero result cannot satisfy
the contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Sequence


SEQUENCE_RE = re.compile(
    r"QWEN25_STATIC_FULL_CMODEL_SEQUENCE position=(\d+) input=(\d+) "
    r"output=(\d+) commands=(\d+) cycles=(\d+)"
)
GENERATED_RE = re.compile(
    r"QWEN25_STATIC_FULL_CMODEL_GENERATED index=(\d+) token=(\d+)"
)


class PromotionError(ValueError):
    """The supplied validation evidence cannot promote the package."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def promote(
    artifact_dir: Path,
    validation_log: Path,
    *,
    expected_generated_tokens: Sequence[int],
    minimum_prompt_positions: int = 30,
) -> dict[str, object]:
    manifest_path = artifact_dir / "manifest.json"
    if not manifest_path.is_file() or not validation_log.is_file():
        raise PromotionError("artifact manifest or validation log is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    context = manifest.get("context_export", {})
    if (
        not manifest.get("reusable_context")
        or context.get("mode") != "reusable_ring"
        or int(context.get("kv_capacity_tokens", 0)) != 32768
        or not context.get("position_independent")
    ):
        raise PromotionError("artifact is not a position-independent 32K package")

    sequence: list[tuple[int, int, int, int, int]] = []
    generated: list[tuple[int, int]] = []
    for line in validation_log.read_text(encoding="utf-8").splitlines():
        match = SEQUENCE_RE.search(line)
        if match:
            sequence.append(tuple(map(int, match.groups())))
        match = GENERATED_RE.search(line)
        if match:
            generated.append(tuple(map(int, match.groups())))
    expected = [int(value) for value in expected_generated_tokens]
    if not expected:
        raise PromotionError("expected generated-token prefix is empty")
    if len(sequence) < minimum_prompt_positions + len(expected) - 1:
        raise PromotionError("validation did not execute enough retained-KV positions")
    if [record[0] for record in sequence] != list(range(len(sequence))):
        raise PromotionError("validation positions are not contiguous from zero")
    if any(record[3] == 0 or record[4] == 0 for record in sequence):
        raise PromotionError("validation contains an empty command graph or cycle count")
    if generated != list(enumerate(expected)):
        raise PromotionError("autoregressive generated-token prefix does not match")

    artifacts = manifest.get("artifacts", {})
    command = artifacts.get("commands", {})
    package = artifacts.get("reusable_package", {})
    command_path = artifact_dir / str(command.get("file", ""))
    package_path = artifact_dir / str(package.get("file", ""))
    if (
        not command_path.is_file()
        or command_path.stat().st_size != int(command.get("bytes", -1))
        or _sha256(command_path) != command.get("sha256")
        or not package_path.is_file()
        or package_path.stat().st_size != int(package.get("bytes", -1))
        or _sha256(package_path) != package.get("sha256")
    ):
        raise PromotionError("package or command image changed after validation")

    proof = {
        "schema": "transformer_npu.qwen25_q25ful2_multitoken_proof.v1",
        "validation_log": str(validation_log.resolve()),
        "position_count": len(sequence),
        "minimum_prompt_positions": minimum_prompt_positions,
        "generated_tokens": expected,
        "last_position_cycles": sequence[-1][4],
        "cycles_per_token_at_100mhz": sequence[-1][4],
        "tokens_per_second_at_100mhz": 100_000_000.0 / sequence[-1][4],
        "command_sha256": command["sha256"],
        "package_sha256": package["sha256"],
    }
    manifest["whole_token_executable"] = True
    manifest["whole_token_capability"] = True
    manifest["structural_compile_only"] = False
    manifest["fail_closed_at"] = None
    manifest["next_validation"] = "soc_ddr_multitoken_chat"
    manifest["numeric_validation"] = proof
    main_graph = manifest.get("main_graph_mqr4_v2")
    if isinstance(main_graph, dict):
        main_graph["whole_token_capability"] = True

    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, manifest_path)
    proof_path = artifact_dir / "q25ful2-multitoken-proof.json"
    proof_path.write_text(
        json.dumps(proof, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return proof


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--validation-log", type=Path, required=True)
    parser.add_argument("--expected-generated-tokens", nargs="+", type=int, required=True)
    parser.add_argument("--minimum-prompt-positions", type=int, default=30)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    proof = promote(
        args.artifact,
        args.validation_log,
        expected_generated_tokens=args.expected_generated_tokens,
        minimum_prompt_positions=args.minimum_prompt_positions,
    )
    print(json.dumps(proof, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
