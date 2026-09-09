#!/usr/bin/env python3
"""Export ordered LFM2 static-decode stage completion boundaries as TSV.

The static decode manifest retains the compiler's ordered stage list, whereas
the SoC DPI harness intentionally consumes only a compact command-count map.
This tool bridges the two without adding a JSON parser or compiler metadata to
the bare-metal image: the harness can load the TSV and snapshot telemetry when
``program_completed_count`` reaches each cumulative boundary.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


STAGE_MAP_FORMAT = "lfm2_soc_stage_map_v1"


class LFM2StageMapError(ValueError):
    """Raised when a static-decode manifest has no safe stage map."""


@dataclass(frozen=True)
class StageBoundary:
    """One ordered compiler stage and its token-relative end command."""

    name: str
    kind: str
    cumulative_completed: int


@dataclass(frozen=True)
class StageMap:
    """Validated stage completion map for a single token command image."""

    token_command_count: int
    stages: tuple[StageBoundary, ...]


def _mapping(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise LFM2StageMapError(f"{location} must be an object")
    return value


def _sequence(value: Any, location: str) -> Sequence[Any]:
    if not isinstance(value, list):
        raise LFM2StageMapError(f"{location} must be an array")
    return value


def _string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value:
        raise LFM2StageMapError(f"{location} must be a nonempty string")
    if any(character in value for character in "\t\r\n"):
        raise LFM2StageMapError(f"{location} cannot contain TSV delimiters")
    return value


def _positive_integer(value: Any, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise LFM2StageMapError(f"{location} must be a positive integer")
    return value


def build_stage_map(manifest_path: Path) -> StageMap:
    """Load a compiler manifest and derive cumulative ordered boundaries."""

    try:
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
    except OSError as error:
        raise LFM2StageMapError(f"cannot read manifest: {error}") from error
    except json.JSONDecodeError as error:
        raise LFM2StageMapError(f"invalid manifest JSON: {error}") from error
    root = _mapping(document, "manifest")
    if root.get("format") != "lfm2_static_decode_dispatch_v1":
        raise LFM2StageMapError("manifest has an unexpected format")
    metadata = _mapping(root.get("metadata"), "manifest.metadata")
    token_command_count = _positive_integer(
        metadata.get("command_count"), "manifest.metadata.command_count"
    )
    stages = _sequence(root.get("stages"), "manifest.stages")
    if not stages:
        raise LFM2StageMapError("manifest.stages cannot be empty")

    cumulative = 0
    boundaries: list[StageBoundary] = []
    names: set[str] = set()
    for index, raw_stage in enumerate(stages):
        stage = _mapping(raw_stage, f"manifest.stages[{index}]")
        name = _string(stage.get("stage"), f"manifest.stages[{index}].stage")
        kind = _string(stage.get("kind"), f"manifest.stages[{index}].kind")
        command_count = _positive_integer(
            stage.get("command_count"),
            f"manifest.stages[{index}].command_count",
        )
        if name in names:
            raise LFM2StageMapError(f"duplicate stage name: {name}")
        names.add(name)
        cumulative += command_count
        boundaries.append(StageBoundary(name, kind, cumulative))
    if cumulative != token_command_count:
        raise LFM2StageMapError(
            "stage command total does not match manifest metadata command_count"
        )
    return StageMap(token_command_count, tuple(boundaries))


def write_stage_map(stage_map: StageMap, output_path: Path) -> None:
    """Atomically write a compact TSV consumed by the Verilator harness."""

    lines = [
        f"format\t{STAGE_MAP_FORMAT}",
        f"token_command_count\t{stage_map.token_command_count}",
    ]
    for stage in stage_map.stages:
        lines.append(
            "\t".join(
                (
                    "stage",
                    stage.name,
                    stage.kind,
                    str(stage.cumulative_completed),
                )
            )
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temporary, output_path)


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    arguments = _parse_arguments()
    try:
        write_stage_map(build_stage_map(arguments.manifest), arguments.output)
    except LFM2StageMapError as error:
        print(f"lfm2_static_decode_stage_map: {error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
