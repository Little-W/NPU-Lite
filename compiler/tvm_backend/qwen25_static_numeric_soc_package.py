#!/usr/bin/env python3
"""Pack one complete static Qwen2.5 token graph for timed SoC validation.

The binary uses the Q25FUL1 memory layout so the production runtime and DDR
mapper are exercised unchanged.  Its manifest explicitly rejects release and
three-turn claims: this one-position image validates full-graph numeric output
and cycle performance while NPU Top-K sampling is still being implemented.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import BinaryIO, Sequence

from compiler.tvm_backend import qwen25_static_full_package as package


FORMAT = "transformer_npu.qwen25_static_numeric_soc_benchmark.v1"
WEIGHT_WINDOW_BYTES = 16 * 16 * 1024 * 1024
INPUT_TOKEN = 151644
KV_CAPACITY = 1129
KV_TOKEN_STRIDE_BYTES = 12288


class Qwen25StaticNumericPackageError(ValueError):
    """The static CModel artifact cannot be represented by the SoC ABI."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy_range(output: BinaryIO, source: Path, offset: int, count: int) -> None:
    with source.open("rb") as stream:
        stream.seek(offset)
        remaining = count
        while remaining:
            block = stream.read(min(8 * 1024 * 1024, remaining))
            if not block:
                raise Qwen25StaticNumericPackageError(f"short artifact: {source}")
            output.write(block)
            remaining -= len(block)


def _artifact(root: Path, manifest: dict, name: str) -> Path:
    record = manifest.get("artifacts", {}).get(name)
    if not isinstance(record, dict):
        raise Qwen25StaticNumericPackageError(f"missing artifact {name}")
    path = root / str(record.get("file", ""))
    if (
        not path.is_file()
        or path.stat().st_size != int(record.get("bytes", -1))
        or _sha256_file(path) != record.get("sha256")
    ):
        raise Qwen25StaticNumericPackageError(f"artifact {name} failed size/SHA check")
    return path


def build(
    artifact_dir: Path,
    output_path: Path,
    *,
    expected_output_token: int,
    maximum_cycles: int = 120_000_000,
) -> dict:
    root = artifact_dir.resolve()
    manifest_path = root / "manifest.json"
    try:
        source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise Qwen25StaticNumericPackageError("cannot read static artifact manifest") from error
    if source_manifest.get("format") != "transformer_npu.qwen25_static_full_token_structure.v1":
        raise Qwen25StaticNumericPackageError("artifact is not a static full-token graph")
    if source_manifest.get("activation_replay") is not False:
        raise Qwen25StaticNumericPackageError("activation replay is forbidden")
    if not 0 <= expected_output_token < 151936 or maximum_cycles <= 0:
        raise Qwen25StaticNumericPackageError("invalid token or cycle bound")

    commands = _artifact(root, source_manifest, "commands")
    embedding = _artifact(root, source_manifest, "embedding")
    weights = _artifact(root, source_manifest, "weights")
    parameters = _artifact(root, source_manifest, "parameters_kv")
    command_count = int(source_manifest.get("command_count", 0))
    kv_file_offset = int(source_manifest.get("kv_ring_file_offset", -1))
    kv_bytes = KV_CAPACITY * KV_TOKEN_STRIDE_BYTES
    if commands.stat().st_size != command_count * 16 or command_count <= 0:
        raise Qwen25StaticNumericPackageError("command image/count mismatch")
    if weights.stat().st_size <= WEIGHT_WINDOW_BYTES:
        raise Qwen25StaticNumericPackageError("shared weight/constants image is truncated")
    if kv_file_offset <= 0 or parameters.stat().st_size != kv_file_offset + kv_bytes:
        raise Qwen25StaticNumericPackageError("parameter/KV image layout mismatch")

    table_offset = package.HEADER_BYTES
    commands_offset = package._align(table_offset + package.POSITION_RECORD_BYTES)
    embedding_offset = package._align(commands_offset + commands.stat().st_size)
    weights_offset = package._align(embedding_offset + embedding.stat().st_size)
    constants_offset = weights_offset + WEIGHT_WINDOW_BYTES
    tokenizer_offset = package._align(weights_offset + weights.stat().st_size)
    initial_kv_offset = package._align(tokenizer_offset + kv_file_offset)
    total_bytes = initial_kv_offset + kv_bytes
    command_sha = _sha256_file(commands)
    header = package.HEADER.pack(
        package.MAGIC,
        package.VERSION,
        package.HEADER_BYTES,
        package.POSITION_RECORD_BYTES,
        1,
        0,
        KV_CAPACITY,
        151936,
        24,
        2,
        64,
        2,
        KV_TOKEN_STRIDE_BYTES,
        0x10000,
        0xE0000,
        package.FLAG_POSITION_SPECIALIZED | package.FLAG_KV_RING,
        expected_output_token,
        total_bytes,
        table_offset,
        commands_offset,
        embedding_offset,
        weights_offset,
        constants_offset,
        tokenizer_offset,
        initial_kv_offset,
        bytes(32),
    )
    record = package.POSITION_RECORD.pack(
        0, 1, commands_offset, command_count, 0, maximum_cycles,
        bytes.fromhex(command_sha),
    )
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    try:
        with temporary.open("wb+") as output:
            output.write(header)
            package._write_padding(output, table_offset)
            output.write(record)
            package._write_padding(output, commands_offset)
            _copy_range(output, commands, 0, commands.stat().st_size)
            package._write_padding(output, embedding_offset)
            _copy_range(output, embedding, 0, embedding.stat().st_size)
            package._write_padding(output, weights_offset)
            _copy_range(output, weights, 0, weights.stat().st_size)
            package._write_padding(output, tokenizer_offset)
            _copy_range(output, parameters, 0, kv_file_offset)
            package._write_padding(output, initial_kv_offset)
            _copy_range(output, parameters, kv_file_offset, kv_bytes)
            package._write_padding(output, total_bytes)
            output.flush()
            output.seek(0)
            digest = hashlib.sha256(output.read()).digest()
            output.seek(package.HEADER.size - 32)
            output.write(digest)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()

    result = {
        "format": FORMAT,
        "package": str(output_path),
        "package_bytes": total_bytes,
        "package_sha256": _sha256_file(output_path),
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": _sha256_file(manifest_path),
        "validation_scope": "one complete numerical token graph; no activation replay",
        "input_token_id": INPUT_TOKEN,
        "expected_output_token_id": expected_output_token,
        "maximum_cycles": maximum_cycles,
        "command_count": command_count,
        "ddr_timing_required": True,
        "release_sampling_executable": False,
        "three_turn_acceptance": False,
        "diagnostic_decode": "greedy_argmax",
    }
    manifest_output = output_path.with_suffix(output_path.suffix + ".json")
    manifest_output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-output-token", type=int, required=True)
    parser.add_argument("--maximum-cycles", type=int, default=120_000_000)
    args = parser.parse_args(argv)
    print(json.dumps(build(
        args.artifact,
        args.output,
        expected_output_token=args.expected_output_token,
        maximum_cycles=args.maximum_cycles,
    ), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
