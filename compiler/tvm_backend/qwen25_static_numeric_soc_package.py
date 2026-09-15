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
import struct
from pathlib import Path
from typing import BinaryIO, Sequence

from compiler.tvm_backend import qwen25_static_full_package as package
from compiler.tvm_backend import qwen25_mqr4_mixed_image as mixed_image
from compiler.tvm_backend.qwen25_mqr4_soc_relocation import (
    Qwen25Mqr4SocRelocationError,
    relocate_external_descriptors,
)


FORMAT = "transformer_npu.qwen25_static_numeric_soc_benchmark.v1"
WEIGHT_WINDOW_BYTES = 16 * 16 * 1024 * 1024
EMPTY_CONSTANTS_BYTES = 64
MIXED_WEIGHT_IMAGE_FORMAT_V1 = "transformer_npu.qwen25_mqr4_mixed_weight_image.v1"
# v2 uses the same selector-2 weight image / selector-5 parameter layout as
# v3, but predates the explicit tile-major metadata fields.  The static v26
# linker emits this ABI, so accept it after validating the same byte ranges
# and SHA-256 identities below.
MIXED_WEIGHT_IMAGE_FORMAT_V2 = "transformer_npu.qwen25_mqr4_mixed_weight_image.v2"
MIXED_WEIGHT_IMAGE_FORMAT = mixed_image.FORMAT
INPUT_TOKEN = 151644
KV_CAPACITY = 1129
KV_TOKEN_STRIDE_BYTES = 12288
LAYER_COUNT = 24
HIDDEN_SIZE = 896
LAYER_ELEMENT_BYTES = 2
DEBUG_MAGIC = b"Q25DBG1\0"
DEBUG_VERSION = 1
DEBUG_HEADER = struct.Struct("<8s6I4Q")
DEBUG_PROBE = struct.Struct("<4I2Q")
SOC_DDR_BASE = 0x0000001000000000


class Qwen25StaticNumericPackageError(ValueError):
    """The static CModel artifact cannot be represented by the SoC ABI."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_range(path: Path, offset: int, count: int) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        stream.seek(offset)
        remaining = count
        while remaining:
            block = stream.read(min(8 * 1024 * 1024, remaining))
            if not block:
                raise Qwen25StaticNumericPackageError(f"short artifact: {path}")
            digest.update(block)
            remaining -= len(block)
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


def _mixed_weight_layout(
    root: Path, source_manifest: dict, weights: Path, parameters: Path
) -> dict | None:
    """Validate the mixed MQR4 weight and LM-head parameter placement."""
    manifest_name = source_manifest.get("weight_window_repack_manifest")
    mixed_count = int(source_manifest.get("mixed_weight_window_count", 0))
    if manifest_name is None and mixed_count == 0:
        return None
    if not isinstance(manifest_name, str) or not manifest_name or mixed_count <= 0:
        raise Qwen25StaticNumericPackageError("mixed weight image metadata is incomplete")
    root = root.resolve()
    repack_path = (root / manifest_name).resolve()
    try:
        repack_path.relative_to(root)
    except ValueError as error:
        raise Qwen25StaticNumericPackageError(
            "mixed weight image manifest escapes artifact directory"
        ) from error
    try:
        repack = json.loads(repack_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise Qwen25StaticNumericPackageError(
            "cannot read mixed weight image manifest"
        ) from error
    repack_format = repack.get("format")
    if repack_format not in {
        MIXED_WEIGHT_IMAGE_FORMAT_V1,
        MIXED_WEIGHT_IMAGE_FORMAT_V2,
        MIXED_WEIGHT_IMAGE_FORMAT,
    }:
        raise Qwen25StaticNumericPackageError("unsupported mixed weight image format")
    shared = repack.get("shared_image")
    if not isinstance(shared, dict):
        raise Qwen25StaticNumericPackageError("mixed weight image record is missing")
    shared_path = (repack_path.parent / str(shared.get("file", ""))).resolve()
    if (
        shared_path != weights.resolve()
        or int(shared.get("size_bytes", -1)) != weights.stat().st_size
        or shared.get("sha256") != _sha256_file(weights)
        or int(shared.get("window_count", -1)) != mixed_count
    ):
        raise Qwen25StaticNumericPackageError(
            "mixed weight image failed path/size/SHA/window validation"
        )

    decoder = repack.get("decoder_linears")
    segments = repack.get("segments")
    coverage = repack.get("coverage")
    if (
        not isinstance(decoder, list)
        or not isinstance(segments, list)
        or not isinstance(coverage, dict)
    ):
        raise Qwen25StaticNumericPackageError("mixed weight image coverage is incomplete")
    if (
        len(decoder) != int(coverage.get("decoder_linear_count", -1))
        or len(segments) != int(coverage.get("lm_head_segment_count", -1))
        or int(coverage.get("packed_payload_bytes", -1))
        + int(coverage.get("packed_padding_bytes", -1)) != weights.stat().st_size
    ):
        raise Qwen25StaticNumericPackageError("mixed weight image coverage mismatch")
    weight_references = [entry.get("weight") for entry in decoder]
    weight_references.extend(entry.get("weight") for entry in segments)
    for reference in weight_references:
        if not isinstance(reference, dict):
            raise Qwen25StaticNumericPackageError("mixed weight image reference is missing")
        offset = int(reference.get("image_offset", -1))
        size = int(reference.get("size_bytes", -1))
        if (
            reference.get("base_select") != "weight"
            or int(reference.get("base_select_id", -1)) != 2
            or offset < 0
            or size <= 0
            or offset + size > weights.stat().st_size
        ):
            raise Qwen25StaticNumericPackageError(
                "mixed weight image contains a non-selector-2 or out-of-range reference"
            )

    parameter_references = [entry.get("parameter") for entry in segments]
    if repack_format == MIXED_WEIGHT_IMAGE_FORMAT_V1:
        for reference in parameter_references:
            if not isinstance(reference, dict):
                raise Qwen25StaticNumericPackageError(
                    "mixed weight image parameter reference is missing"
                )
            offset = int(reference.get("image_offset", -1))
            size = int(reference.get("size_bytes", -1))
            if (
                reference.get("base_select") != "weight"
                or int(reference.get("base_select_id", -1)) != 2
                or offset < 0
                or size <= 0
                or offset + size > weights.stat().st_size
            ):
                raise Qwen25StaticNumericPackageError(
                    "legacy mixed image contains an invalid LM-head parameter reference"
                )
        layout = "mixed_mqr4_selector2_only"
        parameter_record = {}
    else:
        shared_parameters = repack.get("shared_parameter_image")
        if not isinstance(shared_parameters, dict):
            raise Qwen25StaticNumericPackageError(
                "mixed v3 LM-head parameter image record is missing"
            )
        parameter_base = int(shared_parameters.get("base_offset", -1))
        parameter_end = int(shared_parameters.get("end_offset", -1))
        parameter_bytes = int(shared_parameters.get("size_bytes", -1))
        parameter_sha = shared_parameters.get("sha256")
        if (
            parameter_base < 0
            or parameter_end != parameter_base + parameter_bytes
            or parameter_bytes <= 0
            or parameter_end > parameters.stat().st_size
            or parameter_sha != _sha256_range(
                parameters, parameter_base, parameter_bytes
            )
            or int(coverage.get("packed_parameter_payload_bytes", -1))
            + int(coverage.get("packed_parameter_padding_bytes", -1))
            != parameter_bytes
            or int(source_manifest.get(
                "mixed_lm_head_parameter_base_offset", parameter_base
            )) != parameter_base
            or int(source_manifest.get(
                "mixed_lm_head_parameter_bytes", parameter_bytes
            )) != parameter_bytes
        ):
            raise Qwen25StaticNumericPackageError(
                "mixed v3 LM-head parameter image failed range/SHA validation"
            )
        for reference in parameter_references:
            if not isinstance(reference, dict):
                raise Qwen25StaticNumericPackageError(
                    "mixed v3 LM-head parameter reference is missing"
                )
            offset = int(reference.get("image_offset", -1))
            size = int(reference.get("size_bytes", -1))
            if (
                reference.get("base_select") != "kv"
                or int(reference.get("base_select_id", -1)) != 5
                or offset < parameter_base
                or size <= 0
                or offset + size > parameter_end
            ):
                raise Qwen25StaticNumericPackageError(
                    "mixed v3 LM-head parameter is outside selector-5 image"
                )
        layout = "mixed_mqr4_selector2_weight_selector5_parameters"
        parameter_record = {
            "selector5_parameter_base": parameter_base,
            "selector5_parameter_bytes": parameter_bytes,
            "selector5_parameter_sha256": parameter_sha,
        }
    return {
        "format": repack_format,
        "layout": layout,
        "manifest": str(repack_path),
        "manifest_sha256": _sha256_file(repack_path),
        "window_count": mixed_count,
        "selector2_bytes": weights.stat().st_size,
        "selector3_placeholder_bytes": EMPTY_CONSTANTS_BYTES,
        "decoder_linear_count": len(decoder),
        "lm_head_segment_count": len(segments),
        **parameter_record,
    }


def build(
    artifact_dir: Path,
    output_path: Path,
    *,
    cmodel_output: Path,
    expected_output_token: int,
    maximum_cycles: int = 120_000_000,
    layer_diagnostic: bool = True,
    probe_stop_command: int | None = None,
    probe_l1_address: int | None = None,
    probe_expected: Path | None = None,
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
    checkpoints = _artifact(root, source_manifest, "layer_checkpoints")
    command_count = int(source_manifest.get("command_count", 0))
    kv_file_offset = int(source_manifest.get("kv_ring_file_offset", -1))
    kv_bytes = KV_CAPACITY * KV_TOKEN_STRIDE_BYTES
    if commands.stat().st_size != command_count * 16 or command_count <= 0:
        raise Qwen25StaticNumericPackageError("command image/count mismatch")
    if checkpoints.stat().st_size != LAYER_COUNT * 4:
        raise Qwen25StaticNumericPackageError("layer checkpoint table size mismatch")
    checkpoint_values = struct.unpack(
        f"<{LAYER_COUNT}I", checkpoints.read_bytes()
    )
    if any(
        value >= command_count
        or (index != 0 and value <= checkpoint_values[index - 1])
        for index, value in enumerate(checkpoint_values)
    ):
        raise Qwen25StaticNumericPackageError("invalid layer checkpoint table")
    try:
        cmodel_bytes = cmodel_output.resolve().read_bytes()
    except OSError as error:
        raise Qwen25StaticNumericPackageError("cannot read CModel checkpoint output") from error
    expected_layer_bytes = LAYER_COUNT * HIDDEN_SIZE * LAYER_ELEMENT_BYTES
    if len(cmodel_bytes) != 4 + expected_layer_bytes:
        raise Qwen25StaticNumericPackageError("CModel checkpoint output size mismatch")
    if int.from_bytes(cmodel_bytes[:4], "little") != expected_output_token:
        raise Qwen25StaticNumericPackageError(
            "CModel output token differs from expected output token"
        )
    expected_layers = cmodel_bytes[4:]
    probe_arguments = (probe_stop_command, probe_l1_address, probe_expected)
    if any(value is not None for value in probe_arguments):
        if any(value is None for value in probe_arguments):
            raise Qwen25StaticNumericPackageError(
                "probe stop command, L1 address and expected image are required together"
            )
        assert probe_stop_command is not None
        assert probe_l1_address is not None
        assert probe_expected is not None
        if not 0 <= probe_stop_command < command_count:
            raise Qwen25StaticNumericPackageError(
                "diagnostic probe stop command is outside the command image"
            )
        try:
            probe_bytes = probe_expected.resolve().read_bytes()
        except OSError as error:
            raise Qwen25StaticNumericPackageError(
                "cannot read diagnostic probe image"
            ) from error
        if (not probe_bytes or len(probe_bytes) % 4 != 0 or
                probe_l1_address < 0 or probe_l1_address % 4 != 0 or
                probe_l1_address + len(probe_bytes) > 1024 * 1024):
            raise Qwen25StaticNumericPackageError("invalid diagnostic probe range")
    else:
        probe_bytes = b""
    if kv_file_offset <= 0 or parameters.stat().st_size != kv_file_offset + kv_bytes:
        raise Qwen25StaticNumericPackageError("parameter/KV image layout mismatch")
    weight_layout = _mixed_weight_layout(
        root, source_manifest, weights, parameters
    )
    if weight_layout is None and weights.stat().st_size <= WEIGHT_WINDOW_BYTES:
        raise Qwen25StaticNumericPackageError("shared weight/constants image is truncated")

    if probe_bytes and not layer_diagnostic:
        raise Qwen25StaticNumericPackageError(
            "diagnostic probes require layer diagnostic mode"
        )
    table_offset = package.HEADER_BYTES
    debug_offset = table_offset + package.POSITION_RECORD_BYTES
    if layer_diagnostic:
        checkpoints_offset = debug_offset + DEBUG_HEADER.size
        expected_layers_offset = package._align(
            checkpoints_offset + checkpoints.stat().st_size
        )
        probes_offset = package._align(expected_layers_offset + len(expected_layers))
        probe_expected_offset = probes_offset + DEBUG_PROBE.size if probe_bytes else 0
        commands_offset = package._align(
            probe_expected_offset + len(probe_bytes)
            if probe_bytes else probes_offset
        )
    else:
        checkpoints_offset = 0
        expected_layers_offset = 0
        probes_offset = 0
        probe_expected_offset = 0
        commands_offset = package._align(debug_offset)
    embedding_offset = package._align(commands_offset + commands.stat().st_size)
    weights_offset = package._align(embedding_offset + embedding.stat().st_size)
    if weight_layout is None:
        constants_offset = weights_offset + WEIGHT_WINDOW_BYTES
        tokenizer_offset = package._align(weights_offset + weights.stat().st_size)
        weight_layout = {
            "layout": "legacy_split_weight_constants",
            "window_count": WEIGHT_WINDOW_BYTES // (16 * 1024 * 1024),
            "selector2_bytes": WEIGHT_WINDOW_BYTES,
            "selector3_bytes": weights.stat().st_size - WEIGHT_WINDOW_BYTES,
        }
    else:
        constants_offset = package._align(weights_offset + weights.stat().st_size)
        tokenizer_offset = constants_offset + EMPTY_CONSTANTS_BYTES
    initial_kv_offset = package._align(tokenizer_offset + kv_file_offset)
    total_bytes = initial_kv_offset + kv_bytes
    source_parameter_base = package._align(
        package._align(embedding.stat().st_size) + weights.stat().st_size
    )
    source_command_image = commands.read_bytes()
    try:
        relocation = relocate_external_descriptors(
            source_command_image, source_manifest,
            source_parameter_base=source_parameter_base,
            source_parameter_bytes=kv_file_offset,
            target_parameter_base=SOC_DDR_BASE + tokenizer_offset,
            target_parameter_bytes=kv_file_offset,
            axi_guard_base=SOC_DDR_BASE,
            axi_guard_bytes=total_bytes,
        )
    except Qwen25Mqr4SocRelocationError as error:
        raise Qwen25StaticNumericPackageError(
            f"cannot relocate MQR4 descriptors: {error}"
        ) from error
    command_image = relocation.commands
    command_sha = hashlib.sha256(command_image).hexdigest()
    header = package.HEADER.pack(
        package.MAGIC,
        package.VERSION,
        package.HEADER_BYTES,
        package.POSITION_RECORD_BYTES,
        1,
        0,
        KV_CAPACITY,
        151936,
        LAYER_COUNT,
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
    debug_header = DEBUG_HEADER.pack(
        DEBUG_MAGIC,
        DEBUG_VERSION,
        DEBUG_HEADER.size,
        LAYER_COUNT,
        HIDDEN_SIZE,
        LAYER_ELEMENT_BYTES,
        1 if probe_bytes else 0,
        checkpoints_offset,
        expected_layers_offset,
        len(expected_layers),
        probes_offset if probe_bytes else 0,
    )
    debug_probe = (
        DEBUG_PROBE.pack(
            int(probe_stop_command) + 1,
            int(probe_l1_address),
            len(probe_bytes),
            0,
            probe_expected_offset,
            0,
        )
        if probe_bytes else b""
    )
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    try:
        with temporary.open("wb+") as output:
            output.write(header)
            package._write_padding(output, table_offset)
            output.write(record)
            if layer_diagnostic:
                package._write_padding(output, debug_offset)
                output.write(debug_header)
                package._write_padding(output, checkpoints_offset)
                _copy_range(output, checkpoints, 0, checkpoints.stat().st_size)
                package._write_padding(output, expected_layers_offset)
                output.write(expected_layers)
                if probe_bytes:
                    package._write_padding(output, probes_offset)
                    output.write(debug_probe)
                    package._write_padding(output, probe_expected_offset)
                    output.write(probe_bytes)
            package._write_padding(output, commands_offset)
            output.write(command_image)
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
        "weight_image_layout": weight_layout,
        "mqr4_external_descriptor_relocation": {
            "relocated_commands": relocation.relocated_commands,
            "source_command_sha256": hashlib.sha256(
                source_command_image
            ).hexdigest(),
            "linked_command_sha256": command_sha,
            "source_parameter_base": relocation.source_parameter_base,
            "source_parameter_bytes": relocation.source_parameter_bytes,
            "source_parameter_end": (
                relocation.source_parameter_base
                + relocation.source_parameter_bytes
            ),
            "target_parameter_base": relocation.target_parameter_base,
            "target_parameter_bytes": relocation.target_parameter_bytes,
            "target_parameter_end": (
                relocation.target_parameter_base
                + relocation.target_parameter_bytes
            ),
            "target_section": "tokenizer",
            "package_axi_guard_base": SOC_DDR_BASE,
            "package_axi_guard_end": SOC_DDR_BASE + total_bytes,
        },
        "execution_mode": "layer_diagnostic" if layer_diagnostic else "continuous",
        "layer_checkpoint_diagnostic": layer_diagnostic,
        "layer_checkpoint_count": LAYER_COUNT if layer_diagnostic else 0,
        "layer_checkpoint_commands": (
            list(checkpoint_values) if layer_diagnostic else []
        ),
        "expected_layers_sha256": (
            hashlib.sha256(expected_layers).hexdigest()
            if layer_diagnostic else None
        ),
        "cmodel_output": str(cmodel_output.resolve()),
        "cmodel_output_sha256": _sha256_file(cmodel_output.resolve()),
        "diagnostic_probe": (
            {
                "stop_command": probe_stop_command,
                "command_end": int(probe_stop_command) + 1,
                "l1_address": probe_l1_address,
                "bytes": len(probe_bytes),
                "sha256": hashlib.sha256(probe_bytes).hexdigest(),
            }
            if probe_bytes else None
        ),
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
    parser.add_argument("--cmodel-output", type=Path, required=True)
    parser.add_argument("--expected-output-token", type=int, required=True)
    parser.add_argument("--maximum-cycles", type=int, default=120_000_000)
    parser.add_argument(
        "--continuous", action="store_true",
        help="run the complete command stream once without layer stop/readback overhead",
    )
    parser.add_argument("--probe-stop-command", type=int)
    parser.add_argument("--probe-l1-address", type=lambda value: int(value, 0))
    parser.add_argument("--probe-expected", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(build(
        args.artifact,
        args.output,
        cmodel_output=args.cmodel_output,
        expected_output_token=args.expected_output_token,
        maximum_cycles=args.maximum_cycles,
        layer_diagnostic=not args.continuous,
        probe_stop_command=args.probe_stop_command,
        probe_l1_address=args.probe_l1_address,
        probe_expected=args.probe_expected,
    ), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
