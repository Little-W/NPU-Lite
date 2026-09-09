#!/usr/bin/env python3
"""Pack the staged Qwen2.5 AWQ Linear token for bare-metal SoC replay.

This format deliberately identifies itself as a staged validation package:
the commands, W4 weights and requant records are compiler products, while the
per-Linear INT8 inputs are captured at one validated decode position.  The
package therefore proves the SoC Matrix/DMA/program-sequencer path without
claiming that the non-Linear transformer graph has already been lowered.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
from pathlib import Path
from typing import Any, BinaryIO, Mapping, Sequence

from compiler.traditional import npu_assembler


MAGIC = b"Q25STG1\0"
FORMAT = "transformer_npu.qwen25_awq_soc_staged_package.v1"
VERSION = 1
HEADER_BYTES = 192
HEADER = struct.Struct("<8s12I6Q32s")
RECORD = struct.Struct("<QIIQIIQIIQIIII")
ALIGNMENT = 64

FLAG_LOAD_ACTIVATION = 1 << 0
FLAG_FIRST_LINEAR_SEGMENT = 1 << 1
FLAG_LM_HEAD = 1 << 2
FLAG_NPU_POSTPROCESS = 1 << 3

ARGMAX_RESULT_L1 = 0x17FC0
LM_HEAD_TILE_COLUMNS = 16
LM_HEAD_TILE_BYTES = 64
MAX_PROGRAM_COMMANDS = 250


class StagedPackageError(RuntimeError):
    """The composition and captured activations cannot form a package."""


def _align(value: int, alignment: int = ALIGNMENT) -> int:
    return (value + alignment - 1) // alignment * alignment


def _object(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise StagedPackageError(f"{label} must be an object")
    return value


def _array(value: object, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise StagedPackageError(f"{label} must be an array")
    return value


def _integer(value: object, label: str, *, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise StagedPackageError(f"{label} must be an integer >= {minimum}")
    return value


def _inside(directory: Path, filename: object, label: str) -> Path:
    if not isinstance(filename, str) or not filename:
        raise StagedPackageError(f"{label}.file must be a non-empty string")
    path = (directory / filename).resolve()
    try:
        path.relative_to(directory.resolve())
    except ValueError as error:
        raise StagedPackageError(f"{label} escapes its directory") from error
    if not path.is_file():
        raise StagedPackageError(f"missing {label}: {path}")
    return path


def _verified_artifact(directory: Path, descriptor: object, label: str) -> Path:
    item = _object(descriptor, label)
    path = _inside(directory, item.get("file"), label)
    size = _integer(item.get("size_bytes"), f"{label}.size_bytes", minimum=1)
    if path.stat().st_size != size:
        raise StagedPackageError(f"{label} size differs from its manifest")
    expected = item.get("sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise StagedPackageError(f"{label}.sha256 is invalid")
    if _file_sha256(path) != expected:
        raise StagedPackageError(f"{label} SHA-256 differs from its manifest")
    return path


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_padding(stream: BinaryIO, target: int) -> None:
    current = stream.tell()
    if current > target:
        raise StagedPackageError("internal package layout overlap")
    if current != target:
        stream.write(bytes(target - current))


def _compile_command_program(operations: list[dict[str, Any]]) -> bytes:
    document = {
        "schema_version": 1,
        "target": {"command_format": npu_assembler.COMMAND_FORMAT},
        "tensors": {},
        "operations": operations,
    }
    _compiled, image = npu_assembler.compile_document(document)
    return image


def _npu_argmax_programs(vocabulary: int, output_l1: int = 0x50000) -> list[bytes]:
    """Reduce Matrix compact-C INT8 logits without copying or a CPU scan."""
    programs: list[bytes] = []
    argmax_operations: list[dict[str, Any]] = []
    offset = 0
    while offset < vocabulary:
        count = min(256, vocabulary - offset)
        is_final = offset + count == vocabulary
        name = f"lm_head.argmax.{offset // 256}"
        operation = {
            "name": name,
            "engine": "complex",
            "opcode": "ARGMAX",
            "fields": {
                "common": {
                    "src0": {
                        "addr": output_l1 +
                        (offset // LM_HEAD_TILE_COLUMNS) * LM_HEAD_TILE_BYTES,
                        "space": "l1",
                        "dtype": "int8",
                    },
                    "dst": {
                        "addr": ARGMAX_RESULT_L1,
                        "space": "l1",
                        "dtype": "int32",
                    },
                },
                "complex": {
                    "rows": 1,
                    "length": count,
                    "slice_role": "reduce0_final" if is_final else "reduce0_partial",
                    "matrix_tiled_c": True,
                },
            },
        }
        if argmax_operations:
            operation["depends_on"] = [argmax_operations[-1]["name"]]
        argmax_operations.append(operation)
        if len(argmax_operations) == MAX_PROGRAM_COMMANDS or is_final:
            programs.append(_compile_command_program(argmax_operations))
            argmax_operations = []
        offset += count
    return programs


def build_staged_package(
    composition_path: Path,
    activation_manifest_path: Path,
    output_path: Path,
    *,
    layout_path: Path | None = None,
) -> dict[str, Any]:
    composition_path = composition_path.resolve()
    composition_dir = composition_path.parent
    activation_manifest_path = activation_manifest_path.resolve()
    activation_dir = activation_manifest_path.parent
    composition = _object(
        json.loads(composition_path.read_text(encoding="utf-8")), "composition"
    )
    activations = _object(
        json.loads(activation_manifest_path.read_text(encoding="utf-8")),
        "activation manifest",
    )
    if composition.get("format") != "transformer_npu.qwen25_awq_w4a8_composition.v1":
        raise StagedPackageError("unsupported composition format")
    if activations.get("format") != "transformer_npu.qwen25_awq_decode_activations.v1":
        raise StagedPackageError("unsupported activation manifest format")
    composition_sha = composition.get("composition_sha256")
    if not isinstance(composition_sha, str) or len(composition_sha) != 64:
        raise StagedPackageError("composition_sha256 is invalid")
    if activations.get("composition_sha256") != composition_sha:
        raise StagedPackageError("activation bundle belongs to another composition")

    artifact_manifest = _object(composition.get("artifacts"), "artifacts")
    commands = _verified_artifact(
        composition_dir, artifact_manifest.get("commands"), "commands"
    )
    weights = _verified_artifact(
        composition_dir, artifact_manifest.get("weights"), "weights"
    )
    parameters = _verified_artifact(
        composition_dir, artifact_manifest.get("parameters"), "parameters"
    )
    activation_image = _inside(
        activation_dir, activations.get("activation_image"), "activation image"
    )
    activation_bytes = _integer(
        activations.get("activation_image_bytes"), "activation_image_bytes", minimum=1
    )
    if activation_image.stat().st_size != activation_bytes:
        raise StagedPackageError("activation image size differs from its manifest")
    activation_sha = _file_sha256(activation_image)
    if activation_sha != activations.get("activation_image_sha256"):
        raise StagedPackageError("activation image SHA-256 differs from its manifest")

    linear_plans = _array(composition.get("linears"), "linears")
    activation_rows = _array(activations.get("linears"), "activation linears")
    if len(activation_rows) != len(linear_plans):
        raise StagedPackageError("activation and composition Linear counts differ")
    activation_by_linear: dict[int, Mapping[str, Any]] = {}
    for position, raw in enumerate(activation_rows):
        row = _object(raw, f"activation linears[{position}]")
        index = _integer(row.get("linear_index"), "linear_index")
        if index in activation_by_linear:
            raise StagedPackageError("duplicate activation linear_index")
        activation_by_linear[index] = row

    segments = _array(composition.get("segments"), "segments")
    if not segments:
        raise StagedPackageError("composition has no segments")
    vocabulary = _integer(linear_plans[-1].get("n"), "lm_head.n", minimum=1)
    if linear_plans[-1].get("name") != "lm_head":
        raise StagedPackageError("last Linear must be lm_head")
    layout = _object(composition.get("l1_layout"), "l1_layout")
    output_layout = _object(layout.get("output_tile"), "output_tile")
    l1_output = _integer(output_layout.get("base"), "output_tile.base")
    postprocess_programs = _npu_argmax_programs(vocabulary, l1_output)
    command_content = commands.read_bytes() + b"".join(postprocess_programs)
    total_record_count = len(segments) + len(postprocess_programs)
    table_offset = HEADER_BYTES
    commands_offset = _align(table_offset + total_record_count * RECORD.size)
    weights_offset = _align(commands_offset + len(command_content))
    parameters_offset = _align(weights_offset + weights.stat().st_size)
    activations_offset = _align(parameters_offset + parameters.stat().st_size)
    total_bytes = _align(activations_offset + activation_bytes)

    l1_activation = _integer(_object(layout.get("activation"), "activation").get("base"), "activation.base")
    l1_weight = _integer(_object(layout.get("weight"), "weight").get("base"), "weight.base")
    tile_stride = _integer(output_layout.get("tile_stride_bytes"), "tile_stride_bytes", minimum=1)
    param_layout = _object(layout.get("parameter_window"), "parameter_window")
    l1_param_base = _integer(param_layout.get("base"), "parameter_window.base")
    l1_param_limit = _integer(param_layout.get("limit"), "parameter_window.limit", minimum=1)
    expected_token = _integer(activations.get("expected_token_id"), "expected_token_id")

    encoded_records = bytearray()
    previous_linear = -1
    lm_head_index = len(linear_plans) - 1
    for segment_index, raw in enumerate(segments):
        segment = _object(raw, f"segments[{segment_index}]")
        linear_index = _integer(segment.get("linear_index"), "segment.linear_index")
        if linear_index >= len(linear_plans) or linear_index not in activation_by_linear:
            raise StagedPackageError("segment linear_index is outside the activation bundle")
        command = _object(segment.get("command_image"), "segment.command_image")
        weight = _object(segment.get("weight_image"), "segment.weight_image")
        parameter = _object(segment.get("parameter_image"), "segment.parameter_image")
        columns = _array(segment.get("columns"), "segment.columns")
        if len(columns) != 2:
            raise StagedPackageError("segment.columns must contain first and stop")
        command_relative = _integer(command.get("offset"), "command.offset")
        command_size = _integer(command.get("size_bytes"), "command.size_bytes", minimum=16)
        if command_size % 16 != 0 or command_relative + command_size > commands.stat().st_size:
            raise StagedPackageError("segment command range is invalid")
        weight_relative = _integer(weight.get("offset"), "weight.offset")
        weight_size = _integer(weight.get("size_bytes"), "weight.size_bytes", minimum=1)
        parameter_relative = _integer(parameter.get("offset"), "parameter.offset")
        parameter_size = _integer(parameter.get("size_bytes"), "parameter.size_bytes", minimum=1)
        if weight_relative + weight_size > weights.stat().st_size:
            raise StagedPackageError("segment weight range is invalid")
        if parameter_relative + parameter_size > parameters.stat().st_size:
            raise StagedPackageError("segment parameter range is invalid")
        activation = activation_by_linear[linear_index]
        captured_offset = _integer(activation.get("offset"), "activation.offset")
        captured_bytes = _integer(activation.get("bytes"), "activation.bytes", minimum=1)
        if captured_offset + captured_bytes > activation_bytes:
            raise StagedPackageError("captured activation range is invalid")
        first = _integer(columns[0], "columns[0]")
        stop = _integer(columns[1], "columns[1]", minimum=first + 1)
        flags = 0
        residency = _object(segment.get("activation_l1_residency"), "activation_l1_residency")
        if residency.get("loaded_by_this_segment") is True:
            flags |= FLAG_LOAD_ACTIVATION
        if linear_index != previous_linear:
            flags |= FLAG_FIRST_LINEAR_SEGMENT
        if linear_index == lm_head_index and linear_plans[linear_index].get("name") == "lm_head":
            flags |= FLAG_LM_HEAD
        previous_linear = linear_index
        encoded_records.extend(
            RECORD.pack(
                commands_offset + command_relative,
                command_size // 16,
                linear_index,
                weights_offset + weight_relative,
                weight_size,
                flags,
                parameters_offset + parameter_relative,
                parameter_size,
                captured_bytes,
                activations_offset + captured_offset,
                first,
                stop,
                _integer(_object(segment.get("output_l1"), "output_l1").get("base"), "output_l1.base"),
                segment_index,
            )
        )

    postprocess_command_offset = commands.stat().st_size
    for program_index, program in enumerate(postprocess_programs):
        segment_index = len(segments) + program_index
        encoded_records.extend(
            RECORD.pack(
                commands_offset + postprocess_command_offset,
                len(program) // 16,
                lm_head_index,
                weights_offset,
                1,
                FLAG_LM_HEAD | FLAG_NPU_POSTPROCESS,
                parameters_offset,
                1,
                1,
                activations_offset,
                0,
                1,
                ARGMAX_RESULT_L1,
                segment_index,
            )
        )
        postprocess_command_offset += len(program)

    header = HEADER.pack(
        MAGIC,
        VERSION,
        HEADER_BYTES,
        RECORD.size,
        total_record_count,
        len(linear_plans),
        expected_token,
        l1_activation,
        l1_weight,
        l1_output,
        l1_param_base,
        l1_param_limit,
        tile_stride,
        total_bytes,
        table_offset,
        commands_offset,
        weights_offset,
        parameters_offset,
        activations_offset,
        bytes.fromhex(composition_sha),
    )
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    try:
        with temporary.open("wb") as stream:
            stream.write(header)
            _write_padding(stream, HEADER_BYTES)
            stream.write(encoded_records)
            for target, source in (
                (weights_offset, weights),
                (parameters_offset, parameters),
                (activations_offset, activation_image),
            ):
                _write_padding(stream, target)
                with source.open("rb") as input_stream:
                    shutil.copyfileobj(input_stream, stream, 8 * 1024 * 1024)
            stream.seek(commands_offset)
            stream.write(command_content)
            stream.seek(total_bytes)
            _write_padding(stream, total_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()

    result = {
        "activation_source": str(activation_manifest_path),
        "artifacts": {
            "activations": {"offset": activations_offset, "bytes": activation_bytes},
            "commands": {"offset": commands_offset, "bytes": len(command_content)},
            "parameters": {"offset": parameters_offset, "bytes": parameters.stat().st_size},
            "segment_table": {"offset": table_offset, "bytes": len(encoded_records)},
            "weights": {"offset": weights_offset, "bytes": weights.stat().st_size},
        },
        "composition_sha256": composition_sha,
        "expected_token_id": expected_token,
        "format": FORMAT,
        "linear_count": len(linear_plans),
        "package": str(output_path),
        "package_bytes": total_bytes,
        "package_sha256": _file_sha256(output_path),
        "segment_count": total_record_count,
        "linear_segment_count": len(segments),
        "npu_postprocess_program_count": len(postprocess_programs),
        "argmax_result_l1": ARGMAX_RESULT_L1,
        "validation_scope": "all Linear and lm_head commands with captured non-Linear activations",
    }
    if layout_path is None:
        layout_path = output_path.with_suffix(output_path.suffix + ".json")
    layout_path.parent.mkdir(parents=True, exist_ok=True)
    layout_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--composition", type=Path, required=True)
    parser.add_argument("--activations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layout", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    result = build_staged_package(
        args.composition / "composition.json" if args.composition.is_dir() else args.composition,
        args.activations,
        args.output,
        layout_path=args.layout,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
