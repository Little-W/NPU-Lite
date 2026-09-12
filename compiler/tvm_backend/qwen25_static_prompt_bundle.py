"""Compile a complete ChatML prompt into consecutive native NPU programs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from safetensors import safe_open

from compiler.traditional import npu_assembler
from compiler.tvm_backend import qwen25_static_full_token as full
from compiler.tvm_backend import qwen25_static_vertical_slice as vertical
from compiler.tvm_backend import qwen25_weight_window_repacker as repacker


FORMAT = "transformer_npu.qwen25_static_prompt_bundle.v1"
RECORD_FORMAT = "<QII"
RECORD_BYTES = struct.calcsize(RECORD_FORMAT)
KV_TOKEN_BYTES = vertical.QWEN25_LAYERS * vertical.QWEN25_KV_HEADS * 2 * vertical.QWEN25_HEAD_DIM * 2


class Qwen25StaticPromptBundleError(ValueError):
    pass


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_atomic(path: Path, payload: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary.write(payload)
        temporary_path = Path(temporary.name)
    os.replace(temporary_path, path)


def _load_tokens(path: Path) -> list[int]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(document, dict):
        document = document.get("token_ids")
    if not isinstance(document, list) or not document:
        raise Qwen25StaticPromptBundleError("token JSON must contain a nonempty list")
    result = [int(value) for value in document]
    if any(value < 0 or value >= 151936 for value in result):
        raise Qwen25StaticPromptBundleError("prompt token is outside the vocabulary")
    return result


def produce(
    checkpoint: Path,
    composition_dir: Path,
    calibration_path: Path,
    token_ids: Sequence[int],
    output_dir: Path,
    *,
    kv_capacity: int = 1129,
) -> dict[str, Any]:
    if not token_ids or len(token_ids) > kv_capacity:
        raise Qwen25StaticPromptBundleError("prompt must fit the configured KV ring")
    composition, loaded = full.load_composition_documents(composition_dir)
    mqr4_document, mqr4_commands, mqr4_descriptors = (
        full.mqr4_v2_graph.compile_decoder_linear_images(composition)
    )
    calibration = full._read_json(calibration_path)
    repack_plan, _weight_bytes, _parameter_bytes = repacker.plan_repack(composition_dir)

    parameter_blocks: list[bytes] = []
    layouts_by_position: list[list[dict[str, Any]]] = []
    finals: list[dict[str, int]] = []
    parameter_offsets: list[int] = []
    parameter_cursor = 0
    for position in range(len(token_ids)):
        block, layouts, final = full._build_static_parameter_image(
            checkpoint, calibration, composition,
            logical_base=parameter_cursor, position=position,
            kv_capacity=kv_capacity,
        )
        padded = (len(block) + 63) & ~63
        parameter_offsets.append(parameter_cursor)
        parameter_cursor += padded
        block += bytes(padded - len(block))
        parameter_blocks.append(block)
        layouts_by_position.append(layouts)
        finals.append(final)

    command_payload = bytearray()
    record_payload = bytearray()
    records: list[dict[str, Any]] = []
    for position, token in enumerate(token_ids):
        document = full.build_structural_document(
            composition,
            loaded,
            calibration,
            window_repack=repack_plan,
            static_layouts=layouts_by_position[position],
            final_layout=finals[position],
            kv_ring_offset=0,
            position=position,
            kv_capacity=kv_capacity,
        )
        compiled, commands = npu_assembler.compile_document(document)
        offset = len(command_payload)
        command_payload.extend(commands)
        record_payload.extend(struct.pack(RECORD_FORMAT, offset, len(compiled), int(token)))
        records.append(
            {
                "position": position,
                "input_token": int(token),
                "static_parameter_offset": parameter_offsets[position],
                "command_offset": offset,
                "command_count": len(compiled),
                "command_sha256": _sha256(commands),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    parameters = b"".join(parameter_blocks)
    kv_offset = len(parameters)
    parameter_kv = output_dir / "prompt.parameters-kv.bin"
    with parameter_kv.open("wb") as output:
        output.write(parameters)
        output.seek(kv_offset + kv_capacity * KV_TOKEN_BYTES - 1)
        output.write(b"\0")
    _write_atomic(output_dir / "prompt.commands.bin", bytes(command_payload))
    _write_atomic(output_dir / "prompt.records.bin", bytes(record_payload))
    _write_atomic(output_dir / "prompt.mqr4-v2-linear.cmd128.bin", mqr4_commands)
    _write_atomic(output_dir / "prompt.mqr4-v2-linear.desc256.bin", mqr4_descriptors)
    with safe_open(checkpoint / "model.safetensors", framework="np") as handle:
        embedding = vertical._quantize_embedding_table(
            handle.get_tensor("model.embed_tokens.weight"),
            full._calibration_scale(calibration, "model.embed_tokens.output"),
        )
    _write_atomic(output_dir / "prompt.embedding.i8.bin", embedding)
    materialized = repacker.repack(composition_dir, output_dir / "weight-window-repack")
    weight_image = output_dir / "weight-window-repack" / repacker.IMAGE_NAME
    manifest = {
        "format": FORMAT,
        "position_count": len(token_ids),
        "kv_capacity_tokens": kv_capacity,
        "kv_token_bytes": KV_TOKEN_BYTES,
        "static_parameter_offsets": parameter_offsets,
        "static_parameter_bytes": len(parameters),
        "kv_file_offset": kv_offset,
        "command_bytes": len(command_payload),
        "command_count": sum(record["command_count"] for record in records),
        "records": records,
        "artifacts": {
            "commands": {"file": "prompt.commands.bin", "sha256": _sha256(bytes(command_payload))},
            "records": {"file": "prompt.records.bin", "sha256": _sha256(bytes(record_payload))},
            "embedding": {"file": "prompt.embedding.i8.bin", "sha256": _sha256(embedding)},
            "parameters_kv": {"file": "prompt.parameters-kv.bin", "sha256": _sha256_file(parameter_kv)},
            "weights": {"file": str(weight_image.relative_to(output_dir)), "sha256": _sha256_file(weight_image)},
            "mqr4_v2_linear_commands": {
                "file": "prompt.mqr4-v2-linear.cmd128.bin",
                "bytes": len(mqr4_commands), "sha256": _sha256(mqr4_commands),
            },
            "mqr4_v2_linear_descriptors": {
                "file": "prompt.mqr4-v2-linear.desc256.bin",
                "bytes": len(mqr4_descriptors), "sha256": _sha256(mqr4_descriptors),
            },
        },
        "execution_capabilities": {
            "contract": full.mqr4_v2_graph.CAPABILITY,
            "mqr4_v2_tile_local": True,
            "dynamic_a8_external_descriptor": True,
            "matrix_descriptor_version": 2,
            "required_command_fields": [48, 50],
            "mqr3_fallback": False,
            "l1_bytes": full.L1_BYTES,
            "direct_output_scratch_bytes": 64,
        },
        "mqr4_v2_linear_graph": {
            key: mqr4_document["metadata"][key]
            for key in (
                "layer_count", "linear_count", "command_count",
                "descriptor_count", "descriptor_ddr_base", "descriptor_bytes",
                "command_field_counts", "max_l1_end", "peak_linear_l1_bytes",
                "performance_baseline_only", "performance_target_validated",
                "required_performance_work",
            )
        },
        "weight_window_switch_count_per_program": len(materialized["addressing"]["window_switches"]),
        "runtime_cpu_tensor_math": False,
        "runtime_cpu_large_tensor_bytes_per_token": 0,
        "numeric_validation_pending": True,
    }
    _write_atomic(
        output_dir / "manifest.json",
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(),
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--composition", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kv-capacity", type=int, default=1129)
    args = parser.parse_args(argv)
    manifest = produce(
        args.checkpoint, args.composition, args.calibration,
        _load_tokens(args.tokens), args.output, kv_capacity=args.kv_capacity,
    )
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
