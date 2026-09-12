#!/usr/bin/env python3
"""Build a persistent full-graph Qwen2.5 prompt CModel bundle.

Every prompt position receives a position-specialized NPU program while the
embedding, AWQ weights and KV ring remain shared.  This is the functional
bridge between one-token structural validation and a Q25FUL1 decode package;
it deliberately remains a CModel validation artifact until its final token is
checked against the composition-bound quantized CPU reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from safetensors import safe_open

from compiler.examples.qwen3_int8.run import chat_template_token_ids
from compiler.traditional import npu_assembler
from compiler.tvm_backend import qwen25_static_full_token as full_token
from compiler.tvm_backend import qwen25_weight_window_repacker as window_repacker


FORMAT = "transformer_npu.qwen25_static_full_prompt_cmodel.v1"
DEFAULT_SYSTEM_PROMPT = (
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
)
KV_CAPACITY = 1129
KV_TOKEN_BYTES = 12288
RECORD = struct.Struct("<QII")
DYNAMIC_INPUT_TOKEN = 0xFFFFFFFF


class Qwen25StaticFullPromptError(ValueError):
    """The prompt cannot be lowered to a persistent full-graph bundle."""


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _align64(value: int) -> int:
    return (value + 63) & ~63


def _atomic_write(path: Path, payload: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(payload)
        temporary = Path(stream.name)
    os.replace(temporary, path)


def _prompt_tokens(tokenizer_dir: Path, system_prompt: str, prompt: str) -> list[int]:
    return _conversation_tokens(
        tokenizer_dir,
        system_prompt,
        [{"role": "user", "content": prompt}],
    )


def _conversation_tokens(
    tokenizer_dir: Path,
    system_prompt: str,
    messages: Sequence[Mapping[str, str]],
) -> list[int]:
    from transformers import AutoTokenizer

    normalized: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt}
    ]
    expected_role = "user"
    for index, message in enumerate(messages):
        role = str(message.get("role", ""))
        content = str(message.get("content", ""))
        if role != expected_role or (role == "user" and not content.strip()):
            raise Qwen25StaticFullPromptError(
                f"conversation message {index} must be a valid {expected_role} turn"
            )
        normalized.append({"role": role, "content": content})
        expected_role = "assistant" if role == "user" else "user"
    if not messages or expected_role != "assistant":
        raise Qwen25StaticFullPromptError(
            "conversation must end with a non-empty user turn"
        )
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_dir, local_files_only=True
    )
    tokens = chat_template_token_ids(
        tokenizer,
        normalized,
        enable_thinking=False,
    )
    if not tokens or len(tokens) > KV_CAPACITY:
        raise Qwen25StaticFullPromptError(
            f"prompt token count must be in 1..{KV_CAPACITY}"
        )
    if any(token < 0 or token >= full_token.vertical.QWEN25_VOCAB for token in tokens):
        raise Qwen25StaticFullPromptError("prompt contains an invalid token ID")
    return tokens


def position_input_schedule(
    prompt_tokens: Sequence[int], decode_positions: int, kv_capacity: int = KV_CAPACITY
) -> list[int]:
    """Return fixed prompt IDs followed by previous-output sentinel entries."""

    if not prompt_tokens:
        raise Qwen25StaticFullPromptError("prompt token schedule must not be empty")
    if any(token < 0 or token >= full_token.vertical.QWEN25_VOCAB for token in prompt_tokens):
        raise Qwen25StaticFullPromptError("prompt contains an invalid token ID")
    if decode_positions < 0:
        raise Qwen25StaticFullPromptError("decode position count must be non-negative")
    if len(prompt_tokens) + decode_positions > kv_capacity:
        raise Qwen25StaticFullPromptError(
            "prompt and decode positions must fit the configured KV ring"
        )
    return [int(token) for token in prompt_tokens] + [
        DYNAMIC_INPUT_TOKEN
    ] * decode_positions


def produce(
    checkpoint: Path,
    tokenizer_dir: Path,
    composition_dir: Path,
    calibration_path: Path,
    output_dir: Path,
    *,
    prompt: str | None = None,
    messages: Sequence[Mapping[str, str]] | None = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    decode_positions: int = 0,
) -> dict[str, Any]:
    if messages is None:
        if prompt is None or not prompt.strip():
            raise Qwen25StaticFullPromptError("prompt must not be empty")
        conversation = [{"role": "user", "content": prompt}]
    else:
        if prompt is not None:
            raise Qwen25StaticFullPromptError(
                "prompt and conversation messages are mutually exclusive"
            )
        conversation = [
            {"role": str(item.get("role", "")),
             "content": str(item.get("content", ""))}
            for item in messages
        ]
    composition, loaded = full_token.load_composition_documents(composition_dir)
    mqr4_document, mqr4_commands, mqr4_descriptors = (
        full_token.mqr4_v2_graph.compile_decoder_linear_images(composition)
    )
    calibration = full_token._read_json(calibration_path)
    repack_plan, _source_weights, _source_parameters = (
        window_repacker.plan_repack(composition_dir)
    )
    prompt_tokens = _conversation_tokens(
        tokenizer_dir, system_prompt, conversation
    )
    input_schedule = position_input_schedule(prompt_tokens, decode_positions)
    position_count = len(input_schedule)

    static_image = bytearray()
    layouts: list[tuple[list[dict[str, Any]], dict[str, int]]] = []
    for position in range(position_count):
        logical_base = _align64(len(static_image))
        if logical_base > len(static_image):
            static_image.extend(bytes(logical_base - len(static_image)))
        payload, layer_layouts, final_layout = (
            full_token._build_static_parameter_image(
                checkpoint,
                calibration,
                composition,
                logical_base=logical_base,
                position=position,
                kv_capacity=KV_CAPACITY,
            )
        )
        static_image.extend(payload)
        layouts.append((layer_layouts, final_layout))

    kv_file_offset = _align64(len(static_image))
    if kv_file_offset > full_token.GADDR_WINDOW_BYTES:
        raise Qwen25StaticFullPromptError(
            "position-specialized parameters exceed one constants window"
        )
    if KV_CAPACITY * KV_TOKEN_BYTES > full_token.GADDR_WINDOW_BYTES:
        raise Qwen25StaticFullPromptError("prompt KV ring exceeds one output window")

    command_image = bytearray()
    records = bytearray()
    final_checkpoints: list[int] = []
    position_rows: list[dict[str, Any]] = []
    for position in range(position_count):
        input_token = input_schedule[position]
        layer_layouts, final_layout = layouts[position]
        document = full_token.build_structural_document(
            composition,
            loaded,
            calibration,
            window_repack=repack_plan,
            static_layouts=layer_layouts,
            final_layout=final_layout,
            kv_ring_offset=0,
            position=position,
            kv_capacity=KV_CAPACITY,
        )
        compiled, commands = npu_assembler.compile_document(document)
        command_offset = len(command_image)
        command_image.extend(commands)
        records.extend(RECORD.pack(command_offset, len(compiled), input_token))
        position_rows.append(
            {
                "position": position,
                "input_token_id": (
                    input_token if input_token != DYNAMIC_INPUT_TOKEN else None
                ),
                "input_from_previous_output": input_token == DYNAMIC_INPUT_TOKEN,
                "command_offset": command_offset,
                "command_count": len(compiled),
                "command_sha256": _sha256(commands),
            }
        )
        if position + 1 == position_count:
            names = [str(operation["name"]) for operation in document["operations"]]
            final_checkpoints = [
                names.index(f"full.layer{layer}.ffn.residual.768")
                for layer in range(full_token.vertical.QWEN25_LAYERS)
            ]

    with safe_open(checkpoint / "model.safetensors", framework="np") as handle:
        embedding = full_token.vertical._quantize_embedding_table(
            handle.get_tensor("model.embed_tokens.weight"),
            full_token._calibration_scale(
                calibration, "model.embed_tokens.output"
            ),
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    repack_dir = output_dir / "weight-window-repack"
    repack = window_repacker.repack(composition_dir, repack_dir)
    weights = repack_dir / window_repacker.IMAGE_NAME
    parameter_kv = output_dir / "full-prompt.parameters-kv.bin"
    with parameter_kv.open("wb") as stream:
        stream.write(static_image)
        stream.seek(kv_file_offset + KV_CAPACITY * KV_TOKEN_BYTES - 1)
        stream.write(b"\0")

    payloads = {
        "commands": ("full-prompt.cmd128.bin", bytes(command_image)),
        "records": ("full-prompt.records.bin", bytes(records)),
        "embedding": ("full-prompt.embedding.i8.bin", embedding),
        "layer_checkpoints": (
            "full-prompt.final-layer-checkpoints.u32.bin",
            struct.pack(
                f"<{len(final_checkpoints)}I", *final_checkpoints
            ),
        ),
        "mqr4_v2_linear_commands": (
            "full-prompt.mqr4-v2-linear.cmd128.bin", mqr4_commands
        ),
        "mqr4_v2_linear_descriptors": (
            "full-prompt.mqr4-v2-linear.desc256.bin", mqr4_descriptors
        ),
    }
    artifacts: dict[str, Any] = {}
    for name, (filename, payload) in payloads.items():
        path = output_dir / filename
        _atomic_write(path, payload)
        artifacts[name] = {
            "file": filename,
            "bytes": len(payload),
            "sha256": _sha256(payload),
        }
    for name, path in (("weights", weights), ("parameters_kv", parameter_kv)):
        artifacts[name] = {
            "file": str(path.relative_to(output_dir)),
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }

    manifest = {
        "format": FORMAT,
        "validation_scope": (
            "complete ChatML prompt plus greedy decode through full NPU numeric graph"
            if decode_positions
            else "complete ChatML prompt through full NPU numeric graph"
        ),
        "whole_token_executable": False,
        "structural_compile_only": False,
        "activation_replay": False,
        "runtime_cpu_tensor_math": False,
        "runtime_cpu_float_math": False,
        "composition_sha256": composition["composition_sha256"],
        "prompt": conversation[-1]["content"],
        "conversation_messages": conversation,
        "system_prompt": system_prompt,
        "prompt_token_ids": prompt_tokens,
        "prompt_token_count": len(prompt_tokens),
        "decode_position_count": decode_positions,
        "position_count": position_count,
        "dynamic_input_token_sentinel": DYNAMIC_INPUT_TOKEN,
        "greedy_decode_executable": decode_positions > 0,
        "release_sampling_executable": False,
        "execution_capabilities": {
            "contract": full_token.mqr4_v2_graph.CAPABILITY,
            "mqr4_v2_tile_local": True,
            "dynamic_a8_external_descriptor": True,
            "matrix_descriptor_version": 2,
            "required_command_fields": [48, 50],
            "mqr3_fallback": False,
            "l1_bytes": full_token.L1_BYTES,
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
        "command_count": sum(row["command_count"] for row in position_rows),
        "position_programs": position_rows,
        "kv_capacity_tokens": KV_CAPACITY,
        "kv_layout": "layer_major_token_interleaved_kv",
        "kv_token_stride_bytes": 2 * full_token.vertical.KV_RECORD_BYTES,
        "kv_layer_stride_bytes": KV_CAPACITY * 2 * full_token.vertical.KV_RECORD_BYTES,
        "kv_total_bytes_per_token": KV_TOKEN_BYTES,
        "kv_ring_file_offset": kv_file_offset,
        "input_token_l1": full_token.vertical.TOKEN_INDEX_L1,
        "output_token_l1": full_token.ARGMAX_RESULT_L1,
        "layer_output_l1": full_token.vertical.LAYER0_OUTPUT_L1,
        "weight_window_switch_count": len(
            repack["addressing"]["window_switches"]
        ),
        "artifacts": artifacts,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--composition", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", default="你好")
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument(
        "--decode-positions",
        type=int,
        default=0,
        help="feed each previous Argmax result into this many following positions",
    )
    args = parser.parse_args(argv)
    print(
        json.dumps(
            produce(
                args.checkpoint,
                args.tokenizer,
                args.composition,
                args.calibration,
                args.output,
                prompt=args.prompt,
                system_prompt=args.system_prompt,
                decode_positions=args.decode_positions,
            ),
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
