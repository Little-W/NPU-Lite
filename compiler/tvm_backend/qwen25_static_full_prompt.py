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
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import struct
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from safetensors import safe_open
except ModuleNotFoundError:  # pragma: no cover - optional checkpoint dependency
    def safe_open(*_args: Any, **_kwargs: Any) -> Any:
        raise ModuleNotFoundError(
            "safetensors is required to load .safetensors checkpoints"
        )

from compiler.examples.qwen3_int8.run import chat_template_token_ids
from compiler.traditional import npu_assembler
from compiler.tvm_backend import qwen25_static_full_token as full_token


FORMAT = "transformer_npu.qwen25_static_full_prompt_cmodel.v2"
DEFAULT_SYSTEM_PROMPT = (
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
)
KV_CAPACITY = 1129
KV_TOKEN_BYTES = 12288
RECORD = struct.Struct("<QII")
DYNAMIC_INPUT_TOKEN = 0xFFFFFFFF


_POSITION_WORKER_STATE: tuple[
    Mapping[str, Any],
    Sequence[tuple[dict[str, Any], dict[str, Any]]],
    Mapping[str, Any],
    Mapping[str, Any],
    Mapping[str, Any],
    Sequence[tuple[list[dict[str, Any]], dict[str, int]]],
    int,
    int,
    bool,
] | None = None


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


def _prompt_tokens(
    tokenizer_dir: Path,
    system_prompt: str,
    prompt: str,
    kv_capacity: int = KV_CAPACITY,
) -> list[int]:
    return _conversation_tokens(
        tokenizer_dir,
        system_prompt,
        [{"role": "user", "content": prompt}],
        kv_capacity=kv_capacity,
    )


def _conversation_tokens(
    tokenizer_dir: Path,
    system_prompt: str,
    messages: Sequence[Mapping[str, str]],
    *,
    kv_capacity: int = KV_CAPACITY,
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
    if kv_capacity < 1 or kv_capacity > full_token.vertical.QWEN25_HARDWARE_CONTEXT_MAX_TOKENS:
        raise Qwen25StaticFullPromptError(
            "KV capacity must be in 1..262144"
        )
    if not tokens or len(tokens) > kv_capacity:
        raise Qwen25StaticFullPromptError(
            f"prompt token count must be in 1..{kv_capacity}"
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


def _initialize_position_worker(
    composition: Mapping[str, Any],
    loaded: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    calibration: Mapping[str, Any],
    repack_plan: Mapping[str, Any],
    mqr4_link: Mapping[str, Any],
    layouts: Sequence[tuple[list[dict[str, Any]], dict[str, int]]],
    kv_capacity: int,
    prompt_token_count: int = 0,
    skip_intermediate_prefill_lm_head: bool = True,
) -> None:
    global _POSITION_WORKER_STATE
    _POSITION_WORKER_STATE = (
        composition,
        loaded,
        calibration,
        repack_plan,
        mqr4_link,
        layouts,
        kv_capacity,
        prompt_token_count,
        skip_intermediate_prefill_lm_head,
    )


def _compile_position_worker(job: tuple[int, int]) -> dict[str, Any]:
    """Compile one independent absolute-position program.

    The worker is deliberately process based.  Document construction and the
    cmd128 assembler are Python CPU work, so threads remain serialized by the
    GIL and make a 1024-position artifact impractical.
    """

    if _POSITION_WORKER_STATE is None:
        raise Qwen25StaticFullPromptError("position compiler was not initialized")
    (
        composition,
        loaded,
        calibration,
        repack_plan,
        mqr4_link,
        layouts,
        kv_capacity,
        prompt_token_count,
        skip_intermediate_prefill_lm_head,
    ) = _POSITION_WORKER_STATE
    position, input_token = job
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
        kv_capacity=kv_capacity,
        mqr4_decoder_link=mqr4_link,
    )
    full_command_count = len(document["operations"])
    prefill_lm_head_skipped = False
    if skip_intermediate_prefill_lm_head and prompt_token_count > 1 and position < prompt_token_count - 1:
        from compiler.tvm_backend.npu_program_entrypoints import insert_prefill_barrier
        prefill_ops, prefill_entry = insert_prefill_barrier(
            document["operations"],
            before_operation="full.final_norm.parameters",
            scope="full.prefill",
        )
        prefix_count = int(prefill_entry["prefill_command_count"])
        truncated = prefill_ops[:prefix_count]
        for idx, op in enumerate(truncated):
            op["command_id"] = idx % (npu_assembler.MAX_COMMAND_ID + 1)
        document = dict(document, operations=truncated)
        prefill_lm_head_skipped = True
    compiled, commands = npu_assembler.compile_document(document)
    try:
        relocation = full_token.mqr4_relocation.relocate_external_descriptors(
            commands,
            document,
            source_parameter_base=int(mqr4_link["parameter_physical_base"]),
            source_parameter_bytes=int(repack_plan["kv_file_offset"]),
            target_parameter_base=int(mqr4_link["parameter_physical_base"]),
            target_parameter_bytes=int(repack_plan["kv_file_offset"]),
            axi_guard_base=0,
            axi_guard_bytes=(
                int(mqr4_link["parameter_physical_base"])
                + int(repack_plan["kv_file_offset"])
            ),
        )
    except full_token.mqr4_relocation.Qwen25Mqr4SocRelocationError as error:
        raise Qwen25StaticFullPromptError(
            f"position {position} descriptor relocation is invalid: {error}"
        ) from error
    if relocation.commands != commands:
        raise Qwen25StaticFullPromptError(
            "identity descriptor relocation changed a position program"
        )
    names = [str(operation["name"]) for operation in document["operations"]]
    return {
        "position": position,
        "input_token": input_token,
        "commands": commands,
        "command_count": len(compiled),
        "full_command_count": full_command_count,
        "prefill_lm_head_skipped": prefill_lm_head_skipped,
        "final_checkpoints": [
            names.index(f"full.layer{layer}.ffn.residual.768")
            for layer in range(full_token.vertical.QWEN25_LAYERS)
        ],
        "metadata": document["metadata"],
    }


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
    jobs: int = 1,
    kv_capacity: int = KV_CAPACITY,
    skip_intermediate_prefill_lm_head: bool = True,
) -> dict[str, Any]:
    if jobs < 1:
        raise Qwen25StaticFullPromptError("jobs must be positive")
    if kv_capacity < 1 or kv_capacity > full_token.vertical.QWEN25_HARDWARE_CONTEXT_MAX_TOKENS:
        raise Qwen25StaticFullPromptError(
            "KV capacity must be in 1..262144"
        )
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
    calibration = full_token._read_json(calibration_path)
    prompt_tokens = _conversation_tokens(
        tokenizer_dir, system_prompt, conversation, kv_capacity=kv_capacity
    )
    input_schedule = position_input_schedule(
        prompt_tokens, decode_positions, kv_capacity=kv_capacity
    )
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
                kv_capacity=kv_capacity,
            )
        )
        static_image.extend(payload)
        layouts.append((layer_layouts, final_layout))

    # Use the same image contract as the verified one-position graph.  The
    # position-dependent constants come first; decoder MQR4 profiles and
    # descriptors follow them; per-output-channel LM-head MQR3 profiles live
    # in the selector-5 parameter image after the decoder suffix.  Keeping the
    # three regions in this order lets every position share immutable Matrix
    # parameters while retaining its own RoPE/KV constants.
    preliminary_repack, _source_weights, _source_parameters = (
        full_token.mixed_image.plan(composition_dir)
    )
    embedding_bytes = (
        full_token.vertical.QWEN25_VOCAB * full_token.vertical.QWEN25_HIDDEN
    )
    mqr4_link = full_token._layer0_mqr4_static_link(
        checkpoint,
        composition_dir,
        composition,
        repacked_weight_bytes=int(
            preliminary_repack["shared_image"]["size_bytes"]
        ),
        static_parameter_bytes=len(static_image),
        embedding_bytes=embedding_bytes,
        layer_count=full_token.vertical.QWEN25_LAYERS,
        mixed_weight_plan=preliminary_repack,
    )
    lm_parameter_base = _align64(int(mqr4_link["final_parameter_bytes"]))
    repack_plan, _source_weights, _source_parameters = (
        full_token.mixed_image.plan(
            composition_dir, parameter_base_offset=lm_parameter_base
        )
    )
    if repack_plan["shared_image"] != preliminary_repack["shared_image"]:
        raise Qwen25StaticFullPromptError(
            "LM-head parameter placement changed the shared weight plan"
        )
    kv_file_offset = _align64(
        int(repack_plan["shared_parameter_image"]["end_offset"])
    )
    # Workers need the final selector-5 extent for identity descriptor checks.
    repack_plan = dict(repack_plan)
    repack_plan["kv_file_offset"] = kv_file_offset
    if kv_capacity * KV_TOKEN_BYTES > full_token.GADDR_WINDOW_BYTES * 256:
        raise Qwen25StaticFullPromptError(
            "prompt KV ring exceeds the 256-window KV address space"
        )

    position_jobs = list(enumerate(input_schedule))
    worker_args = (
        composition,
        loaded,
        calibration,
        repack_plan,
        mqr4_link,
        layouts,
        kv_capacity,
        len(prompt_tokens),
        skip_intermediate_prefill_lm_head,
    )
    if jobs == 1 or position_count == 1:
        _initialize_position_worker(*worker_args)
        compiled_positions = [
            _compile_position_worker(job) for job in position_jobs
        ]
    else:
        context = multiprocessing.get_context("fork")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(jobs, position_count),
            mp_context=context,
            initializer=_initialize_position_worker,
            initargs=worker_args,
        ) as executor:
            compiled_positions = list(executor.map(
                _compile_position_worker, position_jobs, chunksize=1
            ))

    command_image = bytearray()
    records = bytearray()
    final_checkpoints: list[int] = []
    position_rows: list[dict[str, Any]] = []
    last_metadata: Mapping[str, Any] | None = None
    for result in compiled_positions:
        position = int(result["position"])
        input_token = int(result["input_token"])
        commands = bytes(result["commands"])
        command_count = int(result["command_count"])
        command_offset = len(command_image)
        command_image.extend(commands)
        records.extend(RECORD.pack(command_offset, command_count, input_token))
        position_rows.append(
            {
                "position": position,
                "input_token_id": (
                    input_token if input_token != DYNAMIC_INPUT_TOKEN else None
                ),
                "input_from_previous_output": input_token == DYNAMIC_INPUT_TOKEN,
                "command_offset": command_offset,
                "command_count": command_count,
                "full_command_count": int(result.get("full_command_count", command_count)),
                "prefill_lm_head_skipped": bool(result.get("prefill_lm_head_skipped", False)),
                "command_sha256": _sha256(commands),
            }
        )
        if position + 1 == position_count:
            final_checkpoints = list(result["final_checkpoints"])
        last_metadata = result["metadata"]
    if last_metadata is None:
        raise Qwen25StaticFullPromptError("position compiler produced no programs")

    with safe_open(checkpoint / "model.safetensors", framework="np") as handle:
        embedding = full_token.vertical._quantize_embedding_table(
            handle.get_tensor("model.embed_tokens.weight"),
            full_token._calibration_scale(
                calibration, "model.embed_tokens.output"
            ),
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    repack_dir = output_dir / "mixed-weight-image"
    repack = full_token.mixed_image.repack(
        composition_dir,
        repack_dir,
        parameter_base_offset=lm_parameter_base,
    )
    weights = repack_dir / full_token.mixed_image.IMAGE_NAME
    if weights.stat().st_size != int(mqr4_link["final_weight_bytes"]):
        raise Qwen25StaticFullPromptError("mixed MQR4 weight image size mismatch")
    parameter_kv = output_dir / "full-prompt.parameters-kv.bin"
    with parameter_kv.open("wb") as stream:
        stream.write(static_image)
        stream.write(mqr4_link["parameter_suffix"])
        lm_parameter_image = (
            repack_dir / full_token.mixed_image.PARAMETER_IMAGE_NAME
        )
        stream.seek(int(repack["shared_parameter_image"]["base_offset"]))
        with lm_parameter_image.open("rb") as source:
            while block := source.read(8 * 1024 * 1024):
                stream.write(block)
        stream.seek(kv_file_offset + kv_capacity * KV_TOKEN_BYTES - 1)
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
        "main_graph_mqr4_v2": last_metadata["main_graph_mqr4_v2"],
        "command_count": sum(row["command_count"] for row in position_rows),
        "prefill_lm_head_skip_enabled": bool(skip_intermediate_prefill_lm_head),
        "prefill_lm_head_skipped_positions": sum(
            bool(row.get("prefill_lm_head_skipped")) for row in position_rows
        ),
        "position_programs": position_rows,
        "kv_capacity_tokens": kv_capacity,
        "kv_layout": "layer_major_token_interleaved_kv",
        "kv_token_stride_bytes": 2 * full_token.vertical.KV_RECORD_BYTES,
        "kv_layer_stride_bytes": kv_capacity * 2 * full_token.vertical.KV_RECORD_BYTES,
        "kv_total_bytes_per_token": KV_TOKEN_BYTES,
        "kv_ring_file_offset": kv_file_offset,
        "input_token_l1": full_token.vertical.TOKEN_INDEX_L1,
        "output_token_l1": full_token.ARGMAX_RESULT_L1,
        "layer_output_l1": full_token.vertical.LAYER0_OUTPUT_L1,
        "weight_window_switch_count": last_metadata[
            "weight_window_switch_count"
        ],
        "kv_window_switch_count": last_metadata[
            "kv_window_switch_count"
        ],
        "compile_jobs": min(jobs, position_count),
        "parameter_window_count": (
            kv_file_offset + full_token.GADDR_WINDOW_BYTES - 1
        ) // full_token.GADDR_WINDOW_BYTES,
        "mixed_weight_window_count": repack["shared_image"]["window_count"],
        "mixed_lm_head_parameter_bytes": repack[
            "shared_parameter_image"
        ]["size_bytes"],
        "mixed_lm_head_parameter_base_offset": repack[
            "shared_parameter_image"
        ]["base_offset"],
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
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="parallel absolute-position compiler processes",
    )
    parser.add_argument(
        "--kv-capacity",
        type=int,
        default=KV_CAPACITY,
        help=(
            "KV ring capacity in tokens (1..262144); the current position-specialized "
            "graph still has its independent attention tile limit"
        ),
    )
    parser.add_argument(
        "--skip-intermediate-prefill-lm-head",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="skip final RMSNorm/LM Head/Argmax on intermediate prompt tokens (only last prompt token and decode tokens run LM Head)",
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
                jobs=args.jobs,
                kv_capacity=args.kv_capacity,
                skip_intermediate_prefill_lm_head=args.skip_intermediate_prefill_lm_head,
            ),
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
