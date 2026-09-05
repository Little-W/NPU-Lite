#!/usr/bin/env python3
"""Create the static binary consumed by the native Qwen3 chat application.

This program is a development-host tool.  It resolves the source checkpoint,
quantizes and packs every linear weight, serializes the tokenizer, and embeds
the fixed-shape NPU command programs.  The resulting target artifact does not
require Python, TVM, Transformers, Safetensors, or a model parser.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import BinaryIO

import numpy as np

try:
    from .run import (
        MatmulTemplate,
        RelaxMatmulTemplates,
        Qwen3Config,
        QwenCheckpoint,
        QwenInt8Error,
        pack_matrix_b,
        resolve_model,
        symmetric_int8_per_output,
    )
except ImportError:
    from run import (  # type: ignore[no-redef]
        MatmulTemplate,
        RelaxMatmulTemplates,
        Qwen3Config,
        QwenCheckpoint,
        QwenInt8Error,
        pack_matrix_b,
        resolve_model,
        symmetric_int8_per_output,
    )


MAGIC = b"QNPUAOT\0"
HEADER_BYTES = 192
ALIGNMENT = 64
TENSOR_RECORD_BYTES = 112
TEMPLATE_INDEX_BYTES = 32
VOCAB_RECORD_BYTES = 16
MERGE_RECORD_BYTES = 16
TENSOR_BFLOAT16 = 1
TENSOR_PACKED_INT8 = 2
TENSOR_FLOAT32 = 3


def align(value: int, alignment: int = ALIGNMENT) -> int:
    return (value + alignment - 1) // alignment * alignment


class PackageWriter:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.stream: BinaryIO = path.open("w+b")

    def close(self) -> None:
        self.stream.close()

    def tell(self) -> int:
        return self.stream.tell()

    def pad(self, alignment: int = ALIGNMENT) -> None:
        target = align(self.tell(), alignment)
        self.stream.write(bytes(target - self.tell()))

    def reserve(self, byte_count: int) -> int:
        offset = self.tell()
        self.stream.write(bytes(byte_count))
        return offset

    def write_at(self, offset: int, value: bytes) -> None:
        position = self.tell()
        self.stream.seek(offset)
        self.stream.write(value)
        self.stream.seek(position)


def float32_to_bfloat16(values: np.ndarray) -> np.ndarray:
    source = np.ascontiguousarray(values, dtype=np.float32)
    bits = source.view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))
    return np.ascontiguousarray((rounded >> 16).astype("<u2"))


def byte_encoder() -> dict[int, str]:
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
    return {value: chr(codepoint) for value, codepoint in zip(values, encoded)}


def tokenizer_tables(
    model_dir: Path, vocab_size: int
) -> tuple[list[bytes], list[int], list[tuple[int, int, int, int]], set[int]]:
    tokenizer_path = model_dir / "tokenizer.json"
    try:
        document = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise QwenInt8Error(f"cannot read {tokenizer_path}: {error}") from error
    model = document.get("model", {})
    if model.get("type") != "BPE" or not isinstance(model.get("vocab"), dict):
        raise QwenInt8Error("tokenizer must contain a BPE vocabulary")
    encoded_to_id = {str(key): int(value) for key, value in model["vocab"].items()}
    id_to_encoded = {value: key for key, value in encoded_to_id.items()}
    encoder = byte_encoder()
    decoder = {character: value for value, character in encoder.items()}
    byte_ids = []
    for value in range(256):
        token_id = encoded_to_id.get(encoder[value])
        if token_id is None:
            raise QwenInt8Error(f"tokenizer has no byte token for 0x{value:02x}")
        byte_ids.append(token_id)

    vocab = [b"" for _ in range(vocab_size)]
    for token_id, encoded in id_to_encoded.items():
        if token_id < 0 or token_id >= vocab_size:
            raise QwenInt8Error("tokenizer vocabulary id is outside model vocabulary")
        try:
            vocab[token_id] = bytes(decoder[character] for character in encoded)
        except KeyError as error:
            raise QwenInt8Error(
                f"token {token_id} contains a non-ByteLevel character"
            ) from error

    special_ids: set[int] = set()
    for row in document.get("added_tokens", []):
        token_id = int(row["id"])
        if token_id < 0 or token_id >= vocab_size:
            raise QwenInt8Error("added token id is outside model vocabulary")
        vocab[token_id] = str(row["content"]).encode("utf-8")
        if bool(row.get("special")):
            special_ids.add(token_id)

    merges = []
    for rank, pair in enumerate(model.get("merges", [])):
        if not isinstance(pair, list) or len(pair) != 2:
            raise QwenInt8Error("tokenizer BPE merge must be a two-item array")
        left = encoded_to_id.get(str(pair[0]))
        right = encoded_to_id.get(str(pair[1]))
        result = encoded_to_id.get(str(pair[0]) + str(pair[1]))
        if left is None or right is None or result is None:
            raise QwenInt8Error("tokenizer merge refers to an unknown token")
        merges.append((left, right, result, rank))
    return vocab, byte_ids, merges, special_ids


def tensor_record(
    name: str,
    kind: int,
    shape: Sequence[int],
    offset: int,
    byte_count: int,
) -> bytes:
    encoded = name.encode("ascii")
    if len(encoded) >= 72 or not shape or len(shape) > 3:
        raise QwenInt8Error(f"cannot represent deployment tensor {name!r}")
    dimensions = [int(item) for item in shape] + [0] * (3 - len(shape))
    return struct.pack(
        "<72sIIIII4xQQ",
        encoded,
        kind,
        len(shape),
        *dimensions,
        offset,
        byte_count,
    )


def binding_record(row: dict[str, object]) -> bytes:
    dtype_codes = {"int8": 1, "int32": 2, "int16": 3}
    shape = [int(item) for item in row["shape"]]  # type: ignore[arg-type]
    shape += [0] * (5 - len(shape))
    return struct.pack(
        "<BBBBII5I",
        int(row["base_select"]),
        dtype_codes[str(row["dtype"])],
        len(row["shape"]),  # type: ignore[arg-type]
        0,
        int(row["region_offset"]),
        int(row["bytes"]),
        *shape,
    )


def direct_panel_record(row: dict[str, object]) -> bytes:
    return struct.pack(
        "<3I5B3x8I",
        *(int(row[key]) for key in ("m", "n", "k")),
        {"int8": 1, "int16": 3}[str(row["dtype"])],
        *(int(row[key]) for key in (
            "source_base_select", "destination_base_select",
            "packed_a_base_select", "packed_c_base_select",
            "source_region_offset", "source_bytes",
            "destination_region_offset", "destination_bytes",
            "packed_a_region_offset", "packed_a_bytes",
            "packed_c_region_offset", "packed_c_bytes",
        )),
    )


def write_template(writer: PackageWriter, template: MatmulTemplate) -> tuple[int, int]:
    result = template.result
    runtime = result.runtime
    inputs = list(runtime["inputs"])
    outputs = list(runtime["outputs"])
    command_ids = [item for batch in runtime["batches"] for item in batch]
    batches = []
    command_offset = 0
    for batch, metadata in zip(runtime["batches"], runtime["batch_execution"]):
        batches.append(
            struct.pack(
                "<IIIBBBB",
                command_offset,
                len(batch),
                command_offset,
                bool(metadata["host_sync_before"]),
                bool(metadata["host_sync_after"]),
                bool(metadata["contains_event_rearm"]),
                0,
            )
        )
        command_offset += len(batch)
    patches = [
        (offset, value)
        for offset, value in enumerate(result.constant_image)
        if value != 0
        and not (
            template.weight_offset
            <= offset
            < template.weight_offset + template.weight_bytes
        )
    ]
    regions = [0] * 6
    for row in runtime["ddr_regions"].values():
        regions[int(row["selector"])] = int(row["bytes"])
    header = struct.pack(
        "<32I",
        template.rows,
        template.inner,
        template.columns,
        0,
        len(result.constant_image),
        int(runtime["constant_base_select"]),
        int(runtime["constant_region_offset"]),
        len(result.command_image) // 16,
        len(command_ids),
        len(inputs),
        len(outputs),
        len(batches),
        1,
        len(patches),
        int(runtime["l1_base"]),
        int(runtime["l1_bytes"]),
        int(runtime["l1_banks"]),
        int(runtime["ddr_region_capacity_bytes"]),
        int(runtime["task_entries"]),
        int(runtime["mt"]),
        int(runtime["kt"]),
        int(runtime["nt"]),
        int(runtime["base_mul_rows"]),
        int(runtime["base_mul_cols"]),
        *regions,
        len(runtime.get("direct_panels", [])),
        0,
    )
    writer.pad()
    start = writer.tell()
    writer.stream.write(header)
    writer.pad()
    writer.stream.write(result.command_image)
    writer.pad()
    writer.stream.write(struct.pack(f"<{len(command_ids)}H", *command_ids))
    writer.pad()
    for row in [*inputs, *outputs]:
        writer.stream.write(binding_record(row))
    writer.pad()
    for row in batches:
        writer.stream.write(row)
    writer.pad()
    writer.stream.write(
        struct.pack("<II", template.weight_offset, template.weight_bytes)
    )
    writer.pad()
    for offset, value in patches:
        writer.stream.write(struct.pack("<IB3x", offset, value))
    writer.pad()
    for row in runtime.get("direct_panels", []):
        writer.stream.write(direct_panel_record(row))
    writer.pad()
    return start, writer.tell() - start


def linear_names(layer_count: int) -> Iterable[str]:
    for layer in range(layer_count):
        attention = f"model.layers.{layer}.self_attn"
        mlp = f"model.layers.{layer}.mlp"
        yield f"{attention}.q_proj.weight"
        yield f"{attention}.k_proj.weight"
        yield f"{attention}.v_proj.weight"
        yield f"{attention}.o_proj.weight"
        yield f"{mlp}.gate_proj.weight"
        yield f"{mlp}.up_proj.weight"
        yield f"{mlp}.down_proj.weight"


def norm_names(layer_count: int) -> Iterable[str]:
    for layer in range(layer_count):
        yield f"model.layers.{layer}.input_layernorm.weight"
        yield f"model.layers.{layer}.post_attention_layernorm.weight"
        yield f"model.layers.{layer}.self_attn.q_norm.weight"
        yield f"model.layers.{layer}.self_attn.k_norm.weight"
    yield "model.norm.weight"


def template_shapes(config: Qwen3Config, vocab_chunk: int) -> list[tuple[int, int]]:
    shapes = {
        (config.hidden_size, config.num_attention_heads * config.head_dim),
        (config.hidden_size, config.num_key_value_heads * config.head_dim),
        (config.num_attention_heads * config.head_dim, config.hidden_size),
        (config.hidden_size, config.intermediate_size),
        (config.intermediate_size, config.hidden_size),
    }
    for start in range(0, config.vocab_size, vocab_chunk):
        shapes.add((config.hidden_size, min(vocab_chunk, config.vocab_size - start)))
    return sorted(shapes)


def export_package(args: argparse.Namespace) -> None:
    model_dir = resolve_model(args.model, local_only=args.local_files_only)
    config = Qwen3Config.load(model_dir)
    vocab, byte_ids, merges, special_ids = tokenizer_tables(
        model_dir, config.vocab_size
    )
    generation_path = model_dir / "generation_config.json"
    generation = json.loads(generation_path.read_text(encoding="utf-8"))
    stop_ids = generation.get("eos_token_id", [151643, 151645])
    if isinstance(stop_ids, int):
        stop_ids = [stop_ids]
    stop_ids = [int(item) for item in stop_ids]
    while len(stop_ids) < 2:
        stop_ids.append(stop_ids[0])

    shapes = template_shapes(config, args.vocab_chunk)
    template_cache = RelaxMatmulTemplates()
    # Keep Decode's complete matrix-vector template.  Prefill uses bounded
    # output-column blocks so packed A/B/C fit the existing Direct L1 plan.
    keys = {(1, inner, columns) for inner, columns in shapes}
    prefill_row_counts = {args.prefill_rows}
    if args.prefill_columns and args.prefill_rows == 32:
        prefill_row_counts.add(16)
    for inner, columns in shapes:
        for start in range(0, columns, args.prefill_columns or columns):
            for rows in prefill_row_counts:
                keys.add((rows, inner,
                          min(args.prefill_columns or columns, columns - start)))
    templates = [template_cache.get(*key) for key in sorted(keys)]
    tensor_count = (
        1
        + sum(1 for _ in norm_names(config.num_hidden_layers))
        + 2 * sum(1 for _ in linear_names(config.num_hidden_layers))
        + 2 * math.ceil(config.vocab_size / args.vocab_chunk)
    )
    writer = PackageWriter(args.output)
    tensor_records: list[bytes] = []
    try:
        writer.reserve(HEADER_BYTES)
        tensor_table_offset = writer.reserve(tensor_count * TENSOR_RECORD_BYTES)
        vocab_table_offset = writer.reserve(len(vocab) * VOCAB_RECORD_BYTES)
        merge_table_offset = writer.reserve(len(merges) * MERGE_RECORD_BYTES)
        template_table_offset = writer.reserve(len(templates) * TEMPLATE_INDEX_BYTES)
        writer.pad()
        byte_tokens_offset = writer.tell()
        writer.stream.write(struct.pack("<256I", *byte_ids))

        template_indexes = []
        for template in templates:
            offset, byte_count = write_template(writer, template)
            template_indexes.append(
                struct.pack(
                    "<IIIIQQ",
                    template.rows,
                    template.inner,
                    template.columns,
                    0,
                    offset,
                    byte_count,
                )
            )

        writer.pad()
        vocab_offsets = []
        for token_id, token in enumerate(vocab):
            offset = writer.tell()
            writer.stream.write(token)
            flags = 1 if token_id in special_ids else 0
            vocab_offsets.append(struct.pack("<QII", offset, len(token), flags))

        with QwenCheckpoint(model_dir) as checkpoint:
            writer.pad()
            embedding_offset = writer.tell()
            embedding_name = "model.embed_tokens.weight"
            for start in range(0, config.vocab_size, args.vocab_chunk):
                stop = min(start + args.vocab_chunk, config.vocab_size)
                values = checkpoint.tensor(embedding_name, (start, stop))
                writer.stream.write(float32_to_bfloat16(values).tobytes())
            embedding_bytes = writer.tell() - embedding_offset
            tensor_records.append(
                tensor_record(
                    embedding_name,
                    TENSOR_BFLOAT16,
                    (config.vocab_size, config.hidden_size),
                    embedding_offset,
                    embedding_bytes,
                )
            )

            for name in norm_names(config.num_hidden_layers):
                writer.pad()
                offset = writer.tell()
                values = checkpoint.tensor(name)
                encoded = float32_to_bfloat16(values).tobytes()
                writer.stream.write(encoded)
                tensor_records.append(
                    tensor_record(name, TENSOR_BFLOAT16, values.shape, offset, len(encoded))
                )

            for name in linear_names(config.num_hidden_layers):
                values = checkpoint.tensor(name)
                output_count, input_count = values.shape
                quantized, scale = symmetric_int8_per_output(values)
                packed = pack_matrix_b(quantized.T)
                writer.pad()
                packed_offset = writer.tell()
                writer.stream.write(packed)
                packed_bytes = writer.tell() - packed_offset
                tensor_records.append(
                    tensor_record(
                        name,
                        TENSOR_PACKED_INT8,
                        (output_count, input_count),
                        packed_offset,
                        packed_bytes,
                    )
                )
                writer.pad()
                scale_offset = writer.tell()
                scale_values = np.ascontiguousarray(scale, dtype="<f4")
                writer.stream.write(scale_values.tobytes())
                tensor_records.append(
                    tensor_record(
                        name + ":scale",
                        TENSOR_FLOAT32,
                        scale_values.shape,
                        scale_offset,
                        scale_values.nbytes,
                    )
                )

            for chunk_index, start in enumerate(
                range(0, config.vocab_size, args.vocab_chunk)
            ):
                stop = min(start + args.vocab_chunk, config.vocab_size)
                values = checkpoint.tensor(embedding_name, (start, stop))
                quantized, scale = symmetric_int8_per_output(values)
                packed = pack_matrix_b(quantized.T)
                name = f"lm_head.{chunk_index:03d}"
                writer.pad()
                packed_offset = writer.tell()
                writer.stream.write(packed)
                packed_bytes = writer.tell() - packed_offset
                tensor_records.append(
                    tensor_record(
                        name,
                        TENSOR_PACKED_INT8,
                        (stop - start, config.hidden_size),
                        packed_offset,
                        packed_bytes,
                    )
                )
                writer.pad()
                scale_offset = writer.tell()
                scale_values = np.ascontiguousarray(scale, dtype="<f4")
                writer.stream.write(scale_values.tobytes())
                tensor_records.append(
                    tensor_record(
                        name + ":scale",
                        TENSOR_FLOAT32,
                        scale_values.shape,
                        scale_offset,
                        scale_values.nbytes,
                    )
                )

        if len(tensor_records) != tensor_count:
            raise QwenInt8Error("deployment tensor count changed while exporting")
        file_bytes = writer.tell()
        header = bytearray(HEADER_BYTES)
        header[:8] = MAGIC
        struct.pack_into("<IIQ", header, 8, HEADER_BYTES, ALIGNMENT, file_bytes)
        struct.pack_into(
            "<10I", header, 24,
            config.hidden_size,
            config.intermediate_size,
            config.num_hidden_layers,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            config.vocab_size,
            0,
            args.vocab_chunk,
            args.prefill_rows,
        )
        struct.pack_into("<f", header, 64, config.rms_norm_eps)
        struct.pack_into("<d", header, 72, config.rope_theta)
        struct.pack_into(
            "<8I", header, 80,
            stop_ids[0], stop_ids[1], 151644, 151645,
            tensor_count, len(vocab), len(merges), len(templates),
        )
        struct.pack_into(
            "<5Q", header, 112,
            tensor_table_offset,
            vocab_table_offset,
            merge_table_offset,
            template_table_offset,
            byte_tokens_offset,
        )
        struct.pack_into("<I", header, 152, args.prefill_columns)
        writer.write_at(0, bytes(header))
        writer.write_at(tensor_table_offset, b"".join(tensor_records))
        writer.write_at(vocab_table_offset, b"".join(vocab_offsets))
        writer.write_at(
            merge_table_offset,
            b"".join(struct.pack("<4I", *row) for row in merges),
        )
        writer.write_at(template_table_offset, b"".join(template_indexes))
        writer.stream.flush()
        os.fsync(writer.stream.fileno())
    except Exception:
        writer.close()
        args.output.unlink(missing_ok=True)
        raise
    writer.close()
    print(f"wrote {args.output} ({file_bytes} bytes)")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocab-chunk", type=int, default=4096)
    parser.add_argument("--prefill-rows", type=int, default=32)
    parser.add_argument("--prefill-columns", type=int, default=64,
                        help="Prefill column block: 16, 32, 64; 0 disables blocking")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)
    if args.prefill_rows < 1 or args.prefill_rows > 32:
        parser.error("--prefill-rows must be in 1..32")
    if args.prefill_columns not in (0, 16, 32, 64):
        parser.error("--prefill-columns must be 0, 16, 32, or 64")
    if args.prefill_rows == 1 and args.prefill_columns:
        parser.error("--prefill-rows 1 requires --prefill-columns 0")
    if args.vocab_chunk < 8 or args.vocab_chunk > 4096 or args.vocab_chunk % 8:
        parser.error("--vocab-chunk must be an 8-element multiple in 8..4096")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    try:
        export_package(parse_args(argv))
        return 0
    except (QwenInt8Error, OSError, ValueError) as error:
        print(f"export_deployment.py: {error}", file=os.sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
