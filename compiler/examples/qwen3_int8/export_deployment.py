#!/usr/bin/env python3
"""Create the static binary consumed by the native Qwen chat application.

This program is a development-host tool.  It resolves the source checkpoint,
quantizes and packs every linear weight, serializes the tokenizer, and embeds
the fixed-shape native NPU command programs.  The resulting target artifact does not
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
    from .host_kernels import compile_host_template
    from .run import (
        MatmulTemplate,
        RelaxMatmulTemplates,
        Qwen3Config,
        QwenCheckpoint,
        QwenInt8Error,
        npu_model_compiler,
        direct_int4_l1_working_set_bytes,
        direct_int8_l1_working_set_bytes,
        qwen_linear_bits,
        resolve_model,
        select_direct_int4_column_block,
        select_direct_int8_column_block,
        symmetric_int4_per_output,
        symmetric_int8_per_output,
    )
except ImportError:
    from host_kernels import compile_host_template
    from run import (  # type: ignore[no-redef]
        MatmulTemplate,
        RelaxMatmulTemplates,
        Qwen3Config,
        QwenCheckpoint,
        QwenInt8Error,
        npu_model_compiler,
        direct_int4_l1_working_set_bytes,
        direct_int8_l1_working_set_bytes,
        qwen_linear_bits,
        resolve_model,
        select_direct_int4_column_block,
        select_direct_int8_column_block,
        symmetric_int4_per_output,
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
TENSOR_PACKED_INT4 = 4
TENSOR_INT16 = 5
TENSOR_DIRECT_INT8 = 6
TENSOR_DIRECT_INT4 = 7
COMPLEX_MAX_ELEMENTS = 4096
DIRECT_MAX_COLUMNS = 4096
# npu_inline_desc_decode keeps the Matrix M*N element count in 13 bits.
# Direct prefill must leave one value unused because 8192 wraps to zero.
DIRECT_PREFILL_MAX_OUTPUT_ELEMENTS = (1 << 13) - 1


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


def rope_coefficients(position_count: int, head_dim: int, theta: float) -> np.ndarray:
    """Compile Qwen split-half RoPE coefficients into signed Q1.15."""
    if position_count <= 0 or head_dim < 2 or head_dim > 256 or head_dim % 2:
        raise QwenInt8Error("RoPE table dimensions are outside the hardware range")
    if not math.isfinite(theta) or theta <= 1.0:
        raise QwenInt8Error("RoPE theta must be finite and greater than one")
    item = np.arange(head_dim // 2, dtype=np.float64)
    inverse_frequency = np.power(theta, -(2.0 * item / head_dim))
    phase = np.arange(position_count, dtype=np.float64)[:, None] * inverse_frequency
    values = np.concatenate((np.cos(phase), np.sin(phase)), axis=1)
    quantized = np.clip(np.rint(values * 32768.0), -32768, 32767)
    return np.ascontiguousarray(quantized, dtype="<i2")


def pack_direct_grouped_matrix_b(
    values: np.ndarray, group_size: int, *, dtype: str
) -> bytes:
    """Pack KxN weights in the versioned CPU/CModel package tensor order.

    Every group begins at a 64-byte boundary and contains complete 16-column
    tiles. This archive layout predates the native W4A8 panel order: INT4
    stores 16 K nibbles per column, while INT8 stores four K rows per group.
    The runtime decodes it and build_mqr4_artifact emits the current RTL panel
    order. Do not silently change this file format when hardware packing changes.
    """

    matrix = np.asarray(values)
    if (
        matrix.ndim != 2
        or matrix.dtype != np.int8
        or dtype not in ("int4", "int8")
        or group_size < 16
        or group_size % 16
    ):
        raise QwenInt8Error(
            "Direct grouped Matrix-B input must be rank-2 INT4/INT8 with "
            "a 16-element-aligned group size"
        )
    if dtype == "int4" and (np.any(matrix < -8) or np.any(matrix > 7)):
        raise QwenInt8Error("Direct grouped Matrix-B INT4 value is outside -8..7")
    rows, columns = (int(item) for item in matrix.shape)
    packed = bytearray()
    for start in range(0, rows, group_size):
        group = np.ascontiguousarray(matrix[start : start + group_size])
        # Direct hardware addresses one command panel at a time and encodes
        # N <= 4096.  The deployed tensor keeps a single K-group-contiguous
        # byte stream, so concatenate its aligned N panels here.  Runtime
        # column-block addressing continues to use the same tile offset and
        # never needs a CPU repack for Qwen2.5's 4864-wide MLP projection.
        for column_start in range(0, columns, DIRECT_MAX_COLUMNS):
            panel = group[:, column_start : column_start + DIRECT_MAX_COLUMNS]
            lanes = 16 if dtype == "int4" else 4
            k_groups = (int(panel.shape[0]) + lanes - 1) // lanes
            n_tiles = (int(panel.shape[1]) + 15) // 16
            padded = np.zeros((k_groups * lanes, n_tiles * 16), dtype=np.int8)
            padded[:panel.shape[0], :panel.shape[1]] = panel
            tiles = padded.reshape(k_groups, lanes, n_tiles, 16)
            if dtype == "int4":
                nibbles = tiles.transpose(2, 0, 3, 1).astype(np.uint8) & 15
                payload = nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)
            else:
                payload = tiles.transpose(2, 0, 1, 3)
            packed.extend(payload.tobytes(order="C"))
    return bytes(packed)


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


def bpe_merge_pair(value: object) -> tuple[str, str]:
    """Normalize both Hugging Face BPE merge encodings.

    Older tokenizer.json files serialize a merge as ``[left, right]``. The
    Qwen2.5 tokenizer serializes the same pair as one whitespace-delimited
    string, for example ``"Ġ Ġ"``. ByteLevel replaces real spaces with ``Ġ``,
    so the first ASCII space is an unambiguous separator.
    """

    if isinstance(value, list) and len(value) == 2:
        return str(value[0]), str(value[1])
    if isinstance(value, str):
        left, separator, right = value.partition(" ")
        if separator and left and right:
            return left, right
    raise QwenInt8Error("tokenizer BPE merge must be a two-item array or string")


def complex_elementwise_slices(width: int) -> tuple[int, ...]:
    """Return command-sized slices for a non-reduction Complex operation."""

    if width <= 0:
        raise QwenInt8Error("Complex operation width must be positive")
    whole, remainder = divmod(width, COMPLEX_MAX_ELEMENTS)
    return (COMPLEX_MAX_ELEMENTS,) * whole + ((remainder,) if remainder else ())


def direct_prefill_column_block(rows: int, requested_columns: int) -> int:
    """Return an aligned Direct N block safe for the encoded M*N counter."""

    if rows < 1 or requested_columns < 16:
        raise QwenInt8Error("invalid Direct prefill tile dimensions")
    maximum = (DIRECT_PREFILL_MAX_OUTPUT_ELEMENTS // rows) // 16 * 16
    if maximum < 16:
        raise QwenInt8Error("Direct prefill row count leaves no encodable N tile")
    return min(requested_columns, maximum)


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
        left_text, right_text = bpe_merge_pair(pair)
        left = encoded_to_id.get(left_text)
        right = encoded_to_id.get(right_text)
        result = encoded_to_id.get(left_text + right_text)
        if left is None or right is None or result is None:
            raise QwenInt8Error("tokenizer merge refers to an unknown token")
        merges.append((left, right, result, rank))
    return vocab, byte_ids, merges, special_ids


def deployment_generation_token_ids(
    vocab: Sequence[bytes],
    special_ids: set[int],
    declared_stop_ids: Sequence[int],
) -> tuple[tuple[int, int], int, int]:
    """Resolve chat boundary tokens and keep im_end in the package EOS slots."""

    def required_special_id(text: bytes) -> int:
        matches = [index for index, value in enumerate(vocab) if value == text]
        if len(matches) != 1 or matches[0] not in special_ids:
            raise QwenInt8Error(
                f"tokenizer must define exactly one special {text.decode('ascii')} token"
            )
        return matches[0]

    im_start = required_special_id(b"<|im_start|>")
    im_end = required_special_id(b"<|im_end|>")
    normalized = [im_end]
    for token_id in declared_stop_ids:
        if token_id < 0 or token_id >= len(vocab):
            raise QwenInt8Error("generation EOS token is outside model vocabulary")
        if token_id not in normalized:
            normalized.append(token_id)
    while len(normalized) < 2:
        normalized.append(im_end)
    return (normalized[0], normalized[1]), im_start, im_end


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
    dtype_codes = {"int4": 0, "int8": 1, "int32": 2, "int16": 3}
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
        "<3I7Bx8I",
        *(int(row[key]) for key in ("m", "n", "k")),
        {"int4": 0, "int8": 1, "int16": 3}[str(row["dtype"])],
        *(int(row[key]) for key in (
            "source_base_select", "destination_base_select",
            "packed_a_base_select", "packed_c_base_select")),
        {"int8": 1, "int32": 2, "int16": 3}[str(row["output_dtype"])],
        int(bool(row.get("compact_a", False))),
        *(int(row[key]) for key in (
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
    segments = (template.parameter_segments if hasattr(template, "parameter_segments")
                else ((template.weight_offset, template.weight_bytes),))
    patches = [
        (offset, value)
        for offset, value in enumerate(result.constant_image)
        if value != 0
        and not any(start <= offset < start + size for start, size in segments)
    ]
    regions = [0] * 6
    for row in runtime["ddr_regions"].values():
        regions[int(row["selector"])] = int(row["bytes"])
    header = struct.pack(
        "<32I",
        template.rows,
        template.inner,
        template.columns,
        getattr(template, "operation_kind", 0),
        len(result.constant_image),
        int(runtime["constant_base_select"]),
        int(runtime["constant_region_offset"]),
        len(result.command_image) // 16,
        len(command_ids),
        len(inputs),
        len(outputs),
        len(batches),
        len(segments),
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
    for segment_offset, segment_bytes in segments:
        writer.stream.write(struct.pack("<II", segment_offset, segment_bytes))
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


def norm_names(config: Qwen3Config) -> Iterable[str]:
    """Yield only norm tensors physically present in this Qwen family."""

    for layer in range(config.num_hidden_layers):
        yield f"model.layers.{layer}.input_layernorm.weight"
        yield f"model.layers.{layer}.post_attention_layernorm.weight"
        if config.has_qk_norm:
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


def template_specs(
    config: Qwen3Config, vocab_chunk: int, requested_bits: int
) -> list[tuple[int, int, int]]:
    """Return unique (bits, K, N) shapes for the validated precision policy."""

    hidden = config.hidden_size
    attention = config.num_attention_heads * config.head_dim
    key_value = config.num_key_value_heads * config.head_dim
    rows = [
        ("model.layers.0.self_attn.q_proj.weight", hidden, attention),
        ("model.layers.0.self_attn.k_proj.weight", hidden, key_value),
        ("model.layers.0.self_attn.v_proj.weight", hidden, key_value),
        ("model.layers.0.self_attn.o_proj.weight", attention, hidden),
        ("model.layers.0.mlp.gate_proj.weight", hidden, config.intermediate_size),
        ("model.layers.0.mlp.up_proj.weight", hidden, config.intermediate_size),
        ("model.layers.0.mlp.down_proj.weight", config.intermediate_size, hidden),
    ]
    specs = {
        (
            qwen_linear_bits(
                requested_bits, name, model_type=config.model_type
            ),
            inner,
            columns,
        )
        for name, inner, columns in rows
    }
    for start in range(0, config.vocab_size, vocab_chunk):
        specs.add(
            (
                qwen_linear_bits(
                    requested_bits, "lm_head", model_type=config.model_type
                ),
                hidden,
                min(vocab_chunk, config.vocab_size - start),
            )
        )
    return sorted(specs)


def export_package(args: argparse.Namespace) -> None:
    model_dir = resolve_model(args.model, local_only=args.local_files_only)
    config = Qwen3Config.load(model_dir)
    vocab, byte_ids, merges, special_ids = tokenizer_tables(
        model_dir, config.vocab_size
    )
    generation_path = model_dir / "generation_config.json"
    generation = json.loads(generation_path.read_text(encoding="utf-8"))
    declared_stop_ids = generation.get("eos_token_id", [151643, 151645])
    if isinstance(declared_stop_ids, int):
        declared_stop_ids = [declared_stop_ids]
    stop_ids, im_start, im_end = deployment_generation_token_ids(
        vocab, special_ids, [int(item) for item in declared_stop_ids]
    )

    specs = template_specs(config, args.vocab_chunk, args.linear_bits)
    grouped_shapes = {
        bits: [
            (min(args.quant_group_size, inner), columns)
            for spec_bits, inner, columns in specs
            if spec_bits == bits
        ]
        for bits in (4, 8)
    }
    automatic_prefill = [
        (select_direct_int4_column_block if bits == 4 else select_direct_int8_column_block)(
            grouped_shapes[bits], args.prefill_rows
        )
        for bits in (4, 8)
        if grouped_shapes[bits]
    ]
    automatic_decode = [
        (select_direct_int4_column_block if bits == 4 else select_direct_int8_column_block)(
            grouped_shapes[bits], 1
        )
        for bits in (4, 8)
        if grouped_shapes[bits]
    ]
    prefill_columns = args.prefill_columns or min(automatic_prefill)
    decode_columns = args.decode_columns or min(automatic_decode)
    for option, block, rows in (
        ("--prefill-columns", prefill_columns, args.prefill_rows),
        ("--decode-columns", decode_columns, 1),
    ):
        oversized = [
            (bits, min(args.quant_group_size, inner), min(columns, block))
            for bits, inner, columns in specs
            if (
                direct_int4_l1_working_set_bytes
                if bits == 4 else direct_int8_l1_working_set_bytes
            )(
                rows, min(args.quant_group_size, inner), min(columns, block)
            ) > 1 << 20
        ]
        if oversized:
            automatic = min(automatic_decode if rows == 1 else automatic_prefill)
            raise QwenInt8Error(
                f"{option} {block} exceeds the 1 MiB L1 working set; "
                f"use {automatic} or less"
            )
    template_caches = {
        bits: RelaxMatmulTemplates(dtype=f"int{bits}") for bits in (4, 8)
    }
    # Decode and Prefill use the same bounded Direct panels.  M=1 remains a
    # logical Decode specialization, while its physical A/C panels are padded
    # to one 16-row tile by the common Direct layout.
    keys: set[tuple[int, int, int, int]] = set()
    prefill_row_counts = {
        *range(16, args.prefill_rows, 16),
        args.prefill_rows,
    }
    for bits, inner, columns in specs:
        group_widths = {
            min(args.quant_group_size, inner - start)
            for start in range(0, inner, args.quant_group_size)
        }
        for start in range(0, columns, decode_columns):
            width = min(decode_columns, columns - start)
            for group_width in group_widths:
                keys.add((bits, 1, group_width, width))
        for rows in prefill_row_counts:
            if rows == 1:
                continue
            row_columns = direct_prefill_column_block(rows, prefill_columns)
            for start in range(0, columns, row_columns):
                width = min(row_columns, columns - start)
                for group_width in group_widths:
                    keys.add((bits, rows, group_width, width))
    templates = [
        template_caches[bits].get(rows, inner, columns)
        for bits, rows, inner, columns in sorted(keys)
    ]
    if args.npu_complex_ops:
        # RMSNorm only occurs on the hidden state (and Qwen3's per-head Q/K
        # vectors); do not incorrectly emit one 4864-element reduction for
        # Qwen2.5's SwiGLU intermediate.  Elementwise operations are emitted
        # as 4096+tail templates and replayed as contiguous Complex slices.
        norm_widths = {config.hidden_size}
        if config.has_qk_norm:
            norm_widths.add(config.head_dim)
        for width in sorted(norm_widths):
            templates.extend(
                compile_host_template(
                    kind, width, epsilon=config.rms_norm_eps
                )
                for kind in range(1, 6)
            )
        for width in sorted(complex_elementwise_slices(config.intermediate_size)):
            templates.extend(
                compile_host_template(kind, width, epsilon=config.rms_norm_eps)
                for kind in range(1, 5)
            )
        templates.extend(
            compile_host_template(6, width)
            for width in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
        )
        templates.append(compile_host_template(7, config.head_dim))
        templates.append(
            compile_host_template(
                8, config.head_dim, epsilon=config.rms_norm_eps
            )
        )
        # FP32 MAC consumes each actual Direct N tile.  Derive this set from
        # the Matrix command templates instead of retaining Qwen3-0.6B's
        # hard-coded 384/1024/3072 widths: Qwen2.5 needs 128, 768 and 896.
        fp32_widths = sorted({columns for _, _, _, columns in keys})
        templates.extend(
            compile_host_template(9, width, rows=rows)
            # Wide FP32 accumulation is row-sliced to stay within the 1 MiB
            # L1 working set. Matrix templates may use up to 64 rows, while
            # Complex consumes them as independent 16-row slices.
            for rows in (1, 16)
            for width in fp32_widths
        )
        # One static raw-binary32 Argmax program covers the entire tied
        # vocabulary projection.  It lowers to 256-element slices and emits
        # only the final INT32 token index.
        templates.append(compile_host_template(10, config.vocab_size))
    tensor_count = (
        1
        + sum(1 for _ in norm_names(config))
        + 2 * sum(1 for _ in linear_names(config.num_hidden_layers))
        + 2 * math.ceil(config.vocab_size / args.vocab_chunk)
        + int(args.npu_complex_ops)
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
                    getattr(template, "operation_kind", 0),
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

            for name in norm_names(config):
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
                bits = qwen_linear_bits(
                    args.linear_bits, name, model_type=config.model_type
                )
                dtype = f"int{bits}"
                quantize_weight = (
                    symmetric_int4_per_output
                    if bits == 4 else symmetric_int8_per_output
                )
                quantized = np.empty(values.shape, dtype=np.int8)
                scales = []
                for start in range(0, input_count, args.quant_group_size):
                    stop = min(start + args.quant_group_size, input_count)
                    group, scale = quantize_weight(values[:, start:stop])
                    quantized[:, start:stop] = group
                    scales.append(scale)
                packed = pack_direct_grouped_matrix_b(
                    quantized.T, args.quant_group_size, dtype=dtype
                )
                writer.pad()
                packed_offset = writer.tell()
                writer.stream.write(packed)
                packed_bytes = writer.tell() - packed_offset
                tensor_records.append(
                    tensor_record(
                        name,
                        TENSOR_DIRECT_INT4 if bits == 4 else TENSOR_DIRECT_INT8,
                        (output_count, input_count),
                        packed_offset,
                        packed_bytes,
                    )
                )
                writer.pad()
                scale_offset = writer.tell()
                scale_values = np.ascontiguousarray(np.stack(scales), dtype="<f4")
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
                name = f"lm_head.{chunk_index:03d}"
                bits = qwen_linear_bits(
                    args.linear_bits, "lm_head", model_type=config.model_type
                )
                dtype = f"int{bits}"
                quantize_weight = (
                    symmetric_int4_per_output
                    if bits == 4 else symmetric_int8_per_output
                )
                output_count, input_count = values.shape
                quantized = np.empty(values.shape, dtype=np.int8)
                scales = []
                for group_start in range(0, input_count, args.quant_group_size):
                    group_stop = min(
                        group_start + args.quant_group_size, input_count
                    )
                    group, scale = quantize_weight(
                        values[:, group_start:group_stop]
                    )
                    quantized[:, group_start:group_stop] = group
                    scales.append(scale)
                packed = pack_direct_grouped_matrix_b(
                    quantized.T, args.quant_group_size, dtype=dtype
                )
                writer.pad()
                packed_offset = writer.tell()
                writer.stream.write(packed)
                packed_bytes = writer.tell() - packed_offset
                tensor_records.append(
                    tensor_record(
                        name,
                        TENSOR_DIRECT_INT4 if bits == 4 else TENSOR_DIRECT_INT8,
                        (stop - start, config.hidden_size),
                        packed_offset,
                        packed_bytes,
                    )
                )
                writer.pad()
                scale_offset = writer.tell()
                scale_values = np.ascontiguousarray(np.stack(scales), dtype="<f4")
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

        # Keep all historical model tensor indices stable for small bare-metal
        # parsers. New compiler-owned tables are appended after checkpoint
        # tensors and are discovered by name by feature-aware runtimes.
        if args.npu_complex_ops:
            writer.pad()
            rope_offset = writer.tell()
            rope_values = rope_coefficients(
                getattr(args, "rope_positions", 4096),
                config.head_dim,
                config.rope_theta,
            )
            writer.stream.write(rope_values.tobytes())
            tensor_records.append(
                tensor_record(
                    "rope.coefficients",
                    TENSOR_INT16,
                    rope_values.shape,
                    rope_offset,
                    rope_values.nbytes,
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
            args.linear_bits,
            args.vocab_chunk,
            args.prefill_rows,
        )
        struct.pack_into("<f", header, 64, config.rms_norm_eps)
        struct.pack_into("<d", header, 72, config.rope_theta)
        struct.pack_into(
            "<8I", header, 80,
            stop_ids[0], stop_ids[1], im_start, im_end,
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
        struct.pack_into("<II", header, 152, prefill_columns, decode_columns)
        struct.pack_into("<I", header, 160, args.quant_group_size)
        # 0 remains the legacy Qwen3 package marker.  New packages mark the
        # Q/K-normalization contract explicitly so the native runtime does
        # not ask Qwen2.5 checkpoints for nonexistent tensors.
        struct.pack_into("<I", header, 164, 1 if config.model_type == "qwen2" else 2)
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
    print(
        f"wrote {args.output} ({file_bytes} bytes, "
        f"INT{args.linear_bits} {config.model_type} native policy, K-group "
        f"{args.quant_group_size}, grouped Direct weights, "
        f"Direct Prefill/Decode column blocks "
        f"{prefill_columns}/{decode_columns})"
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--linear-bits", type=int, choices=(4, 8), default=4,
                        help="use validated INT4 mixed precision or uniform INT8; default: 4")
    parser.add_argument("--quant-group-size", type=int, default=32,
                        help="K-axis scale group size; default: 32")
    parser.add_argument("--vocab-chunk", type=int, default=4096)
    parser.add_argument("--prefill-rows", type=int, default=64)
    parser.add_argument("--prefill-columns", type=int, default=0,
                        help="Matrix column block: 0 selects the widest L1-safe Direct block; explicit values are multiples of 16 through 4096")
    parser.add_argument("--decode-columns", type=int, default=0,
                        help="M=1 Decode column block: 0 selects its independent widest L1-safe Direct block")
    parser.add_argument("--npu-complex-ops", dest="npu_complex_ops", action="store_true",
                        help="Embed native NPU Complex templates for INT16 RMSNorm, residual, SwiGLU, Softmax and RoPE")
    parser.add_argument("--integer-host-ops", dest="npu_complex_ops", action="store_true",
                        help=argparse.SUPPRESS)
    parser.add_argument("--rope-positions", type=int, default=4096,
                        help="Compile this many Q1.15 RoPE coefficient rows; default: 4096")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)
    if args.prefill_rows < 1 or args.prefill_rows > 64:
        parser.error("--prefill-rows must be in 1..64")
    if args.prefill_columns < 0 or args.prefill_columns > 4096 or args.prefill_columns % 16:
        parser.error("--prefill-columns must be 0 or a multiple of 16 in 16..4096")
    if args.decode_columns < 0 or args.decode_columns > 4096 or args.decode_columns % 16:
        parser.error("--decode-columns must be 0 or a multiple of 16 in 16..4096")
    if args.vocab_chunk < 8 or args.vocab_chunk > 4096 or args.vocab_chunk % 8:
        parser.error("--vocab-chunk must be an 8-element multiple in 8..4096")
    if (args.quant_group_size < 16 or args.quant_group_size > 4096 or
            args.quant_group_size % 16):
        parser.error("--quant-group-size must be a multiple of 16 in 16..4096")
    if args.rope_positions < 1 or args.rope_positions > 4096:
        parser.error("--rope-positions must be in 1..4096")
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
