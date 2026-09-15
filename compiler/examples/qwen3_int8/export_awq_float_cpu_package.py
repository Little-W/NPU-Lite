#!/usr/bin/env python3
"""Export the Qwen2.5 AWQ package used by the floating CPU oracle.

The package keeps the checkpoint's affine UINT4 Linear weights and preserves
the tied FP16 embedding/lm_head tensors.  Activations and transformer
operators are evaluated with the floating reference path in the C++ runtime.
It is intentionally independent of the static W4A8 NPU composition package.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
from pathlib import Path

import numpy as np

try:
    from .export_deployment import (
        ALIGNMENT,
        HEADER_BYTES,
        MAGIC,
        MERGE_RECORD_BYTES,
        TENSOR_RECORD_BYTES,
        VOCAB_RECORD_BYTES,
        PackageWriter,
        deployment_generation_token_ids,
        linear_names,
        norm_names,
        pack_direct_grouped_matrix_b,
        tensor_record,
        tokenizer_tables,
    )
    from .run import Qwen3Config, QwenInt8Error
    from ...tvm_backend.awq_w4a8_lowering import unpack_awq_gemm
    from ...tvm_backend.qwen25_tokenizer import resolve_qwen25_tokenizer
except ImportError:
    from export_deployment import (  # type: ignore[no-redef]
        ALIGNMENT,
        HEADER_BYTES,
        MAGIC,
        MERGE_RECORD_BYTES,
        TENSOR_RECORD_BYTES,
        VOCAB_RECORD_BYTES,
        PackageWriter,
        deployment_generation_token_ids,
        linear_names,
        norm_names,
        pack_direct_grouped_matrix_b,
        tensor_record,
        tokenizer_tables,
    )
    from run import Qwen3Config, QwenInt8Error  # type: ignore[no-redef]
    from compiler.tvm_backend.awq_w4a8_lowering import unpack_awq_gemm
    from compiler.tvm_backend.qwen25_tokenizer import resolve_qwen25_tokenizer


TENSOR_FLOAT32 = 3
TENSOR_DIRECT_INT4 = 7
TENSOR_INT8 = 8
TENSOR_FLOAT16 = 9
AWQ_FLOAT_CPU_PACKAGE_MARKER = 1


def _f16_bytes(value: np.ndarray) -> bytes:
    return np.ascontiguousarray(value, dtype="<f2").tobytes()


def _write_tensor(
    writer: PackageWriter,
    records: list[bytes],
    name: str,
    kind: int,
    shape: tuple[int, ...],
    value: bytes,
) -> int:
    writer.pad()
    offset = writer.tell()
    writer.stream.write(value)
    records.append(tensor_record(name, kind, shape, offset, len(value)))
    return offset


def export(args: argparse.Namespace) -> None:
    try:
        from safetensors import safe_open
    except ImportError as error:
        raise QwenInt8Error("safetensors is required for AWQ export") from error

    tokenizer_dir = resolve_qwen25_tokenizer(args.tokenizer, local_files_only=True)
    checkpoint = args.awq_checkpoint.resolve()
    model_path = checkpoint / "model.safetensors"
    if not model_path.is_file():
        raise QwenInt8Error(f"AWQ tensor file is missing: {model_path}")
    raw_config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    config = Qwen3Config.load(checkpoint, allow_quantized=True)
    if config.model_type != "qwen2" or raw_config.get("model_type") != "qwen2":
        raise QwenInt8Error("AWQ floating CPU package requires a Qwen2 checkpoint")
    quant = raw_config.get("quantization_config")
    if not isinstance(quant, dict) or quant.get("quant_method") != "awq":
        raise QwenInt8Error("checkpoint is not declared as AWQ")
    if quant.get("bits") != 4 or not quant.get("zero_point", False):
        raise QwenInt8Error("CPU reference requires affine UINT4 AWQ weights")
    group_size = int(quant.get("group_size", 0))
    if group_size <= 0 or group_size % 16:
        raise QwenInt8Error("AWQ group size must be a positive multiple of 16")

    vocab, byte_ids, merges, special_ids = tokenizer_tables(
        tokenizer_dir, config.vocab_size
    )
    generation = json.loads(
        (tokenizer_dir / "generation_config.json").read_text(encoding="utf-8")
    )
    declared = generation.get("eos_token_id", [151643, 151645])
    if isinstance(declared, int):
        declared = [declared]
    stop_ids, im_start, im_end = deployment_generation_token_ids(
        vocab, special_ids, [int(item) for item in declared]
    )

    bias_names = [
        f"model.layers.{layer}.self_attn.{projection}.bias"
        for layer in range(config.num_hidden_layers)
        for projection in ("q_proj", "k_proj", "v_proj")
    ]
    chunk_count = math.ceil(config.vocab_size / args.vocab_chunk)
    tensor_count = (
        1
        + sum(1 for _ in norm_names(config))
        + 3 * sum(1 for _ in linear_names(config.num_hidden_layers))
        + len(bias_names)
        + chunk_count
    )
    writer = PackageWriter(args.output)
    records: list[bytes] = []
    try:
        writer.reserve(HEADER_BYTES)
        tensor_table_offset = writer.reserve(tensor_count * TENSOR_RECORD_BYTES)
        vocab_table_offset = writer.reserve(len(vocab) * VOCAB_RECORD_BYTES)
        merge_table_offset = writer.reserve(len(merges) * MERGE_RECORD_BYTES)
        template_table_offset = writer.tell()
        writer.pad()
        byte_tokens_offset = writer.tell()
        writer.stream.write(struct.pack("<256I", *byte_ids))

        vocab_records: list[bytes] = []
        for token_id, token in enumerate(vocab):
            offset = writer.tell()
            writer.stream.write(token)
            vocab_records.append(
                struct.pack("<QII", offset, len(token), int(token_id in special_ids))
            )

        with safe_open(model_path, framework="pt", device="cpu") as handle:
            keys = frozenset(handle.keys())

            def tensor(name: str) -> np.ndarray:
                if name not in keys:
                    raise QwenInt8Error(f"AWQ tensor {name!r} is missing")
                return np.ascontiguousarray(handle.get_tensor(name).cpu().numpy())

            embedding = tensor("model.embed_tokens.weight")
            embedding_offset = _write_tensor(
                writer,
                records,
                "model.embed_tokens.weight",
                TENSOR_FLOAT16,
                tuple(int(item) for item in embedding.shape),
                _f16_bytes(embedding),
            )
            for name in norm_names(config):
                value = tensor(name)
                _write_tensor(
                    writer,
                    records,
                    name,
                    TENSOR_FLOAT16,
                    tuple(int(item) for item in value.shape),
                    _f16_bytes(value),
                )
            for bias_name in bias_names:
                value = tensor(bias_name)
                _write_tensor(
                    writer,
                    records,
                    bias_name,
                    TENSOR_FLOAT16,
                    tuple(int(item) for item in value.shape),
                    _f16_bytes(value),
                )

            for weight_name in linear_names(config.num_hidden_layers):
                prefix = weight_name.removesuffix(".weight")
                weights = unpack_awq_gemm(
                    tensor(prefix + ".qweight"),
                    tensor(prefix + ".qzeros"),
                    tensor(prefix + ".scales"),
                    group_size=group_size,
                )
                _write_tensor(
                    writer,
                    records,
                    weight_name,
                    TENSOR_DIRECT_INT4,
                    (weights.n, weights.k),
                    pack_direct_grouped_matrix_b(
                        weights.signed_codes, group_size, dtype="int4"
                    ),
                )
                signed_zero = weights.signed_zero_points
                _write_tensor(
                    writer,
                    records,
                    weight_name + ":zero",
                    TENSOR_INT8,
                    tuple(int(item) for item in signed_zero.shape),
                    signed_zero.tobytes(),
                )
                scales = np.ascontiguousarray(weights.scales, dtype="<f4")
                _write_tensor(
                    writer,
                    records,
                    weight_name + ":scale",
                    TENSOR_FLOAT32,
                    tuple(int(item) for item in scales.shape),
                    scales.tobytes(),
                )

            lm_head = tensor("lm_head.weight")
            if lm_head.shape != embedding.shape or not np.array_equal(lm_head, embedding):
                raise QwenInt8Error("AWQ checkpoint does not preserve tied lm_head weights")
            for index, start in enumerate(range(0, config.vocab_size, args.vocab_chunk)):
                stop = min(start + args.vocab_chunk, config.vocab_size)
                records.append(
                    tensor_record(
                        f"lm_head.{index:03d}",
                        TENSOR_FLOAT16,
                        (stop - start, config.hidden_size),
                        embedding_offset + start * config.hidden_size * 2,
                        (stop - start) * config.hidden_size * 2,
                    )
                )

        if len(records) != tensor_count:
            raise QwenInt8Error("AWQ floating CPU tensor inventory changed during export")
        file_bytes = writer.tell()
        header = bytearray(HEADER_BYTES)
        header[:8] = MAGIC
        struct.pack_into("<IIQ", header, 8, HEADER_BYTES, ALIGNMENT, file_bytes)
        struct.pack_into(
            "<10I",
            header,
            24,
            config.hidden_size,
            config.intermediate_size,
            config.num_hidden_layers,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            config.vocab_size,
            4,
            args.vocab_chunk,
            1,
        )
        struct.pack_into("<f", header, 64, config.rms_norm_eps)
        struct.pack_into("<d", header, 72, config.rope_theta)
        struct.pack_into(
            "<8I",
            header,
            80,
            stop_ids[0],
            stop_ids[1],
            im_start,
            im_end,
            tensor_count,
            len(vocab),
            len(merges),
            0,
        )
        struct.pack_into(
            "<5Q",
            header,
            112,
            tensor_table_offset,
            vocab_table_offset,
            merge_table_offset,
            template_table_offset,
            byte_tokens_offset,
        )
        struct.pack_into("<II", header, 152, 0, 0)
        struct.pack_into("<I", header, 160, group_size)
        struct.pack_into("<I", header, 164, 1)
        struct.pack_into("<I", header, 168, AWQ_FLOAT_CPU_PACKAGE_MARKER)
        writer.write_at(0, bytes(header))
        writer.write_at(tensor_table_offset, b"".join(records))
        writer.write_at(vocab_table_offset, b"".join(vocab_records))
        writer.write_at(
            merge_table_offset,
            b"".join(struct.pack("<4I", *row) for row in merges),
        )
        writer.stream.flush()
        os.fsync(writer.stream.fileno())
    except Exception:
        writer.close()
        args.output.unlink(missing_ok=True)
        raise
    writer.close()
    print(
        f"wrote AWQ floating CPU reference package {args.output} "
        f"({file_bytes} bytes, group_size={group_size})"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--awq-checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocab-chunk", type=int, default=4096)
    args = parser.parse_args()
    if args.vocab_chunk < 8 or args.vocab_chunk > 4096 or args.vocab_chunk % 8:
        parser.error("--vocab-chunk must be a multiple of 8 in 8..4096")
    return args


def main() -> int:
    try:
        export(parse_args())
        return 0
    except (QwenInt8Error, OSError, ValueError) as error:
        print(f"export_awq_float_cpu_package.py: {error}", file=os.sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
