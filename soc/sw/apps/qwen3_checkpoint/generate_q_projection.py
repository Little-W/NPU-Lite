#!/usr/bin/env python3
"""Generate a reusable layer-0 Q-projection INT4 tile and SoC goldens."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "compiler" / "traditional"))
sys.path.insert(0, str(ROOT / "compiler" / "tvm_backend"))

import tvm_relax_backend  # noqa: E402
import tvm_static_aot_compiler  # noqa: E402


ROWS = 1
GROUP_SIZE = 32
TILE_COLUMNS = 16
TOKEN_ID = 151643
TENSOR_RECORD_BYTES = 112
FNV1A_OFFSET = 2166136261
FNV1A_PRIME = 16777619
EMBEDDING_NAME = "model.embed_tokens.weight"
INPUT_NORM_NAME = "model.layers.0.input_layernorm.weight"
Q_WEIGHT_NAME = "model.layers.0.self_attn.q_proj.weight"
Q_SCALE_NAME = Q_WEIGHT_NAME + ":scale"


@dataclass(frozen=True)
class Tensor:
    name: str
    kind: int
    shape: tuple[int, ...]
    offset: int
    byte_count: int


@dataclass(frozen=True)
class Package:
    path: Path
    byte_count: int
    tensors: dict[str, Tensor]

    def read(self, tensor: Tensor, offset: int = 0,
             byte_count: int | None = None) -> bytes:
        if byte_count is None:
            byte_count = tensor.byte_count - offset
        if (offset < 0 or byte_count < 0 or offset > tensor.byte_count or
                byte_count > tensor.byte_count - offset):
            raise ValueError(f"read outside tensor {tensor.name}")
        with self.path.open("rb") as stream:
            stream.seek(tensor.offset + offset)
            data = stream.read(byte_count)
        if len(data) != byte_count:
            raise ValueError(f"short read from tensor {tensor.name}")
        return data


def parse_package(path: Path) -> Package:
    with path.open("rb") as stream:
        header = stream.read(192)
        if len(header) != 192 or header[:8] != b"QNPUAOT\0":
            raise ValueError("input is not a Qwen NPU deployment package")
        header_bytes, alignment, file_bytes = struct.unpack_from("<IIQ", header, 8)
        tensor_count = struct.unpack_from("<I", header, 96)[0]
        tensor_table = struct.unpack_from("<Q", header, 112)[0]
        if header_bytes != 192 or alignment != 64 or file_bytes != path.stat().st_size:
            raise ValueError("deployment package header is inconsistent")
        stream.seek(tensor_table)
        records = stream.read(tensor_count * TENSOR_RECORD_BYTES)
    if len(records) != tensor_count * TENSOR_RECORD_BYTES:
        raise ValueError("deployment tensor table is truncated")
    tensors: dict[str, Tensor] = {}
    for index in range(tensor_count):
        record = records[index * TENSOR_RECORD_BYTES:(index + 1) * TENSOR_RECORD_BYTES]
        raw_name = record[:72].split(b"\0", 1)[0]
        name = raw_name.decode("utf-8")
        kind, rank = struct.unpack_from("<II", record, 72)
        dimensions = struct.unpack_from("<4I", record, 80)
        offset, byte_count = struct.unpack_from("<QQ", record, 96)
        if (not name or rank < 1 or rank > 4 or byte_count == 0 or
                offset > file_bytes or byte_count > file_bytes - offset):
            raise ValueError(f"invalid tensor record {index}")
        if name in tensors:
            raise ValueError(f"duplicate tensor {name}")
        tensors[name] = Tensor(name, kind, tuple(dimensions[:rank]), offset,
                               byte_count)
    return Package(path, file_bytes, tensors)


def require_tensor(package: Package, name: str, kind: int,
                   shape: tuple[int, ...]) -> Tensor:
    tensor = package.tensors.get(name)
    if tensor is None or tensor.kind != kind or tensor.shape != shape:
        raise ValueError(
            f"{name} must be kind {kind} with shape {list(shape)}"
        )
    return tensor


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def f32_from_bits(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def fnv1a(data: bytes) -> int:
    result = FNV1A_OFFSET
    for value in data:
        result ^= value
        result = (result * FNV1A_PRIME) & 0xFFFFFFFF
    return result


def fnv1a_int32(values: list[int]) -> int:
    return fnv1a(b"".join(struct.pack("<i", value) for value in values))


def fnv1a_float(values: list[float]) -> int:
    return fnv1a(b"".join(struct.pack("<f", value) for value in values))


def unpack_weight(packed: bytes, columns: int, k: int, n: int) -> int:
    column_tiles = (columns + 7) // 8
    scalar = (((k // 16) * column_tiles + n // 8) * 16 + k % 16) * 8 + n % 8
    nibble = (packed[scalar // 2] >> (4 * (scalar & 1))) & 0x0F
    return nibble - 16 if nibble & 8 else nibble


def normalized_input(package: Package, embedding: Tensor,
                     norm: Tensor) -> tuple[list[float], float]:
    hidden = embedding.shape[1]
    embedding_data = package.read(
        embedding, TOKEN_ID * hidden * 2, hidden * 2
    )
    norm_data = package.read(norm)
    values = [
        f32_from_bits(struct.unpack_from("<H", embedding_data, index * 2)[0] << 16)
        for index in range(hidden)
    ]
    weights = [
        f32_from_bits(struct.unpack_from("<H", norm_data, index * 2)[0] << 16)
        for index in range(hidden)
    ]
    square_sum = 0.0
    for value in values:
        square_sum += value * value
    mean = f32(square_sum / float(hidden))
    root = f32(math.sqrt(f32(mean + f32(1.0e-6))))
    inverse = f32(f32(1.0) / root)
    output: list[float] = []
    for value, weight in zip(values, weights):
        normalized_weight = f32(inverse * weight)
        output.append(f32(value * normalized_weight))
    return output, inverse


def quantize_group(values: list[float]) -> tuple[bytes, float, list[int]]:
    maximum = max(abs(value) for value in values)
    scale = f32(1.0) if maximum == 0.0 else f32(maximum / f32(7.0))
    quantized: list[int] = []
    for value in values:
        scaled = f32(value / scale)
        integer = int(round(scaled))
        quantized.append(max(-7, min(7, integer)))
    packed = bytes(
        (quantized[index] & 0x0F) |
        ((quantized[index + 1] & 0x0F) << 4)
        for index in range(0, len(quantized), 2)
    )
    return packed, scale, quantized


def row_major_group(weight: bytes, columns: int,
                    group: int) -> tuple[bytes, list[list[int]]]:
    rows: list[list[int]] = []
    packed = bytearray(GROUP_SIZE * ((TILE_COLUMNS + 1) // 2))
    for local_k in range(GROUP_SIZE):
        row = [
            unpack_weight(weight, columns, group * GROUP_SIZE + local_k, column)
            for column in range(TILE_COLUMNS)
        ]
        rows.append(row)
        for column in range(0, TILE_COLUMNS, 2):
            packed[local_k * 8 + column // 2] = (
                (row[column] & 0x0F) | ((row[column + 1] & 0x0F) << 4)
            )
    return bytes(packed), rows


def pack_b_image(row_major: bytes, weight_bytes: int) -> bytes:
    required = 2 * 128
    if weight_bytes < required:
        raise ValueError("generated weight image is smaller than the INT4 B panel")
    output = bytearray(weight_bytes)
    for local_k in range(GROUP_SIZE):
        for column in range(TILE_COLUMNS):
            source = row_major[local_k * 8 + column // 2]
            nibble = (source >> (4 * (column & 1))) & 0x0F
            offset = (local_k // 16) * 128 + column * 8 + (local_k % 16) // 2
            output[offset] |= nibble << (4 * (local_k & 1))
    return bytes(output)


def description(weight: bytes, columns: int) -> dict[str, object]:
    _, rows = row_major_group(weight, columns, 0)
    symbol = "soc_qwen3_q_group_tile"
    return {
        "schema_version": 1,
        "codegen": "transformer_npu",
        "attrs": {"Codegen": "transformer_npu", "global_symbol": symbol},
        "global_symbol": symbol,
        "inputs": [
            {"name": "input", "shape": [ROWS, GROUP_SIZE], "dtype": "int4"}
        ],
        "constants": [
            {
                "name": "weight",
                "shape": [GROUP_SIZE, TILE_COLUMNS],
                "dtype": "int4",
                "data": [value for row in rows for value in row],
            }
        ],
        "nodes": [
            {
                "name": "projected",
                "op": "relax.matmul",
                "inputs": ["input", "weight"],
                "outputs": [
                    {
                        "name": "projected",
                        "shape": [ROWS, TILE_COLUMNS],
                        "dtype": "int32",
                    }
                ],
                "attrs": {"out_dtype": "int32"},
            }
        ],
        "outputs": ["projected"],
    }


def generated_weight_bytes(npu_dir: Path, artifact_key: str) -> bytes:
    source = (npu_dir / f"{artifact_key}_model.c").read_text(encoding="ascii")
    match = re.search(
        rf"{re.escape(artifact_key)}_model_weights\[[^]]+\]\s*=\s*\{{(.*?)\n\}};",
        source,
        flags=re.DOTALL,
    )
    if match is None:
        raise ValueError("could not find generated model weight image")
    return bytes(int(value, 16) for value in re.findall(r"0x([0-9a-fA-F]{2})", match.group(1)))


def c_u32_array(name: str, values: list[int]) -> str:
    rows = []
    for start in range(0, len(values), 4):
        rows.append("    " + ", ".join(
            f"UINT32_C(0x{value:08x})" for value in values[start:start + 4]
        ))
    return f"static const uint32_t {name}[{len(values)}] = {{\n" + ",\n".join(rows) + "\n};\n"


def emit_runtime_wrapper(output: Path, entry_symbol: str,
                         weight_bytes: int) -> None:
    header = f"""\
#ifndef QWEN3_Q_TILE_RUNTIME_H
#define QWEN3_Q_TILE_RUNTIME_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {{
#endif

#define QWEN3_Q_TILE_INPUT_BYTES 16u
#define QWEN3_Q_TILE_OUTPUT_COUNT 16u
#define QWEN3_Q_TILE_WEIGHT_BYTES {weight_bytes}u

int32_t qwen3_q_tile_run(
    uint8_t *input,
    int32_t *output,
    const uint8_t *weights);

#ifdef __cplusplus
}}
#endif

#endif
"""
    source = f"""\
#include "qwen3_q_tile_runtime.h"
#include <npu_tvm_runtime.h>

#include <stddef.h>
#include <stdint.h>

extern int32_t {entry_symbol}_with_weights(
    DLTensor *const *inputs,
    int32_t num_inputs,
    DLTensor *const *outputs,
    int32_t num_outputs,
    const uint8_t *weights,
    uint32_t weight_bytes);

static int64_t qwen3_q_tile_input_shape[2] = {{1, 32}};
static int64_t qwen3_q_tile_output_shape[2] = {{1, 16}};

int32_t qwen3_q_tile_run(
    uint8_t *input,
    int32_t *output,
    const uint8_t *weights)
{{
    DLTensor input_tensor;
    DLTensor output_tensor;
    DLTensor *inputs[1];
    DLTensor *outputs[1];

    if (input == NULL || output == NULL || weights == NULL) {{
        return -1;
    }}
    input_tensor.data = input;
    input_tensor.device.device_type = kDLCPU;
    input_tensor.device.device_id = 0;
    input_tensor.ndim = 2;
    input_tensor.dtype.code = 0u;
    input_tensor.dtype.bits = 4u;
    input_tensor.dtype.lanes = 1u;
    input_tensor.shape = qwen3_q_tile_input_shape;
    input_tensor.strides = NULL;
    input_tensor.byte_offset = 0u;
    output_tensor.data = output;
    output_tensor.device.device_type = kDLCPU;
    output_tensor.device.device_id = 0;
    output_tensor.ndim = 2;
    output_tensor.dtype.code = 0u;
    output_tensor.dtype.bits = 32u;
    output_tensor.dtype.lanes = 1u;
    output_tensor.shape = qwen3_q_tile_output_shape;
    output_tensor.strides = NULL;
    output_tensor.byte_offset = 0u;
    inputs[0] = &input_tensor;
    outputs[0] = &output_tensor;
    return {entry_symbol}_with_weights(
        inputs, 1, outputs, 1, weights, QWEN3_Q_TILE_WEIGHT_BYTES);
}}
"""
    (output / "qwen3_q_tile_runtime.h").write_text(header, encoding="ascii")
    (output / "qwen3_q_tile_runtime.c").write_text(source, encoding="ascii")


def emit_golden_header(output: Path, package: Package, embedding: Tensor,
                       norm: Tensor, q_weight: Tensor, q_scale: Tensor,
                       normalized: list[float], inverse: float,
                       input_hashes: list[int], scale_bits: list[int],
                       weight_hashes: list[int], raw_hashes: list[int],
                       accumulated: list[float]) -> None:
    contents = f"""\
#ifndef QWEN3_Q_PROJECTION_GOLDEN_H
#define QWEN3_Q_PROJECTION_GOLDEN_H

#include <stdint.h>

#define QWEN3_PACKAGE_BYTES UINT64_C({package.byte_count})
#define QWEN3_EMBEDDING_TOKEN_OFFSET UINT64_C({embedding.offset + TOKEN_ID * embedding.shape[1] * 2})
#define QWEN3_INPUT_NORM_OFFSET UINT64_C({norm.offset})
#define QWEN3_Q_WEIGHT_OFFSET UINT64_C({q_weight.offset})
#define QWEN3_Q_WEIGHT_BYTES UINT64_C({q_weight.byte_count})
#define QWEN3_Q_SCALE_OFFSET UINT64_C({q_scale.offset})
#define QWEN3_Q_SCALE_BYTES UINT64_C({q_scale.byte_count})
#define QWEN3_Q_INNER {q_weight.shape[1]}u
#define QWEN3_Q_COLUMNS {q_weight.shape[0]}u
#define QWEN3_Q_GROUP_SIZE {GROUP_SIZE}u
#define QWEN3_Q_GROUP_COUNT {q_weight.shape[1] // GROUP_SIZE}u
#define QWEN3_Q_TILE_COLUMNS {TILE_COLUMNS}u
#define QWEN3_Q_RMS_INVERSE_BITS UINT32_C(0x{f32_bits(inverse):08x})
#define QWEN3_Q_RMS_OUTPUT_FNV1A UINT32_C(0x{fnv1a_float(normalized):08x})
#define QWEN3_Q_TILE0_FLOAT_FNV1A UINT32_C(0x{fnv1a_float(accumulated):08x})

"""
    contents += c_u32_array("qwen3_q_group_input_fnv1a", input_hashes) + "\n"
    contents += c_u32_array("qwen3_q_group_scale_bits", scale_bits) + "\n"
    contents += c_u32_array("qwen3_q_group_weight_image_fnv1a", weight_hashes) + "\n"
    contents += c_u32_array("qwen3_q_group_raw_output_fnv1a", raw_hashes) + "\n"
    contents += c_u32_array(
        "qwen3_q_tile0_float_bits", [f32_bits(value) for value in accumulated]
    )
    contents += "\n#endif\n"
    (output / "qwen3_q_projection_golden.h").write_text(contents, encoding="ascii")


def generate(package_path: Path, output: Path) -> None:
    package = parse_package(package_path)
    embedding = require_tensor(package, EMBEDDING_NAME, 1, (151936, 1024))
    norm = require_tensor(package, INPUT_NORM_NAME, 1, (1024,))
    q_weight = require_tensor(package, Q_WEIGHT_NAME, 4, (2048, 1024))
    q_scale = require_tensor(package, Q_SCALE_NAME, 3, (32, 2048))
    weight = package.read(q_weight)
    scales = package.read(q_scale)
    normalized, inverse = normalized_input(package, embedding, norm)
    group_count = q_weight.shape[1] // GROUP_SIZE
    if q_weight.shape[1] % GROUP_SIZE != 0 or q_scale.shape[0] != group_count:
        raise ValueError("Q projection group geometry is inconsistent")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="qwen3_q_gen_", dir=output.parent) as temporary:
        staging = Path(temporary) / "generated"
        npu_dir = staging / "npu"
        callback = tvm_relax_backend.make_artifact_callback(
            artifact_dir=npu_dir,
            emit_raw=False,
            embed_artifacts=False,
        )
        artifact = callback(
            description(weight, q_weight.shape[0]),
            {
                "array_rows": 16,
                "array_cols": 16,
                "direct_array_enable": 1,
                "ddr_bytes": 32 * 1024,
            },
        )
        plan = {
            "format_version": 1,
            "model_name": "qwen3_q_checkpoint",
            "entry_symbol": "qwen3_q_checkpoint_run",
            "tensors": [
                {
                    "id": "input", "shape": [ROWS, GROUP_SIZE],
                    "dtype": "int4", "storage": "input", "index": 0,
                },
                {
                    "id": "projected", "shape": [ROWS, TILE_COLUMNS],
                    "dtype": "int32", "storage": "output", "index": 0,
                },
            ],
            "steps": [
                {
                    "kind": "npu", "symbol": artifact["entry_symbol"],
                    "inputs": ["input"], "outputs": ["projected"],
                }
            ],
        }
        tvm_static_aot_compiler.emit_static_aot_package(
            plan, staging, stem="qwen3_q_checkpoint"
        )

        weight_bytes = int(artifact["weight_bytes"])
        input_hashes: list[int] = []
        activation_scale_bits: list[int] = []
        weight_image_hashes: list[int] = []
        raw_output_hashes: list[int] = []
        accumulated = [f32(0.0) for _ in range(TILE_COLUMNS)]
        first_input = b""
        first_raw: list[int] = []
        first_image = b""
        for group in range(group_count):
            packed_input, activation_scale, activation = quantize_group(
                normalized[group * GROUP_SIZE:(group + 1) * GROUP_SIZE]
            )
            row_major, weight_rows = row_major_group(
                weight, q_weight.shape[0], group
            )
            image = pack_b_image(row_major, weight_bytes)
            raw = [
                sum(activation[k] * weight_rows[k][column]
                    for k in range(GROUP_SIZE))
                for column in range(TILE_COLUMNS)
            ]
            input_hashes.append(fnv1a(packed_input))
            activation_scale_bits.append(f32_bits(activation_scale))
            weight_image_hashes.append(fnv1a(image))
            raw_output_hashes.append(fnv1a_int32(raw))
            for column in range(TILE_COLUMNS):
                weight_scale = struct.unpack_from(
                    "<f", scales,
                    (group * q_weight.shape[0] + column) * 4,
                )[0]
                partial = f32(f32(float(raw[column])) * activation_scale)
                partial = f32(partial * weight_scale)
                accumulated[column] = f32(accumulated[column] + partial)
            if group == 0:
                first_input = packed_input
                first_raw = raw
                first_image = image

        known_input = bytes.fromhex(
            "70 d0 63 cc 0f 1f e3 3b 2d e1 01 e0 10 41 3e 03"
        )
        if (first_input != known_input or f32_bits(f32_from_bits(
                activation_scale_bits[0])) != 0x3DEA1A13 or
                fnv1a_int32(first_raw) != 0xF9E87BBD):
            raise ValueError("group-0 numerical checkpoint changed")
        compiled_image = generated_weight_bytes(
            npu_dir, str(artifact["artifact_key"])
        )
        if compiled_image != first_image:
            raise ValueError("compiler and independent B-panel packing disagree")

        emit_runtime_wrapper(
            staging, str(artifact["entry_symbol"]), weight_bytes
        )
        emit_golden_header(
            staging, package, embedding, norm, q_weight, q_scale,
            normalized, inverse, input_hashes, activation_scale_bits,
            weight_image_hashes, raw_output_hashes, accumulated,
        )
        metadata = {
            "format_version": 1,
            "package_bytes": package.byte_count,
            "token_id": TOKEN_ID,
            "q_weight": {
                "offset": q_weight.offset,
                "bytes": q_weight.byte_count,
                "shape": list(q_weight.shape),
            },
            "q_scale": {
                "offset": q_scale.offset,
                "bytes": q_scale.byte_count,
                "shape": list(q_scale.shape),
            },
            "group_size": GROUP_SIZE,
            "group_count": group_count,
            "tile_columns": TILE_COLUMNS,
            "artifact_key": artifact["artifact_key"],
            "entry_symbol": artifact["entry_symbol"],
            "runtime_weight_bytes": weight_bytes,
            "rms_inverse_bits": f"0x{f32_bits(inverse):08x}",
            "rms_output_fnv1a": f"0x{fnv1a_float(normalized):08x}",
            "tile0_float_bits": [
                f"0x{f32_bits(value):08x}" for value in accumulated
            ],
            "tile0_float_fnv1a": f"0x{fnv1a_float(accumulated):08x}",
        }
        (staging / "qwen3_q_projection.generated.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="ascii",
        )
        if output.exists():
            shutil.rmtree(output)
        staging.replace(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    generate(arguments.package.resolve(), arguments.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
