#!/usr/bin/env python3
"""Read LFM2 GGUF tensors and prepare scale-preserving W4A8 panels.

The module has no dependency on llama.cpp or the Python ``gguf`` package.  It
implements only the GGUF scalar types needed to inspect a model and the three
tensor encodings present in LFM2.5-350M-QAD-Q4_0: F32, Q4_0 and Q6_K.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
from typing import Any, BinaryIO, Sequence


GGML_TYPE_F32 = 0
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q6_K = 14
GGML_TYPE_NAMES = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_Q4_0: "Q4_0",
    GGML_TYPE_Q6_K: "Q6_K",
}
GGML_BLOCK_INFO = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_Q4_0: (32, 18),
    GGML_TYPE_Q6_K: (256, 210),
}

QUANTIZATION_ORIGIN_NATIVE_Q4_0 = "native_q4_0"
QUANTIZATION_ORIGIN_NATIVE_Q6_K = "native_q6_k"
QUANTIZATION_ORIGIN_EXPERIMENTAL_Q6_K_TO_Q4_0 = (
    "experimental_q6_k_to_q4_0"
)

GGUF_VALUE_UINT8 = 0
GGUF_VALUE_INT8 = 1
GGUF_VALUE_UINT16 = 2
GGUF_VALUE_INT16 = 3
GGUF_VALUE_UINT32 = 4
GGUF_VALUE_INT32 = 5
GGUF_VALUE_FLOAT32 = 6
GGUF_VALUE_BOOL = 7
GGUF_VALUE_STRING = 8
GGUF_VALUE_ARRAY = 9
GGUF_VALUE_UINT64 = 10
GGUF_VALUE_INT64 = 11
GGUF_VALUE_FLOAT64 = 12


class GGUFError(ValueError):
    """The GGUF file or requested tensor is unsupported or malformed."""


@dataclass(frozen=True)
class GGUFTensor:
    name: str
    dimensions: tuple[int, ...]
    ggml_type: int
    offset: int
    byte_count: int

    @property
    def element_count(self) -> int:
        result = 1
        for dimension in self.dimensions:
            result *= dimension
        return result


@dataclass(frozen=True)
class GGUFModel:
    version: int
    metadata: dict[str, Any]
    tensors: tuple[GGUFTensor, ...]
    data_offset: int

    def tensor(self, name: str) -> GGUFTensor:
        for tensor in self.tensors:
            if tensor.name == name:
                return tensor
        raise GGUFError(f"GGUF tensor {name!r} does not exist")


@dataclass(frozen=True)
class Q4DirectW4A8:
    """Direct B bytes plus block scales for one logical B[K,N] matrix.

    ``weight_bytes`` uses the hardware's N-tile/K-group/lane layout.  Scale
    records use N-tile/K-block order and contain 16 little-endian binary32
    values, so each record is directly usable as an FP32_MAC feature vector.
    """

    k: int
    n: int
    weight_bytes: bytes
    scale_bytes: bytes
    quant_block_k: int = 32
    direct_group_k: int = 8
    tile_n: int = 16
    quantization_origin: str = QUANTIZATION_ORIGIN_NATIVE_Q4_0

    @property
    def k_block_count(self) -> int:
        return self.k // self.quant_block_k

    @property
    def n_tile_count(self) -> int:
        return (self.n + self.tile_n - 1) // self.tile_n

    def scale_record_offset(self, k_block: int, n_tile: int) -> int:
        if not 0 <= k_block < self.k_block_count:
            raise IndexError("K block is outside the Q4 tensor")
        if not 0 <= n_tile < self.n_tile_count:
            raise IndexError("N tile is outside the Q4 tensor")
        return (n_tile * self.k_block_count + k_block) * 64


@dataclass(frozen=True)
class Q6DirectW6A8:
    """Losslessly rearranged native Q6_K codes and effective scale records.

    Each signed six-bit code occupies the low six bits of one byte in the
    Direct panel.  Four K values for sixteen output lanes form one 64-byte
    hardware group.  ``scale_bytes`` contains one 16-lane binary32 record for
    every native 16-K Q6_K scale group.  The value is the exact product of the
    block FP16 delta and its signed INT8 subgroup scale; no weight is rounded
    or requantized.
    """

    k: int
    n: int
    weight_bytes: bytes
    scale_bytes: bytes
    quant_block_k: int = 256
    scale_group_k: int = 16
    direct_group_k: int = 4
    tile_n: int = 16
    quantization_origin: str = QUANTIZATION_ORIGIN_NATIVE_Q6_K

    @property
    def scale_group_count(self) -> int:
        return self.k // self.scale_group_k

    @property
    def n_tile_count(self) -> int:
        return (self.n + self.tile_n - 1) // self.tile_n

    def scale_record_offset(self, scale_group: int, n_tile: int) -> int:
        if not 0 <= scale_group < self.scale_group_count:
            raise IndexError("K scale group is outside the Q6_K tensor")
        if not 0 <= n_tile < self.n_tile_count:
            raise IndexError("N tile is outside the Q6_K tensor")
        return (n_tile * self.scale_group_count + scale_group) * 64


@dataclass(frozen=True)
class Q6EmbeddingRows:
    """Native Q6_K embedding rows prepared for one-index DMA gather.

    Each fixed-size record contains signed INT8 code bytes followed by one
    16-byte scale slot for every native 16-K subgroup.  The scale is stored as
    binary32 in the first word of its slot.  The padding matches the existing
    row-scaled FP32_MAC input contract, so embedding lookup reuses the shared
    Complex multiply pipelines without a model-specific arithmetic block.
    """

    k: int
    n: int
    row_bytes: int
    code_bytes: int
    scale_byte_offset: int
    scale_slot_bytes: int
    image: bytes
    quantization_origin: str = QUANTIZATION_ORIGIN_NATIVE_Q6_K


@dataclass(frozen=True)
class NativeQ4LinearSegment:
    """One long Matrix task and its following batched scale reduction."""

    n_start: int
    n_length: int
    k_start: int
    k_length: int
    activation_byte_offset: int
    weight_byte_offset: int
    scale_byte_offset: int
    partial_block_count: int
    partial_bytes: int


@dataclass(frozen=True)
class NativeQ4ReductionBatch:
    """One FP32_REDUCE_MAC command over consecutive Q4_0 block rows."""

    k_block_start: int
    rows: int
    partial_byte_offset: int
    scale_byte_offset: int


@dataclass(frozen=True)
class NativeQ6LinearSegment:
    """One native W6A8 Matrix task and its scale-reduction rows."""

    n_start: int
    n_length: int
    k_start: int
    k_length: int
    activation_byte_offset: int
    weight_byte_offset: int
    scale_byte_offset: int
    partial_group_count: int
    partial_bytes: int


@dataclass(frozen=True)
class NativeQ6ReductionBatch:
    """One batched reduction over native Q6_K 16-K partial rows."""

    scale_group_start: int
    rows: int
    partial_byte_offset: int
    scale_byte_offset: int


def plan_native_q4_w4a8_linear(
    k: int,
    n: int,
    *,
    maximum_matrix_k: int = 4096,
) -> tuple[NativeQ4LinearSegment, ...]:
    """Plan lossless-Q4 block partials for an M=1 W4A8 linear layer.

    Each returned segment maps to one ``DIRECT_GEMM`` command with
    ``q4_block_partials=true``.  Its output contains one aligned 64-byte row
    of 16 INT32 partial sums for every 32-K Q4_0 block.  The following static
    FP32_MAC commands walk those rows and the equally ordered scale records.
    K segment boundaries remain 64-byte aligned so the encoded L1 references
    do not require runtime address arithmetic.
    """

    if k <= 0 or n <= 0 or k % 32:
        raise GGUFError("native Q4_0 W4A8 planning requires K divisible by 32")
    if maximum_matrix_k < 32 or maximum_matrix_k > 4096:
        raise GGUFError("maximum Matrix K must be in 32..4096")
    maximum_matrix_k -= maximum_matrix_k % 64
    if maximum_matrix_k == 0:
        raise GGUFError("maximum Matrix K must contain an aligned 64-K segment")

    group_count = k // 8
    block_count = k // 32
    segments: list[NativeQ4LinearSegment] = []
    # K segments are outermost so all N tiles that consume the same compact
    # activation segment remain adjacent.  The command generator can retain
    # that A segment while it streams successive B tiles.
    for k_start in range(0, k, maximum_matrix_k):
        for n_start in range(0, n, 16):
            tile = n_start // 16
            k_length = min(maximum_matrix_k, k - k_start)
            segment_blocks = k_length // 32
            segments.append(
                NativeQ4LinearSegment(
                    n_start=n_start,
                    n_length=min(16, n - n_start),
                    k_start=k_start,
                    k_length=k_length,
                    activation_byte_offset=k_start,
                    weight_byte_offset=(tile * group_count + k_start // 8) * 64,
                    scale_byte_offset=(tile * block_count + k_start // 32) * 64,
                    partial_block_count=segment_blocks,
                    partial_bytes=segment_blocks * 64,
                )
            )
    return tuple(segments)


def plan_native_q4_reduction_batches(
    segment: NativeQ4LinearSegment,
    *,
    maximum_rows: int = 32,
) -> tuple[NativeQ4ReductionBatch, ...]:
    """Collapse a segment's per-block scale MACs into static row reductions.

    The inline Complex rows field supports at most 32 rows, so a 4096-K
    Matrix segment (128 native Q4_0 blocks) becomes four commands instead of
    128 independent FP32_MAC commands.  Partials and scales have identical
    64-byte row strides and the destination address remains fixed.
    """

    if maximum_rows <= 0 or maximum_rows > 32:
        raise GGUFError("FP32_REDUCE_MAC maximum rows must be in 1..32")
    batches: list[NativeQ4ReductionBatch] = []
    first_k_block = segment.k_start // 32
    for row_start in range(0, segment.partial_block_count, maximum_rows):
        rows = min(maximum_rows, segment.partial_block_count - row_start)
        batches.append(
            NativeQ4ReductionBatch(
                k_block_start=first_k_block + row_start,
                rows=rows,
                partial_byte_offset=row_start * 64,
                scale_byte_offset=segment.scale_byte_offset + row_start * 64,
            )
        )
    return tuple(batches)


def plan_native_q6_w6a8_linear(
    k: int,
    n: int,
    *,
    maximum_matrix_k: int = 2048,
) -> tuple[NativeQ6LinearSegment, ...]:
    """Plan a lossless native-Q6_K M=1 vocabulary projection.

    W6A8 consumes four K values per Matrix step.  It emits one aligned INT32
    partial row per native 16-K scale group so the existing FP32 reduction
    pipeline can apply the exact Q6_K effective scale.  Segment boundaries
    preserve 256-K Q6_K blocks and all L1 references remain 64-byte aligned.
    """

    if k <= 0 or n <= 0 or k % 256:
        raise GGUFError("native Q6_K W6A8 planning requires K divisible by 256")
    if maximum_matrix_k < 256 or maximum_matrix_k > 2048:
        raise GGUFError("maximum W6A8 Matrix K must be in 256..2048")
    maximum_matrix_k -= maximum_matrix_k % 256
    group_count = k // 4
    scale_group_count = k // 16
    segments: list[NativeQ6LinearSegment] = []
    # Keep identical A segments adjacent across N tiles.  W6 compact A stores
    # four activation bytes in each 8-byte root, hence a K offset advances by
    # twice as many physical bytes.
    for k_start in range(0, k, maximum_matrix_k):
        for n_start in range(0, n, 16):
            tile = n_start // 16
            k_length = min(maximum_matrix_k, k - k_start)
            partial_groups = k_length // 16
            segments.append(
                NativeQ6LinearSegment(
                    n_start=n_start,
                    n_length=min(16, n - n_start),
                    k_start=k_start,
                    k_length=k_length,
                    activation_byte_offset=k_start * 2,
                    weight_byte_offset=(tile * group_count + k_start // 4) * 64,
                    scale_byte_offset=(
                        tile * scale_group_count + k_start // 16
                    ) * 64,
                    partial_group_count=partial_groups,
                    partial_bytes=partial_groups * 64,
                )
            )
    return tuple(segments)


def plan_native_q6_reduction_batches(
    segment: NativeQ6LinearSegment,
    *,
    maximum_rows: int = 32,
) -> tuple[NativeQ6ReductionBatch, ...]:
    """Batch native Q6_K scale groups for FP32_REDUCE_MAC."""

    if maximum_rows <= 0 or maximum_rows > 32:
        raise GGUFError("FP32_REDUCE_MAC maximum rows must be in 1..32")
    batches: list[NativeQ6ReductionBatch] = []
    first_scale_group = segment.k_start // 16
    for row_start in range(0, segment.partial_group_count, maximum_rows):
        rows = min(maximum_rows, segment.partial_group_count - row_start)
        batches.append(
            NativeQ6ReductionBatch(
                scale_group_start=first_scale_group + row_start,
                rows=rows,
                partial_byte_offset=row_start * 64,
                scale_byte_offset=segment.scale_byte_offset + row_start * 64,
            )
        )
    return tuple(batches)


def _read_exact(stream: BinaryIO, count: int) -> bytes:
    data = stream.read(count)
    if len(data) != count:
        raise GGUFError("unexpected end of GGUF file")
    return data


def _u32(stream: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(stream, 4))[0]


def _u64(stream: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(stream, 8))[0]


def _string(stream: BinaryIO) -> str:
    length = _u64(stream)
    if length > (1 << 30):
        raise GGUFError("GGUF string is unreasonably large")
    try:
        return _read_exact(stream, length).decode("utf-8")
    except UnicodeDecodeError as error:
        raise GGUFError("GGUF string is not UTF-8") from error


def _metadata_value(stream: BinaryIO, value_type: int) -> Any:
    scalar_formats = {
        GGUF_VALUE_UINT8: "<B",
        GGUF_VALUE_INT8: "<b",
        GGUF_VALUE_UINT16: "<H",
        GGUF_VALUE_INT16: "<h",
        GGUF_VALUE_UINT32: "<I",
        GGUF_VALUE_INT32: "<i",
        GGUF_VALUE_FLOAT32: "<f",
        GGUF_VALUE_BOOL: "<B",
        GGUF_VALUE_UINT64: "<Q",
        GGUF_VALUE_INT64: "<q",
        GGUF_VALUE_FLOAT64: "<d",
    }
    if value_type == GGUF_VALUE_STRING:
        return _string(stream)
    if value_type == GGUF_VALUE_ARRAY:
        element_type = _u32(stream)
        count = _u64(stream)
        if count > (1 << 28):
            raise GGUFError("GGUF metadata array is unreasonably large")
        return [_metadata_value(stream, element_type) for _ in range(count)]
    if value_type not in scalar_formats:
        raise GGUFError(f"unsupported GGUF metadata type {value_type}")
    fmt = scalar_formats[value_type]
    result = struct.unpack(fmt, _read_exact(stream, struct.calcsize(fmt)))[0]
    return bool(result) if value_type == GGUF_VALUE_BOOL else result


def _tensor_byte_count(dimensions: Sequence[int], ggml_type: int) -> int:
    if not dimensions or any(dimension <= 0 for dimension in dimensions):
        raise GGUFError("GGUF tensor dimensions must be positive")
    if ggml_type not in GGML_BLOCK_INFO:
        raise GGUFError(f"unsupported GGML tensor type {ggml_type}")
    elements = 1
    for dimension in dimensions:
        elements *= dimension
    block_elements, block_bytes = GGML_BLOCK_INFO[ggml_type]
    if elements % block_elements:
        raise GGUFError(
            f"tensor element count {elements} is not divisible by "
            f"the {block_elements}-element quantization block"
        )
    return elements // block_elements * block_bytes


def read_gguf(path: str | Path) -> GGUFModel:
    source = Path(path)
    with source.open("rb") as stream:
        if _read_exact(stream, 4) != b"GGUF":
            raise GGUFError("invalid GGUF magic")
        version = _u32(stream)
        if version != 3:
            raise GGUFError(f"unsupported GGUF version {version}; expected 3")
        tensor_count = _u64(stream)
        metadata_count = _u64(stream)
        metadata: dict[str, Any] = {}
        for _ in range(metadata_count):
            key = _string(stream)
            if key in metadata:
                raise GGUFError(f"duplicate GGUF metadata key {key!r}")
            metadata[key] = _metadata_value(stream, _u32(stream))
        raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
        names: set[str] = set()
        for _ in range(tensor_count):
            name = _string(stream)
            if name in names:
                raise GGUFError(f"duplicate GGUF tensor {name!r}")
            names.add(name)
            dimension_count = _u32(stream)
            if dimension_count == 0 or dimension_count > 4:
                raise GGUFError(
                    f"tensor {name!r} has unsupported rank {dimension_count}"
                )
            dimensions = tuple(_u64(stream) for _ in range(dimension_count))
            ggml_type = _u32(stream)
            offset = _u64(stream)
            raw_tensors.append((name, dimensions, ggml_type, offset))
        alignment = int(metadata.get("general.alignment", 32))
        if alignment <= 0 or alignment & (alignment - 1):
            raise GGUFError("general.alignment must be a positive power of two")
        data_offset = (stream.tell() + alignment - 1) & ~(alignment - 1)
        file_bytes = source.stat().st_size
        tensors = tuple(
            GGUFTensor(
                name=name,
                dimensions=dimensions,
                ggml_type=ggml_type,
                offset=offset,
                byte_count=_tensor_byte_count(dimensions, ggml_type),
            )
            for name, dimensions, ggml_type, offset in raw_tensors
        )
        for tensor in tensors:
            if data_offset + tensor.offset + tensor.byte_count > file_bytes:
                raise GGUFError(f"tensor {tensor.name!r} extends past end of file")
    return GGUFModel(version, metadata, tensors, data_offset)


def read_tensor_bytes(path: str | Path, model: GGUFModel, name: str) -> bytes:
    tensor = model.tensor(name)
    with Path(path).open("rb") as stream:
        stream.seek(model.data_offset + tensor.offset)
        return _read_exact(stream, tensor.byte_count)


def decode_q4_0_block(block: bytes) -> tuple[float, tuple[int, ...]]:
    if len(block) != 18:
        raise GGUFError("Q4_0 block must contain 18 bytes")
    scale = struct.unpack_from("<e", block, 0)[0]
    values = [0] * 32
    for index, packed in enumerate(block[2:]):
        values[index] = (packed & 0xF) - 8
        values[index + 16] = (packed >> 4) - 8
    return scale, tuple(values)


def pack_q4_0_direct_w4a8(raw: bytes, k: int, n: int) -> Q4DirectW4A8:
    """Transpose GGML Q4_0 rows into Direct B and preserve every block scale."""

    if k <= 0 or n <= 0 or k % 32:
        raise GGUFError("Q4_0 W4A8 tensor requires positive N and K divisible by 32")
    blocks_per_row = k // 32
    expected = n * blocks_per_row * 18
    if len(raw) != expected:
        raise GGUFError(
            f"Q4_0 tensor has {len(raw)} bytes; expected {expected} for [{k},{n}]"
        )
    scales: list[list[float]] = [[0.0] * blocks_per_row for _ in range(n)]
    quants: list[list[tuple[int, ...]]] = [
        [tuple()] * blocks_per_row for _ in range(n)
    ]
    for column in range(n):
        for block_index in range(blocks_per_row):
            offset = (column * blocks_per_row + block_index) * 18
            scale, values = decode_q4_0_block(raw[offset : offset + 18])
            scales[column][block_index] = scale
            quants[column][block_index] = values

    groups = k // 8
    tile_count = (n + 15) // 16
    weight_bytes = bytearray(tile_count * groups * 64)
    for tile in range(tile_count):
        for group in range(groups):
            block_index = group // 4
            block_element = (group % 4) * 8
            group_base = (tile * groups + group) * 64
            for lane in range(8):
                for tile_column in range(16):
                    column = tile * 16 + tile_column
                    value = 0 if column >= n else quants[column][block_index][
                        block_element + lane
                    ]
                    offset = group_base + lane * 8 + tile_column // 2
                    weight_bytes[offset] |= (value & 0xF) << (
                        4 * (tile_column & 1)
                    )

    scale_bytes = bytearray(blocks_per_row * tile_count * 64)
    for tile in range(tile_count):
        for block_index in range(blocks_per_row):
            offset = (tile * blocks_per_row + block_index) * 64
            for tile_column in range(16):
                column = tile * 16 + tile_column
                scale = 0.0 if column >= n else scales[column][block_index]
                struct.pack_into("<f", scale_bytes, offset + tile_column * 4, scale)
    return Q4DirectW4A8(k, n, bytes(weight_bytes), bytes(scale_bytes))


def decode_q6_k_block_components(
    block: bytes,
) -> tuple[float, tuple[int, ...], tuple[int, ...]]:
    """Return native Q6_K delta, subgroup scales and signed six-bit codes."""

    if len(block) != 210:
        raise GGUFError("Q6_K block must contain 210 bytes")
    ql = block[:128]
    qh = block[128:192]
    scales = struct.unpack_from("<16b", block, 192)
    delta = struct.unpack_from("<e", block, 208)[0]
    quants = [0] * 256
    for half in range(2):
        ql_base = half * 64
        qh_base = half * 32
        output_base = half * 128
        for index in range(32):
            high = qh[qh_base + index]
            q0 = (ql[ql_base + index] & 0xF) | ((high & 0x03) << 4)
            q1 = (ql[ql_base + index + 32] & 0xF) | (((high >> 2) & 0x03) << 4)
            q2 = (ql[ql_base + index] >> 4) | (((high >> 4) & 0x03) << 4)
            q3 = (ql[ql_base + index + 32] >> 4) | (((high >> 6) & 0x03) << 4)
            for quarter, quant in enumerate((q0, q1, q2, q3)):
                quants[output_base + quarter * 32 + index] = quant - 32
    return delta, tuple(scales), tuple(quants)


def decode_q6_k_block(block: bytes) -> tuple[float, ...]:
    """Decode the llama.cpp 256-value Q6_K reference layout."""

    delta, scales, quants = decode_q6_k_block_components(block)
    result = [0.0] * 256
    for index, quant in enumerate(quants):
        result[index] = delta * scales[index // 16] * quant
    return tuple(result)


def pack_q6_k_direct_w6a8(raw: bytes, k: int, n: int) -> Q6DirectW6A8:
    """Losslessly rearrange native Q6_K rows for a Direct W6A8 Matrix path.

    The source's signed six-bit integers are preserved exactly in byte
    containers.  Converting ``FP16 delta * INT8 subgroup scale`` to binary32
    is exact because their product needs at most 18 significant bits.
    """

    if k <= 0 or n <= 0 or k % 256:
        raise GGUFError("Q6_K W6A8 tensor requires positive N and K divisible by 256")
    blocks_per_row = k // 256
    expected = n * blocks_per_row * 210
    if len(raw) != expected:
        raise GGUFError(
            f"Q6_K tensor has {len(raw)} bytes; expected {expected} for [{k},{n}]"
        )

    direct_groups = k // 4
    scale_groups = k // 16
    tile_count = (n + 15) // 16
    weight_bytes = bytearray(tile_count * direct_groups * 64)
    scale_bytes = bytearray(tile_count * scale_groups * 64)
    for tile in range(tile_count):
        tile_quants: list[tuple[int, ...]] = [tuple()] * 16
        tile_scales: list[tuple[float, ...]] = [tuple()] * 16
        for tile_column in range(16):
            column = tile * 16 + tile_column
            if column >= n:
                continue
            column_quants: list[int] = []
            column_scales: list[float] = []
            for block_index in range(blocks_per_row):
                offset = (column * blocks_per_row + block_index) * 210
                delta, scales, values = decode_q6_k_block_components(
                    raw[offset : offset + 210]
                )
                column_quants.extend(values)
                column_scales.extend(delta * scale for scale in scales)
            tile_quants[tile_column] = tuple(column_quants)
            tile_scales[tile_column] = tuple(column_scales)
        for group in range(direct_groups):
            group_base = (tile * direct_groups + group) * 64
            for k_lane in range(4):
                k_index = group * 4 + k_lane
                for tile_column in range(16):
                    column = tile * 16 + tile_column
                    value = (
                        0
                        if column >= n
                        else tile_quants[tile_column][k_index]
                    )
                    weight_bytes[group_base + k_lane * 16 + tile_column] = value & 0x3F
        for scale_group in range(scale_groups):
            record = (tile * scale_groups + scale_group) * 64
            for tile_column in range(16):
                column = tile * 16 + tile_column
                scale = (
                    0.0
                    if column >= n
                    else tile_scales[tile_column][scale_group]
                )
                struct.pack_into("<f", scale_bytes, record + tile_column * 4, scale)
    return Q6DirectW6A8(k, n, bytes(weight_bytes), bytes(scale_bytes))


def pack_q6_k_embedding_rows(raw: bytes, k: int, n: int) -> Q6EmbeddingRows:
    """Rearrange native Q6_K rows for runtime token-indexed lookup.

    The transformation is lossless: codes remain signed six-bit integers in
    signed-byte containers and every effective ``FP16 delta * INT8 scale`` is
    represented exactly as binary32.  A record is deliberately fixed-size so
    one ``DMA_GATHER_ND`` command can select it with the runtime token ID.
    """

    if k <= 0 or n <= 0 or k % 256:
        raise GGUFError(
            "Q6_K embedding rows require positive N and K divisible by 256"
        )
    blocks_per_row = k // 256
    expected = n * blocks_per_row * 210
    if len(raw) != expected:
        raise GGUFError(
            f"Q6_K tensor has {len(raw)} bytes; expected {expected} for [{k},{n}]"
        )

    scale_groups = k // 16
    scale_slot_bytes = 16
    scale_byte_offset = k
    row_bytes = scale_byte_offset + scale_groups * scale_slot_bytes
    image = bytearray(n * row_bytes)
    for row in range(n):
        row_base = row * row_bytes
        code_cursor = row_base
        scale_cursor = row_base + scale_byte_offset
        for block in range(blocks_per_row):
            source = (row * blocks_per_row + block) * 210
            delta, scales, values = decode_q6_k_block_components(
                raw[source : source + 210]
            )
            for value in values:
                image[code_cursor] = value & 0xFF
                code_cursor += 1
            for scale in scales:
                struct.pack_into("<f", image, scale_cursor, delta * scale)
                scale_cursor += scale_slot_bytes
    return Q6EmbeddingRows(
        k=k,
        n=n,
        row_bytes=row_bytes,
        code_bytes=k,
        scale_byte_offset=scale_byte_offset,
        scale_slot_bytes=scale_slot_bytes,
        image=bytes(image),
    )


def encode_q4_0_block(values: Sequence[float]) -> bytes:
    """Reference-style Q4_0 encoding used for Q6_K to all-INT4 conversion."""

    if len(values) != 32:
        raise GGUFError("Q4_0 encoding requires 32 values")
    maximum = 0.0
    absolute_maximum = 0.0
    for value in values:
        if abs(value) > absolute_maximum:
            absolute_maximum = abs(value)
            maximum = float(value)
    scale = maximum / -8.0 if absolute_maximum != 0.0 else 0.0
    inverse = 1.0 / scale if scale != 0.0 else 0.0
    result = bytearray(18)
    struct.pack_into("<e", result, 0, scale)
    for index in range(16):
        low = min(15, int(values[index] * inverse + 8.5))
        high = min(15, int(values[index + 16] * inverse + 8.5))
        result[2 + index] = low | (high << 4)
    return bytes(result)


def transcode_q6_k_to_q4_0(raw: bytes, k: int, n: int) -> bytes:
    """Experimentally convert GGML Q6_K [K,N] into row-wise Q4_0.

    This conversion is lossy and is deliberately not selected by the default
    LFM2 import path.  Callers must opt in through
    :func:`prepare_direct_w4a8`; production deployment should keep the native
    Q6_K tensor whenever the model-quality gate rejects the conversion.
    """

    if k <= 0 or n <= 0 or k % 256:
        raise GGUFError("Q6_K tensor requires positive N and K divisible by 256")
    expected = n * (k // 256) * 210
    if len(raw) != expected:
        raise GGUFError(
            f"Q6_K tensor has {len(raw)} bytes; expected {expected} for [{k},{n}]"
        )
    output = bytearray(n * (k // 32) * 18)
    source_offset = 0
    destination_offset = 0
    for _column in range(n):
        for _block in range(k // 256):
            values = decode_q6_k_block(raw[source_offset : source_offset + 210])
            source_offset += 210
            for start in range(0, 256, 32):
                encoded = encode_q4_0_block(values[start : start + 32])
                output[destination_offset : destination_offset + 18] = encoded
                destination_offset += 18
    return bytes(output)


def prepare_direct_w4a8(
    raw: bytes,
    ggml_type: int,
    k: int,
    n: int,
    *,
    allow_q6_k_requantization: bool = False,
) -> Q4DirectW4A8:
    """Prepare a Direct W4A8 tensor under the native-quantization policy.

    Native Q4_0 is losslessly rearranged while retaining every 32-element
    FP16 block scale.  Native Q6_K is preserved by default: it cannot enter
    the W4A8 path until a native Q6_K lowering exists.  The optional Q6_K to
    Q4_0 conversion is explicit and its result is permanently marked as an
    experimental requantization so packaging and accuracy reports cannot
    mistake it for the source model's native quantization.
    """

    if ggml_type == GGML_TYPE_Q4_0:
        return pack_q4_0_direct_w4a8(raw, k, n)
    if ggml_type != GGML_TYPE_Q6_K:
        raise GGUFError(
            f"GGML tensor type {ggml_type} cannot be lowered to Direct W4A8"
        )
    if not allow_q6_k_requantization:
        raise GGUFError(
            "native Q6_K is preserved by default; implement/use a native Q6_K "
            "lowering or explicitly set allow_q6_k_requantization=True for an "
            "accuracy-gated experiment"
        )
    q4 = transcode_q6_k_to_q4_0(raw, k, n)
    prepared = pack_q4_0_direct_w4a8(q4, k, n)
    return Q4DirectW4A8(
        k=prepared.k,
        n=prepared.n,
        weight_bytes=prepared.weight_bytes,
        scale_bytes=prepared.scale_bytes,
        quant_block_k=prepared.quant_block_k,
        direct_group_k=prepared.direct_group_k,
        tile_n=prepared.tile_n,
        quantization_origin=QUANTIZATION_ORIGIN_EXPERIMENTAL_Q6_K_TO_Q4_0,
    )


def model_summary(path: str | Path) -> dict[str, Any]:
    model = read_gguf(path)
    by_type: dict[str, dict[str, int]] = {}
    for tensor in model.tensors:
        name = GGML_TYPE_NAMES.get(tensor.ggml_type, str(tensor.ggml_type))
        row = by_type.setdefault(name, {"tensors": 0, "elements": 0, "bytes": 0})
        row["tensors"] += 1
        row["elements"] += tensor.element_count
        row["bytes"] += tensor.byte_count
    return {
        "path": str(Path(path)),
        "version": model.version,
        "architecture": model.metadata.get("general.architecture"),
        "quantization_policy": {
            "default": "preserve_native",
            "q4_0": "repack_codes_preserve_block_scales",
            "q6_k": "preserve_native",
            "q6_k_direct": "lossless_repack_codes_preserve_subgroup_scales",
            "q6_k_to_q4_0": "explicit_accuracy_gated_experiment",
        },
        "tensor_count": len(model.tensors),
        "data_offset": model.data_offset,
        "payload_bytes": sum(tensor.byte_count for tensor in model.tensors),
        "types": by_type,
        "shape": {
            "layers": model.metadata.get("lfm2.block_count"),
            "hidden": model.metadata.get("lfm2.embedding_length"),
            "ffn": model.metadata.get("lfm2.feed_forward_length"),
            "vocab": model.metadata.get("lfm2.vocab_size"),
            "context": model.metadata.get("lfm2.context_length"),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    result = model_summary(args.gguf)
    result["sha256"] = hashlib.sha256(args.gguf.read_bytes()).hexdigest()
    content = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.json is None:
        print(content, end="")
    else:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(content, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
