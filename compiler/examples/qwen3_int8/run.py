"""Run one Qwen3-0.6B next-token step with packed INT4/INT8 NPU linear layers.

The host keeps model-control work that is outside the NPU instruction set:
tokenization, embedding lookup, RoPE, causal attention, RMSNorm and sampling.
Every dense projection dynamically quantizes its activation to the selected
symmetric integer width.  The weight uses the same width, is packed in
Matrix-B layout and is either
executed by the driver/CModel path or by an exact NumPy INT32 reference.
"""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import json
import math
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
COMPILER = HERE.parents[1]
REPOSITORY = COMPILER.parent
for candidate in (COMPILER / "traditional", COMPILER / "tvm_backend"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import npu_model_compiler  # noqa: E402
import tvm_relax_backend  # noqa: E402


class QwenInt8Error(RuntimeError):
    """The checkpoint or NPU execution cannot satisfy the test contract."""


@dataclasses.dataclass(frozen=True)
class QwenConfig:
    """Architecture data shared by Qwen2.5 and Qwen3 static export.

    Both families use the same decoder, GQA, RMSNorm and SwiGLU dataflow, but
    Qwen3 adds per-head Q/K RMSNorm.  Keeping that distinction in the compile
    time model descriptor prevents a Qwen2.5 package from inventing tensor
    reads that do not exist in its checkpoint.
    """

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    model_type: str = "qwen3"
    has_qk_norm: bool = True

    @classmethod
    def load(
        cls,
        model_dir: Path,
        *,
        allow_quantized: bool = False,
    ) -> QwenConfig:
        config_path = model_dir / "config.json"
        try:
            document = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise QwenInt8Error(f"cannot read {config_path}: {error}") from error
        model_type = document.get("model_type")
        if model_type not in ("qwen2", "qwen3"):
            raise QwenInt8Error("checkpoint model_type must be qwen2 or qwen3")
        if document.get("quantization_config") is not None and not allow_quantized:
            raise QwenInt8Error(
                "the source checkpoint must contain dense weights; the test "
                "performs its own symmetric INT8 conversion"
            )
        fields = {
            "hidden_size": document.get("hidden_size"),
            "intermediate_size": document.get("intermediate_size"),
            "num_hidden_layers": document.get("num_hidden_layers"),
            "num_attention_heads": document.get("num_attention_heads"),
            "num_key_value_heads": document.get("num_key_value_heads"),
            "vocab_size": document.get("vocab_size"),
        }
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in fields.values()
        ):
            raise QwenInt8Error("Qwen dimensions must be positive integers")
        raw_head_dim = document.get("head_dim")
        if raw_head_dim is None:
            hidden_size = int(fields["hidden_size"])
            heads = int(fields["num_attention_heads"])
            if hidden_size % heads:
                raise QwenInt8Error(
                    "checkpoint omits head_dim but hidden_size is not divisible "
                    "by num_attention_heads"
                )
            raw_head_dim = hidden_size // heads
        if (
            isinstance(raw_head_dim, bool)
            or not isinstance(raw_head_dim, int)
            or raw_head_dim <= 0
        ):
            raise QwenInt8Error("head_dim must be a positive integer")
        fields["head_dim"] = raw_head_dim
        epsilon = document.get("rms_norm_eps")
        theta = document.get("rope_theta")
        if not isinstance(epsilon, (int, float)) or not 0.0 < epsilon < 1.0:
            raise QwenInt8Error("rms_norm_eps must be finite and positive")
        if not isinstance(theta, (int, float)) or not math.isfinite(theta) or theta <= 1.0:
            raise QwenInt8Error("rope_theta must be finite and greater than one")
        result = cls(
            **{name: int(value) for name, value in fields.items()},
            rms_norm_eps=float(epsilon),
            rope_theta=float(theta),
            tie_word_embeddings=bool(document.get("tie_word_embeddings")),
            model_type=str(model_type),
            has_qk_norm=model_type == "qwen3",
        )
        result.validate_profile()
        return result

    def validate_profile(self) -> None:
        if self.model_type not in ("qwen2", "qwen3"):
            raise QwenInt8Error("unsupported Qwen architecture")
        if not self.tie_word_embeddings:
            raise QwenInt8Error("the static native export requires tied embeddings")
        if self.num_attention_heads % self.num_key_value_heads:
            raise QwenInt8Error("query heads must be divisible by KV heads")
        query_width = self.num_attention_heads * self.head_dim
        key_value_width = self.num_key_value_heads * self.head_dim
        if (
            self.hidden_size % 16
            or self.intermediate_size % 16
            or query_width % 16
            or key_value_width % 16
            or self.head_dim % 2
            or self.head_dim > 256
            or query_width > 4096
            or key_value_width > 4096
        ):
            raise QwenInt8Error(
                "Qwen dimensions do not fit the native Direct/Complex profile"
            )
        if self.model_type == "qwen2" and self.has_qk_norm:
            raise QwenInt8Error("Qwen2 checkpoints must not require Q/K RMSNorm")
        if self.model_type == "qwen3" and not self.has_qk_norm:
            raise QwenInt8Error("Qwen3 checkpoints require Q/K RMSNorm")


# Existing Qwen3 callers retain this import name.  The object now also accepts
# Qwen2.5's native ``model_type=qwen2`` geometry.
Qwen3Config = QwenConfig


def symmetric_int8(values: np.ndarray) -> tuple[np.ndarray, float]:
    """Return zero-point-zero INT8 values and their positive scale."""

    array = np.asarray(values, dtype=np.float32)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise QwenInt8Error("quantized tensors must be finite and non-empty")
    maximum = float(np.max(np.abs(array)))
    scale = maximum / 127.0 if maximum != 0.0 else 1.0
    quantized = np.clip(np.rint(array / scale), -127, 127).astype(np.int8)
    return np.ascontiguousarray(quantized), scale


def symmetric_int4(values: np.ndarray) -> tuple[np.ndarray, float]:
    """Return zero-point-zero INT4 values in an INT8 logical array."""

    array = np.asarray(values, dtype=np.float32)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise QwenInt8Error("quantized tensors must be finite and non-empty")
    maximum = float(np.max(np.abs(array)))
    scale = maximum / 7.0 if maximum != 0.0 else 1.0
    quantized = np.clip(np.rint(array / scale), -7, 7).astype(np.int8)
    return np.ascontiguousarray(quantized), scale


def symmetric_int8_per_row(
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize each row independently across its complete K axis."""

    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2 or matrix.size == 0 or not np.all(np.isfinite(matrix)):
        raise QwenInt8Error("linear activations must be a finite rank-2 tensor")
    maximum = np.max(np.abs(matrix), axis=1)
    scales = np.where(maximum == 0.0, 1.0, maximum / 127.0).astype(np.float32)
    quantized = np.clip(
        np.rint(matrix / scales[:, None]), -127, 127
    ).astype(np.int8)
    return np.ascontiguousarray(quantized), scales


def symmetric_int8_per_output(
    weight: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize an [output, input] weight matrix per output channel."""

    matrix = np.asarray(weight, dtype=np.float32)
    if matrix.ndim != 2 or matrix.size == 0 or not np.all(np.isfinite(matrix)):
        raise QwenInt8Error("linear weights must be a finite rank-2 tensor")
    maximum = np.max(np.abs(matrix), axis=1)
    scales = np.where(maximum == 0.0, 1.0, maximum / 127.0).astype(np.float32)
    quantized = np.clip(
        np.rint(matrix / scales[:, None]), -127, 127
    ).astype(np.int8)
    return np.ascontiguousarray(quantized), scales


def symmetric_int4_per_row(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize each row to symmetric INT4 across its complete K axis."""

    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2 or matrix.size == 0 or not np.all(np.isfinite(matrix)):
        raise QwenInt8Error("linear activations must be a finite rank-2 tensor")
    maximum = np.max(np.abs(matrix), axis=1)
    scales = np.where(maximum == 0.0, 1.0, maximum / 7.0).astype(np.float32)
    quantized = np.clip(np.rint(matrix / scales[:, None]), -7, 7).astype(np.int8)
    return np.ascontiguousarray(quantized), scales


def symmetric_int4_per_output(
    weight: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize an [output, input] weight matrix to per-output INT4."""

    return symmetric_int4_per_row(weight)


def pack_int4_rows(values: np.ndarray) -> np.ndarray:
    """Pack the final axis low-nibble first and zero the odd high-nibble tail."""

    matrix = np.asarray(values)
    if matrix.ndim < 1 or matrix.dtype != np.int8 or np.any(matrix < -8) or np.any(matrix > 7):
        raise QwenInt8Error("INT4 packing requires a signed INT8 logical array in -8..7")
    row_elements = int(matrix.shape[-1])
    flat_rows = np.ascontiguousarray(matrix).reshape(-1, row_elements)
    packed = np.zeros((flat_rows.shape[0], (row_elements + 1) // 2), dtype=np.uint8)
    packed[:, : row_elements // 2] = (
        (flat_rows[:, 0 : row_elements - 1 : 2].astype(np.uint8) & 0x0F)
        | ((flat_rows[:, 1:row_elements:2].astype(np.uint8) & 0x0F) << 4)
    )
    if row_elements & 1:
        packed[:, -1] = flat_rows[:, -1].astype(np.uint8) & 0x0F
    return packed.reshape((*matrix.shape[:-1], (row_elements + 1) // 2))


def pack_matrix_b(
    values: np.ndarray, kt: int = 16, nt: int = 8, *, dtype: str = "int8"
) -> bytes:
    """Pack a logical KxN matrix into the compiler's Matrix-B tile order."""

    matrix = np.asarray(values)
    if matrix.ndim != 2 or matrix.dtype != np.int8 or dtype not in ("int4", "int8"):
        raise QwenInt8Error("Matrix-B input must be a rank-2 signed INT4/INT8 array")
    if dtype == "int4" and (np.any(matrix < -8) or np.any(matrix > 7)):
        raise QwenInt8Error("Matrix-B INT4 value is outside -8..7")
    rows, columns = (int(item) for item in matrix.shape)
    return npu_model_compiler.pack_matrix_b_values(
        [int(item) for item in matrix.reshape(-1)],
        rows,
        columns,
        dtype,
        npu_model_compiler.TargetConfig(kt=kt, nt=nt),
    )


def direct_int8_l1_working_set_bytes(
    rows: int,
    inner: int,
    columns: int,
    *,
    l1_base: int = 0x1000,
) -> int:
    """Return the exact static-L1 footprint of one Direct INT8 MatMul."""

    if not 1 <= rows <= 64 or inner <= 0 or not 1 <= columns <= 4096:
        raise QwenInt8Error("Direct INT8 dimensions are outside the hardware range")
    packed_b = npu_model_compiler.direct_panel_b_bytes(columns, inner, "int8")
    # Every standalone MatMul template also contains the eight-byte shift-0
    # requant record; the constant arena closes on a 64-byte boundary.
    constant_bytes = (packed_b + 8 + 63) // 64 * 64
    return (
        (l1_base + 255) // 256 * 256
        + constant_bytes
        + npu_model_compiler.direct_compact_a_bytes(rows, inner, "int8")
        + npu_model_compiler.direct_panel_c_bytes(rows, columns)
    )


def direct_int4_l1_working_set_bytes(
    rows: int, inner: int, columns: int, *, l1_base: int = 0x1000
) -> int:
    """Return the exact static-L1 footprint of one Direct INT4 MatMul."""

    if not 1 <= rows <= 64 or inner <= 0 or not 1 <= columns <= 4096:
        raise QwenInt8Error("Direct INT4 dimensions are outside the hardware range")
    packed_b = npu_model_compiler.direct_panel_b_bytes(columns, inner, "int4")
    constant_bytes = (packed_b + 8 + 63) // 64 * 64
    natural_a_bytes = (inner + 1) // 2
    compact_c_bytes = (
        npu_model_compiler.direct_compact_c_bytes(columns)
        if rows == 1
        and npu_model_compiler.direct_compact_a_bytes(rows, inner, "int4")
        == natural_a_bytes
        else npu_model_compiler.direct_panel_c_bytes(rows, columns)
    )
    return (
        (l1_base + 255) // 256 * 256
        + constant_bytes
        + npu_model_compiler.direct_compact_a_bytes(rows, inner, "int4")
        + compact_c_bytes
    )


def select_direct_int8_column_block(
    shapes: Sequence[tuple[int, int]],
    rows: int,
    *,
    l1_bytes: int = 1 << 20,
    l1_base: int = 0x1000,
    maximum: int = 4096,
) -> int:
    """Choose the widest 16-column block that keeps every shape Direct."""

    normalized = tuple((int(inner), int(columns)) for inner, columns in shapes)
    if (
        not normalized
        or not 1 <= rows <= 64
        or l1_bytes <= l1_base
        or maximum < 16
        or maximum > 4096
        or maximum % 16
        or any(inner <= 0 or columns <= 0 for inner, columns in normalized)
    ):
        raise QwenInt8Error("cannot select a Direct INT8 column block")
    widest_shape = max(columns for _inner, columns in normalized)
    candidate = min(maximum, max(16, (widest_shape + 15) // 16 * 16))
    for block in range(candidate, 15, -16):
        if all(
            direct_int8_l1_working_set_bytes(
                rows, inner, min(columns, block), l1_base=l1_base
            ) <= l1_bytes
            for inner, columns in normalized
        ):
            return block
    raise QwenInt8Error("no Direct INT8 column block fits in L1")


def select_direct_int4_column_block(
    shapes: Sequence[tuple[int, int]],
    rows: int,
    *,
    l1_bytes: int = 1 << 20,
    l1_base: int = 0x1000,
    maximum: int = 4096,
) -> int:
    """Choose the widest 16-column INT4 block that fits in L1."""

    normalized = tuple((int(inner), int(columns)) for inner, columns in shapes)
    if (
        not normalized or not 1 <= rows <= 64 or l1_bytes <= l1_base
        or maximum < 16 or maximum > 4096 or maximum % 16
        or any(inner <= 0 or columns <= 0 for inner, columns in normalized)
    ):
        raise QwenInt8Error("cannot select a Direct INT4 column block")
    widest_shape = max(columns for _inner, columns in normalized)
    candidate = min(maximum, max(16, (widest_shape + 15) // 16 * 16))
    for block in range(candidate, 15, -16):
        if all(
            direct_int4_l1_working_set_bytes(
                rows, inner, min(columns, block), l1_base=l1_base
            ) <= l1_bytes
            for inner, columns in normalized
        ):
            return block
    raise QwenInt8Error("no Direct INT4 column block fits in L1")


class _Binding(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("base_select", ctypes.c_uint8),
        ("dtype", ctypes.c_uint8),
        ("rank", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
        ("region_offset", ctypes.c_uint32),
        ("bytes", ctypes.c_uint32),
        ("shape", ctypes.c_uint32 * 5),
    ]


class _DirectPanel(ctypes.Structure):
    _fields_ = [
        ("m", ctypes.c_uint32),
        ("n", ctypes.c_uint32),
        ("k", ctypes.c_uint32),
        ("dtype", ctypes.c_uint8),
        ("source_base_select", ctypes.c_uint8),
        ("destination_base_select", ctypes.c_uint8),
        ("packed_a_base_select", ctypes.c_uint8),
        ("packed_c_base_select", ctypes.c_uint8),
        ("output_dtype", ctypes.c_uint8),
        ("compact_a", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
        ("source_region_offset", ctypes.c_uint32),
        ("source_bytes", ctypes.c_uint32),
        ("destination_region_offset", ctypes.c_uint32),
        ("destination_bytes", ctypes.c_uint32),
        ("packed_a_region_offset", ctypes.c_uint32),
        ("packed_a_bytes", ctypes.c_uint32),
        ("packed_c_region_offset", ctypes.c_uint32),
        ("packed_c_bytes", ctypes.c_uint32),
    ]


class _Batch(ctypes.Structure):
    _fields_ = [
        ("command_offset", ctypes.c_uint32),
        ("command_count", ctypes.c_uint32),
        ("command_id_offset", ctypes.c_uint32),
        ("host_sync_before", ctypes.c_uint8),
        ("host_sync_after", ctypes.c_uint8),
        ("contains_event_rearm", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
    ]


class _RuntimeModel(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("model_name", ctypes.c_char_p),
        ("command_bytes", ctypes.POINTER(ctypes.c_uint8)),
        ("command_count", ctypes.c_uint32),
        ("command_ids", ctypes.POINTER(ctypes.c_uint16)),
        ("command_id_count", ctypes.c_uint32),
        ("weights", ctypes.POINTER(ctypes.c_uint8)),
        ("weight_bytes", ctypes.c_uint32),
        ("weight_base_select", ctypes.c_uint8),
        ("reserved0", ctypes.c_uint8 * 3),
        ("weight_region_offset", ctypes.c_uint32),
        ("region_bytes", ctypes.c_uint32 * 6),
        ("inputs", ctypes.POINTER(_Binding)),
        ("input_count", ctypes.c_uint32),
        ("outputs", ctypes.POINTER(_Binding)),
        ("output_count", ctypes.c_uint32),
        ("direct_panels", ctypes.POINTER(_DirectPanel)),
        ("direct_panel_count", ctypes.c_uint32),
        ("batches", ctypes.POINTER(_Batch)),
        ("batch_count", ctypes.c_uint32),
        ("l1_base", ctypes.c_uint32),
        ("l1_bytes", ctypes.c_uint32),
        ("l1_banks", ctypes.c_uint32),
        ("ddr_region_capacity_bytes", ctypes.c_uint32),
        ("task_entries", ctypes.c_uint16),
        ("mt", ctypes.c_uint8),
        ("kt", ctypes.c_uint8),
        ("nt", ctypes.c_uint8),
        ("base_mul_rows", ctypes.c_uint8),
        ("base_mul_cols", ctypes.c_uint8),
        ("reserved1", ctypes.c_uint8),
    ]


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


_DTYPE_CODE = {"int4": 0, "int8": 1, "int32": 2, "int16": 3}
_NUMPY_DTYPE = {"int8": np.int8, "int16": np.int16, "int32": np.int32}


def _build_cmodel_library(output: Path) -> None:
    compiler = shutil.which("cc")
    if compiler is None:
        raise QwenInt8Error("a C11 compiler is required for the CModel test")
    sources = [
        REPOSITORY / "compiler" / "tests" / "tvm_mixed_host_cmodel_platform.c",
        REPOSITORY / "cmodel" / "examples" / "common" / "cmodel_driver_backend.c",
        *sorted((REPOSITORY / "driver" / "src").glob("*.c")),
        *sorted((REPOSITORY / "cmodel" / "src").glob("*.c")),
    ]
    headers = [
        *sorted((REPOSITORY / "driver" / "include").glob("*.h")),
        *sorted((REPOSITORY / "cmodel" / "include").glob("*.h")),
    ]
    if output.is_file() and all(
        source.stat().st_mtime_ns <= output.stat().st_mtime_ns
        for source in [*sources, *headers]
    ):
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        compiler,
        "-std=c11",
        "-O2",
        "-fPIC",
        "-shared",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wpedantic",
        f"-I{REPOSITORY / 'driver' / 'include'}",
        f"-I{REPOSITORY / 'driver' / 'src'}",
        f"-I{REPOSITORY / 'cmodel' / 'include'}",
        f"-I{REPOSITORY / 'cmodel' / 'src'}",
        f"-I{REPOSITORY / 'cmodel' / 'examples' / 'common'}",
        *(str(source) for source in sources),
        "-lm",
        "-o",
        str(output),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)


@dataclasses.dataclass
class MatmulTemplate:
    result: npu_model_compiler.CompilationResult
    weight_offset: int
    weight_bytes: int
    rows: int
    inner: int
    columns: int
    dtype: str = "int8"

    def constant_image(self, packed_weight: bytes) -> bytes:
        if self.result.runtime.get("direct_panels"):
            # Deployment weights retain the Scalar B layout shared by Decode.
            # Only the current Prefill column block is converted to Direct B.
            k_tiles = (self.inner + 15) // 16
            n_tiles = (self.columns + 7) // 8
            tile_bytes = 64 if self.dtype == "int4" else 128
            if len(packed_weight) != k_tiles * n_tiles * tile_bytes:
                raise QwenInt8Error("packed Matrix-B weight size is invalid")
            weight = np.zeros((k_tiles * 16, n_tiles * 8), dtype=np.int8)
            for k in range(self.inner):
                for n in range(self.columns):
                    scalar = (((k // 16) * n_tiles + n // 8) * 16 + k % 16) * 8 + n % 8
                    if self.dtype == "int4":
                        nibble = (packed_weight[scalar // 2] >> (4 * (scalar & 1))) & 0xF
                        weight[k, n] = nibble - 16 if nibble & 8 else nibble
                    else:
                        weight[k, n] = np.frombuffer(
                            packed_weight[scalar : scalar + 1], dtype=np.int8
                        )[0]
            packed_weight = npu_model_compiler.pack_direct_panel_b_values(
                weight[:self.inner, :self.columns].reshape(-1).tolist(),
                self.inner, self.columns, self.dtype,
            )
        if len(packed_weight) != self.weight_bytes:
            raise QwenInt8Error(
                f"packed weight uses {len(packed_weight)} bytes; "
                f"template requires {self.weight_bytes}"
            )
        result = bytearray(self.result.constant_image)
        result[self.weight_offset : self.weight_offset + self.weight_bytes] = (
            packed_weight
        )
        return bytes(result)


class RelaxMatmulTemplates:
    """Compile and cache static INT4/INT8 MatMul command templates."""

    def __init__(self, *, direct_array_enable: bool = True, dtype: str = "int8") -> None:
        if dtype not in ("int4", "int8"):
            raise QwenInt8Error("Qwen MatMul templates require int4 or int8")
        self._cache: dict[tuple[int, int, int], MatmulTemplate] = {}
        self.direct_array_enable = direct_array_enable
        self.dtype = dtype

    def get(self, rows: int, inner: int, columns: int) -> MatmulTemplate:
        key = (rows, inner, columns)
        if key not in self._cache:
            self._cache[key] = self._compile(
                *key, direct_array_enable=self.direct_array_enable,
                dtype=self.dtype,
            )
        return self._cache[key]

    @staticmethod
    def _description(
        rows: int, inner: int, columns: int, dtype: str = "int8"
    ) -> dict[str, Any]:
        if dtype == "int4":
            symbol = "fused_relax_matmul_transformer_npu"
            return {
                "schema_version": 1,
                "codegen": "transformer_npu",
                "attrs": {"Codegen": "transformer_npu", "global_symbol": symbol},
                "global_symbol": symbol,
                "inputs": [{"name": "input", "shape": [rows, inner], "dtype": dtype}],
                "constants": [{
                    "name": "const_0", "shape": [inner, columns],
                    "dtype": dtype, "data": [0] * (inner * columns),
                }],
                "nodes": [{
                    "name": "gv", "op": "relax.matmul",
                    "inputs": ["input", "const_0"],
                    "outputs": [{"name": "gv", "shape": [rows, columns], "dtype": "int32"}],
                    "attrs": {"out_dtype": "int32"},
                }],
                "outputs": ["gv"],
            }
        try:
            from tvm import relax
            from tvm.relax.backend.contrib.transformer_npu import (
                extract_partition_descriptions,
                partition_for_transformer_npu,
            )
        except (ImportError, OSError) as error:
            raise QwenInt8Error(
                "the TVM checkout and its runtime library are required"
            ) from error
        builder = relax.BlockBuilder()
        source = relax.Var(
            "input",
            relax.TensorType((rows, inner), "int8"),
        )
        weight = relax.const(np.zeros((inner, columns), dtype=np.int8))
        with builder.function("main", [source]):
            with builder.dataflow():
                output = builder.emit(
                    relax.op.matmul(source, weight, out_dtype="int32")
                )
                output = builder.emit_output(output)
            builder.emit_func_output(output)
        partitioned = partition_for_transformer_npu(builder.get())
        descriptions = extract_partition_descriptions(partitioned)
        if len(descriptions) != 1:
            raise QwenInt8Error(
                f"expected one Relax MatMul partition, got {len(descriptions)}"
            )
        return descriptions[0]

    @staticmethod
    def _compile(rows: int, inner: int, columns: int, *,
                 direct_array_enable: bool = True,
                 dtype: str = "int8") -> MatmulTemplate:
        description = RelaxMatmulTemplates._description(rows, inner, columns, dtype)
        result = tvm_relax_backend.compile_relax_function(
            description,
            npu_model_compiler.TargetConfig(
                ddr_bytes=1 << 24,
                task_entries=8,
                direct_array_enable=direct_array_enable,
            ),
        )
        candidates = [
            entry
            for entry in result.runtime["memory_plan"]
            if entry["kind"] == "constant"
            and (
                (str(entry["layout"]).startswith("matrix_b:")
                 and entry["shape"] == [inner, columns])
                or entry["layout"] == "direct_panel_b"
            )
        ]
        if len(candidates) != 1:
            raise QwenInt8Error("compiled MatMul has no unique Matrix-B weight")
        weight_entry = candidates[0]
        constant_base = int(result.runtime["constant_region_offset"])
        weight_offset = int(weight_entry["region_offset"]) - constant_base
        weight_bytes = int(weight_entry["bytes"])
        if weight_offset < 0 or weight_offset + weight_bytes > len(result.constant_image):
            raise QwenInt8Error("compiled Matrix-B weight lies outside constants")
        for tensor in result.tensors.values():
            if tensor.kind == "constant":
                tensor.data = None
        return MatmulTemplate(
            result=result,
            weight_offset=weight_offset,
            weight_bytes=weight_bytes,
            rows=rows,
            inner=inner,
            columns=columns,
            dtype=dtype,
        )

class CModelRuntime:
    """Invoke compiled command images through the C11 driver and CModel."""

    def __init__(self, library: Path | None = None) -> None:
        library_path = library or (
            REPOSITORY / ".work" / "qwen3_int8" / "libnpu_qwen3_cmodel.so"
        )
        _build_cmodel_library(library_path)
        self._library = ctypes.CDLL(str(library_path))
        self._library.tvm_npu_test_platform_init.argtypes = []
        self._library.tvm_npu_test_platform_init.restype = ctypes.c_int
        self._library.tvm_npu_test_platform_shutdown.argtypes = []
        self._library.tvm_npu_test_platform_shutdown.restype = None
        self._library.npu_tvm_runtime_invoke.argtypes = [
            ctypes.POINTER(_RuntimeModel),
            ctypes.POINTER(ctypes.POINTER(_DLTensor)),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(_DLTensor)),
            ctypes.c_int32,
        ]
        self._library.npu_tvm_runtime_invoke.restype = ctypes.c_int32
        for name in (
            "submitted_bursts",
            "submitted_beats",
            "responses",
            "cycles",
            "core_active_cycles",
            "dma_active_cycles",
            "dma_compute_overlap_cycles",
            "matrix_mac_active_cycles",
            "matrix_complex_overlap_cycles",
        ):
            function = getattr(self._library, f"tvm_npu_test_{name}")
            function.argtypes = []
            function.restype = ctypes.c_uint64
        if self._library.tvm_npu_test_platform_init() != 0:
            raise QwenInt8Error("cannot initialize the driver/CModel platform")
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self._library.tvm_npu_test_platform_shutdown()
            self._closed = True

    def __enter__(self) -> CModelRuntime:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def counters(self) -> dict[str, int]:
        return {
            name: int(getattr(self._library, f"tvm_npu_test_{name}")())
            for name in (
                "submitted_bursts",
                "submitted_beats",
                "responses",
                "cycles",
                "core_active_cycles",
                "dma_active_cycles",
                "dma_compute_overlap_cycles",
                "matrix_mac_active_cycles",
                "matrix_complex_overlap_cycles",
            )
        }

    @staticmethod
    def _bindings(rows: Sequence[Mapping[str, Any]], refs: list[Any]):
        bindings = (_Binding * len(rows))()
        for index, row in enumerate(rows):
            encoded_name = str(row["name"]).encode("utf-8")
            refs.append(encoded_name)
            bindings[index].name = encoded_name
            bindings[index].base_select = int(row["base_select"])
            bindings[index].dtype = _DTYPE_CODE[str(row["dtype"])]
            shape = tuple(int(item) for item in row["shape"])
            bindings[index].rank = len(shape)
            bindings[index].region_offset = int(row["region_offset"])
            bindings[index].bytes = int(row["bytes"])
            bindings[index].shape[:] = (*shape, *(0 for _ in range(5 - len(shape))))
        refs.append(bindings)
        return bindings

    @staticmethod
    def _dl_tensor(
        array: np.ndarray,
        refs: list[Any],
        *,
        logical_shape: Sequence[int] | None = None,
        bits: int | None = None,
    ) -> _DLTensor:
        dimensions = tuple(
            int(item) for item in (
                array.shape if logical_shape is None else logical_shape
            )
        )
        shape = (ctypes.c_int64 * len(dimensions))(*dimensions)
        refs.append(shape)
        return _DLTensor(
            array.ctypes.data,
            _DLDevice(1, 0),
            len(dimensions),
            _DLDataType(0, array.dtype.itemsize * 8 if bits is None else bits, 1),
            shape,
            None,
            0,
        )

    def invoke(
        self,
        template: MatmulTemplate,
        constants: bytes,
        source: np.ndarray,
    ) -> np.ndarray:
        outputs = self.invoke_many(template.result, constants, [source])
        if len(outputs) != 1:
            raise QwenInt8Error("MatMul template returned multiple outputs")
        return outputs[0]

    def invoke_many(
        self,
        result: npu_model_compiler.CompilationResult,
        constants: bytes,
        sources: Sequence[np.ndarray],
    ) -> list[np.ndarray]:
        if self._closed:
            raise QwenInt8Error("CModel runtime is closed")
        runtime = result.runtime
        inputs = runtime["inputs"]
        outputs = runtime["outputs"]
        if len(sources) != len(inputs) or not outputs:
            raise QwenInt8Error("runtime tensor count does not match the template")
        input_arrays = []
        for source, expected_input in zip(sources, inputs):
            input_array = np.ascontiguousarray(source)
            logical_shape = [int(item) for item in expected_input["shape"]]
            expected_shape = (
                [*logical_shape[:-1], (logical_shape[-1] + 1) // 2]
                if expected_input["dtype"] == "int4"
                else logical_shape
            )
            expected_dtype = "uint8" if expected_input["dtype"] == "int4" else expected_input["dtype"]
            if str(input_array.dtype) != expected_dtype or list(input_array.shape) != expected_shape:
                raise QwenInt8Error(
                    "runtime input does not match the MatMul template"
                )
            input_arrays.append(input_array)
        output_arrays = []
        for row in outputs:
            logical_shape = [int(item) for item in row["shape"]]
            if row["dtype"] == "int4":
                physical_shape = [
                    *logical_shape[:-1],
                    (logical_shape[-1] + 1) // 2,
                ]
                output_arrays.append(
                    np.empty(physical_shape, dtype=np.uint8)
                )
            else:
                output_arrays.append(
                    np.empty(logical_shape, dtype=_NUMPY_DTYPE[row["dtype"]])
                )
        if len(constants) != int(runtime["constant_bytes"]):
            raise QwenInt8Error("constant image size does not match runtime metadata")

        refs: list[Any] = []
        command_storage = (ctypes.c_uint8 * len(result.command_image))(
            *result.command_image
        )
        weight_storage = (ctypes.c_uint8 * len(constants))(*constants)
        command_ids = [item for batch in runtime["batches"] for item in batch]
        command_id_storage = (ctypes.c_uint16 * len(command_ids))(*command_ids)
        refs.extend((command_storage, weight_storage, command_id_storage))
        input_bindings = self._bindings(inputs, refs)
        output_bindings = self._bindings(outputs, refs)
        batches = (_Batch * len(runtime["batches"]))()
        command_offset = 0
        for index, (batch, metadata) in enumerate(
            zip(runtime["batches"], runtime["batch_execution"])
        ):
            batches[index] = _Batch(
                command_offset,
                len(batch),
                command_offset,
                bool(metadata["host_sync_before"]),
                bool(metadata["host_sync_after"]),
                bool(metadata["contains_event_rearm"]),
                0,
            )
            command_offset += len(batch)
        refs.append(batches)
        region_bytes = (ctypes.c_uint32 * 6)()
        for row in runtime["ddr_regions"].values():
            region_bytes[int(row["selector"])] = int(row["bytes"])
        name = str(runtime["model_name"]).encode("utf-8")
        refs.append(name)
        model = _RuntimeModel()
        model.abi_version = 2
        model.model_name = name
        model.command_bytes = command_storage
        model.command_count = len(result.command_image) // 16
        model.command_ids = command_id_storage
        model.command_id_count = len(command_ids)
        model.weights = weight_storage
        model.weight_bytes = len(constants)
        model.weight_base_select = int(runtime["constant_base_select"])
        model.weight_region_offset = int(runtime["constant_region_offset"])
        model.region_bytes = region_bytes
        model.inputs = input_bindings
        model.input_count = len(inputs)
        model.outputs = output_bindings
        model.output_count = len(outputs)
        panel_rows = runtime.get("direct_panels", [])
        panels = (_DirectPanel * len(panel_rows))()
        for index, row in enumerate(panel_rows):
            for field, _ctype in _DirectPanel._fields_:
                if field != "reserved":
                    setattr(panels[index], field,
                            _DTYPE_CODE[row[field]]
                            if field in ("dtype", "output_dtype")
                            else int(row.get(field, 0)))
        refs.append(panels)
        model.direct_panels = panels
        model.direct_panel_count = len(panel_rows)
        model.batches = batches
        model.batch_count = len(batches)
        for field in (
            "l1_base",
            "l1_bytes",
            "l1_banks",
            "ddr_region_capacity_bytes",
            "task_entries",
            "mt",
            "kt",
            "nt",
            "base_mul_rows",
            "base_mul_cols",
        ):
            setattr(model, field, int(runtime[field]))

        input_tensors = [
            self._dl_tensor(
                array,
                refs,
                logical_shape=row["shape"],
                bits=4 if row["dtype"] == "int4" else None,
            )
            for array, row in zip(input_arrays, inputs)
        ]
        output_tensors = [
            self._dl_tensor(
                array,
                refs,
                logical_shape=row["shape"],
                bits=4 if row["dtype"] == "int4" else None,
            )
            for array, row in zip(output_arrays, outputs)
        ]
        input_pointers = (ctypes.POINTER(_DLTensor) * len(input_tensors))(
            *(ctypes.pointer(tensor) for tensor in input_tensors)
        )
        output_pointers = (ctypes.POINTER(_DLTensor) * len(output_tensors))(
            *(ctypes.pointer(tensor) for tensor in output_tensors)
        )
        return_code = self._library.npu_tvm_runtime_invoke(
            ctypes.byref(model),
            input_pointers,
            len(input_tensors),
            output_pointers,
            len(output_tensors),
        )
        if return_code != 0:
            raise QwenInt8Error(
                f"driver/CModel invocation failed with status {return_code}"
            )
        return output_arrays


class FloatLinear:
    name = "float32"

    def __init__(self) -> None:
        self.linear_calls = 0
        self.weight_bytes = 0

    def linear(self, source: np.ndarray, weight: np.ndarray) -> np.ndarray:
        self.linear_calls += 1
        self.weight_bytes += int(weight.size * weight.dtype.itemsize)
        return np.asarray(source, dtype=np.float32) @ np.asarray(
            weight, dtype=np.float32
        ).T

    def metrics(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "linear_calls": self.linear_calls,
            "weight_bytes": self.weight_bytes,
        }


def qwen_linear_bits(
    requested_bits: int, weight_name: str, *, model_type: str = "qwen3"
) -> int:
    """Return the validated Qwen precision for one projection.

    Qwen3-0.6B does not tolerate naive W4A4 quantization in its SwiGLU MLP.
    Keep those three projections at INT8 until a calibrated INT4 transform is
    available.  Attention and the tied vocabulary projection retain W4A4.
    An empty name is used by isolated MatMul tests and means exactly the
    requested width.
    """

    if model_type == "qwen3" and requested_bits == 4 and weight_name and ".mlp." in weight_name:
        return 8
    return requested_bits


class NumpyInt8Linear:
    def __init__(
        self, *, bits: int = 8, group_size: int = 32, model_type: str = "qwen3"
    ) -> None:
        if bits not in (4, 8):
            raise QwenInt8Error("linear quantization width must be 4 or 8")
        if group_size <= 0:
            raise QwenInt8Error("quantization group size must be positive")
        self.bits = bits
        self.group_size = group_size
        self.model_type = model_type
        self.name = f"numpy-int{bits}-group{group_size}"
        self.linear_calls = 0
        self.matrix_invocations = 0
        self.weight_bytes = 0
        self.calls_by_bits = {4: 0, 8: 0}

    def linear(self, source: np.ndarray, weight: np.ndarray) -> np.ndarray:
        return self.linear_named(source, weight, "")

    def linear_named(
        self, source: np.ndarray, weight: np.ndarray, weight_name: str
    ) -> np.ndarray:
        source_f32 = np.asarray(source, dtype=np.float32)
        weight_f32 = np.asarray(weight, dtype=np.float32)
        if source_f32.ndim != 2 or weight_f32.ndim != 2:
            raise QwenInt8Error("linear tensors must be rank two")
        if source_f32.shape[1] != weight_f32.shape[1]:
            raise QwenInt8Error("linear input and weight dimensions do not match")
        bits = qwen_linear_bits(
            self.bits, weight_name, model_type=self.model_type
        )
        quantize_rows = symmetric_int4_per_row if bits == 4 else symmetric_int8_per_row
        quantize_weight = symmetric_int4_per_output if bits == 4 else symmetric_int8_per_output
        output = np.zeros((source_f32.shape[0], weight_f32.shape[0]), dtype=np.float32)
        self.linear_calls += 1
        self.calls_by_bits[bits] += 1
        for start in range(0, source_f32.shape[1], self.group_size):
            stop = min(start + self.group_size, source_f32.shape[1])
            qsource, source_scale = quantize_rows(source_f32[:, start:stop])
            qweight, weight_scale = quantize_weight(weight_f32[:, start:stop])
            accumulator = qsource.astype(np.int32) @ qweight.astype(np.int32).T
            output += accumulator.astype(np.float32) * (
                source_scale[:, None] * weight_scale[None, :]
            )
            self.matrix_invocations += 1
            self.weight_bytes += (qweight.size * bits + 7) // 8
        return output

    def metrics(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "linear_calls": self.linear_calls,
            "matrix_invocations": self.matrix_invocations,
            "activation_scale_scope": "per_token_k_group",
            "weight_scale_scope": "per_output_channel_k_group",
            "linear_bits": self.bits,
            "quant_group_size": self.group_size,
            "linear_calls_by_bits": self.calls_by_bits,
            "precision_policy": (
                "w4a4_all_linears"
                if self.bits == 4 and self.model_type == "qwen2"
                else "w4a4_attention_and_lm_head_w8a8_mlp"
                if self.bits == 4
                else "w8a8"
            ),
            "packed_weight_bytes": self.weight_bytes,
        }


class CModelInt8Linear:
    def __init__(
        self,
        *,
        verify: bool = False,
        bits: int = 8,
        group_size: int = 32,
        model_type: str = "qwen3",
    ) -> None:
        if bits not in (4, 8):
            raise QwenInt8Error("linear quantization width must be 4 or 8")
        if group_size <= 0:
            raise QwenInt8Error("quantization group size must be positive")
        self.bits = bits
        self.group_size = group_size
        self.model_type = model_type
        self.name = f"npu-cmodel-int{bits}-group{group_size}"
        self._templates_by_bits = {
            4: RelaxMatmulTemplates(dtype="int4"),
            8: RelaxMatmulTemplates(dtype="int8"),
        }
        self.templates = self._templates_by_bits[bits]
        self.runtime = CModelRuntime()
        self.verify = verify
        self.linear_calls = 0
        self.matrix_invocations = 0
        self.weight_bytes = 0
        self.command_count = 0
        self.calls_by_bits = {4: 0, 8: 0}

    def close(self) -> None:
        self.runtime.close()

    def __enter__(self) -> CModelInt8Linear:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def linear(self, source: np.ndarray, weight: np.ndarray) -> np.ndarray:
        return self.linear_named(source, weight, "")

    def linear_named(
        self, source: np.ndarray, weight: np.ndarray, weight_name: str
    ) -> np.ndarray:
        source_f32 = np.asarray(source, dtype=np.float32)
        weight_f32 = np.asarray(weight, dtype=np.float32)
        if source_f32.ndim != 2 or weight_f32.ndim != 2:
            raise QwenInt8Error("linear tensors must be rank two")
        rows, inner = source_f32.shape
        columns, weight_inner = weight_f32.shape
        if inner != weight_inner:
            raise QwenInt8Error("linear input and weight dimensions do not match")
        bits = qwen_linear_bits(
            self.bits, weight_name, model_type=self.model_type
        )
        dtype = f"int{bits}"
        quantize_rows = symmetric_int4_per_row if bits == 4 else symmetric_int8_per_row
        quantize_weight = symmetric_int4_per_output if bits == 4 else symmetric_int8_per_output
        select_columns = select_direct_int4_column_block if bits == 4 else select_direct_int8_column_block
        output = np.zeros((rows, columns), dtype=np.float32)
        self.linear_calls += 1
        self.calls_by_bits[bits] += 1
        for group_start in range(0, inner, self.group_size):
            group_stop = min(group_start + self.group_size, inner)
            group_width = group_stop - group_start
            qsource, source_scale = quantize_rows(
                source_f32[:, group_start:group_stop]
            )
            qweight, weight_scale = quantize_weight(
                weight_f32[:, group_start:group_stop]
            )
            self.weight_bytes += (qweight.size * bits + 7) // 8
            column_block = (
                select_columns([(group_width, columns)], rows)
                if rows <= 64 else columns
            )
            runtime_source = pack_int4_rows(qsource) if bits == 4 else qsource
            for column_start in range(0, columns, column_block):
                column_stop = min(column_start + column_block, columns)
                block_weight = qweight[column_start:column_stop]
                template = self._templates_by_bits[bits].get(
                    rows, group_width, block_weight.shape[0]
                )
                constants = template.constant_image(
                    pack_matrix_b(block_weight.T, dtype=dtype)
                )
                accumulator = self.runtime.invoke(
                    template, constants, runtime_source
                )
                if self.verify:
                    expected = (
                        qsource.astype(np.int32)
                        @ block_weight.astype(np.int32).T
                    )
                    if not np.array_equal(accumulator, expected):
                        mismatch = int(np.count_nonzero(accumulator != expected))
                        raise QwenInt8Error(
                            "NPU MatMul differs from INT32 reference at "
                            f"{mismatch} elements"
                        )
                output[:, column_start:column_stop] += (
                    accumulator.astype(np.float32)
                    * (
                        source_scale[:, None]
                        * weight_scale[None, column_start:column_stop]
                    )
                )
                self.matrix_invocations += 1
                self.command_count += len(template.result.command_image) // 16
        return output

    def metrics(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "linear_calls": self.linear_calls,
            "matrix_invocations": self.matrix_invocations,
            "runtime_invocations": self.matrix_invocations,
            "activation_scale_scope": "per_token_k_group",
            "weight_scale_scope": "per_output_channel_k_group",
            "linear_bits": self.bits,
            "quant_group_size": self.group_size,
            "linear_calls_by_bits": self.calls_by_bits,
            "precision_policy": (
                "w4a4_all_linears"
                if self.bits == 4 and self.model_type == "qwen2"
                else "w4a4_attention_and_lm_head_w8a8_mlp"
                if self.bits == 4
                else "w8a8"
            ),
            "packed_weight_bytes": self.weight_bytes,
            "submitted_commands": self.command_count,
            **self.runtime.counters(),
        }


class QwenCheckpoint:
    """Lazy tensor access for one dense safetensors checkpoint."""

    def __init__(self, model_dir: Path) -> None:
        try:
            from safetensors import safe_open
        except ImportError as error:
            raise QwenInt8Error("safetensors is required") from error
        model_path = model_dir / "model.safetensors"
        if not model_path.is_file():
            raise QwenInt8Error(
                f"{model_path} is required; sharded checkpoints are not accepted"
            )
        self._context = safe_open(model_path, framework="pt", device="cpu")
        self._handle = self._context.__enter__()
        self.keys = frozenset(self._handle.keys())

    def close(self) -> None:
        if self._context is not None:
            self._context.__exit__(None, None, None)
            self._context = None

    def __enter__(self) -> QwenCheckpoint:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def tensor(
        self,
        name: str,
        row_range: tuple[int, int] | None = None,
    ) -> np.ndarray:
        if name not in self.keys:
            raise QwenInt8Error(f"checkpoint tensor {name!r} is missing")
        if row_range is None:
            value = self._handle.get_tensor(name)
        else:
            start, stop = row_range
            value = self._handle.get_slice(name)[start:stop]
        return np.ascontiguousarray(value.float().cpu().numpy())


def rms_norm(values: np.ndarray, weight: np.ndarray, epsilon: float) -> np.ndarray:
    values_f32 = np.asarray(values, dtype=np.float32)
    variance = np.mean(values_f32 * values_f32, axis=-1, keepdims=True)
    return values_f32 * (1.0 / np.sqrt(variance + epsilon)) * weight


def apply_rope(
    values: np.ndarray,
    positions: np.ndarray,
    theta: float,
) -> np.ndarray:
    head_dim = values.shape[-1]
    inverse_frequency = 1.0 / (
        theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim)
    )
    frequency = np.outer(positions.astype(np.float32), inverse_frequency)
    embedding = np.concatenate((frequency, frequency), axis=-1)
    cosine = np.cos(embedding)[None, :, :]
    sine = np.sin(embedding)[None, :, :]
    half = head_dim // 2
    rotated = np.concatenate((-values[..., half:], values[..., :half]), axis=-1)
    return values * cosine + rotated * sine


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values, axis=-1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / np.sum(exponent, axis=-1, keepdims=True)


class Qwen3Runner:
    def __init__(
        self,
        checkpoint: QwenCheckpoint,
        config: Qwen3Config,
        linear_backend: Any,
        *,
        vocab_chunk: int = 4096,
    ) -> None:
        maximum_vocab_chunk = (1 << 24) // config.hidden_size
        if vocab_chunk <= 0 or vocab_chunk > maximum_vocab_chunk:
            raise QwenInt8Error(
                f"vocab_chunk must be in 1..{maximum_vocab_chunk} so each "
                "weight window fits the 24-bit NPU region offset"
            )
        self.checkpoint = checkpoint
        self.config = config
        self.linear_backend = linear_backend
        self.vocab_chunk = vocab_chunk

    def _weight(self, name: str) -> np.ndarray:
        return self.checkpoint.tensor(name)

    def _embedding(self, token_ids: Sequence[int]) -> np.ndarray:
        rows = []
        name = "model.embed_tokens.weight"
        for token_id in token_ids:
            if token_id < 0 or token_id >= self.config.vocab_size:
                raise QwenInt8Error(f"token id {token_id} is outside the vocabulary")
            rows.append(self.checkpoint.tensor(name, (token_id, token_id + 1)))
        return np.concatenate(rows, axis=0)

    def _linear(self, values: np.ndarray, name: str) -> np.ndarray:
        named = getattr(self.linear_backend, "linear_named", None)
        if named is not None:
            return named(values, self._weight(name), name)
        return self.linear_backend.linear(values, self._weight(name))

    def _attention(self, values: np.ndarray, layer: int) -> np.ndarray:
        config = self.config
        prefix = f"model.layers.{layer}.self_attn"
        query = self._linear(values, f"{prefix}.q_proj.weight")
        key = self._linear(values, f"{prefix}.k_proj.weight")
        value = self._linear(values, f"{prefix}.v_proj.weight")
        tokens = values.shape[0]
        query = query.reshape(tokens, config.num_attention_heads, config.head_dim)
        key = key.reshape(tokens, config.num_key_value_heads, config.head_dim)
        value = value.reshape(tokens, config.num_key_value_heads, config.head_dim)
        query = np.transpose(query, (1, 0, 2))
        key = np.transpose(key, (1, 0, 2))
        value = np.transpose(value, (1, 0, 2))
        if config.has_qk_norm:
            query = rms_norm(
                query,
                self._weight(f"{prefix}.q_norm.weight"),
                config.rms_norm_eps,
            )
            key = rms_norm(
                key,
                self._weight(f"{prefix}.k_norm.weight"),
                config.rms_norm_eps,
            )
        positions = np.arange(tokens, dtype=np.int32)
        query = apply_rope(query, positions, config.rope_theta)
        key = apply_rope(key, positions, config.rope_theta)
        repeats = config.num_attention_heads // config.num_key_value_heads
        key = np.repeat(key, repeats, axis=0)
        value = np.repeat(value, repeats, axis=0)
        scores = query @ np.transpose(key, (0, 2, 1))
        scores *= 1.0 / math.sqrt(config.head_dim)
        causal = np.triu(np.ones((tokens, tokens), dtype=bool), k=1)
        scores = np.where(causal[None, :, :], -np.inf, scores)
        context = softmax(scores) @ value
        context = np.transpose(context, (1, 0, 2)).reshape(tokens, -1)
        return self._linear(context, f"{prefix}.o_proj.weight")

    def _feed_forward(self, values: np.ndarray, layer: int) -> np.ndarray:
        prefix = f"model.layers.{layer}.mlp"
        gate = self._linear(values, f"{prefix}.gate_proj.weight")
        up = self._linear(values, f"{prefix}.up_proj.weight")
        silu = gate / (1.0 + np.exp(-np.clip(gate, -80.0, 80.0)))
        return self._linear(silu * up, f"{prefix}.down_proj.weight")

    def _logits(self, hidden: np.ndarray) -> np.ndarray:
        last = hidden[-1:, :]
        chunks = []
        embedding_name = "model.embed_tokens.weight"
        for start in range(0, self.config.vocab_size, self.vocab_chunk):
            stop = min(start + self.vocab_chunk, self.config.vocab_size)
            weight = self.checkpoint.tensor(embedding_name, (start, stop))
            named = getattr(self.linear_backend, "linear_named", None)
            chunk = (
                named(last, weight, "lm_head")
                if named is not None
                else self.linear_backend.linear(last, weight)
            )
            chunks.append(chunk.reshape(-1))
        return np.concatenate(chunks)

    def forward(self, token_ids: Sequence[int]) -> np.ndarray:
        if not token_ids:
            raise QwenInt8Error("at least one token is required")
        values = self._embedding(token_ids)
        for layer in range(self.config.num_hidden_layers):
            prefix = f"model.layers.{layer}"
            residual = values
            normalized = rms_norm(
                values,
                self._weight(f"{prefix}.input_layernorm.weight"),
                self.config.rms_norm_eps,
            )
            values = residual + self._attention(normalized, layer)
            residual = values
            normalized = rms_norm(
                values,
                self._weight(f"{prefix}.post_attention_layernorm.weight"),
                self.config.rms_norm_eps,
            )
            values = residual + self._feed_forward(normalized, layer)
        values = rms_norm(
            values,
            self._weight("model.norm.weight"),
            self.config.rms_norm_eps,
        )
        return self._logits(values)


def resolve_model(source: str, *, local_only: bool) -> Path:
    local = Path(source).expanduser()
    if local.is_dir():
        return local.resolve()
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise QwenInt8Error("huggingface_hub is required for model download") from error
    try:
        return Path(
            snapshot_download(
                repo_id=source,
                allow_patterns=(
                    "config.json",
                    "generation_config.json",
                    "model.safetensors",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "vocab.json",
                    "merges.txt",
                ),
                local_files_only=local_only,
            )
        ).resolve()
    except Exception as error:
        raise QwenInt8Error(f"cannot resolve model {source!r}: {error}") from error


def chat_template_token_ids(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    enable_thinking: bool,
) -> list[int]:
    """Normalize tokenizer chat-template results to one flat token list."""

    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    if isinstance(encoded, Mapping):
        if "input_ids" not in encoded:
            raise QwenInt8Error("chat template result has no input_ids")
        encoded = encoded["input_ids"]
    to_list = getattr(encoded, "tolist", None)
    if to_list is not None:
        encoded = to_list()
    if not isinstance(encoded, (list, tuple)):
        raise QwenInt8Error("chat template did not return a token sequence")
    if encoded and isinstance(encoded[0], (list, tuple)):
        if len(encoded) != 1:
            raise QwenInt8Error("chat template returned more than one token sequence")
        encoded = encoded[0]
    try:
        return [int(item) for item in encoded]
    except (TypeError, ValueError) as error:
        raise QwenInt8Error("chat template returned invalid token IDs") from error


def token_ids_from_args(args: argparse.Namespace, model_dir: Path) -> list[int]:
    if args.token_ids:
        try:
            result = [int(item, 0) for item in args.token_ids.split(",")]
        except ValueError as error:
            raise QwenInt8Error("--token-ids must be comma-separated integers") from error
        return result
    if args.prompt is None:
        return [151643]
    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise QwenInt8Error("transformers is required for prompt tokenization") from error
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    encoded = chat_template_token_ids(
        tokenizer,
        [{"role": "user", "content": args.prompt}],
        enable_thinking=False,
    )
    if args.max_input_tokens is not None and len(encoded) > args.max_input_tokens:
        raise QwenInt8Error(
            f"prompt has {len(encoded)} tokens, exceeding --max-input-tokens"
        )
    return [int(item) for item in encoded]


def compare_logits(reference: np.ndarray, actual: np.ndarray) -> dict[str, Any]:
    if reference.shape != actual.shape:
        raise QwenInt8Error("reference and INT8 logits have different shapes")
    reference_f64 = reference.astype(np.float64)
    actual_f64 = actual.astype(np.float64)
    denominator = float(np.linalg.norm(reference_f64) * np.linalg.norm(actual_f64))
    cosine = float(np.dot(reference_f64, actual_f64) / denominator) if denominator else 1.0
    reference_top5 = np.argsort(reference)[-5:][::-1]
    actual_top5 = np.argsort(actual)[-5:][::-1]
    return {
        "reference_token": int(reference_top5[0]),
        "int8_token": int(actual_top5[0]),
        "top1_match": bool(reference_top5[0] == actual_top5[0]),
        "top5_overlap": len(set(reference_top5) & set(actual_top5)),
        "cosine_similarity": cosine,
        "mean_absolute_error": float(np.mean(np.abs(reference_f64 - actual_f64))),
        "maximum_absolute_error": float(np.max(np.abs(reference_f64 - actual_f64))),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--backend", choices=("numpy", "cmodel"), default="cmodel")
    parser.add_argument("--linear-bits", type=int, choices=(4, 8), default=4,
                        help="use validated INT4 mixed precision or uniform INT8; default: 4")
    parser.add_argument("--quant-group-size", type=int, default=32,
                        help="K-axis scale group size; default: 32")
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--prompt")
    input_group.add_argument("--token-ids")
    parser.add_argument("--max-input-tokens", type=int, default=8)
    parser.add_argument("--vocab-chunk", type=int, default=4096)
    parser.add_argument("--compare-float", action="store_true")
    parser.add_argument("--require-top1-match", action="store_true")
    parser.add_argument("--verify-matmul", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.require_top1_match and not args.compare_float:
        raise QwenInt8Error("--require-top1-match requires --compare-float")
    model_dir = resolve_model(args.model, local_only=args.local_files_only)
    config = Qwen3Config.load(model_dir)
    token_ids = token_ids_from_args(args, model_dir)
    reference_logits = None
    with QwenCheckpoint(model_dir) as checkpoint:
        if args.compare_float:
            reference_backend = FloatLinear()
            reference_logits = Qwen3Runner(
                checkpoint,
                config,
                reference_backend,
                vocab_chunk=args.vocab_chunk,
            ).forward(token_ids)
            reference_metrics = reference_backend.metrics()
        else:
            reference_metrics = None

        backend: Any
        if args.backend == "numpy":
            backend = NumpyInt8Linear(
                bits=args.linear_bits,
                group_size=args.quant_group_size,
                model_type=config.model_type,
            )
        else:
            backend = CModelInt8Linear(
                verify=args.verify_matmul,
                bits=args.linear_bits,
                group_size=args.quant_group_size,
                model_type=config.model_type,
            )
        try:
            int8_logits = Qwen3Runner(
                checkpoint,
                config,
                backend,
                vocab_chunk=args.vocab_chunk,
            ).forward(token_ids)
            backend_metrics = backend.metrics()
        finally:
            close = getattr(backend, "close", None)
            if close is not None:
                close()

    summary: dict[str, Any] = {
        "model": config.model_type,
        "input_token_ids": token_ids,
        "output_token_id": int(np.argmax(int8_logits)),
        "backend": backend_metrics,
    }
    if reference_logits is not None:
        comparison = compare_logits(reference_logits, int8_logits)
        summary["float_reference"] = reference_metrics
        summary["comparison"] = comparison
        if args.require_top1_match and not comparison["top1_match"]:
            raise QwenInt8Error(
                f"INT{args.linear_bits} and float32 next-token results differ: "
                f"{comparison['int8_token']} != {comparison['reference_token']}"
            )
    rendered = json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False)
    print(rendered)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, subprocess.CalledProcessError, QwenInt8Error) as error:
        raise SystemExit(f"Qwen3 quantized inference failed: {error}") from error
