"""Lower an affine AWQ GEMM tensor to native Direct Matrix W4A8 commands.

This module is model-neutral.  A checkpoint reader supplies the three standard
AutoAWQ GEMM tensors (``qweight``, ``qzeros`` and ``scales``) plus compile-time
activation/output quantization.  The result contains Direct-packed signed INT4
weights, fixed ``MQR1``/compact ``MQR2`` records and a static DMA/Matrix dependency
schedule.  Model parameters stay in DDR; the NPU DMA stages two ping-pong
records into the small L1 parameter window without CPU copies or per-command
CSR writes.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from compiler.traditional.npu_model_compiler import pack_direct_panel_b_values
from compiler.tvm_backend.quantization_contract import (
    MATRIX_COMPACT_REQUANT_RECORD_BYTES,
    MATRIX_COMPACT_REQUANT_RECORD_SLOTS,
    MATRIX_REQUANT_CHANNELS,
    MATRIX_REQUANT_RECORD_BYTES,
    MATRIX_REQUANT_RECORD_SLOTS,
    MATRIX_REQUANT_SLOT_BYTES,
    MATRIX_ULTRA_COMPACT_REQUANT_RECORD_BYTES,
    MATRIX_ULTRA_COMPACT_REQUANT_RECORD_SLOTS,
    MatrixRequantEntry,
    MatrixRequantHeader,
    QuantizationContractError,
    matrix_fixed_point,
    pack_matrix_compact_requant_record,
    pack_matrix_requant_record,
    pack_matrix_ultra_compact_requant_record,
)


AWQ_BITS = 4
AWQ_VALUES_PER_WORD = 32 // AWQ_BITS
AWQ_REVERSE_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)
MATRIX_REQUANT_PROFILE_MAX = 1023
MATRIX_REQUANT_PROFILE_LAST_START = (
    MATRIX_REQUANT_PROFILE_MAX + 1 - MATRIX_REQUANT_RECORD_SLOTS
)


@dataclasses.dataclass(frozen=True)
class AwqGemmWeights:
    """Canonical unpacked AutoAWQ GEMM tensors.

    ``codes`` and ``zero_points`` retain their source UINT4 domain.  AutoAWQ
    GEMM ``qzeros`` already contains the actual zero point after unpacking;
    the ``-1`` convention belongs only to conversion into ExLlama layout and
    must not be applied here.  The signed views subtract eight from both
    values, preserving ``scale * (code - zero_point)`` exactly.
    """

    codes: np.ndarray
    zero_points: np.ndarray
    scales: np.ndarray
    group_size: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.group_size, bool)
            or not isinstance(self.group_size, int)
            or self.group_size <= 0
        ):
            raise QuantizationContractError("AWQ group_size must be positive")
        codes = np.asarray(self.codes)
        zero_points = np.asarray(self.zero_points)
        scales = np.asarray(self.scales)
        if codes.ndim != 2 or codes.shape[0] <= 0 or codes.shape[1] <= 0:
            raise QuantizationContractError("AWQ codes must be a non-empty matrix")
        groups = (codes.shape[0] + self.group_size - 1) // self.group_size
        if zero_points.shape != (groups, codes.shape[1]) or scales.shape != zero_points.shape:
            raise QuantizationContractError("AWQ zero points/scales do not match codes")
        if np.any(codes < 0) or np.any(codes > 15):
            raise QuantizationContractError("AWQ weight code is outside UINT4")
        if np.any(zero_points < 0) or np.any(zero_points > 15):
            raise QuantizationContractError("AWQ weight zero point is outside UINT4")
        if not np.all(np.isfinite(scales)) or np.any(scales <= 0.0):
            raise QuantizationContractError("AWQ scales must be positive and finite")

    @property
    def k(self) -> int:
        return int(self.codes.shape[0])

    @property
    def n(self) -> int:
        return int(self.codes.shape[1])

    @property
    def group_count(self) -> int:
        return int(self.zero_points.shape[0])

    @property
    def signed_codes(self) -> np.ndarray:
        return np.ascontiguousarray(self.codes.astype(np.int8) - 8)

    @property
    def signed_zero_points(self) -> np.ndarray:
        return np.ascontiguousarray(self.zero_points.astype(np.int8) - 8)


@dataclasses.dataclass(frozen=True)
class MatrixRequantProfileWindow:
    """Validated L1 profile window addressed by ten-bit 64-byte slots."""

    param_l1_base: int
    param_l1_limit: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.param_l1_base, bool)
            or isinstance(self.param_l1_limit, bool)
            or not isinstance(self.param_l1_base, int)
            or not isinstance(self.param_l1_limit, int)
        ):
            raise QuantizationContractError("Matrix parameter bounds must be integers")
        if self.param_l1_base < 0 or self.param_l1_base % MATRIX_REQUANT_SLOT_BYTES:
            raise QuantizationContractError("PARAM_L1_BASE must be 64-byte aligned")
        if self.param_l1_limit <= self.param_l1_base or self.param_l1_limit % 8:
            raise QuantizationContractError(
                "PARAM_L1_LIMIT must be an aligned address above PARAM_L1_BASE"
            )
        if self.param_l1_limit > 1 << 20:
            raise QuantizationContractError("Matrix parameter window exceeds L1")

    def record_address(
        self, profile_slot: int, *, record_bytes: int = MATRIX_REQUANT_RECORD_BYTES
    ) -> int:
        if record_bytes not in (
            MATRIX_REQUANT_RECORD_BYTES,
            MATRIX_COMPACT_REQUANT_RECORD_BYTES,
            MATRIX_ULTRA_COMPACT_REQUANT_RECORD_BYTES,
        ):
            raise QuantizationContractError("unsupported Matrix profile size")
        record_slots = record_bytes // MATRIX_REQUANT_SLOT_BYTES
        last_start = MATRIX_REQUANT_PROFILE_MAX + 1 - record_slots
        if (
            isinstance(profile_slot, bool)
            or not isinstance(profile_slot, int)
            or not 1 <= profile_slot <= last_start
        ):
            raise QuantizationContractError(
                f"Matrix profile start slot must be in 1..{last_start}"
            )
        address = self.param_l1_base + profile_slot * MATRIX_REQUANT_SLOT_BYTES
        if address + record_bytes > self.param_l1_limit:
            raise QuantizationContractError(
                f"Matrix profile {profile_slot} exceeds PARAM_L1_LIMIT"
            )
        return address

    def validate_nonoverlapping(
        self,
        profile_slots: Sequence[int],
        *,
        record_bytes: int = MATRIX_REQUANT_RECORD_BYTES,
    ) -> tuple[int, ...]:
        if any(isinstance(value, bool) or not isinstance(value, int) for value in profile_slots):
            raise QuantizationContractError("Matrix profile slots must be integers")
        slots = tuple(profile_slots)
        occupied: set[int] = set()
        record_slots = record_bytes // MATRIX_REQUANT_SLOT_BYTES
        for slot in slots:
            self.record_address(slot, record_bytes=record_bytes)
            record_range = set(range(slot, slot + record_slots))
            if occupied & record_range:
                raise QuantizationContractError("Matrix profile records overlap")
            occupied.update(record_range)
        return slots

    def allocate_static(self, record_count: int, *, first_slot: int = 1) -> tuple[int, ...]:
        """Allocate resident records in non-overlapping three-slot strides."""

        if isinstance(record_count, bool) or not isinstance(record_count, int) or record_count < 0:
            raise QuantizationContractError("Matrix record count must be nonnegative")
        slots = tuple(
            first_slot + index * MATRIX_REQUANT_RECORD_SLOTS
            for index in range(record_count)
        )
        return self.validate_nonoverlapping(slots)


@dataclasses.dataclass(frozen=True)
class MatrixParameterDma:
    name: str
    record_index: int
    ddr_address: int
    l1_address: int
    byte_count: int
    profile_slot: int
    wait_for: tuple[str, ...]
    completion_event: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "engine": "dma",
            "opcode": "COPY_1D",
            "src": {"space": "ddr", "addr": self.ddr_address},
            "dst": {"space": "l1", "addr": self.l1_address},
            "bytes": self.byte_count,
            "conversion": "none",
            "requires_param_lock": 0,
            "profile_slot": self.profile_slot,
            "depends_on": list(self.wait_for),
            "completion_event": self.completion_event,
        }


@dataclasses.dataclass(frozen=True)
class DirectMatrixRequantCommand:
    name: str
    group_index: int
    column_start: int
    n: int
    k_start: int
    k: int
    a_byte_offset: int
    a_region_bytes: int
    b_byte_offset: int
    b_region_bytes: int
    c_byte_offset: int
    output_dtype: str
    requant_profile: int
    accumulate_c: bool
    wait_for: tuple[str, ...]
    completion_event: str
    compact_requant_profile: bool = False
    ultra_compact_requant_profile: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "engine": "matrix",
            "opcode": "DIRECT_GEMM",
            "depends_on": list(self.wait_for),
            "completion_event": self.completion_event,
            "common": {
                "src0": {
                    "space": "l1",
                    "tensor": "activation",
                    "byte_offset": self.a_byte_offset,
                    "region_bytes": self.a_region_bytes,
                    "dtype": "int8",
                },
                "src1": {
                    "space": "l1",
                    "tensor": "direct_signed_int4_weight",
                    "byte_offset": self.b_byte_offset,
                    "region_bytes": self.b_region_bytes,
                    "dtype": "int4",
                },
                "dst": {
                    "space": "l1",
                    "tensor": "output",
                    "byte_offset": self.c_byte_offset,
                    "region_bytes": MATRIX_REQUANT_SLOT_BYTES,
                    "dtype": self.output_dtype,
                },
                "round_mode": "nearest_even",
                "saturate_enable": True,
            },
            "matrix": {
                "m": 1,
                "n": self.n,
                "k": self.k,
                "b_int4": True,
                "compact_a": True,
                "compact_c": True,
                "accumulate_c": self.accumulate_c,
                "requant_profile": self.requant_profile,
                "compact_requant_profile": self.compact_requant_profile,
                "ultra_compact_requant_profile": self.ultra_compact_requant_profile,
            },
            "planning": {
                "awq_group_index": self.group_index,
                "k_start": self.k_start,
                "column_start": self.column_start,
                "requant_owner": "matrix",
                "group_accumulation": "post_scale_int32",
            },
        }


@dataclasses.dataclass(frozen=True)
class AwqW4A8Lowering:
    """Static artifacts and dependency graph for one M=1 AWQ Linear."""

    name: str
    k: int
    n: int
    group_size: int
    packed_weight: bytes
    mqr1_ddr_image: bytes
    profile_window: MatrixRequantProfileWindow
    parameter_dmas: tuple[MatrixParameterDma, ...]
    matrix_commands: tuple[DirectMatrixRequantCommand, ...]
    requant_record_format: str = "MQR1"
    requant_record_bytes: int = MATRIX_REQUANT_RECORD_BYTES
    requant_record_slots: int = MATRIX_REQUANT_RECORD_SLOTS

    def schedule(self) -> tuple[dict[str, Any], ...]:
        operations: list[dict[str, Any]] = []
        for dma, matrix in zip(self.parameter_dmas, self.matrix_commands):
            operations.extend((dma.as_dict(), matrix.as_dict()))
        return tuple(operations)

    def parameter_contract(self) -> dict[str, Any]:
        return {
            "record_format": self.requant_record_format,
            "record_bytes": self.requant_record_bytes,
            "profile_slot_bytes": MATRIX_REQUANT_SLOT_BYTES,
            "record_slots": self.requant_record_slots,
            "param_l1_base": self.profile_window.param_l1_base,
            "param_l1_limit": self.profile_window.param_l1_limit,
            "param_lock": 0,
            "csr_policy": "configure_once_while_idle",
            "staging_owner": "npu_dma",
            "overwrite_protection": "event_dependency",
        }

    def assembler_document(
        self,
        *,
        activation_l1_base: int,
        weight_l1_base: int,
        output_l1_base: int,
        target: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Materialize the staging schedule as assembler-ready static IR.

        Activation and Direct-packed weight bytes are assumed to be resident
        in L1.  Parameter records stay in DDR until an NPU ``COPY_1D`` stages
        them.  Matrix waits for that copy, and reuse of a three-slot profile
        waits for the preceding Matrix consumer, so no CPU copy or dynamic
        parameter CSR update is needed.
        """

        for field, address in (
            ("activation_l1_base", activation_l1_base),
            ("weight_l1_base", weight_l1_base),
            ("output_l1_base", output_l1_base),
        ):
            if isinstance(address, bool) or not isinstance(address, int) or address < 0:
                raise QuantizationContractError(
                    f"{field} must be a nonnegative integer"
                )
            if address % MATRIX_REQUANT_SLOT_BYTES:
                raise QuantizationContractError(f"{field} must be 64-byte aligned")

        tensors: dict[str, dict[str, Any]] = {}
        operations: list[dict[str, Any]] = []
        for index, (dma, matrix) in enumerate(
            zip(self.parameter_dmas, self.matrix_commands, strict=True)
        ):
            ddr_name = f"mqr1_ddr_{index}"
            profile_name = f"mqr1_profile_{index}"
            a_name = f"activation_{index}"
            b_name = f"weight_{index}"
            c_name = f"output_{index}"
            tensors[ddr_name] = {
                "addr": dma.ddr_address,
                "space": "ddr",
                "dtype": "int8",
                "region_bytes": MATRIX_REQUANT_RECORD_BYTES,
            }
            tensors[profile_name] = {
                "addr": dma.l1_address,
                "space": "l1",
                "dtype": "int8",
                "region_bytes": MATRIX_REQUANT_RECORD_BYTES,
            }
            tensors[a_name] = {
                "addr": activation_l1_base + matrix.a_byte_offset,
                "space": "l1",
                "dtype": "int8",
                "region_bytes": matrix.a_region_bytes,
            }
            tensors[b_name] = {
                "addr": weight_l1_base + matrix.b_byte_offset,
                "space": "l1",
                "dtype": "int4",
                "region_bytes": matrix.b_region_bytes,
            }
            tensors[c_name] = {
                "addr": output_l1_base + matrix.c_byte_offset,
                "space": "l1",
                "dtype": matrix.output_dtype,
                "region_bytes": MATRIX_REQUANT_SLOT_BYTES,
            }
            operations.append({
                "name": dma.name,
                "engine": "dma",
                "opcode": "COPY_1D",
                "depends_on": list(dma.wait_for),
                "fields": {
                    "common": {"src0": ddr_name, "dst": profile_name},
                    "dma": {
                        "shape": [MATRIX_REQUANT_RECORD_BYTES],
                        "count": MATRIX_REQUANT_RECORD_BYTES,
                    },
                },
            })
            operations.append({
                "name": matrix.name,
                "engine": "matrix",
                "opcode": "DIRECT_GEMM",
                "depends_on": list(matrix.wait_for),
                "fields": {
                    "common": {"src0": a_name, "src1": b_name, "dst": c_name},
                    "matrix": matrix.as_dict()["matrix"],
                },
            })
        return {
            "schema_version": 1,
            "target": dict(target or {"axi_addr_bits": 40}),
            "tensors": tensors,
            "operations": operations,
        }


def _unpack_awq_words(values: np.ndarray) -> np.ndarray:
    words = np.asarray(values)
    if words.ndim != 2 or words.dtype.kind not in "iu" or words.dtype.itemsize != 4:
        raise QuantizationContractError("AWQ packed tensor must be a rank-2 32-bit integer array")
    unsigned = words.astype(np.uint32, copy=False)
    shifts = np.arange(0, 32, AWQ_BITS, dtype=np.uint32)
    unpacked = ((unsigned[:, :, None] >> shifts) & np.uint32(0xF)).astype(np.uint8)
    unpacked = unpacked.reshape(words.shape[0], -1)
    order = np.arange(unpacked.shape[1]).reshape(-1, AWQ_VALUES_PER_WORD)
    order = order[:, AWQ_REVERSE_ORDER].reshape(-1)
    return np.ascontiguousarray(unpacked[:, order])


def unpack_awq_gemm(
    qweight: np.ndarray,
    qzeros: np.ndarray,
    scales: np.ndarray,
    *,
    group_size: int,
    g_idx: np.ndarray | None = None,
) -> AwqGemmWeights:
    """Decode standard AutoAWQ GEMM packing without dequantizing weights.

    The unpacked ``qzeros`` nibbles are the real UINT4 zero points.  Do not
    add one here: AutoAWQ applies the ``-1`` adjustment only while converting
    this GEMM layout into the separate ExLlama representation.
    """

    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
        raise QuantizationContractError("AWQ group_size must be a positive integer")
    codes = _unpack_awq_words(qweight)
    zero_points = _unpack_awq_words(qzeros)
    scale_values = np.asarray(scales)
    group_count = (codes.shape[0] + group_size - 1) // group_size
    expected_shape = (group_count, codes.shape[1])
    if zero_points.shape != expected_shape or scale_values.shape != expected_shape:
        raise QuantizationContractError(
            "AWQ qzeros/scales shape must be ceil(K/group_size) by N"
        )
    scale_values = np.asarray(scale_values, dtype=np.float64)
    if not np.all(np.isfinite(scale_values)) or np.any(scale_values <= 0.0):
        raise QuantizationContractError("AWQ scales must be positive and finite")
    if g_idx is not None:
        groups = np.asarray(g_idx)
        expected = np.arange(codes.shape[0], dtype=np.int64) // group_size
        if groups.ndim != 1 or groups.shape[0] != codes.shape[0] or not np.array_equal(groups, expected):
            raise QuantizationContractError(
                "AWQ g_idx must describe contiguous K groups"
            )
    return AwqGemmWeights(
        codes=codes,
        zero_points=zero_points,
        scales=np.ascontiguousarray(scale_values),
        group_size=group_size,
    )


def load_awq_gemm_safetensors(
    checkpoint: str | Path,
    tensor_prefix: str,
    *,
    group_size: int,
) -> AwqGemmWeights:
    """Read one AutoAWQ GEMM tensor set from a single or sharded checkpoint."""

    try:
        from safetensors import safe_open
    except ImportError as error:
        raise QuantizationContractError("safetensors is required for AWQ export") from error
    root = Path(checkpoint)
    weight_map: dict[str, str] = {}
    if root.is_file() and root.suffix == ".safetensors":
        default_file = root
    elif root.is_dir() and (root / "model.safetensors").is_file():
        default_file = root / "model.safetensors"
    elif root.is_dir() and (root / "model.safetensors.index.json").is_file():
        default_file = None
        try:
            index = json.loads(
                (root / "model.safetensors.index.json").read_text(encoding="utf-8")
            )
            weight_map = dict(index["weight_map"])
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
            raise QuantizationContractError("invalid safetensors shard index") from error
    else:
        raise QuantizationContractError("AWQ checkpoint safetensors file is missing")

    def read(name: str, *, optional: bool = False) -> np.ndarray | None:
        if default_file is not None:
            path = default_file
        else:
            relative = weight_map.get(name)
            if relative is None:
                if optional:
                    return None
                raise QuantizationContractError(f"AWQ tensor {name!r} is missing")
            path = root / relative
        try:
            with safe_open(path, framework="np") as handle:
                if name not in handle.keys():
                    if optional:
                        return None
                    raise QuantizationContractError(f"AWQ tensor {name!r} is missing")
                return np.ascontiguousarray(handle.get_tensor(name))
        except OSError as error:
            raise QuantizationContractError(f"cannot read AWQ shard {path}") from error

    qweight = read(f"{tensor_prefix}.qweight")
    qzeros = read(f"{tensor_prefix}.qzeros")
    scales = read(f"{tensor_prefix}.scales")
    g_idx = read(f"{tensor_prefix}.g_idx", optional=True)
    assert qweight is not None and qzeros is not None and scales is not None
    return unpack_awq_gemm(
        qweight, qzeros, scales, group_size=group_size, g_idx=g_idx
    )


def _positive_scale(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise QuantizationContractError(f"{name} must be positive and finite")
    return result


def lower_awq_w4a8_linear(
    name: str,
    weights: AwqGemmWeights,
    *,
    activation_scale: float,
    activation_zero_point: int,
    output_scale: float,
    output_zero_point: int,
    parameter_ddr_base: int,
    profile_window: MatrixRequantProfileWindow,
    profile_slots: Sequence[int] = (1, 4),
    output_dtype: str = "int8",
    activation_min: int | None = None,
    activation_max: int | None = None,
    compact_requant_profile: bool = False,
    ultra_compact_requant_profile: bool = False,
) -> AwqW4A8Lowering:
    """Produce Direct W4A8 commands and ping-pong-staged ``MQR1`` records.

    Each AWQ K group is scaled into the output quantization domain separately.
    Non-final groups write INT32 partials with zero output point.  Later groups
    set ``accumulate_c`` so Matrix adds the old INT32 C value *after* applying
    the current group's Q31 scale.  Only the last group packs/clamps the final
    output dtype.
    """

    if not isinstance(name, str) or not name:
        raise QuantizationContractError("AWQ Linear name must be non-empty")
    input_scale = _positive_scale(activation_scale, "activation_scale")
    result_scale = _positive_scale(output_scale, "output_scale")
    if not -128 <= activation_zero_point <= 127:
        raise QuantizationContractError("activation_zero_point must fit INT8")
    dtype_limits = {
        "int4": (-8, 7),
        "int8": (-128, 127),
        "int16": (-32768, 32767),
        "int32": (-(1 << 31), (1 << 31) - 1),
    }
    if output_dtype not in dtype_limits:
        raise QuantizationContractError("unsupported AWQ output dtype")
    output_limits = dtype_limits[output_dtype]
    if not output_limits[0] <= output_zero_point <= output_limits[1]:
        raise QuantizationContractError("output_zero_point is outside output dtype")
    final_min = output_limits[0] if activation_min is None else int(activation_min)
    final_max = output_limits[1] if activation_max is None else int(activation_max)
    if not output_limits[0] <= final_min <= final_max <= output_limits[1]:
        raise QuantizationContractError("activation clamp is outside output dtype")
    if (
        isinstance(parameter_ddr_base, bool)
        or not isinstance(parameter_ddr_base, int)
        or parameter_ddr_base < 0
        or parameter_ddr_base % MATRIX_REQUANT_SLOT_BYTES
    ):
        raise QuantizationContractError("MQR1 DDR base must be 64-byte aligned")
    if not isinstance(compact_requant_profile, bool):
        raise QuantizationContractError("compact_requant_profile must be a boolean")
    if not isinstance(ultra_compact_requant_profile, bool):
        raise QuantizationContractError(
            "ultra_compact_requant_profile must be a boolean"
        )
    if ultra_compact_requant_profile and not compact_requant_profile:
        raise QuantizationContractError(
            "ultra_compact_requant_profile requires compact_requant_profile"
        )
    record_bytes = (
        MATRIX_ULTRA_COMPACT_REQUANT_RECORD_BYTES
        if ultra_compact_requant_profile else
        MATRIX_COMPACT_REQUANT_RECORD_BYTES
        if compact_requant_profile else MATRIX_REQUANT_RECORD_BYTES
    )
    record_slots = (
        MATRIX_ULTRA_COMPACT_REQUANT_RECORD_SLOTS
        if ultra_compact_requant_profile else
        MATRIX_COMPACT_REQUANT_RECORD_SLOTS
        if compact_requant_profile else MATRIX_REQUANT_RECORD_SLOTS
    )
    staging_slots = profile_window.validate_nonoverlapping(
        profile_slots, record_bytes=record_bytes
    )
    if not staging_slots:
        raise QuantizationContractError("at least one Matrix staging profile is required")
    if compact_requant_profile and any(
        bool(slot & 0x100) != ultra_compact_requant_profile
        for slot in staging_slots
    ):
        raise QuantizationContractError(
            "compact Matrix profile slot bit 8 must select the requested MQR2/MQR3 format"
        )
    if weights.group_size % MATRIX_REQUANT_SLOT_BYTES:
        raise QuantizationContractError(
            "AWQ group_size must be a multiple of 64 for aligned Direct A slices"
        )

    signed_codes = weights.signed_codes
    signed_zeros = weights.signed_zero_points
    packed_weight = bytearray()
    records = bytearray()
    dmas: list[MatrixParameterDma] = []
    commands: list[DirectMatrixRequantCommand] = []
    previous_slot_consumer: dict[int, str] = {}
    previous_group_consumer: dict[int, str] = {}
    record_index = 0

    for group_index in range(weights.group_count):
        k_start = group_index * weights.group_size
        k_stop = min(k_start + weights.group_size, weights.k)
        group_k = k_stop - k_start
        final_group = group_index + 1 == weights.group_count
        for column_start in range(0, weights.n, MATRIX_REQUANT_CHANNELS):
            column_stop = min(column_start + MATRIX_REQUANT_CHANNELS, weights.n)
            command_n = column_stop - column_start
            weight_tile = np.ascontiguousarray(
                signed_codes[k_start:k_stop, column_start:column_stop],
                dtype=np.int8,
            )
            b_offset = len(packed_weight)
            tile_bytes = pack_direct_panel_b_values(
                weight_tile.reshape(-1).tolist(),
                group_k,
                command_n,
                "int4",
                "int8",
            )
            packed_weight.extend(tile_bytes)

            entries: list[MatrixRequantEntry] = []
            for lane in range(MATRIX_REQUANT_CHANNELS):
                column = column_start + lane
                if column < weights.n:
                    multiplier, shift = matrix_fixed_point(
                        input_scale * float(weights.scales[group_index, column])
                        / result_scale
                    )
                    weight_zero_point = int(signed_zeros[group_index, column])
                    weight_sum = (
                        int(signed_codes[k_start:k_stop, column].sum(dtype=np.int64))
                        if activation_zero_point != 0
                        else 0
                    )
                else:
                    multiplier, shift = matrix_fixed_point(1.0)
                    weight_zero_point = 0
                    weight_sum = 0
                entries.append(MatrixRequantEntry(
                    multiplier=multiplier,
                    shift=shift,
                    weight_zero_point=weight_zero_point,
                    weight_sum=weight_sum,
                ))
            record_output_dtype = output_dtype if final_group else "int32"
            header = MatrixRequantHeader(
                output_dtype=record_output_dtype,
                input_zero_point=activation_zero_point,
                output_zero_point=output_zero_point if final_group else 0,
                activation_min=final_min if final_group else -(1 << 31),
                activation_max=final_max if final_group else (1 << 31) - 1,
                group_size=group_k,
                entry_count=MATRIX_REQUANT_CHANNELS,
                per_output_channel=True,
            )
            records.extend(
                pack_matrix_ultra_compact_requant_record(header, entries)
                if ultra_compact_requant_profile
                else pack_matrix_compact_requant_record(header, entries)
                if compact_requant_profile
                else pack_matrix_requant_record(header, entries)
            )

            slot = staging_slots[record_index % len(staging_slots)]
            dma_name = (
                f"{name}.mqr2_dma.{record_index}"
                if compact_requant_profile
                else f"{name}.mqr1_dma.{record_index}"
            )
            matrix_name = f"{name}.direct.g{group_index}.n{column_start}"
            dma_wait = (
                (previous_slot_consumer[slot],)
                if slot in previous_slot_consumer else ()
            )
            dmas.append(MatrixParameterDma(
                name=dma_name,
                record_index=record_index,
                ddr_address=parameter_ddr_base + record_index * record_bytes,
                l1_address=profile_window.record_address(
                    slot, record_bytes=record_bytes
                ),
                byte_count=record_bytes,
                profile_slot=slot,
                wait_for=dma_wait,
                completion_event=f"{dma_name}.done",
            ))
            tile_index = column_start // MATRIX_REQUANT_CHANNELS
            matrix_wait = [dma_name]
            if tile_index in previous_group_consumer:
                matrix_wait.append(previous_group_consumer[tile_index])
            commands.append(DirectMatrixRequantCommand(
                name=matrix_name,
                group_index=group_index,
                column_start=column_start,
                n=command_n,
                k_start=k_start,
                k=group_k,
                a_byte_offset=k_start,
                a_region_bytes=((group_k + 7) // 8) * 8,
                b_byte_offset=b_offset,
                b_region_bytes=len(tile_bytes),
                c_byte_offset=tile_index * MATRIX_REQUANT_SLOT_BYTES,
                output_dtype=record_output_dtype,
                requant_profile=slot,
                accumulate_c=group_index != 0,
                wait_for=tuple(matrix_wait),
                completion_event=f"{matrix_name}.done",
                compact_requant_profile=compact_requant_profile,
                ultra_compact_requant_profile=ultra_compact_requant_profile,
            ))
            previous_slot_consumer[slot] = matrix_name
            previous_group_consumer[tile_index] = matrix_name
            record_index += 1

    return AwqW4A8Lowering(
        name=name,
        k=weights.k,
        n=weights.n,
        group_size=weights.group_size,
        packed_weight=bytes(packed_weight),
        mqr1_ddr_image=bytes(records),
        profile_window=profile_window,
        parameter_dmas=tuple(dmas),
        matrix_commands=tuple(commands),
        requant_record_format=(
            "MQR3" if ultra_compact_requant_profile else
            "MQR2" if compact_requant_profile else "MQR1"
        ),
        requant_record_bytes=record_bytes,
        requant_record_slots=record_slots,
    )


__all__ = [
    "AWQ_REVERSE_ORDER",
    "AwqGemmWeights",
    "AwqW4A8Lowering",
    "DirectMatrixRequantCommand",
    "MatrixParameterDma",
    "MatrixRequantProfileWindow",
    "load_awq_gemm_safetensors",
    "lower_awq_w4a8_linear",
    "unpack_awq_gemm",
]
